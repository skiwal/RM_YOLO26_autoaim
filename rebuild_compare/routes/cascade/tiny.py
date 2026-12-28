"""C2. Reduce both full-frame and per-candidate cost. Predict fractional centers & log-size."""
import argparse
import time

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from armor_color_prior import colour_energy
from armornet_model import ConvBNAct as Conv
from armornet_model import DSBlock as DS
from rebuild_compare.common import data_paths, dump, setup, split_data
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.cascade.proposal import assess, targets
from rebuild_compare.routes.cascade.train import jitter


def small_input(im):
    x = cv.resize(im, (256, 256), interpolation=cv.INTER_LINEAR)
    return np.dstack([x, colour_energy(x).clip(0, 255).astype("uint8")])


def ensure_small(s):
    path = C / (s + "_p.npy")
    if path.is_file():
        return
    from concurrent.futures import ThreadPoolExecutor

    paths, _ = data_paths(s)
    a = np.lib.format.open_memmap(path, mode="w+", shape=(len(paths), 256, 256, 4), dtype=np.uint8)

    def one(i):
        a[i] = small_input(cv.imread(str(paths[i])))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, range(len(paths))))
    a.flush()


class TProp(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(4, 12, 3, 2), Conv(12, 24, 3, 2), DS(24, 32), DS(32, 32))
        self.mid = nn.Sequential(Conv(32, 48, 3, 2), DS(48, 48))
        self.top = nn.Sequential(DS(48, 80, 2), DS(80, 80), DS(80, 80), Conv(80, 48, 1))
        self.mix = nn.Sequential(DS(48, 48), Conv(48, 32, 1))
        self.head = nn.Sequential(Conv(32, 32, 3), nn.Conv2d(32, 5, 1))
        nn.init.constant_(self.head[-1].bias[0], -2.2)

    def forward(self, x):
        f = self.stem(x)
        g = self.mid(f)
        h = self.top(g)
        g = self.mix(g + F.interpolate(h, scale_factor=2))
        return self.head(f + F.interpolate(g, scale_factor=2))


class TCls(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            Conv(3, 16, 3, 2),
            Conv(16, 32, 3, 2),
            DS(32, 40),
            DS(40, 64, 2),
            DS(64, 64),
            Conv(64, 96, 3, 2),
            DS(96, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.color = nn.Linear(128, 4)
        self.id = nn.Linear(128, 9)

    def forward(self, x):
        x = self.f(x)
        return self.color(x), self.id(x)


def decode(z, k=20):
    p = z[:, :1].float().sigmoid()
    peak = p * (p == F.max_pool2d(p, 5, 1, 2))
    score, ix = peak.flatten(1).topk(k, dim=1)
    vec = z.float().flatten(2).transpose(1, 2).gather(1, ix[..., None].expand(-1, -1, 5))
    xy = (torch.stack([ix % 64, ix // 64], 2) + 0.5 + 0.5 * vec[:, :, 3:5].tanh()) / 64
    wh = vec[:, :, 1:3].clamp(-2.5, 2.5).exp() / 16
    return torch.cat([xy, wh, score[..., None]], -1)


def get_net(task, dev):
    net = TProp() if task == "prop" else TCls()
    net.load_state_dict(
        torch.load(W / ("t_" + task + ".pt"), weights_only=True, map_location="cpu")
    )
    return net.eval().to(dev)


@torch.no_grad()
def predict(net, x, task):
    net.eval()
    a = []
    for b in x.split(48):
        y = net(b.permute(0, 3, 1, 2).float() / 255)
        if task == "prop":
            p = decode(y)
        else:
            p = y[0].argmax(1) * 9 + y[1].argmax(1)
        a.append(p.cpu().numpy())
    return np.concatenate(a)


def train(task, epochs, dev, seed):
    from armor_proposal_model import focal_heatmap_loss

    torch.manual_seed(seed)
    isprop = task == "prop"
    name = "p" if isprop else "rect"
    if isprop:
        ensure_small("train")
        ensure_small("val")
    x, v = [
        torch.as_tensor(np.load(C / (s + "_" + name + ".npy"), mmap_mode="c"), device=dev)
        for s in ("train", "val")
    ]
    if isprop:
        net = TProp()
        labs = split_data("train")[0]
        hm = targets(labs, dev)[:, 0].contiguous()
        labels = torch.as_tensor(labs, device=dev)
    else:
        net = TCls()
        labels = torch.as_tensor(np.load(C / "train_cm.npz")["all_cls"], device=dev)
    net = net.to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.0002, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00002)
    hist = []
    for ep in range(epochs):
        st = time.perf_counter()
        net.train()
        costs = []
        for ix in torch.randperm(len(x), device=dev).split(64 if isprop else 128):
            a = x[ix].permute(0, 3, 1, 2).float() / 255
            t = labels[ix]
            if not isprop:
                a, t = jitter(a, t)
            a = (a * (0.78 + 0.44 * torch.rand(len(a), 1, 1, 1, device=dev))).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = net(a.contiguous(memory_format=torch.channels_last))
            if isprop:
                z = z.float()
                heat = focal_heatmap_loss(z[:, 0], hm[ix])
                g = t[:, :, 1:3] * 64
                cc = g.floor().clamp(0, 63)
                u = z.permute(0, 2, 3, 1)[
                    torch.arange(len(a), device=dev)[:, None],
                    cc[:, :, 1].long(),
                    cc[:, :, 0].long(),
                ]
                wh = (t[:, :, 3:5] * 16).clamp(min=0.08).log()
                reg = F.smooth_l1_loss(u[:, :, 1:3], wh, reduction="none", beta=0.15).sum(2)
                cent = F.smooth_l1_loss(
                    u[:, :, 3:5].tanh() * 0.5, g - cc - 0.5, reduction="none", beta=0.15
                ).sum(2)
                use = t[:, :, 0] >= 0
                loss = heat + ((reg * 0.6 + cent * 0.4) * use).sum() / use.sum().clamp(min=1)
            else:
                loss = F.cross_entropy(z[0].float(), t // 9) + F.cross_entropy(z[1].float(), t % 9)
            loss.backward()
            opt.step()
            costs.append(loss.detach())
        sch.step()
        row = dict(
            epoch=ep + 1,
            loss=float(torch.stack(costs).mean()),
            seconds=round(time.perf_counter() - st, 2),
        )
        if ep in (0, 4, 9, epochs - 1):
            y = predict(net, v, task)
            if isprop:
                row.update(assess("val", y))
            else:
                row["gt_rect_acc"] = float(np.mean(y == np.load(C / "val_cm.npz")["all_cls"]))
            print(task, row, flush=True)
        hist.append(row)
        dump(R / ("t_" + task + "_history.json"), hist)
    torch.save(net.state_dict(), W / ("t_" + task + ".pt"))
    if isprop:
        for s, xx in [("val", v), ("train", x)]:
            bb = predict(net, xx, task)
            np.save(C / (s + "_tiny_peaks.npy"), bb)
            dump(R / ("t_prop_" + s + ".json"), assess(s, bb))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["prop", "cls"])
    p.add_argument("--epochs", type=int, default=28)
    a = p.parse_args()
    dev = setup()
    for task in a.tasks:
        train(task, a.epochs, dev, 26)
