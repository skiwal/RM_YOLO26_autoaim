"""C. Keep proposal data identical. Three corners ablations + rectified 4x9 classifier."""
import argparse
import time

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from armor_classifier import ArmorClsNet
from armor_corner_model import CornerNet
from armornet_model import ConvBNAct as Conv
from armornet_model import DSBlock as DS
from rebuild_compare.common import dump, setup
from rebuild_compare.paths import C, R, W


def classifier():
    model = ArmorClsNet()
    model.head_f = nn.Linear(128, 4)
    return model


class Spatial(nn.Module):
    """64px crop. Do not globally average the four spatial locations."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 16, 3, 2), Conv(16, 24, 3, 2), DS(24, 32), DS(32, 32))
        self.context = nn.Sequential(DS(32, 64, 2), DS(64, 64), DS(64, 64), Conv(64, 32, 1))
        self.head = nn.Sequential(DS(32, 32), nn.Conv2d(32, 4, 1))
        yy, xx = torch.meshgrid(*([torch.arange(16, dtype=torch.float32)] * 2), indexing="ij")
        self.register_buffer(
            "coords", torch.stack([xx, yy], -1).reshape(1, 1, 256, 2) / 16 + 0.5 / 16
        )

    def heat(self, x):
        a = self.stem(x)
        return self.head(a + F.interpolate(self.context(a), scale_factor=2)).flatten(2)

    def convert(self, h):
        return (h.float().softmax(-1).unsqueeze(-1) * self.coords).sum(-2).flatten(1)

    def forward(self, x):
        return self.convert(self.heat(x))


def restore(tag, dev):
    net = classifier() if tag == "cls" else (Spatial() if tag == "spatial" else CornerNet())
    net.load_state_dict(torch.load(W / ("c_" + tag + ".pt"), map_location="cpu", weights_only=True))
    return net.eval().to(dev)


def loadcache(s, tag, dev):
    name = {"cls": "rect", "old": "old"}.get(tag, "fixed")
    a = np.load(C / (s + "_" + name + ".npy"), mmap_mode="c")
    info = np.load(C / (s + "_cm.npz"))
    if tag == "spatial":
        # Block average of each 2x2 region within the exact same 128 crop.
        b = np.empty((len(a), 64, 64, 3), np.uint8)
        for i, im in enumerate(a):
            b[i] = cv.resize(im, (64, 64), interpolation=cv.INTER_AREA)
        a = b
    if tag == "cls":
        t = info["all_cls"]
    else:
        meta = info["meta"]
        t = (info["pts"] - meta[:, None, :2]) / meta[:, None, 2:] + 0.5
    return torch.as_tensor(a, device=dev), torch.as_tensor(t, device=dev), info


def jitter(x, t):
    u = torch.rand(len(x), 3, device=x.device)
    shift = (u[:, 1:] - 0.5) * 0.13
    sc = 0.94 + u[:, :1] * 0.13
    theta = torch.cat([torch.eye(2, device=x.device)[None] * sc[:, :, None], shift[:, :, None]], 2)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if t.ndim > 1:
        t = 0.5 + ((t - 0.5) - 0.5 * shift[:, None, :]) / sc[:, None, :]
    return x, t


@torch.no_grad()
def test(net, tag, dev):
    net.eval()
    x, t, m = loadcache("val", tag, dev)
    yy = []
    for xx in x.split(128):
        y = net(xx.permute(0, 3, 1, 2).float() / 255)
        if tag == "cls":
            y = y[0].argmax(-1) * 9 + y[1].argmax(-1)
        yy.append(y.detach().cpu().numpy())
    y = np.concatenate(yy)
    if tag == "cls":
        return dict(eval="GT-rectified", acc=float((y == m["all_cls"]).mean()))
    pts = (y.reshape(-1, 4, 2) - 0.5) * m["meta"][:, None, 2:] + m["meta"][:, None, :2]
    e = np.linalg.norm(pts - m["pts"], axis=-1).mean(1)
    return dict(
        hits=len(e),
        corner_mean_px=float(e.mean()),
        corner_median_px=float(np.median(e)),
        corner_p95_px=float(np.percentile(e, 95)),
        under5=int(sum(e < 5)),
        under10=int(sum(e < 10)),
    )


def train(tag, dev, epochs, batch, seed):
    torch.manual_seed(seed)
    print("train", tag, epochs, batch, flush=True)
    x, t, m = loadcache("train", tag, dev)
    net = classifier() if tag == "cls" else (Spatial() if tag == "spatial" else CornerNet())
    net = net.to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.0001, fused=dev.type == "cuda"
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    hist = []
    for ep in range(epochs):
        st = time.perf_counter()
        net.train()
        losses = []
        for ix in torch.randperm(len(x), device=dev).split(batch):
            a = x[ix].permute(0, 3, 1, 2).float() / 255
            b = t[ix]
            n = len(ix)
            if tag in ("spatial", "cls"):
                a, b = jitter(a, b)
            a = (
                a * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=dev))
                + 0.05 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
            ).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                y = (
                    net.heat(a.contiguous(memory_format=torch.channels_last))
                    if tag == "spatial"
                    else net(a.contiguous(memory_format=torch.channels_last))
                )
            if tag == "cls":
                loss = F.cross_entropy(y[0].float(), b // 9) + F.cross_entropy(y[1].float(), b % 9)
            elif tag == "spatial":
                trg = (
                    -((net.coords - b[:, :, None, :]) * 16).square().sum(-1) / (2 * 0.80**2)
                ).softmax(-1)
                heat = -(trg * F.log_softmax(y.float(), -1)).sum(-1).mean()
                loss = heat + 12 * F.smooth_l1_loss(net.convert(y), b.flatten(1), beta=0.025)
            else:
                loss = F.smooth_l1_loss(y.float(), b.flatten(1), beta=0.04)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sched.step()
        cost = float(torch.stack(losses).mean())
        assert np.isfinite(cost)
        row = dict(epoch=ep + 1, loss=round(cost, 6), seconds=round(time.perf_counter() - st, 2))
        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            row.update(test(net, tag, dev))
        hist.append(row)
        dump(R / ("c_" + tag + "_history.json"), hist)
        print(tag, row, flush=True)
    torch.save(net.cpu().state_dict(), W / ("c_" + tag + ".pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["old", "fixed", "spatial", "cls"])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=26)
    a = ap.parse_args()
    dev = setup(a.seed)
    for tag in a.tasks:
        train(
            tag,
            dev,
            a.epochs if tag in ("old", "fixed") else 2 * a.epochs,
            96 if tag != "cls" else 128,
            a.seed,
        )
