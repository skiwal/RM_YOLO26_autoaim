"""D. Independent stride-4/8/16 pyramid with 25,200 output rows at 640 by 480."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rebuild_compare.common import dump, save_metrics, setup, split_data
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.armornet.train import neural_eval


def conv(ci, co, k=1, s=1, g=1, act=True):
    seq = [nn.Conv2d(ci, co, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(co)]
    if act:
        seq.append(nn.ReLU(inplace=True))
    return nn.Sequential(*seq)


def down(ci, co):
    return nn.Sequential(conv(ci, ci, 3, 2, ci), conv(ci, co))


class Res(nn.Module):
    def __init__(self, c, k=3):
        super().__init__()
        self.ops = nn.Sequential(conv(c, c, k, 1, c), conv(c, c, act=False))

    def forward(self, x):
        return F.relu(x + self.ops(x))


class Dnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s4 = nn.Sequential(conv(3, 8, 3, 2), down(8, 24), Res(24))
        self.s8 = nn.Sequential(down(24, 40), Res(40), Res(40))
        self.s16 = nn.Sequential(down(40, 80), Res(80), Res(80, 5), Res(80, 5))
        self.p16 = nn.Sequential(conv(80, 48), Res(48))
        self.a8 = conv(40, 32, act=False)
        self.up8 = conv(48, 32, act=False)
        self.f8 = Res(32)
        self.up4 = conv(32, 24, act=False)
        self.f4 = Res(24)
        self.h = nn.ModuleList([nn.Conv2d(i, 22, 1) for i in (24, 32, 48)])
        for head in self.h:
            nn.init.constant_(head.bias[8], -4.6)

    def forward(self, x):
        c4 = self.s4(x)
        c8 = self.s8(c4)
        p16 = self.p16(self.s16(c8))
        p8 = self.f8(F.relu(self.a8(c8) + F.interpolate(self.up8(p16), scale_factor=2)))
        p4 = self.f4(F.relu(c4 + F.interpolate(self.up4(p8), scale_factor=2)))
        return [m(z) for m, z in zip(self.h, [p4, p8, p16])]


def grid(H, W, dev):
    ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    return torch.stack([xs.flatten(), ys.flatten()], -1).float() + 0.5


class Dport(nn.Module):
    def __init__(self, model, h=480, w=640, pad=True):
        super().__init__()
        self.model = model
        self.pad = pad
        self.fill = 25200 - sum((h // s) * (w // s) for s in [4, 8, 16])
        for i, s in enumerate([4, 8, 16]):
            self.register_buffer("xy" + str(i), grid(h // s, w // s, "cpu").repeat(1, 4))
        if pad and self.fill:
            blank = torch.zeros(1, self.fill, 22)
            blank[:, :, 8] = -80.0
            self.register_buffer("blank", blank)

    def forward(self, x):
        zz = []
        for i, (s, y) in enumerate(zip([4, 8, 16], self.model(x))):
            t = y.flatten(2).transpose(1, 2)
            z = (t[:, :, :8] + getattr(self, "xy" + str(i))) * s
            zz.append(torch.cat([z, t[:, :, 8:]], -1))
        if self.pad and self.fill:
            zz.append(self.blank.expand(x.size(0), -1, -1))
        return torch.cat(zz, 1)


def d_decode(y, mode="joint"):
    obj = y[:, :, 8].sigmoid()
    # Sparse read after full predictor only for evaluation. Keep class scores unmodified at ABI.
    p, ix = obj.topk(200, dim=1)
    rows = y.gather(1, ix[:, :, None].expand(-1, -1, 22))
    fc, fi = rows[:, :, 9:13].softmax(-1).max(-1)
    tc, ti = rows[:, :, 13:22].softmax(-1).max(-1)
    return (
        p * fc * tc if mode == "joint" else p,
        fi * 9 + ti,
        rows[:, :, :8].reshape(len(y), -1, 4, 2),
    )


def loss(out, q, c):
    xy = (q.amax(2) + q.amin(2)) * 0.5
    wh = (q.amax(2) - q.amin(2)).clamp(min=0.1)
    side = wh.prod(-1).sqrt()
    valid = (
        (c >= 0)
        & (xy[..., 0] >= 0)
        & (xy[..., 0] < out[0].shape[3] * 4)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] < out[0].shape[2] * 4)
    )
    b = torch.arange(len(c), device=c.device)[:, None, None]
    parts = []
    total = 0
    for z, s, mask in zip(
        out, [4.0, 8.0, 16.0], [side < 32, (side >= 32) & (side < 80), side >= 80]
    ):
        z = z.float().permute(0, 2, 3, 1)
        B, H, W, _ = z.shape
        g = xy / s
        base = g.floor()
        step = ((g - base) >= 0.5).float() * 2 - 1
        offsets = torch.stack(
            (
                torch.zeros_like(step),
                torch.stack((step[:, :, 0], step[:, :, 1] * 0), -1),
                torch.stack((step[:, :, 0] * 0, step[:, :, 1]), -1),
            ),
            2,
        )
        ij = (base[:, :, None, :] + offsets).long()
        ok = (mask & valid)[:, :, None] & ((ij >= 0) & (ij < ij.new_tensor([W, H]))).all(-1)
        # Rare crowding: give the nearest instance the cell; prefer lower object index for exact ties.
        x = ij[..., 0].clamp(0, W - 1)
        y = ij[..., 1].clamp(0, H - 1)
        cost = (ij + 0.5 - g[:, :, None, :]).square().sum(-1) + torch.arange(
            c.shape[1], device=z.device
        )[None, :, None] * 0.00001
        mid = torch.full((B, H * W), 1.0e5, device=z.device)
        ind = (y * W + x).flatten(1)
        mid.scatter_reduce_(
            1, ind, torch.where(ok, cost, 1.0e5).flatten(1), reduce="amin", include_self=True
        )
        ok = ok & (cost <= mid.gather(1, ind).reshape_as(cost))
        w = ok.float()
        total = total + w.sum()
        pos = (mid < 1e5).reshape(B, H, W)
        logit = z[:, :, :, 8]
        p = logit.sigmoid()
        l_obj = torch.where(
            pos, F.softplus(-logit) * (1 - p) ** 2, F.softplus(logit) * p**2
        ).sum()
        u = z[b, y, x]
        target = q[:, :, None, :, :] / s - (ij.float() + 0.5).unsqueeze(-2)
        kp = F.smooth_l1_loss(u[:, :, :, :8], target.flatten(3), reduction="none", beta=0.25).mean(
            -1
        )
        labels = c.clamp(min=0)[:, :, None].expand_as(ok).reshape(-1)
        lcol = F.cross_entropy(
            u[..., 9:13].reshape(-1, 4), labels // 9, reduction="none"
        ).reshape_as(w)
        lid = F.cross_entropy(u[..., 13:].reshape(-1, 9), labels % 9, reduction="none").reshape_as(
            w
        )
        parts.append(torch.stack([l_obj, (kp * w).sum(), (lcol * w).sum(), (lid * w).sum()]))
    comp = torch.stack(parts).sum(0) / total.clamp(min=1)
    return comp[0] + 5 * comp[1] + comp[2] + 2 * comp[3], comp.detach()


def load_xy(dev):
    lab, _ = split_data("train")
    wh = np.load(C / "main_shape.npy")
    z = lab[:, :, 5:13].reshape(len(lab), -1, 4, 2) * wh[:, None, None, 2:4] + wh[:, None, None, 4:]
    return torch.as_tensor(z, dtype=torch.float32, device=dev), torch.as_tensor(
        lab[:, :, 0], dtype=torch.long, device=dev
    )


def augment(x, q):
    dev = x.device
    n = len(x)
    u = torch.rand(n, 7, device=dev)
    sc = 0.8 + 0.5 * u[:, :1]
    tr = (u[:, 1:3] - 0.5) * 0.12
    theta = torch.cat([torch.eye(2, device=dev)[None] / sc[:, :, None], (-tr / sc)[:, :, None]], 2)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    y = F.grid_sample(x - 114 / 255, grid, align_corners=False) + 114 / 255
    y = (y * (0.7 + 0.4 * u[:, 3:4, None, None] + 0.2 * u[:, 4:, None, None])).clamp_(0, 1)
    half = q.new_tensor([x.shape[-1] / 2, x.shape[-2] / 2])
    qt = (q - half) * sc[:, None, None, :] + half + tr[:, None, None, :] * half
    return y, qt


def evaluate(net, tag, dev, group, size, mode="joint"):
    port = Dport(net.eval(), *size, pad=False).eval().to(dev)
    pr = neural_eval(port, group, dev, size, lambda y: d_decode(y, mode), batch=16)
    return save_metrics(tag + "_" + str(size[1]) + "_" + mode, group, pr)


def read_net(dev, tag="d"):
    m = Dnet()
    m.load_state_dict(torch.load(W / (tag + ".pt"), map_location="cpu", weights_only=True))
    return m.eval().to(dev)


def run(epochs, batch, seed, tag):
    dev = setup(seed)
    net = Dnet().to(dev, memory_format=torch.channels_last)
    print("independent", sum(p.numel() for p in net.parameters()), "params")
    x = np.load(C / "main_input.npy", mmap_mode="c")
    q, c = load_xy(dev)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.0002, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        start = time.perf_counter()
        net.train()
        parts = []
        order = rng.permutation(len(x))
        for j in range(0, len(x), batch):
            ids = order[j : j + batch]
            lab = c[ids]
            half = ((j // batch + ep) % 2) == 0
            a = torch.as_tensor(x[ids], device=dev).permute(0, 3, 1, 2).float() / 255
            pts = q[ids]
            if half:
                a = F.avg_pool2d(a, 2)
                pts = pts * 0.5
            im, gt = augment(a, pts)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = net(im.contiguous(memory_format=torch.channels_last))
            l, p = loss(o, gt, lab)
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            parts.append(p)
        sch.step()
        v = torch.stack(parts).mean(0).cpu().numpy()
        assert np.isfinite(v).all()
        row = dict(epoch=ep + 1, losses=v.tolist(), seconds=round(time.perf_counter() - start, 2))
        hist.append(row)
        dump(R / (tag + "_history.json"), hist)
        print(tag, row, flush=True)
        if (ep + 1) % 10 == 0 or ep + 1 == epochs:
            torch.save(net.state_dict(), W / (tag + ".pt"))
    for size in [(480, 640), (240, 320)]:
        evaluate(net, tag, dev, "val", size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--seed", type=int, default=26)
    p.add_argument("--tag", default="d")
    run(**vars(p.parse_args()))
