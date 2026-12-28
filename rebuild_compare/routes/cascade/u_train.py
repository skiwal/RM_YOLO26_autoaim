"""U. Transfer the tiny proposal backbone to a 320 x 240 RGB input, with no HSV map.
The shared training cache and labels both use the same 640 x 480 letterbox transform."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from armor_proposal_model import focal_heatmap_loss
from rebuild_compare.common import dump, setup
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.cascade.tiny import TProp, get_net
from rebuild_compare.routes.independent.model import load_xy


def build(transfer=True):
    net = get_net("prop", "cpu") if transfer else TProp()
    conv = nn.Conv2d(3, 12, 3, 2, 1, bias=False)
    if transfer:
        with torch.no_grad():
            conv.weight.copy_(net.stem[0][0].weight[:, [2, 1, 0]])
    net.stem[0][0] = conv
    return net


def get_u(dev):
    n = build(False)
    n.load_state_dict(torch.load(W / "u_prop.pt", map_location="cpu", weights_only=True))
    return n.eval().to(dev)


def inputs(dev):
    src = np.load(C / "main_input.npy", mmap_mode="c")
    a = torch.empty((len(src), 240, 320, 3), dtype=torch.uint8, device=dev)
    for i in range(0, len(src), 60):
        t = torch.as_tensor(src[i : i + 60], device=dev).permute(0, 3, 1, 2)
        a[i : i + len(t)] = F.avg_pool2d(t.float(), 2).permute(0, 2, 3, 1).round().byte()
    return a


def warp(x, q, c):
    b = len(x)
    u = torch.rand(b, 16, device=x.device)
    # Synchronous image and label transform. Include larger, cropped targets centred at train GTs.
    rand = torch.rand(c.shape, device=x.device) * (c >= 0)
    chosen = q[torch.arange(b, device=x.device), rand.argmax(1)].mean(1)
    half = q.new_tensor([160.0, 120.0])
    g = chosen / half - 1.0
    enlarge = u[:, :1] < 0.24
    s = torch.where(enlarge, 1.35 + u[:, 1:2] * 1.45, 0.82 + u[:, 1:2] * 0.46)
    s = s * (0.94 + 0.12 * u[:, 2:4])
    tr = torch.where(enlarge, (u[:, 4:6] - 0.5) * 0.80 - s * g, (u[:, 4:6] - 0.5) * 0.21)
    sc = s.reciprocal()
    matrix = torch.cat((torch.diag_embed(sc), (-tr * sc)[..., None]), 2)
    z = (
        F.grid_sample(
            x - 0.447, F.affine_grid(matrix, x.shape, align_corners=False), align_corners=False
        )
        + 0.447
    )
    z = torch.where((u[:, 6:7, None, None] < 0.45), z.flip(1), z)
    z = (
        z.clamp(0.0001, 1).pow(0.84 + u[:, 7:8, None, None] * 0.44)
        * (0.72 + 0.58 * u[:, 8:9, None, None])
        * (0.91 + 0.18 * u[:, 9:12, None, None])
    )
    gt = (q - half) * s[:, None, None, :] + half * (1 + tr[:, None, None, :])
    return z.clamp_(0, 1), gt


def loss(z, q, c):
    z = z.float()
    b, ch, h, w = z.shape
    lo = q.amin(-2)
    hi = q.amax(-2)
    wh = (hi - lo).clamp(min=0.5) / z.new_tensor([320, 240])
    xy = (lo + hi) / 8
    cc = xy.floor()
    ok = (c >= 0) & (cc >= 0).all(2) & (cc < z.new_tensor([w, h])).all(2)
    k = torch.arange(-3, 4, device=z.device)
    dy, dx = torch.meshgrid(k, k, indexing="ij")
    of = torch.stack((dx.flatten(), dy.flatten()), -1).float()
    ij = cc[:, :, None, :] + of
    valid = ok[..., None] & (ij >= 0).all(-1) & (ij < z.new_tensor([w, h])).all(-1)
    index = (ij[..., 0] + ij[..., 1] * w).long().clamp(0, h * w - 1)
    d = (ij + 0.5 - xy[:, :, None, :]).square().sum(-1)
    wt = (
        torch.where(of.square().sum(-1) == 0, 1.0, (-d * 0.5).exp().clamp(max=0.97)) * valid.float()
    )
    hm = z.new_zeros(b, h * w)
    hm.scatter_reduce_(1, index.flatten(1), wt.flatten(1), reduce="amax")
    hl = focal_heatmap_loss(z[:, 0], hm.reshape(b, h, w))
    u = z.permute(0, 2, 3, 1)[
        torch.arange(b, device=z.device)[:, None],
        cc[:, :, 1].long().clamp(0, h - 1),
        cc[:, :, 0].long().clamp(0, w - 1),
    ]
    ls = F.smooth_l1_loss(
        u[:, :, 1:3], (wh * 16).clamp(min=0.08).log(), beta=0.12, reduction="none"
    ).sum(-1)
    lc = F.smooth_l1_loss(0.5 * u[:, :, 3:5].tanh(), xy - cc - 0.5, beta=0.1, reduction="none").sum(
        -1
    )
    parts = torch.stack(
        [hl, (ls * ok).sum() / ok.sum().clamp(min=1), (lc * ok).sum() / ok.sum().clamp(min=1)]
    )
    return (parts * z.new_tensor([1.0, 0.7, 0.5])).sum(), parts.detach()


def run(epochs, batch):
    dev = setup()
    net = build().train().to(dev, memory_format=torch.channels_last)
    x = inputs(dev)
    q, c = load_xy(dev)
    q = q * 0.5
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0014, weight_decay=0.0002, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.0e-5)
    hist = []
    print("prepared RGB", x.shape, flush=True)
    for i in range(epochs):
        st = time.perf_counter()
        cost = []
        for ix in torch.randperm(len(x), device=dev).split(batch):
            a = x[ix].permute(0, 3, 1, 2).float() / 255
            cl = c[ix]
            a, y = warp(a, q[ix], cl)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = net(a.contiguous(memory_format=torch.channels_last))
            l, v = loss(p, y, cl)
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 7.0)
            opt.step()
            cost.append(v)
        sch.step()
        r = dict(
            epoch=i + 1,
            losses=torch.stack(cost).mean(0).tolist(),
            seconds=round(time.perf_counter() - st, 2),
        )
        hist.append(r)
        dump(R / "u_history.json", hist)
        if i == 0 or (i + 1) % 5 == 0:
            print("U", r, flush=True)
    torch.save(net.state_dict(), W / "u_prop.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=80)
    run(**vars(ap.parse_args()))
