"""B. Controlled re-train. Only pre-/post-warp box targets differ between stale and fixed.
All variants use the four original colours, the same seed and the same order of samples."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import armornet_model as old
from rebuild_compare.common import dump, nms, raw_data, save_metrics, setup, split_data
from rebuild_compare.paths import C, R, W


def data(split, dev):
    x = torch.as_tensor(np.load(C / (split + "_b.npy"), mmap_mode="c"), device=dev)
    lab, sh = split_data(split)
    q = lab[:, :, 5:].reshape(len(lab), -1, 4, 2).copy()
    wh = sh[:, ::-1]
    sz = np.rint(wh * 320 / wh.max(1, keepdims=True)).astype(int)
    pad = (320 - sz) // 2
    q = (q * sz[:, None, None, :] + pad[:, None, None, :]).astype(np.float32)
    return (
        x,
        torch.as_tensor(q, device=dev),
        torch.as_tensor(lab[:, :, 0].astype("int64"), device=dev),
    )


def aug(x, q):
    # Forward affine transforms point coordinates; grid_sample must receive its inverse.
    n = len(x)
    dev = x.device
    u = torch.rand(n, 8, device=dev)
    a = (u[:, 0] - 0.5) * 0.27925268
    s = 0.85 + 0.4 * u[:, 1]
    co = a.cos()
    si = a.sin()
    T = torch.stack([co, si, -si, co], 1).reshape(-1, 2, 2)
    trans = (u[:, 2:4] - 0.5) * 0.16
    inv = T.transpose(1, 2) / s[:, None, None]
    M = torch.cat((inv, inv @ (-trans[..., None])), 2)
    grid = F.affine_grid(M, x.shape, align_corners=False)
    y = F.grid_sample(x - 114 / 255, grid, align_corners=False) + 114 / 255
    y = (y * (0.74 + u[:, 4:, None, None][:, :3] * 0.22 + u[:, 7:, None, None] * 0.31)).clamp_(0, 1)
    qt = (
        (q.reshape(n, -1, 2) - 160) @ T.transpose(1, 2) * s[:, None, None]
        + 160
        + trans[:, None, :] * 160
    )
    return y, qt.reshape_as(q)


def center_box(q):
    a = q.amin(-2)
    b = q.amax(-2)
    return (a + b) / 2, (b - a).clamp(min=0.2)


class Bnet(old.ArmorNet):
    def __init__(self, mode="fixed"):
        super().__init__(num_factions=4, num_types=9)
        self.mode = mode
        # Original output metadata was hard-coded to 3 colours. Restore 4*9 classes.
        self.head[-1] = nn.Conv2d(64, 26, 1)
        nn.init.constant_(self.head[-1].bias[0], -2.19)
        if mode == "detail":
            self.link = nn.Sequential(nn.PixelUnshuffle(2), old.ConvBNAct(128, 64, 1, act=False))
            nn.init.constant_(self.link[-1][1].weight, 0.2)

    def forward(self, x):
        p1 = self.s1(self.stem(x))
        p2 = self.s2(p1)
        p3 = self.s3(p2)
        p4 = self.s4(p3)
        x = self.f3(self.lat3(p3) + F.interpolate(self.lat4(p4), scale_factor=2))
        x = self.lat2(p2) + F.interpolate(x, scale_factor=2)
        if self.mode == "detail":
            x = x + self.link(p1)
        return self.head(self.f2(x))


def b_loss(o, xy, wh, pts, cls):
    y = o.permute(0, 2, 3, 1).float()
    n, H, W, _ = y.shape
    xy = xy / 8
    wh = wh / 8
    limit = xy.new_tensor([W, H])
    valid = ((xy >= 0) & (xy < limit)).all(-1) & (cls >= 0)
    g = torch.minimum(xy.floor().clamp_min(0), limit - 1)
    ind = g.long()
    bi = torch.arange(n, device=y.device)[:, None]
    vec = y[bi, ind[:, :, 1], ind[:, :, 0]]
    w = valid.float()
    count = w.sum().clamp(min=1)
    r = torch.arange(-3, 4, device=y.device)
    dy, dx = torch.meshgrid(r, r, indexing="ij")
    offset = torch.stack((dx.flatten(), dy.flatten()), -1)
    radius = (0.13 * wh.amin(-1)).round().clamp(1, 3)
    dist = (offset**2).sum(-1).float()
    gaussian = torch.exp(-dist / (2 * ((radius[..., None] * 2 + 1) / 6) ** 2)) * w[..., None]
    indices = ind[:, :, None, :] + offset
    ok = ((indices >= 0) & (indices < limit)).all(-1) & (offset.abs().amax(-1) <= radius[..., None])
    idx = (indices[:, :, :, 0] + indices[:, :, :, 1] * W).clamp(0, H * W - 1)
    h = y.new_zeros(n, H * W)
    h.scatter_reduce_(
        1, idx.flatten(1), (gaussian * ok).flatten(1), reduce="amax", include_self=True
    )
    h = h.view(n, H, W)
    z = y[:, :, :, 0]
    p = z.sigmoid()
    loc = (
        F.softplus(-z) * (1 - p) ** 2 * (h == 1) + F.softplus(z) * p**2 * (1 - h) ** 4
    ).sum() / count
    xywh = torch.cat([xy - g, wh.log()], -1)
    key = (pts / 8 - xy[:, :, None, :]).flatten(2)
    geom = (vec[:, :, 1:5] - xywh).abs().sum(-1) + (vec[:, :, 5:13] - key).abs().sum(-1)
    color = F.cross_entropy(
        vec[:, :, 13:17].transpose(1, 2), cls.clamp(min=0) // 9, reduction="none"
    )
    sticker = F.cross_entropy(
        vec[:, :, 17:].transpose(1, 2), cls.clamp(min=0) % 9, reduction="none"
    )
    l1 = (geom * w).sum() / count
    lc = ((color + sticker) * w).sum() / count
    return loc + l1 + lc, torch.stack([loc, l1, lc]).detach()


def unpack(y):
    return dict(
        hm=y[:, 0:1],
        off=y[:, 1:3],
        wh=y[:, 3:5],
        kpt=y[:, 5:13],
        faction=y[:, 13:17],
        type=y[:, 17:26],
    )


def b_decode(y):
    v = y.float()
    B, C, H, W = v.shape
    heat = v[:, 0:1].sigmoid()
    flat = (heat * (F.max_pool2d(heat, 3, 1, 1) == heat)).flatten(1)
    score, ix = flat.topk(100, dim=1)
    row = v.flatten(2).transpose(1, 2).gather(1, ix[..., None].expand(-1, -1, C))
    fc, fi = row[:, :, 13:17].softmax(-1).max(-1)
    tc, ti = row[:, :, 17:26].softmax(-1).max(-1)
    center = (torch.stack((ix % W, ix // W), -1) + row[:, :, 1:3]) * 8
    pts = center[:, :, None, :] + row[:, :, 5:13].reshape(B, -1, 4, 2) * 8
    return score * fc * tc, fi * 9 + ti, pts


def group_input(group, H, W):
    from rebuild_compare.preparation.resize import letterbox

    for im, _ in raw_data(group):
        z, pad, sc = letterbox(im, H, W, False)
        yield z[0], pad, sc


@torch.no_grad()
def neural_eval(model, group, dev, size, decode_fn, batch=48):
    H, W = size
    model.eval()
    out = []
    buf = []

    def run(xs):
        im, off, sc = zip(*xs)
        y = model(torch.as_tensor(np.stack(im), device=dev))
        scores, classes, pts = [t.cpu().numpy() for t in decode_fn(y)]
        for i in range(len(xs)):
            q = (pts[i] - off[i]) / sc[i]
            out.append(nms(scores[i], classes[i], q))

    for sample in group_input(group, H, W):
        buf.append(sample)
        if len(buf) == batch:
            run(buf)
            buf = []
    if buf:
        run(buf)
    return out


def eval_one(model, tag, dev, group):
    pred = neural_eval(model, group, dev, (320, 320), b_decode)
    return save_metrics(tag, group, pred)


def train(mode, x, q, c, dev, epochs, batch, seed):
    tag = "b_" + mode
    torch.manual_seed(seed)
    net = Bnet(mode).to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.0005, fused=dev.type == "cuda"
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    torch.manual_seed(seed + 1)
    hist = []
    print("training", tag, "parameters", sum(t.numel() for t in net.parameters()))
    for ep in range(epochs):
        st = time.perf_counter()
        losses = []
        net.train()
        for ids in torch.randperm(len(x), device=dev).split(batch):
            im = x[ids].permute(0, 3, 1, 2).float() / 255
            src = q[ids]
            im, pts = aug(im, src)
            xy, wh = center_box(src if mode == "stale" else pts)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                y = net(im.contiguous(memory_format=torch.channels_last))
            loss, parts = b_loss(y, xy, wh, pts, c[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            losses.append(parts)
        sched.step()
        vals = torch.stack(losses).mean(0).tolist()
        assert np.isfinite(vals).all()
        row = dict(
            epoch=ep + 1,
            hm=round(vals[0], 4),
            geom=round(vals[1], 4),
            cls=round(vals[2], 4),
            seconds=round(time.perf_counter() - st, 2),
        )
        hist.append(row)
        print(tag, row, flush=True)
        dump(R / (tag + "_history.json"), hist)
        if (ep + 1) % 10 == 0 or ep + 1 == epochs:
            torch.save(net.state_dict(), W / (tag + ".pt"))
    return eval_one(net, tag, dev, "val")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["stale", "fixed", "detail"])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=26)
    p.add_argument("--epochs", type=int, default=24)
    a = p.parse_args()
    dev = setup(a.seed)
    x, q, c = data("train", dev)
    for mode in a.modes:
        train(mode, x, q, c, dev, a.epochs, a.batch, a.seed)


if __name__ == "__main__":
    main()
