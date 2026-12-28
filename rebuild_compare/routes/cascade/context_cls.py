"""Classify with a larger view of the sticker. All data selection is from TRAIN only."""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from rebuild_compare.common import data_paths, dump, setup, split_data
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.cascade.evaluate import score
from rebuild_compare.routes.cascade.tiny import TCls


def context_crop(im, q):
    # Keep some context above and below the light-bar endpoints.
    dst = np.float32([[6, 16], [6, 47], [89, 47], [89, 16]])
    return cv.warpPerspective(
        im,
        cv.getPerspectiveTransform(q.astype("float32"), dst),
        (96, 64),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def make_cache():
    p = C / "train_context.npy"
    if p.is_file() and (C / "train_context_done.json").is_file():
        return
    files, _ = data_paths("train")
    labels, hw = split_data("train")
    i, j = np.where(labels[:, :, 0] >= 0)
    corners = (labels[i, j, 5:].reshape(-1, 4, 2) * hw[i, None, ::-1]).astype("float32")
    assert np.array_equal(labels[i, j, 0], np.load(C / "train_cm.npz")["all_cls"])
    dst = np.lib.format.open_memmap(p, mode="w+", shape=(len(i), 64, 96, 3), dtype=np.uint8)

    def one(k):
        x = cv.imread(str(files[k]))
        for h in range(i.searchsorted(k), i.searchsorted(k + 1)):
            dst[h] = context_crop(x, corners[h])[:, :, ::-1]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, range(len(files))))
    dst.flush()
    dump(C / "train_context_done.json", dict(train_items=len(i)))


def perturb(a, t):
    b = len(a)
    d = a.device
    u = torch.rand(b, 16, device=d)
    # Random red/blue exchange is defined only for coloured labels.
    swap = (u[:, 0] < 0.5) & (t < 18)
    a = torch.where(swap[:, None, None, None], a.flip(1), a)
    t = torch.where(swap, (1 - t // 9) * 9 + t % 9, t)
    sc = 0.86 + 0.30 * u[:, 1:3]
    angle = (u[:, 3] - 0.5) * 0.19
    si = angle.sin()
    co = angle.cos()
    mat = torch.stack([co, -si, si, co], 1).view(b, 2, 2) / sc[:, :, None]
    theta = torch.cat((mat, (u[:, 4:6, None] - 0.5) * 0.17), 2)
    a = F.grid_sample(
        a,
        F.affine_grid(theta, a.shape, align_corners=False),
        padding_mode="border",
        align_corners=False,
    )
    gamma = 0.65 + u[:, 6:7, None, None] * 0.95
    scale = (0.62 + 0.95 * u[:, 7:8, None, None]) * (0.85 + 0.30 * u[:, 8:11, None, None])
    a = a.clamp(0.0001, 1).pow(gamma) * scale + (u[:, 11:12, None, None] - 0.5) * 0.07
    blur = F.avg_pool2d(a, 3, 1, 1)
    a = a + (blur - a) * ((u[:, 12:13, None, None] - 0.35) * 1.5)
    a = a + torch.randn_like(a) * (0.015 * u[:, 13:14, None, None])
    return a.clamp(0, 1), t


def train(tag, dev, ep, seed):
    torch.manual_seed(seed)
    net = TCls().to(dev, memory_format=torch.channels_last)
    key = "rect" if tag == "reb" else "context"
    x = torch.as_tensor(np.load(C / ("train_" + key + ".npy"), mmap_mode="c"), device=dev)
    t = torch.as_tensor(np.load(C / "train_cm.npz")["all_cls"], device=dev)
    count = torch.bincount(t % 9, minlength=9)
    probs = count[t % 9].float().clamp(min=50) ** -0.60
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.00025, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=4e-5)
    hist = []
    for i in range(ep):
        st = time.perf_counter()
        cost = []
        ix = torch.multinomial(probs, len(x), replacement=True)
        for j in ix.split(128):
            a, y = perturb(x[j].permute(0, 3, 1, 2).float() / 255, t[j])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                u, v = net(a.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(u.float(), y // 9) + 1.5 * F.cross_entropy(v.float(), y % 9)
            loss.backward()
            opt.step()
            cost.append(loss.detach())
        sch.step()
        report = dict(
            epoch=i + 1,
            train_loss=float(torch.stack(cost).mean()),
            seconds=round(time.perf_counter() - st, 3),
        )
        hist.append(report)
        dump(R / (tag + "_history.json"), hist)
        if (i + 1) % 10 == 0 or i == ep - 1:
            print(tag, report, flush=True)
    torch.save(net.state_dict(), W / (tag + "_cls.pt"))
    return net.eval()


def restore(tag, dev):
    n = TCls()
    n.load_state_dict(torch.load(W / (tag + "_cls.pt"), map_location="cpu", weights_only=True))
    return n.eval().to(dev)


@torch.no_grad()
def apply(group, nets, dev):
    from armor_classifier import rectify

    b = np.load(C / (group + "_tiny_peaks.npy"))
    src = np.load(C / ("t_z100_" + group + "_raw.npz"))["predictions"]
    assert b.shape[:2] == src.shape[:2]
    # Classify exactly the same candidates for both variations.
    results = {tag: src.copy() for tag in nets}

    def do(k):
        im = cv.imread(str(files[k]))
        q = src[k, :, 2:].reshape(20, 4, 2)
        return {
            tag: np.stack(
                [(rectify if tag == "reb" else context_crop)(im, t)[:, :, ::-1] for t in q]
            )
            for tag in nets
        }

    files, _ = data_paths(group)
    with ThreadPoolExecutor(3) as pool:
        for i in range(0, len(files), 12):
            batch = list(pool.map(do, range(i, min(len(files), i + 12))))
            for tag, net in nets.items():
                xx = np.concatenate([x[tag] for x in batch])
                x = torch.as_tensor(xx, device=dev).permute(0, 3, 1, 2).float() / 255
                fc, tc = net(x)
                u, ci = fc.softmax(1).max(1)
                v, li = tc.softmax(1).max(1)
                dst = results[tag][i : i + len(batch)]
                dst[:, :, 0] = b[i : i + len(batch), :, 4] * (u * v).cpu().numpy().reshape(-1, 20)
                dst[:, :, 1] = (ci * 9 + li).cpu().numpy().reshape(-1, 20)
    for name, pred in results.items():
        np.savez_compressed(C / (name + "_" + group + "_raw.npz"), predictions=pred)
        score(group, b, pred, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", default=["reb", "ctx"])
    p.add_argument("--groups", nargs="*", default=["val", "mixed_armor_1440", "mixed_armor_640"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--only-eval", action="store_true")
    p.add_argument("--cache-only", action="store_true")
    a = p.parse_args()
    make_cache()
    if a.cache_only:
        sys.exit(0)
    dev = setup()
    nets = {
        tag: (restore(tag, dev) if a.only_eval else train(tag, dev, a.epochs, 26)) for tag in a.tags
    }
    for group in a.groups:
        apply(group, nets, dev)
