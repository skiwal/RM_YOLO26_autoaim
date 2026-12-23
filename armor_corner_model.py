"""Dedicated four-corner regression model for the decoupled ArmorNet pipeline.

Input: a square crop centred on an armour candidate (or GT box = oracle range).
Output: 8 numbers -> 4 corner points (normalised to crop, in TL,BL,BR,TR order).
This is stage 2 of: colour/light-bar prior -> corner model -> rectified classifier.
"""
import cv2
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26"
OUT = f"{ROOT}/experiments/armor_corner"
CROP = 128
CTX = 1.6  # crop side = max(box_w, box_h) * 1.6


def load_split(split):
    files = sorted(glob.glob(f"{DATA}/images/{split}/*"))
    items = []
    for f in files:
        lp = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        lines = open(lp).read().splitlines()
        for line in lines:
            v = line.split()
            if len(v) != 13:
                continue
            a = np.array(v[1:], np.float32)
            cls = int(v[0])
            cx, cy, bw, bh = a[0], a[1], a[2], a[3]
            k = a[4:12].reshape(4, 2)
            items.append((f, cls, cx, cy, bw, bh, k))
    return items


def make_crop(im, cx_px, cy_px, side_px, out=CROP):
    """Crop a square of side_px around (cx_px, cy_px), resized to out×out."""
    s = side_px / out
    S = np.array([[s, 0, cx_px - side_px / 2],
                  [0, s, cy_px - side_px / 2]], np.float32)
    crop = cv2.warpAffine(im, S, (out, out), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return crop


class CornerDataset(Dataset):
    def __init__(self, split="train", limit=None, augment=False, seed=0):
        self.items = load_split(split)
        if limit:
            self.items = self.items[:limit]
        self.augment = augment
        self.rng = random.Random(seed)
        self.imgs = {}
        self.cache_crops = None
        self.cache_tgts = None
        cp = f"{ROOT}/experiments/armor_corner/crops_{split}.npy"
        tp = f"{ROOT}/experiments/armor_corner/tgts_{split}.npy"
        if os.path.exists(cp) and os.path.exists(tp):
            self.cache_crops = np.load(cp, mmap_mode="r")
            self.cache_tgts = np.load(tp, mmap_mode="r")
            print("corner cache", split, self.cache_crops.shape, flush=True)

    def __len__(self):
        return len(self.items)

    def _getim(self, f):
        if f not in self.imgs:
            self.imgs[f] = cv2.imread(f)
        return self.imgs[f]

    def __getitem__(self, i):
        if self.cache_crops is not None:
            crop = np.asarray(self.cache_crops[i]).astype(np.float32)
            if self.augment:
                alpha = self.rng.uniform(0.8, 1.2); beta = self.rng.uniform(-10, 10)
                crop = np.clip(crop * alpha + beta, 0, 255)
            img = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))) / 255.0
            return img, torch.from_numpy(np.asarray(self.cache_tgts[i], dtype=np.float32)), i
        f, cls, cx, cy, bw, bh, k = self.items[i]
        im = self._getim(f)
        h, w = im.shape[:2]
        px, py = cx * w, cy * h
        side_px = max(bw * w, bh * h) * CTX
        crop = make_crop(im, px, py, side_px, CROP)
        # normalised corner targets in crop coordinates
        kk = k.copy()
        kk[:, 0] = (k[:, 0] * w - (px - side_px / 2)) / side_px
        kk[:, 1] = (k[:, 1] * h - (py - side_px / 2)) / side_px
        tgt = kk.reshape(-1).astype(np.float32)

        if self.augment:
            # tiny brightness only (do not shift geometry)
            alpha = self.rng.uniform(0.8, 1.2); beta = self.rng.uniform(-10, 10)
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        return img, torch.from_numpy(tgt), i


def conv_bn(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class CornerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            conv_bn(3, 32, 1), conv_bn(32, 64, 2), conv_bn(64, 128, 2),
            conv_bn(128, 192, 2), conv_bn(192, 256, 2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.1), nn.Linear(128, 8))

    def forward(self, x):
        return self.head(self.f(x)).sigmoid()


def evaluate(model, ds, device="cuda"):
    model.eval(); errs = []; p5 = p10 = 0; n = 0
    with torch.no_grad():
        for img, tgt, _ in DataLoader(ds, batch_size=128, num_workers=4):
            pred = model(img.to(device)).cpu().numpy(); t = tgt.numpy()
            # convert to pixels in the 128 crop then rescale by side: use normalised 128
            e = np.linalg.norm((pred.reshape(-1, 4, 2) - t.reshape(-1, 4, 2)) * CROP, axis=-1).mean(1)  # crop px
            errs.append(e); p5 += (e < 5).sum(); p10 += (e < 10).sum(); n += len(e)
    e = np.concatenate(errs);
    return {"mean_corner_err_crop_px": float(e.mean()), "median": float(np.median(e)),
            "pck5_crop_px": float(p5 / n), "pck10_crop_px": float(p10 / n), "n": int(n)}


def main():
    ap = argparse.ArgumentParser() if False else None
    # argparse is not imported at top; simple env args
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=OUT); p.add_argument("--resume", default="")
    args = p.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    tr = CornerDataset("train", limit=args.limit or None, augment=True)
    va = CornerDataset("val", limit=args.limit or None)
    print("data", len(tr), len(va), flush=True)
    model = CornerNet().to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=8, pin_memory=True)
    best = 1e9
    hist = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for img, tgt, _ in loader:
            img = img.cuda(); tgt = tgt.cuda()
            outv = model(img)
            loss = F.smooth_l1_loss(outv, tgt, beta=0.01)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss); nb += 1
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            ev = evaluate(model, va); hist.append({"ep": ep, "loss": tl / nb, **ev})
            print(ep, round(tl / nb, 5), round(ev['mean_corner_err_crop_px'], 2), round(ev['pck5_crop_px'], 3), flush=True)
            if ev['mean_corner_err_crop_px'] < best:
                best = ev['mean_corner_err_crop_px']
                torch.save({"model": model.state_dict(), "epoch": ep, "ev": ev}, f"{out}/best.pt")
        if ep % 10 == 0:
            torch.save({"model": model.state_dict(), "epoch": ep}, f"{out}/last.pt")
    res = {"history": hist, "best": best, "elapsed_s": round(time.time() - t0, 1), "args": vars(args)}
    json.dump(res, open(f"{out}/train_results.json", "w"), indent=2)
    print("DONE", json.dumps(res)[-1000:])


if __name__ == "__main__":
    main()
