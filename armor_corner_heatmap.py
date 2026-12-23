"""Heatmap-based four-corner model — stage-2 corner refinement (replaces the
global-pool regression CornerNet of stage 4).

The 128x128 crop is processed by a small U-Net which outputs 4 keypoint
heatmaps (64x64) + sub-cell offsets.  Decoding argmax + offset gives four
sub-pixel corners in crop-normalised coordinates.  Evaluated against the
stage-4 CornerNet baseline (mean 3.29px, PCK<5 81.0%).
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from armor_corner_model import CornerDataset, CROP, CTX, conv_bn

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
OUT_DIR = f"{ROOT}/experiments/armor_corner_heatmap"
HM = 64
SIGMA = 1.5


def cbr(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class CornerHeatmapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = nn.Sequential(cbr(3, 24), cbr(24, 32))
        self.e2 = nn.Sequential(cbr(32, 48, 2), cbr(48, 64))
        self.e3 = nn.Sequential(cbr(64, 96, 2), cbr(96, 128))
        self.e4 = nn.Sequential(cbr(128, 192, 2), cbr(192, 192))
        self.d3 = nn.Sequential(cbr(192 + 128, 96), cbr(96, 96))
        self.d2 = nn.Sequential(cbr(96 + 64, 64), cbr(64, 64))
        self.d1 = nn.Sequential(cbr(64, 48), cbr(48, 48))
        self.head = nn.Conv2d(48, 12, 1)  # 4 heatmaps + 4x(2 offsets)
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        y = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d3(torch.cat([y, e3], 1))
        y = F.interpolate(y, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, e2], 1))
        y = self.d1(y)
        return F.interpolate(self.head(y), size=(HM, HM), mode="bilinear", align_corners=False)


def build_heat_targets(tgt):
    """tgt: (B,8) normalised corner coords; returns hm(B,4,64,64), ox,oy(B,4)."""
    B = tgt.shape[0]
    p = tgt.view(B, 4, 2).float()
    gx = p[:, :, 0] * HM - 0.5
    gy = p[:, :, 1] * HM - 0.5
    grid = torch.arange(HM, dtype=torch.float32)
    d2 = (grid[None, None, None, :] - gx[:, :, None, None]) ** 2 + \
         (grid[None, None, :, None] - gy[:, :, None, None]) ** 2
    hm = torch.exp(-d2 / (2 * SIGMA * SIGMA))
    ix = torch.round(gx).long().clamp(0, HM - 1); iy = torch.round(gy).long().clamp(0, HM - 1)
    b = torch.arange(B)[:, None]
    k = torch.arange(4)[None, :]
    hm[b, k, iy, ix] = 1.0
    ox = (gx - ix.float()); oy = (gy - iy.float())
    return hm, ox, oy, iy, ix


def heat_loss(out, tgt):
    hm_t, ox, oy, iy, ix = build_heat_targets(tgt)
    logits = out[:, :4].cpu(); hm_t = hm_t.cpu(); ox = ox.cpu(); oy = oy.cpu()
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (hm_t >= 0.999).float()
    neg = 1 - pos
    loss = ((-torch.log(p) * (1 - p) ** 2 * pos).sum() + (-torch.log(1 - p) * (1 - hm_t) ** 4 * p ** 2 * neg).sum()) / pos.sum().clamp(min=1)
    # offsets: gather at positive locations
    B = tgt.shape[0]; o = out[:, 4:].view(B, 4, 2, HM, HM).cpu()
    b = torch.arange(B)[:, None]; k = torch.arange(4)[None, :]
    px = o[b, k, 0, iy, ix]; py = o[b, k, 1, iy, ix]
    loss = loss + F.smooth_l1_loss(px, ox, beta=0.1) + F.smooth_l1_loss(py, oy, beta=0.1)
    return loss


@torch.no_grad()
def predict_corners(model, img):
    """Return pred (B,4,2) in normalised crop coords."""
    out = model(img)
    B = out.shape[0]
    hm = torch.sigmoid(out[:, :4]).cpu().view(B, 4, -1)
    idx = hm.argmax(-1)
    iy = (idx // HM).float(); ix = (idx % HM).float()
    o = out[:, 4:].cpu().view(B, 4, 2, HM, HM)
    b = torch.arange(B)[:, None]; k = torch.arange(4)[None, :]
    px = o[b, k, 0, iy.long(), ix.long()]; py = o[b, k, 1, iy.long(), ix.long()]
    x = (ix + px + 0.5) / HM; y = (iy + py + 0.5) / HM
    return torch.stack([x, y], -1)


@torch.no_grad()
def evaluate(model, ds, device="cuda"):
    model.eval(); ldr = DataLoader(ds, batch_size=128, num_workers=4)
    errs = []; n = 0
    for img, tgt, _ in ldr:
        pred = predict_corners(model, img.to(device))
        e = torch.linalg.norm((pred - tgt.view(-1, 4, 2)) * CROP, dim=-1).mean(1).numpy()
        errs.extend(e.tolist()); n += len(e)
    e = np.array(errs)
    # orig-image pixel errors: side = max(bw*w,bh*h)*CTX for this item's GT box
    sides = []
    for i, it in enumerate(ds.items):
        f, cls, cx, cy, bw, bh, k = it
        im = cv2.imread(f); h, w = im.shape[:2]
        sides.append(max(bw * w, bh * h) * CTX)
    sides = np.array(sides); eo = e * sides / CROP
    return {"n": int(n), "mean_corner_err_crop_px": float(e.mean()), "median_err_crop_px": float(np.median(e)),
            "mean_corner_err_orig_px": float(eo.mean()), "median_err_orig_px": float(np.median(eo)),
            "pck_2px_orig": float((eo < 2).mean()), "pck_5px_orig": float((eo < 5).mean()), "pck_10px_orig": float((eo < 10).mean()),
            "pck5_crop_px": float((e < 5).mean()), "pck10_crop_px": float((e < 10).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch", type=int, default=96)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--limit", type=int, default=0); args = p.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(0); np.random.seed(0); random.seed(0)
    tr = CornerDataset("train", limit=args.limit or None, augment=True); va = CornerDataset("val")
    print("data", len(tr), len(va), flush=True)
    model = CornerHeatmapNet().cuda(); print("params", sum(q.numel() for q in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ldr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=8, pin_memory=True)
    best = 1e9; hist = []; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for img, tgt, _ in ldr:
            out = model(img.cuda())
            loss = heat_loss(out, tgt)
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss); nb += 1
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            ev = evaluate(model, va); ev["ep"] = ep; ev["loss"] = tl / nb; hist.append(ev)
            print(ep, round(tl / nb, 4), round(ev["mean_corner_err_crop_px"], 3), round(ev["pck5_crop_px"], 3), round(ev["pck10_crop_px"], 3), flush=True)
            if ev["mean_corner_err_crop_px"] < best:
                best = ev["mean_corner_err_crop_px"]
                torch.save({"model": model.state_dict(), "epoch": ep, "ev": ev}, f"{args.out}/best.pt")
        if ep % 10 == 0: torch.save({"model": model.state_dict(), "epoch": ep}, f"{args.out}/last.pt")
    json.dump({"history": hist, "best": best, "elapsed_s": round(time.time() - t0, 1), "args": vars(args)}, open(f"{args.out}/train_results.json", "w"), indent=2)
    print("DONE", best)


if __name__ == "__main__":
    main()
