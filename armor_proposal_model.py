"""Learned colour-guided candidate proposal for the decoupled ArmorNet pipeline.

Stage 1 of the pipeline: a small fully-convolutional heatmap network takes the
(downscaled) image + its colour-energy map and predicts object-centre heatmaps
(and a coarse size map) at stride 4.  Top local peaks become candidate ranges
for the corner model, replacing the hand-thresholded colour prior.

Outputs (default): experiments/armor_proposal/
  proposal_imgs_{split}.npy  (N,4,256,256 uint8: BGR + colour energy)
  best.pt / train_results.json / eval_results.json
"""
import argparse
import glob
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from armor_color_prior import colour_energy

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26"
PROP_DIR = f"{ROOT}/experiments/armor_proposal"
IMG = 128
OUT = 32
SIGMA = 1.0


def load_items(split):
    """Return list of dicts, one per instance (same 13-field label format)."""
    items = []
    for f in sorted(glob.glob(f"{DATA}/images/{split}/*")):
        lp = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        for line in open(lp).read().splitlines():
            v = line.split()
            if len(v) != 13:
                continue
            a = np.array(v[1:], np.float32)
            items.append({"file": f, "cls": int(v[0]), "cx": float(a[0]), "cy": float(a[1]),
                          "w": float(a[2]), "h": float(a[3])})
    return items


def build_cache():
    os.makedirs(PROP_DIR, exist_ok=True)
    for split in ("train", "val"):
        files = sorted(glob.glob(f"{DATA}/images/{split}/*"))
        arr = np.empty((len(files), 4, IMG, IMG), np.uint8)
        for i, f in enumerate(files):
            im = cv2.imread(f)
            small = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
            e = colour_energy(im)
            e = cv2.resize(e, (IMG, IMG), interpolation=cv2.INTER_AREA)
            arr[i, :3] = small.transpose(2, 0, 1)
            # e / 128 clipped to 1 -> 0..255
            arr[i, 3] = np.clip(e / 128.0 * 255.0, 0, 255).astype(np.uint8)
        np.save(f"{PROP_DIR}/proposal_imgs_{split}.npy", arr)
        print(split, len(files), arr.shape, flush=True)


class ProposalDataset(Dataset):
    def __init__(self, split="train", limit=None):
        self.split = split
        self.items = load_items(split)
        # group by image path
        self.byfile = {}
        for it in self.items:
            self.byfile.setdefault(it["file"], []).append(it)
        self.files = sorted(glob.glob(f"{DATA}/images/{split}/*"))
        for f in self.files:
            self.byfile.setdefault(f, [])
        if limit:
            self.files = self.files[:limit]
        p = f"{PROP_DIR}/proposal_imgs_{split}.npy"
        self.arr = np.load(p, mmap_mode="r") if os.path.exists(p) else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        arr = np.asarray(self.arr[i]).astype(np.float32) / 255.0  # 4,256,256
        hm = np.zeros((OUT, OUT), np.float32)
        sz = np.zeros((2, OUT, OUT), np.float32)
        mask = np.zeros((OUT, OUT), np.float32)
        yy, xx = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
        for it in self.byfile[f]:
            gx = it["cx"] * OUT - 0.5
            gy = it["cy"] * OUT - 0.5
            g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * SIGMA * SIGMA))
            hm = np.maximum(hm, g)
            ix = int(round(gx)); iy = int(round(gy))
            ix = min(max(ix, 0), OUT - 1); iy = min(max(iy, 0), OUT - 1)
            hm[iy, ix] = 1.0
            mask[iy, ix] = 1.0
            sz[0, iy, ix] = it["w"]; sz[1, iy, ix] = it["h"]
        return torch.from_numpy(arr), torch.from_numpy(hm), torch.from_numpy(sz), torch.from_numpy(mask)


def cbr(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class ProposalNet(nn.Module):
    """Mini U-Net: 256x256 -> 64x64 heatmap(1) + size(2)."""
    def __init__(self, in_ch=4):
        super().__init__()
        self.b1 = nn.Sequential(cbr(in_ch, 16, 2), cbr(16, 32))   # 64
        self.b2 = nn.Sequential(cbr(32, 48, 2), cbr(48, 48))       # 32
        self.b3 = nn.Sequential(cbr(48, 64, 2), cbr(64, 64))       # 16
        self.b4 = nn.Sequential(cbr(64, 96, 2), cbr(96, 96))       # 8
        self.d3 = nn.Sequential(cbr(96 + 64, 64), cbr(64, 64))      # 16
        self.d2 = nn.Sequential(cbr(64 + 48, 48), cbr(48, 32))      # 32
        self.d1 = nn.Sequential(cbr(32, 32))                         # 32
        self.head = nn.Conv2d(32, 3, 1)
        nn.init.constant_(self.head.bias, -2.19)

    def forward(self, x):
        h1 = self.b1(x); h2 = self.b2(h1); h3 = self.b3(h2); h4 = self.b4(h3)
        y = F.interpolate(h4, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d3(torch.cat([y, h3], 1))
        y = F.interpolate(y, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, h2], 1))
        y = self.d1(y)
        return self.head(y)


def focal_heatmap_loss(logits, target):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 0.999).float()
    neg = 1.0 - pos
    pos_loss = -torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = -torch.log(1 - p) * (1 - target) ** 4 * p ** 2 * neg
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def decode_peaks(hm, k=100):
    """hm: (B,1,H,W) tensor of probabilities. Return top-k peak (x,y,score) per image (normalised 0-1)."""
    pm = (hm == F.max_pool2d(hm, kernel_size=5, stride=1, padding=2)).float() * hm
    B = hm.shape[0]
    out = []
    for b in range(B):
        s = pm[b, 0].flatten()
        ind = torch.topk(s, min(k, s.numel())).indices
        ys = (ind // OUT).float() + 0.5; xs = (ind % OUT).float() + 0.5
        out.append((xs.cpu() / OUT, ys.cpu() / OUT, s[ind].cpu()))
    return out


@torch.no_grad()
def evaluate(model, ds, device="cuda"):
    model.eval()
    ldr = DataLoader(ds, batch_size=32, num_workers=4)
    rec = {k: 0 for k in (1, 5, 20, 50, 100)}
    tot = 0; base = 0
    for x, hm, sz, mask in ldr:
        logits = model(x.to(device))
        prob = torch.sigmoid(logits[:, :1])
        peaks = decode_peaks(prob.cpu())
        for i in range(len(x)):
            f = ds.files[base + i]
            for it in ds.byfile[f]:
                x0 = it["cx"] - it["w"] / 2; x1 = it["cx"] + it["w"] / 2
                y0 = it["cy"] - it["h"] / 2; y1 = it["cy"] + it["h"] / 2
                for k in rec:
                    if ((peaks[i][0][:k] >= x0) & (peaks[i][0][:k] <= x1) & (peaks[i][1][:k] >= y0) & (peaks[i][1][:k] <= y1)).any():
                        rec[k] += 1
                tot += 1
        base += len(x)
    out = {f"recall@{k}": rec[k] / max(1, tot) for k in rec}
    out["n"] = tot
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build-cache", action="store_true")
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-color", action="store_true"); p.add_argument("--out", default=PROP_DIR)
    args = p.parse_args()
    if args.build_cache: build_cache(); return
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(0); np.random.seed(0); random.seed(0)
    tr = ProposalDataset("train", limit=args.limit or None); va = ProposalDataset("val")
    print("data", len(tr), len(va), flush=True)
    model = ProposalNet(in_ch=3 if args.no_color else 4).cuda()
    print("params", sum(q.numel() for q in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ldr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=8, pin_memory=True)
    best = 0.0; hist = []; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for x, hm, sz, mask in ldr:
            if args.no_color: x = x[:, :3]
            out = model(x.cuda())
            loss = focal_heatmap_loss(out[:, 0], hm.cuda())
            pm = out[:, 1:3].sigmoid() * mask.cuda().unsqueeze(1)
            tm = sz.cuda() * mask.cuda().unsqueeze(1)
            loss = loss + (F.smooth_l1_loss(pm, tm, reduction="sum") / mask.cuda().sum().clamp(min=1))
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss); nb += 1
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            ev = evaluate(model, va); ev["ep"] = ep; ev["loss"] = tl / nb; hist.append(ev)
            print(ep, round(tl / nb, 4), {k: round(v, 3) for k, v in ev.items() if k != "n"}, flush=True)
            if ev["recall@20"] > best:
                best = ev["recall@20"]
                torch.save({"model": model.state_dict(), "epoch": ep, "ev": ev}, f"{args.out}/best.pt")
        if ep % 10 == 0: torch.save({"model": model.state_dict(), "epoch": ep}, f"{args.out}/last.pt")
    json.dump({"history": hist, "best_recall20": best, "elapsed_s": round(time.time() - t0, 1), "args": vars(args)},
              open(f"{args.out}/train_results.json", "w"), indent=2)
    print("DONE", best)


if __name__ == "__main__":
    main()
