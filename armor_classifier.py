"""Dedicated faction + type classifier for the decoupled ArmorNet pipeline.

Input: perspective-rectified armour plate crop (96x64) built from the four
corner points.  Two heads: faction 0=蓝 1=红 2=其他, type 0..8 (G,1,2,3,4,5,O,Bs,Bb).
Stage 3 after the four-corner model.
"""
import cv2
import glob
import json
import os
import random
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26"
CLS_DIR = f"{ROOT}/experiments/armor_cls"
W, H = 96, 64
STICKERS = ["G", "1", "2", "3", "4", "5", "O", "Bs", "Bb"]


def labels_of(cls):
    """36 class idx -> (faction 0..2, type 0..8). N/P -> other."""
    ci, si = divmod(int(cls), 9)
    fac = 0 if ci == 0 else 1 if ci == 1 else 2
    return fac, si


def rectify(im, pts):
    """pts: 4x2 (TL, BL, BR, TR) pixels -> 96x64 rectified image."""
    dst = np.float32([[0, 0], [0, H - 1], [W - 1, H - 1], [W - 1, 0]])
    M = cv2.getPerspectiveTransform(pts.astype(np.float32), dst)
    return cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def load_items(split):
    items = []
    for f in sorted(glob.glob(f"{DATA}/images/{split}/*")):
        for s in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")).read().splitlines():
            v = s.split()
            if len(v) != 13:
                continue
            a = np.array(v[1:], np.float32)
            items.append((f, int(v[0]), a[4:12].reshape(4, 2)))
    return items


class ClsDataset(Dataset):
    def __init__(self, split="train", limit=None, augment=False, seed=0):
        self.items = load_items(split)
        if limit:
            self.items = self.items[:limit]
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.crops = None; self.facs = None; self.typs = None
        cp = f"{CLS_DIR}/crops_{split}.npy"; fp = f"{CLS_DIR}/facs_{split}.npy"; tp = f"{CLS_DIR}/typs_{split}.npy"
        if os.path.exists(cp) and os.path.exists(fp) and os.path.exists(tp):
            self.crops = np.load(cp, mmap_mode="r"); self.facs = np.load(fp); self.typs = np.load(tp)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.crops is not None:
            crop = np.asarray(self.crops[i]).astype(np.float32)
            fac = int(self.facs[i]); typ = int(self.typs[i])
        else:
            f, cls, k = self.items[i]
            im = cv2.imread(f); h, w = im.shape[:2]
            pts = k * [w, h]
            crop = cv2.cvtColor(rectify(im, pts), cv2.COLOR_BGR2RGB).astype(np.float32)
            fac, typ = labels_of(cls)
        if self.augment:
            # brightness/contrast only; no horizontal flip (digits would mirror)
            a = float(self.rng.uniform(0.8, 1.2)); b = float(self.rng.uniform(-10, 10))
            crop = np.clip(crop * a + b, 0, 255)
        img = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))) / 255.0
        return img, torch.tensor(fac, dtype=torch.long), torch.tensor(typ, dtype=torch.long)


def conv_bn(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class ArmorClsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(conv_bn(3, 32, 1), conv_bn(32, 64, 2), conv_bn(64, 128, 2),
                               conv_bn(128, 192, 2), conv_bn(192, 256, 2))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head_f = nn.Linear(128, 3)
        self.head_t = nn.Linear(128, 9)

    def forward(self, x):
        z = self.fc(self.pool(self.f(x)))
        return self.head_f(z), self.head_t(z)


@torch.no_grad()
def evaluate(model, ds):
    model.eval(); L = DataLoader(ds, batch_size=256, num_workers=2)
    tot = fok = tok = both = 0; fcnt = [0, 0, 0]; fhit = [0, 0, 0]
    for im, fac, typ in L:
        of, ot = model(im.cuda())
        pf = of.argmax(1).cpu(); pt = ot.argmax(1).cpu()
        fok += (pf == fac).sum().item(); tok += (pt == typ).sum().item()
        both += ((pf == fac) & (pt == typ)).sum().item(); tot += len(fac)
        for k in range(3):
            m = fac == k; fcnt[k] += int(m.sum()); fhit[k] += int((pf[m] == fac[m]).sum())
    return {"faction_top1": fok / tot, "type_top1": tok / tot, "joint_top1": both / tot,
            "faction_per_class": {str(k): round(fhit[k] / max(1, fcnt[k]), 4) for k in range(3)}}


def build_cache():
    os.makedirs(CLS_DIR, exist_ok=True)
    for split in ("train", "val"):
        it = load_items(split); n = len(it)
        cr = np.empty((n, H, W, 3), np.uint8); fa = np.empty(n, np.int64); ty = np.empty(n, np.int64)
        for i, (f, cls, k) in enumerate(it):
            im = cv2.imread(f); h, w = im.shape[:2]
            crop = cv2.cvtColor(rectify(im, k * [w, h]), cv2.COLOR_BGR2RGB)
            cr[i] = crop; fa[i], ty[i] = labels_of(cls)
        np.save(f"{CLS_DIR}/crops_{split}.npy", cr); np.save(f"{CLS_DIR}/facs_{split}.npy", fa); np.save(f"{CLS_DIR}/typs_{split}.npy", ty)
        print(split, n, "cached", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=25); p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--out", default=f"{ROOT}/experiments/armor_cls")
    p.add_argument("--build-cache", action="store_true"); args = p.parse_args()
    if args.build_cache: build_cache(); return
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(0); np.random.seed(0); random.seed(0)
    tr = ClsDataset("train", augment=True); va = ClsDataset("val")
    model = ArmorClsNet().cuda(); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ldr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=4)
    # class weights: slight correction for rare 'other' and type imbalance
    fw = torch.tensor([1.0, 1.0, 3.0], device="cuda")
    cnt = np.bincount(tr.typs, minlength=9).astype(np.float32) if tr.typs is not None else None
    tw = torch.tensor(np.clip(cnt.max() / np.maximum(cnt, 1), 0.3, 3.0) if cnt is not None else np.ones(9), device="cuda")
    hist = []; best = 0; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for im, fac, typ in ldr:
            im, fac, typ = im.cuda(), fac.cuda(), typ.cuda()
            of, ot = model(im)
            loss = F.cross_entropy(of, fac, weight=fw) + F.cross_entropy(ot, typ, weight=tw)
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss.detach()); nb += 1
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            ev = evaluate(model, va); ev["ep"] = ep; ev["loss"] = tl / nb; hist.append(ev)
            print(ep, round(tl / nb, 3), round(ev["faction_top1"], 3), round(ev["type_top1"], 3), round(ev["joint_top1"], 3), flush=True)
            if ev["joint_top1"] > best:
                best = ev["joint_top1"]; torch.save({"model": model.state_dict(), "epoch": ep, "ev": ev}, f"{args.out}/best.pt")
        if ep % 10 == 0: torch.save({"model": model.state_dict(), "epoch": ep}, f"{args.out}/last.pt")
    json.dump({"history": hist, "best_joint": best, "elapsed_s": round(time.time() - t0, 1)}, open(f"{args.out}/train_results.json", "w"), indent=2)
    print("DONE", best)


if __name__ == "__main__":
    main()
