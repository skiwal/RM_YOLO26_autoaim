#!/usr/bin/env python3
"""Candidate-jitter robust CornerNet training.

Problem: the original CornerNet was trained only on GT-box-centred crops
(perfect centre and size).  At inference the crop comes from the proposal
stage: peak centre has ~6.9px median error and predicted size is biased.
This script fine-tunes CornerNet with jittered crops whose centre offset and
size ratio are sampled from the measured candidate distribution
(experiments/armor_corner_robust/jitter_stats.json), so the model sees the
actual candidate-crop distribution during training.

Evaluation: oracle GT-crop val (same protocol as stage-4) and the 739
candidate-hit val crops (same protocol as armor_funnel_eval.py).
"""
import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from armor_corner_model import CornerNet, load_split, make_crop, CROP, CTX, evaluate as oracle_evaluate

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
RDIR = f"{ROOT}/experiments/armor_corner_robust"
STATS = f"{RDIR}/jitter_stats.json"
CAND = f"{RDIR}/cand_eval.pt"


class JitterCornerDataset(Dataset):
    """Corner training keypoint dataset with candidate-distribution jitter."""

    def __init__(self, split="train", limit=None, p_jitter=0.8, seed=0):
        self.items = load_split(split)
        if limit:
            self.items = self.items[:limit]
        st = json.load(open(STATS))
        self.center_frac = np.array(st["center_frac"], dtype=np.float32)
        self.size_ratio = np.array(st["size_ratio"], dtype=np.float32)
        self.p_jitter = p_jitter
        self.rng = random.Random(seed)
        self.imgs = {}

    def __len__(self):
        return len(self.items)

    def _getim(self, f):
        if f not in self.imgs:
            self.imgs[f] = cv2.imread(f)
        return self.imgs[f]

    def __getitem__(self, i):
        f, cls, cx, cy, bw, bh, k = self.items[i]
        im = self._getim(f)
        h, w = im.shape[:2]
        px, py = cx * w, cy * h
        side_px = max(bw * w, bh * h) * CTX

        if random.random() < self.p_jitter:
            for _ in range(20):
                j = random.randrange(len(self.center_frac))
                mag = float(self.center_frac[j]) * side_px
                ang = random.uniform(0, 2 * math.pi)
                px2 = px + math.cos(ang) * mag
                py2 = py + math.sin(ang) * mag
                side2 = side_px * float(self.size_ratio[j])
                kk = k.copy()
                kk[:, 0] = (kk[:, 0] * w - (px2 - side2 / 2)) / side2
                kk[:, 1] = (kk[:, 1] * h - (py2 - side2 / 2)) / side2
                if (kk[:, 0].min() >= -0.02 and kk[:, 0].max() <= 1.02 and
                        kk[:, 1].min() >= -0.02 and kk[:, 1].max() <= 1.02):
                    px, py, side_px = px2, py2, side2
                    break
            else:
                kk = k.copy()
                kk[:, 0] = (kk[:, 0] * w - (px - side_px / 2)) / side_px
                kk[:, 1] = (kk[:, 1] * h - (py - side_px / 2)) / side_px
        else:
            kk = k.copy()
            kk[:, 0] = (kk[:, 0] * w - (px - side_px / 2)) / side_px
            kk[:, 1] = (kk[:, 1] * h - (py - side_px / 2)) / side_px

        crop = make_crop(im, px, py, side_px, CROP)
        if self.rng.random() < 0.5:  # mild brightness jitter, geometry untouched
            alpha = self.rng.uniform(0.8, 1.2)
            beta = self.rng.uniform(-10, 10)
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        tgt = kk.reshape(-1).astype(np.float32)
        return img, torch.from_numpy(tgt), i


class JitterBankDataset(Dataset):
    """Fast in-memory jitter-data loader: precomputed banks + original clean cache."""

    def __init__(self, split="train", p_jitter=0.5, seed=0):
        self.items = load_split(split)
        nb = 3
        self.banks = [np.load(f"{RDIR}/jitter_bank_{b}.npy", mmap_mode="r") for b in range(nb)]
        self.banktg = [np.load(f"{RDIR}/jitter_tgts_{b}.npy", mmap_mode="r") for b in range(nb)]
        self.clean = np.load(f"{ROOT}/experiments/armor_corner/crops_{split}.npy", mmap_mode="r")
        self.cleantg = np.load(f"{ROOT}/experiments/armor_corner/tgts_{split}.npy", mmap_mode="r")
        self.p_jitter = p_jitter

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if random.random() < self.p_jitter:
            b = random.randrange(3)
            arr = np.asarray(self.banks[b][i]).astype(np.float32) / 255.0
            tg = np.asarray(self.banktg[b][i], dtype=np.float32)
        else:
            arr = np.asarray(self.clean[i]).astype(np.float32) / 255.0
            tg = np.asarray(self.cleantg[i], dtype=np.float32)
        img = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).contiguous()
        return img, torch.from_numpy(tg), i


class CandidateTrainDataset(Dataset):
    """Actual candidate-centred crops from the TRAIN split (cand_train.pt)."""

    def __init__(self):
        d = torch.load(f"{RDIR}/cand_train.pt", map_location="cpu")
        self.x = d["x"]; self.gt = d["gt"]; self.meta = d["meta"]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        m = self.meta[i]
        kk = (self.gt[i] - m[:2] + m[2] / 2) / m[2]
        return self.x[i].float(), kk.reshape(-1).float(), i


def eval_candidate(model, ce):
    """Evaluate on the cached 739 candidate-hit crops (candidate centre+pred size)."""
    model.eval()
    x = ce["x"]; gt = ce["gt"].numpy(); meta = ce["meta"].numpy()
    with torch.no_grad():
        pr = model(x).numpy().reshape(-1, 4, 2) * CROP  # crop pixels
    pts = np.stack([pr[q] / CROP * float(meta[q, 2]) + np.array([float(meta[q, 0]) - float(meta[q, 2]) / 2,
                                                                  float(meta[q, 1]) - float(meta[q, 2]) / 2])
                    for q in range(len(pr))])
    e = np.linalg.norm(pts - gt, axis=-1).mean(1)
    return {"n": int(len(e)), "mean_corner_err_orig_px": float(e.mean()), "median_err_orig_px": float(np.median(e)),
            "pck_2px_orig": float((e < 2).mean()), "pck_5px_orig": float((e < 5).mean()),
            "pck_10px_orig": float((e < 10).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-jitter", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--use-bank", action="store_true")
    ap.add_argument("--cand-train", action="store_true")
    ap.add_argument("--init", default=f"{ROOT}/experiments/armor_corner/best.pt")
    ap.add_argument("--out", default=f"{RDIR}/r1_jitter")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(14)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    ck = torch.load(args.init, map_location="cpu")
    model = CornerNet()
    model.load_state_dict(ck["model"])
    print("init", args.init, "epoch", ck.get("epoch"), "ev", ck.get("ev"), flush=True)

    ce = torch.load(CAND, map_location="cpu")
    base_c = eval_candidate(model, ce)
    from armor_corner_model import CornerDataset
    base_o = oracle_evaluate(model, CornerDataset("val"), device="cpu")
    print("BASELINE candidate", base_c, "oracle", base_o, flush=True)

    if args.cand_train:
        ds = CandidateTrainDataset()
    elif args.use_bank:
        ds = JitterBankDataset("train", p_jitter=args.p_jitter)
    else:
        ds = JitterCornerDataset("train", limit=args.limit or None, p_jitter=args.p_jitter)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        persistent_workers=(args.workers > 0))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = []
    best = 1e9
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for img, tgt, _ in loader:
            out = model(img)
            loss = F.smooth_l1_loss(out, tgt, beta=0.01)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss.detach()); nb += 1
        sched.step()
        cv = eval_candidate(model, ce)
        ov = oracle_evaluate(model, CornerDataset("val"), device="cpu")
        rec = {"ep": ep, "loss": tl / nb, **cv, "oracle_mean": ov["mean_corner_err_crop_px"],
               "oracle_pck5": ov["pck5_crop_px"], "elapsed_s": round(time.time() - t0, 1)}
        hist.append(rec)
        print(ep, round(tl / nb, 4), "cand", round(cv["mean_corner_err_orig_px"], 2), round(cv["pck_5px_orig"], 3),
              "oracle", round(ov["mean_corner_err_crop_px"], 2), round(ov["pck5_crop_px"], 3), flush=True)
        if cv["mean_corner_err_orig_px"] < best:
            best = cv["mean_corner_err_orig_px"]
            torch.save({"model": model.state_dict(), "epoch": ep, "cand": cv, "oracle": ov}, f"{args.out}/best.pt")
        if ep == args.epochs:
            torch.save({"model": model.state_dict(), "epoch": ep}, f"{args.out}/last.pt")

    res = {"args": vars(args), "baseline_candidate": base_c, "baseline_oracle": base_o,
           "best_candidate_mean": best, "history": hist, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(res, open(f"{args.out}/train_results.json", "w"), indent=2)
    print("DONE", json.dumps(res)[-800:], flush=True)


if __name__ == "__main__":
    main()
