#!/usr/bin/env python3
"""Precompute jittered-corner training banks from the measured candidate distribution."""
import json, math, random
import cv2, numpy as np
from armor_corner_model import load_split, make_crop, CROP, CTX

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
RD = f"{ROOT}/experiments/armor_corner_robust"


def main(nbanks=3):
    items = load_split("train")
    st = json.load(open(f"{RD}/jitter_stats.json"))
    cf = np.array(st["center_frac"], np.float32); sr = np.array(st["size_ratio"], np.float32)
    print("items", len(items), "cf mean", cf.mean(), "sr mean", sr.mean(), flush=True)
    for b in range(nbanks):
        rng = random.Random(1000 + b)
        arr = np.empty((len(items), CROP, CROP, 3), np.uint8)
        tgt = np.empty((len(items), 8), np.float32)
        nvalid = 0
        for i, (f, cls, cx, cy, bw, bh, k) in enumerate(items):
            im = cv2.imread(f); h, w = im.shape[:2]
            px, py = cx * w, cy * h
            side = max(bw * w, bh * h) * CTX
            kk = None
            for _ in range(30):
                j = rng.randrange(len(cf))
                mag = float(cf[j]) * side; ang = rng.uniform(0, 2 * math.pi)
                px2 = px + math.cos(ang) * mag; py2 = py + math.sin(ang) * mag
                side2 = side * float(sr[j])
                kk = k.copy()
                kk[:, 0] = (kk[:, 0] * w - (px2 - side2 / 2)) / side2
                kk[:, 1] = (kk[:, 1] * h - (py2 - side2 / 2)) / side2
                if kk[:, 0].min() >= -.02 and kk[:, 0].max() <= 1.02 and kk[:, 1].min() >= -.02 and kk[:, 1].max() <= 1.02:
                    px, py, side = px2, py2, side2; nvalid += 1; break
            if kk is None:
                kk = k.copy(); kk[:, 0] = (kk[:, 0] * w - (px - side / 2)) / side; kk[:, 1] = (kk[:, 1] * h - (py - side / 2)) / side
            crop = cv2.cvtColor(make_crop(im, px, py, side, CROP), cv2.COLOR_BGR2RGB)
            arr[i] = crop; tgt[i] = kk.reshape(-1).astype(np.float32)
            if i % 2000 == 0: print(b, i, flush=True)
        np.save(f"{RD}/jitter_bank_{b}.npy", arr); np.save(f"{RD}/jitter_tgts_{b}.npy", tgt)
        print("bank", b, "saved", arr.shape, "valid", nvalid, "/", len(items), flush=True)


if __name__ == "__main__":
    main()
