#!/usr/bin/env python3
"""Stage 10: 256-input ProposalNet top-20 candidates -> candidate-centred CornerNet data.

Builds, for the best 256-resolution ProposalNet:
  experiments/armor_corner_256/cand_val.pt / cand_train.pt
  experiments/armor_corner_256/stats.json
and reports candidate-centre error / predicted-size ratio distribution on val and train.
"""
import json, os, time
import cv2
import numpy as np
import torch

import armor_proposal_model as M
from armor_corner_model import load_split, make_crop, CROP, CTX

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
R256 = f"{ROOT}/experiments/armor_proposal_res256"
OUT = f"{ROOT}/experiments/armor_corner_256"
K = 20


def setup():
    M.IMG = 256
    M.OUT = 64
    M.PROP_DIR = R256


@torch.no_grad()
def proposal_outputs(model, ds, batch=16):
    peaks, sizes = [], []
    for i in range(0, len(ds), batch):
        xs = torch.stack([ds[j][0] for j in range(i, min(i + batch, len(ds)))])
        out = model(xs)
        prob = torch.sigmoid(out[:, 0].unsqueeze(1))
        sz = out[:, 1:3].sigmoid()
        peaks.extend(M.decode_peaks(prob.cpu(), 100))
        sizes.extend(sz[j] for j in range(len(sz)))
    return peaks, sizes


def first_candidates(ds, peaks, k):
    """same selection as armor_funnel_eval.get_first_candidates: first peak in GT box."""
    out = []; gi = 0
    for i, f in enumerate(ds.files):
        for it in ds.byfile[f]:
            xs, ys = peaks[i][0][:k], peaks[i][1][:k]
            ok = np.where((xs >= it["cx"] - it["w"] / 2) & (xs <= it["cx"] + it["w"] / 2) &
                          (ys >= it["cy"] - it["h"] / 2) & (ys <= it["cy"] + it["h"] / 2))[0]
            if len(ok):
                j = int(ok[0])
                out.append((i, gi, j, float(xs[j]), float(ys[j])))
            gi += 1
    return out


def recall_table(ds, peaks):
    res = {}; N = len(ds.items)
    for k in (1, 5, 20, 50, 100):
        hit = 0
        for i, f in enumerate(ds.files):
            xs, ys = peaks[i][0][:k], peaks[i][1][:k]
            for it in ds.byfile[f]:
                ok = ((xs >= it["cx"] - it["w"] / 2) & (xs <= it["cx"] + it["w"] / 2) &
                      (ys >= it["cy"] - it["h"] / 2) & (ys <= it["cy"] + it["h"] / 2)).any()
                hit += int(ok)
        res[str(k)] = {"hits": hit, "n": N, "recall": hit / N}
    return res


def build_split(model, split):
    ds = M.ProposalDataset(split)
    ls = load_split(split)
    assert len(ds.items) == len(ls)
    peaks, sizes = proposal_outputs(model, ds)
    tab = recall_table(ds, peaks)
    cands = first_candidates(ds, peaks, K)
    errs, ratios = [], []
    xs, gts, metas = [], [], []
    for q, (i, gi, j, nx, ny) in enumerate(cands):
        im = cv2.imread(ds.files[i]); h, w = im.shape[:2]
        g = ls[gi]
        gx, gy = float(g[2] * w), float(g[3] * h)
        errs.append(float(np.hypot(nx * w - gx, ny * h - gy)))
        iy = min(M.OUT - 1, int(ny * M.OUT)); ix = min(M.OUT - 1, int(nx * M.OUT))
        sp = CTX * max(float(sizes[i][0, iy, ix]) * w, float(sizes[i][1, iy, ix]) * h)
        sg = CTX * max(float(g[4]) * w, float(g[5]) * h)
        ratios.append(sp / sg)
        crop = make_crop(im, nx * w, ny * h, sp, CROP)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        xs.append(torch.from_numpy(crop.transpose(2, 0, 1)).to(torch.uint8))
        kk = np.asarray(g[6], np.float32) * [w, h]
        gts.append(kk)
        metas.append([nx * w, ny * h, sp])
    d = {"x": torch.stack(xs), "gt": torch.tensor(np.stack(gts), dtype=torch.float32),
         "meta": torch.tensor(np.array(metas), dtype=torch.float32)}
    torch.save(d, f"{OUT}/cand_{split}.pt")
    e = np.array(errs); r = np.array(ratios)
    st = {"split": split, "n_instances": len(ds.items), "n_hit": len(cands),
          "recall": tab,
          "center_err_px": {"mean": float(e.mean()), "median": float(np.median(e)),
                            "p90": float(np.quantile(e, .9)), "max": float(e.max())},
          "size_ratio": {"mean": float(r.mean()), "median": float(np.median(r)),
                         "p10": float(np.quantile(r, .1)), "p90": float(np.quantile(r, .9))},
          "elapsed_s": round(time.time(), 1)}
    print(split, json.dumps(st, ensure_ascii=False), flush=True)
    return st


def main():
    os.makedirs(OUT, exist_ok=True)
    setup()
    ck = torch.load(f"{R256}/best.pt", map_location="cpu")
    model = M.ProposalNet(in_ch=4); model.load_state_dict(ck["model"]); model.eval()
    torch.set_num_threads(8)
    t0 = time.time()
    st = {}
    for s in ("val", "train"):
        st[s] = build_split(model, s)
    st["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(st, open(f"{OUT}/stats.json", "w"), ensure_ascii=False, indent=2)
    print("DONE", st["elapsed_s"], flush=True)

if __name__ == "__main__":
    main()
