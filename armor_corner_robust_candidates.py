#!/usr/bin/env python3
"""Build the actual-candidate training set for CornerNet robust fine-tuning.

Runs the trained ProposalNet on the TRAIN split, takes the first top-20 peak
inside each GT box (same rule as armor_funnel_eval.py), and stores the exact
candidate-centred crop for every hit. Output: experiments/armor_corner_robust/cand_train.pt
"""
import json, time
import cv2, numpy as np, torch
from torch.utils.data import DataLoader
from armor_proposal_model import ProposalNet, ProposalDataset, OUT, decode_peaks
from armor_corner_model import load_split, make_crop, CROP, CTX

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
RDIR = f"{ROOT}/experiments/armor_corner_robust"


def main():
    torch.set_num_threads(14)
    prop = ProposalNet(in_ch=4)
    ck = torch.load(f"{ROOT}/experiments/armor_proposal/best.pt", map_location="cpu")
    prop.load_state_dict(ck["model"]); prop.eval()
    ds = ProposalDataset("train")
    allp, alls = [], []
    t0 = time.time()
    for i in range(0, len(ds), 64):
        x = torch.stack([ds[j][0] for j in range(i, min(i + 64, len(ds)))])
        with torch.no_grad():
            o = prop(x)
        prob = torch.sigmoid(o[:, 0].unsqueeze(1)).cpu()
        for p in decode_peaks(prob, 100):
            allp.append((p[0][:20].numpy(), p[1][:20].numpy()))
        alls.append(o[:, 1:3].sigmoid())
    sizes = torch.cat(alls)
    print("peaks", len(allp), "time", round(time.time() - t0, 1), flush=True)
    ls = load_split("train")
    cands = []
    gi = 0
    for i, f in enumerate(ds.files):
        xs, ys = allp[i]
        for it in ds.byfile[f]:
            ok = np.where((xs >= it["cx"] - it["w"] / 2) & (xs <= it["cx"] + it["w"] / 2) &
                          (ys >= it["cy"] - it["h"] / 2) & (ys <= it["cy"] + it["h"] / 2))[0]
            if len(ok):
                j = int(ok[0]); cands.append((i, gi, it, float(xs[j]), float(ys[j]), j))
            gi += 1
    print("hits", len(cands), "of", len(ds.items), "recall", len(cands) / len(ds.items), flush=True)
    xs_, gts_, metas_ = [], [], []
    for i, ii, it, nx, ny, j in cands:
        im = cv2.imread(ds.files[i]); h, w = im.shape[:2]
        cx, cy = nx * w, ny * h
        ix = min(OUT - 1, int(nx * OUT)); iy = min(OUT - 1, int(ny * OUT))
        # need per-image size map: recover from alls via i (stack order is images sequentially)
        # rebuild by slicing sizes (len(ds.files) rows) - sizes is (N,2,32,32)
        side = CTX * max(float(sizes[i][0, iy, ix]) * w, float(sizes[i][1, iy, ix]) * h)
        crop = make_crop(im, cx, cy, side, CROP)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        xs_.append(torch.from_numpy(crop.transpose(2, 0, 1)))
        gts_.append(torch.from_numpy(np.asarray(ls[ii][6], dtype=np.float32) * np.array([w, h], np.float32)).reshape(4, 2))
        metas_.append(torch.tensor([cx, cy, side], dtype=torch.float32))
    out = {"x": torch.stack(xs_), "gt": torch.stack(gts_).float(), "meta": torch.stack(metas_)}
    torch.save(out, f"{RDIR}/cand_train.pt")
    json.dump({"n_hit": len(cands), "n_items": len(ds.items), "recall": len(cands) / len(ds.items)}, open(f"{RDIR}/cand_train_summary.json", "w"))
    print("saved", len(xs_))

if __name__ == "__main__":
    main()
