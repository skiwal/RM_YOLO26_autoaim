#!/usr/bin/env python3
"""Stage 10 funnel: 256-ProposalNet top-20 candidates -> CornerNet -> classifier (CPU)."""
import argparse, json, time
import cv2
import numpy as np
import torch

import armor_proposal_model as M
from armor_corner_model import load_split, CROP
from armor_classifier import ArmorClsNet, rectify, labels_of

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
D = f"{ROOT}/experiments/armor_corner_256"
R256 = f"{ROOT}/experiments/armor_proposal_res256"


def get_cands_and_peaks():
    M.IMG = 256; M.OUT = 64; M.PROP_DIR = R256
    ds = M.ProposalDataset("val")
    ck = torch.load(f"{R256}/best.pt", map_location="cpu")
    prop = M.ProposalNet(in_ch=4); prop.load_state_dict(ck["model"]); prop.eval()
    peaks = []
    with torch.no_grad():
        for i in range(0, len(ds), 16):
            x = torch.stack([ds[j][0] for j in range(i, min(i + 16, len(ds)))])
            out = prop(x); prob = torch.sigmoid(out[:, 0].unsqueeze(1))
            peaks.extend(M.decode_peaks(prob.cpu(), 100))
    out = []; gi = 0
    for i, f in enumerate(ds.files):
        for it in ds.byfile[f]:
            xs, ys = peaks[i][0][:20], peaks[i][1][:20]
            ok = np.where((xs >= it["cx"] - it["w"] / 2) & (xs <= it["cx"] + it["w"] / 2) &
                          (ys >= it["cy"] - it["h"] / 2) & (ys <= it["cy"] + it["h"] / 2))[0]
            if len(ok):
                out.append((i, gi, int(ok[0]), float(xs[ok[0]]), float(ys[ok[0]])))
            gi += 1
    return out, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corner", default=f"{ROOT}/experiments/armor_corner/best.pt")
    ap.add_argument("--out", default=f"{D}/funnel_oldcorner.json")
    a = ap.parse_args()
    t0 = time.time()
    cands, ds = get_cands_and_peaks()
    d = torch.load(f"{D}/cand_val.pt", map_location="cpu")
    assert len(cands) == len(d["x"]) == 1004
    x = d["x"].float() / 255.0; gt = d["gt"].numpy(); meta = d["meta"].numpy()

    from armor_corner_model import CornerNet
    ck = torch.load(a.corner, map_location="cpu"); corner = CornerNet(); corner.load_state_dict(ck["model"]); corner.eval()
    with torch.no_grad():
        outs = [corner(x[i:i + 128]).numpy().reshape(-1, 4, 2) * CROP for i in range(0, len(x), 128)]
    pr = np.concatenate(outs)
    pts = pr / CROP * meta[:, 2][:, None, None] + (meta[:, :2][:, None, :] - meta[:, 2][:, None, None] / 2)
    e = np.linalg.norm(pts - gt, axis=-1).mean(1)
    cm = {"n": len(e), "mean_corner_err_orig_px": float(e.mean()), "median_err_orig_px": float(np.median(e)),
          "pck_2px_orig": float((e < 2).mean()), "pck_5px_orig": float((e < 5).mean()),
          "pck_10px_orig": float((e < 10).mean())}

    cls_ck = torch.load(f"{ROOT}/experiments/armor_cls/best.pt", map_location="cpu")
    cls = ArmorClsNet(); cls.load_state_dict(cls_ck["model"]); cls.eval()
    ls = load_split("val")
    imgs = []
    for q, (i, gi, j, nx, ny) in enumerate(cands):
        im = cv2.imread(ls[gi][0]); r = rectify(im, pts[q].astype(np.float32))
        r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        imgs.append(torch.from_numpy(r.transpose(2, 0, 1)))
    pf, pt = [], []
    with torch.no_grad():
        for z in range(0, len(imgs), 128):
            a1, b1 = cls(torch.stack(imgs[z:z + 128])); pf.append(a1.argmax(1)); pt.append(b1.argmax(1))
    pf = torch.cat(pf).numpy(); pt = torch.cat(pt).numpy()
    gf = np.array([labels_of(ls[c[1]][1])[0] for c in cands]); gtt = np.array([labels_of(ls[c[1]][1])[1] for c in cands])
    ok = (pf == gf) & (pt == gtt)
    pass5 = e < 5; pass10 = e < 10
    res = {"corner": a.corner, "n_instances": 1039, "candidate_hit": len(cands), "candidate_recall": len(cands) / 1039,
           "corner_metrics_on_hit": cm,
           "classifier_metrics_on_all_hit": {"joint_top1": float(ok.mean()), "n": int(len(ok))},
           "classifier_metrics_on_corner_pck5": {"joint_top1": float(ok[pass5].mean()) if pass5.any() else None},
           "funnel": {"stage1_candidate_hit": len(cands), "stage2_corner_pck5": int(pass5.sum()),
                      "stage3_correct": int((pass5 & ok).sum()),
                      "final_success_pck5_n": int((pass5 & ok).sum()),
                      "final_success_pck5_rate": float((pass5 & ok).mean()),
                      "final_success_pck10_n": int((pass10 & ok).sum()),
                      "final_success_pck10_rate": float((pass10 & ok).mean())},
           "elapsed_s": round(time.time() - t0, 1)}
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
