"""Stage 7 feasibility experiment: colour energy as a SOFT MARKER for candidate proposals.

Question: instead of hard-cropping around a colour blob, can colour be an implicit,
whole-image marker that gives candidate areas *more weight* while keeping all pixels?

This is the minimal falsifiable test of "tier 1" from the design discussion:
on the frozen 4-channel ProposalNet, add a small scalar colour-energy bias to the
32x32 object-centre heatmap logits:

    logit'(x, y) = logit(x, y) + lam * E32(x, y)

E32 is the 4x4 average-pooled colour-energy input channel (0..1, same map the
proposal model already receives as its 4th input channel).  No crop, no mask,
full image retained.  We sweep a fixed lam grid (a stand-in for a learnable
scalar) and also report the zero-colour-channel control.

Outputs:
  experiments/color_marker/color_marker_results.json
  experiments/color_marker/color_marker_table.md
"""
import json
import os

import torch
import torch.nn.functional as F

from armor_proposal_model import ProposalDataset, ProposalNet, decode_peaks

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
CKPT = f"{ROOT}/experiments/armor_proposal/best.pt"
OUT = f"{ROOT}/experiments/color_marker"
KS = (1, 5, 20, 50, 100)


def _hits_for_instance(peaks_i, it):
    """Return (hit@1, hit@5, hit@20, hit@50, hit@100) booleans for one GT instance."""
    x0 = it["cx"] - it["w"] / 2; x1 = it["cx"] + it["w"] / 2
    y0 = it["cy"] - it["h"] / 2; y1 = it["cy"] + it["h"] / 2
    res = {}
    for k in KS:
        px, py = peaks_i[0][:k], peaks_i[1][:k]
        res[k] = bool(((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)).any())
    return res


def evaluate_prob(prob, ds):
    """prob: (B,32,32) sigmoid heatmap -> overall recall@K dict."""
    peaks = decode_peaks(prob.unsqueeze(1))
    rec = {k: 0 for k in KS}; tot = 0
    for i in range(len(ds)):
        for it in ds.byfile[ds.files[i]]:
            h = _hits_for_instance(peaks[i], it)
            for k in KS: rec[k] += int(h[k])
            tot += 1
    return {f"recall@{k}": round(rec[k] / tot, 4) for k in KS}


def hit_list(prob, ds):
    """Per-instance hit@20 list aligned to (image order, instance order)."""
    peaks = decode_peaks(prob.unsqueeze(1)); out = []
    for i in range(len(ds)):
        for it in ds.byfile[ds.files[i]]:
            out.append(_hits_for_instance(peaks[i], it)[20])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(14)
    ds = ProposalDataset("val")
    ck = torch.load(CKPT, map_location="cpu")
    model = ProposalNet(in_ch=4).eval(); model.load_state_dict(ck["model"])

    # ---- forward cached tensors -------------------------------------------------
    xs = []
    for i in range(0, len(ds), 32):
        xs.append(torch.stack([ds[j][0] for j in range(i, min(i + 32, len(ds)))]))
    X = torch.cat(xs)  # (607,4,128,128) float
    with torch.no_grad():
        logits = torch.cat([model(X[i:i + 32])[:, 0] for i in range(0, len(X), 32)])
        z = X.clone(); z[:, 3] = 0
        logits_zero = torch.cat([model(z[i:i + 32])[:, 0] for i in range(0, len(X), 32)])
    E_avg = F.avg_pool2d(X[:, 3:4], 4)[:, 0]   # (607,32,32) 0..1
    E_max = F.max_pool2d(X[:, 3:4], 4)[:, 0]
    torch.save({"logits": logits, "E_avg": E_avg, "E_max": E_max, "logits_zero": logits_zero},
               f"{OUT}/val_logits.pt")

    baseline = evaluate_prob(torch.sigmoid(logits), ds)
    zero = evaluate_prob(torch.sigmoid(logits_zero), ds)

    lam_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0]
    grid_avg, grid_max = [], []
    for lam in lam_grid:
        grid_avg.append({"lam": lam, **evaluate_prob(torch.sigmoid(logits + lam * E_avg), ds)})
        grid_max.append({"lam": lam, **evaluate_prob(torch.sigmoid(logits + lam * E_max), ds)})

    best_avg = max(grid_avg, key=lambda r: r["recall@20"])
    best_max = max(grid_max, key=lambda r: r["recall@20"])
    best_lam = best_avg["lam"]; best_prob = torch.sigmoid(logits + best_lam * E_avg)

    # paired hit@20 analysis vs baseline
    hb = hit_list(torch.sigmoid(logits), ds); hb2 = hit_list(best_prob, ds)
    gained = sum(1 for a, b in zip(hb, hb2) if (not a) and b)
    lost = sum(1 for a, b in zip(hb, hb2) if a and (not b))

    # split by number of GT instances in the image (multi-armor issue)
    def split_name(i):
        return "multi" if len(ds.byfile[ds.files[i]]) > 1 else "single"

    def grp(p):
        peaks = decode_peaks(p.unsqueeze(1)); c = {"single": [0, 0], "multi": [0, 0]}
        for i in range(len(ds)):
            for it in ds.byfile[ds.files[i]]:
                g = split_name(i); c[g][1] += 1
                c[g][0] += int(_hits_for_instance(peaks[i], it)[20])
        return {k: round(v[0] / max(1, v[1]), 4) for k, v in c.items()}

    # deterministic split-half: choose lambda on odd images, read on even (and vice versa)
    idx_even = [i for i in range(len(ds)) if i % 2 == 0]
    idx_odd = [i for i in range(len(ds)) if i % 2 == 1]

    def rec_sub(prob, idx):
        peaks = decode_peaks(prob.unsqueeze(1)); h = 0; n = 0
        for i in idx:
            for it in ds.byfile[ds.files[i]]:
                h += int(_hits_for_instance(peaks[i], it)[20]); n += 1
        return h / max(1, n)

    def choose_on_train_and_read(other):
        vals = []
        for lam in lam_grid:
            p = torch.sigmoid(logits + lam * E_avg)
            vals.append((rec_sub(p, other), lam))
        pick = max(vals)[1]
        return pick, rec_sub(torch.sigmoid(logits + pick * E_avg), other)

    half = {"pick_on_even_read_odd": choose_on_train_and_read(idx_even),
            "pick_on_odd_read_even": choose_on_train_and_read(idx_odd),
            "baseline_even": rec_sub(torch.sigmoid(logits), idx_even),
            "baseline_odd": rec_sub(torch.sigmoid(logits), idx_odd)}

    out = {
        "meta": {"n_val": len(ds), "n_instances": sum(len(ds.byfile[f]) for f in ds.files),
                 "definition": "recall@K = any of top-K heatmap peaks inside GT bbox; baselines from armor_proposal/eval_results.json",
                 "formula": "sigmoid(logit + lam*E32), E32 = avgpool4(color_energy_channel); no crop/no mask"},
        "baseline": baseline,
        "color_channel_zero_at_inference": zero,
        "bias_grid_avg": grid_avg,
        "bias_grid_max": grid_max,
        "best_avg": {**best_avg, "delta_recall@20": round(best_avg["recall@20"] - baseline["recall@20"], 4),
                      "gained_hits": gained, "lost_hits": lost},
        "best_max": best_max,
        "by_num_objects_recall20": {"baseline": grp(torch.sigmoid(logits)), "best_avg": grp(best_prob)},
        "split_half": half,
        "notes": "lam makes an external scalar bias on the heatmap logits; baseline ProposalNet already takes colour energy as a 4th input channel, so this tests the extra explicit weighting over early fusion.",
    }
    json.dump(out, open(f"{OUT}/color_marker_results.json", "w"), indent=2)

    with open(f"{OUT}/color_marker_table.md", "w") as f:
        f.write("| lam | recall@1 | recall@5 | recall@20 | recall@50 | recall@100 |\n|---:|---:|---:|---:|---:|---:|\n")
        for r in grid_avg:
            f.write(f"| {r['lam']} | {r['recall@1']} | {r['recall@5']} | {r['recall@20']} | {r['recall@50']} | {r['recall@100']} |\n")
    print(json.dumps({k: out[k] for k in ("baseline", "color_channel_zero_at_inference", "best_avg", "best_max", "by_num_objects_recall20", "split_half")}, indent=2))


if __name__ == "__main__":
    main()
