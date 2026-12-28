"""Unified operating points, PR diagnostics and exports. No training or source writes.
Archived YOLO26 metrics retain the repository's dedicated box matching. Candidate boxes use corner envelopes."""
import csv
from functools import lru_cache

import numpy as np

from rebuild_compare.common import bounds, data_paths, dump, load, split_data
from rebuild_compare.evaluation.metrics import at_precision, match, summarize, truth
from rebuild_compare.paths import ROOT, SOURCE, R

GROUPS = ["val", "mixed_armor_1440", "mixed_armor_640", "qdu_damo_1440"]
archive = {"m26": "m_480x640_trained", "n26": "n_480x640_trained", "w75": "w75_480x640_trained"}
tags = [
    *archive,
    "ov_v5_25",
    "ov_slim_25",
    "a_w75",
    "a_5",
    "a_45",
    "b_stale",
    "b_fixed",
    "b_detail",
    "b_wide",
    "b_sep",
    "c_old_k20",
    "c_fixed_k20",
    "c_spatial_k20",
    "c_spatial_k5",
    "t_z100_k20",
    "t_z100_k5",
    "reb_k5",
    "ctx_k5",
    "d_640_joint",
    "d_320_joint",
    "ov_t_k5_25",
    "ov_t_ctx_k5_25",
    "ov_q_t_ctx_k5_1",
    "ov_u_ctx_k5_1",
    "ov_q_u_ctx_k5_1",
    "ov_q_ref_d_1",
    "ov_q_ref_b_fixed_1",
    "ov_q_u_flip_k5_1",
    "ov_q_u_shape_k5_1",
    "ov_q_u_shape_fine_k5_1",
    "ov_q_u_shape_g25_k5_1",
    "ov_q_u_shape_fine_g25_k5_1",
] + [f"ab_{s}_{k}" for s in ["base", "aux", "ref"] for k in ["a_5", "b_fixed", "d"]]


@lru_cache(None)
def data(group):
    paths, ldir = data_paths(group)
    _, hw = split_data(group)
    out = []
    for p, (h, w) in zip(paths, hw):
        out.append(truth(ldir / (p.stem + ".txt"), h, w))
    return paths, out


def read(tag, group):
    if tag in archive:
        directory = SOURCE / "runs/p34/compare" / ("gkd" if group == "val" else group)
        if not (directory / "frames" / (archive[tag] + ".json")).is_file():
            return None
    elif not (R / (tag + "_" + group + ".npz")).is_file():
        return None
    files, labels = data(group)
    sizes = []
    records = []
    if tag in archive:
        parent = SOURCE / "runs/p34/compare" / ("gkd" if group == "val" else group)
        seq = load(parent / "frames" / (archive[tag] + ".json"))
        assert len(seq) == len(files)
        for p, g, entry in zip(files, labels, seq):
            assert entry["image"] == p.name and len(g) == len(entry["gt"])
            for s, j, e, m in entry["pred"]:
                records.append(
                    (
                        s,
                        j + len(sizes) if j >= 0 else -1,
                        e if j >= 0 else np.inf,
                        m if j >= 0 else np.inf,
                    )
                )
            sizes.extend(entry["gt"])
        checks = load(parent / (archive[tag] + ".metrics.json"))["class_aware"]
        for s in checks:
            if s["threshold"] in (0.25, 0.8):
                assert (
                    summarize(sizes, records, s["threshold"])["overall"]["tp"] == s["overall"]["tp"]
                )
    else:
        p = R / (tag + "_" + group + ".npz")
        if not p.is_file():
            return None
        a = np.load(p)["detections"]
        off = np.searchsorted(a[:, 0], np.arange(len(labels) + 1))
        for k, g in enumerate(labels):
            x = a[off[k] : off[k + 1]]
            q = x[:, 3:].reshape(-1, 4, 2).astype(float)
            y = list(zip(x[:, 1], x[:, 2].astype(int), bounds(q), q))
            # Original saved evaluation has already removed ignored predictions.
            records.extend(
                (float(s), len(sizes) + j if j >= 0 else -1, e, m) for s, j, e, m in match(y, g)
            )
            sizes.extend(z[-1] for z in g)
        orig = load(p.with_suffix(".json"))
        for th in [0.25, 0.8]:
            m = summarize(sizes, records, th)
            if m["overall"]["tp"] != orig[str(th)]["overall"]["tp"]:
                print(
                    "fp32-roundtrip",
                    tag,
                    group,
                    th,
                    m["overall"]["tp"],
                    orig[str(th)]["overall"]["tp"],
                )
    return sizes, records


def point(tag, g, which, summary):
    r = summary["overall"]
    s = summary["small"]
    return dict(
        tag=tag,
        group=g,
        op=which,
        threshold=summary["threshold"],
        gt=r["gt"],
        pred=summary["predictions"],
        tp=r["tp"],
        precision=summary["precision"],
        recall=r["recall"],
        smallgt=s["gt"],
        smalltp=s["tp"],
        small_recall=s["recall"],
        mean_px=r["mean_px"],
        p95_px=r["p95_px"],
        success5=r["success5_n"],
        all_four_under5=r["all_four_under5"],
        medium_tp=summary["medium"]["tp"],
        large_tp=summary["large"]["tp"],
    )


def csvfile(p, allrows):
    if not allrows:
        return
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(allrows[0]))
        wr.writeheader()
        wr.writerows(allrows)


def run():
    out = []
    team = []
    allresults = {}
    for tag in tags:
        op = None
        allresults[tag] = {}
        for g in GROUPS:
            raw = read(tag, g)
            if raw is None:
                continue
            size, rec = raw
            if g == "val":
                m = at_precision(size, rec, 0.92)
                if m and m["overall"]["tp"] > 0:
                    op = float(m["threshold"])
            log = {}
            for label, th in [("0.25", 0.25), ("0.70", 0.7), ("0.80", 0.8), ("val_p92", op)]:
                if th is None:
                    continue
                r = point(tag, g, label, summarize(size, rec, th))
                out.append(r)
                log[label] = r
            for target in [0.9, 0.95]:
                tmp = at_precision(size, rec, target)
                if tmp is None:
                    continue
                which = "descriptive_p" + str(round(target * 100))
                r = point(tag, g, which, tmp)
                out.append(r)
                log[which] = r
            allresults[tag][g] = log
    for p in sorted(R.glob("team_*.json")):
        item = load(p)
        team.append(
            dict(
                tag=item["tag"],
                group=item["group"],
                all_objects=item["all_objects"],
                gt=item["objects"],
                gate07=item["funnel"][0],
                after_whitelist=item["funnel"][1],
                after_nms=item["funnel"][2],
                tp_pre=item["before_final"]["overall"]["tp"],
                final_n=item["funnel"][3],
                final_tp=item["final"]["overall"]["tp"],
                precision=item["final"]["precision"],
                recall=item["final"]["overall"]["recall"],
                small_tp=item["final"]["small"]["tp"],
                small_gt=item["final"]["small"]["gt"],
                mean_px=item["final"]["overall"]["mean_px"],
                success5=item["final"]["overall"]["success5_n"],
            )
        )
    if not out and not team:
        raise SystemExit("No evaluation records. Run verify_runtime or team_eval first.")
    dump(R / "all_points.json", allresults)
    csvfile(ROOT / "scores.csv", out)
    csvfile(ROOT / "team_scores.csv", team)
    print("points", len(out), "team", len(team), flush=True)


if __name__ == "__main__":
    run()
