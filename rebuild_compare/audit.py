"""Check the committed experiment tables and recompute key comparisons. Standard library only."""
import argparse
import csv
import json
from math import isclose
from statistics import median

from rebuild_compare.paths import PACKAGE

RESULTS = PACKAGE / "results"
CANDIDATE = "q_u_shape_fine_g25_k5"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def table(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate():
    scores, team, validation = table("scores"), table("team_scores"), table("validation")
    manifest = read("datasets")
    groups = {g: v["instances"] for g, v in manifest["groups"].items()}
    groups["val"] = manifest["splits"]["val"]["objects"]
    indexed = {(r["tag"], r["group"], r["op"]): r for r in scores}
    require(len(indexed) == len(scores) == 827, "Missing or duplicated score rows")
    require(len(validation) == 85, "Validation ablations missing")
    for row in scores:
        n, tp, pred, small, smalls, success = (
            int(row[k]) for k in ["gt", "tp", "pred", "smalltp", "smallgt", "success5"]
        )
        require(n == groups[row["group"]] and 0 <= success <= tp <= min(pred, n), row)
        require(
            0 <= small <= min(tp, smalls)
            and small + int(row["medium_tp"]) + int(row["large_tp"]) == tp,
            row,
        )
        require(float(row["recall"]) == round(tp / n, 6), row)
        if pred:
            require(float(row["precision"]) == round(tp / pred, 6), row)
    diagnostic = read("classification_audit")["first_hit"]
    require(
        diagnostic["score_and_iou"] == 693 and diagnostic["marking_error"] == 305,
        "Archived sticker diagnostic mismatch",
    )
    details = read("team_detail")
    require(len(team) == len(details) == 26, "Incomplete team table")
    for row in team:
        item = details[f"team_{row['tag']}_{row['group']}"]
        require(
            item["funnel"]
            == [int(row[k]) for k in ("gate07", "after_whitelist", "after_nms", "final_n")],
            row,
        )
        require(item["final"]["overall"]["tp"] == int(row["final_tp"]), row)
        require(item["final"]["small"]["tp"] == int(row["small_tp"]), row)
        require(item["final"]["overall"]["success5_n"] == int(row["success5"]), row)
    graphs, budget = read("graphs"), read("model_budget")
    exported = [m for m in graphs.values() if "file" in m]
    require(len(exported) == 28 and all(m["close"] for m in exported), "ONNX validation")
    local = sum(graphs[k]["conv_gflops"] for k in ("c_fine", "shape_cls"))
    work = graphs["u_prop"]["conv_gflops"] + local * budget["omni_mean_calls"]
    require(isclose(work, budget["mean_omni_gflops"]), "Per-frame convolution budget")
    require(
        isclose(
            30 * graphs["slim"]["conv_gflops"] + 60 * work, budget["conv_gflops_s"]["slim_mix"]
        ),
        "Five-stream budget",
    )
    raw = read("five")
    summary = read("five_summary")
    cfg = raw["settings"]
    require(
        set(summary) == set(cfg["models"]) and len(raw["runs"]) == len(summary) * cfg["rounds"],
        "Replay count",
    )
    for tag, agg in summary.items():
        runs = [r for r in raw["runs"] if r["tag"] == tag]
        require(
            len(runs) == cfg["rounds"] and median(r["cores"] for r in runs) == agg["median_cores"],
            tag,
        )
        for r in runs:
            require(len(r["streams"]) == 5, tag)
            for i, stream in enumerate(r["streams"]):
                require(stream["scheduled"] == (30 if i == 0 else 15) * cfg["seconds"], tag)
                require(
                    stream["dropped"] + stream["done"] == stream["scheduled"]
                    and stream["late"] <= stream["done"],
                    tag,
                )
        for cam, indices in [("main", [0]), ("omni", [1, 2, 3, 4])]:
            rows = [r["streams"][i] for r in runs for i in indices]
            require(agg[cam]["worst_age95"] == max(t["age"]["p95_ms"] for t in rows), tag)
            for field in ("scheduled", "late", "done", "dropped"):
                require(agg[cam][field] == sum(t[field] for t in rows), tag)
        for field in ("scheduled", "done", "late"):
            require(agg[field] == agg["main"][field] + agg["omni"][field], tag)
    mix = summary["slim__" + CANDIDATE]
    saved = 1 - mix["median_cores"] / summary["v5"]["median_cores"]
    print(
        f"Verified {len(scores)} operating points, {len(team)} team rows, {len(validation)} validation rows and {len(raw['runs'])} five-stream runs."
    )
    print(f"Desktop CPU time reduction by median cores: {saved:.1%}. No board power estimate.")
    return saved


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    validate()
