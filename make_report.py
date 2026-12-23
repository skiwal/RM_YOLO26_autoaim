#!/usr/bin/env python3
"""Build the final experiment comparison table (baseline vs width-pruned)."""
import json, os, subprocess

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
KEEP = ["b01_yolo26n_pose_baseline", "p_w75", "p_w50"]

# Fused (Conv+BN merged, deployment form) stats, measured via model.info(imgsz=640).
FUSED = {
    "b01_yolo26n_pose_baseline": (129, 2453784, 5.6),
    "p_w75": (129, 1416310, 3.4),
    "p_w50": (129, 664964, 1.6),
}


rows = []
for name in KEEP:
    d = f"{ROOT}/experiments/{name}"
    with open(f"{d}/experiment_summary.json", encoding="utf-8") as f:
        s = json.load(f)
    w = s["best_pt"]
    layers, params, gflops = FUSED[name]
    rows.append({
        "exp_id": s.get("exp_id", name),
        "type": s.get("type", "baseline"),
        "width_factor": s.get("width_factor"),
        "size_mb": round(os.path.getsize(w) / 1e6, 3),
        "layers": layers,
        "params_fused": params,
        "gflops_fused": gflops,
        "gpu_latency_ms": s.get("gpu_latency_ms"),
        "map50": s.get("map50"),
        "map50_95": s.get("map50_95"),
        "pose_map50": s.get("pose_map50"),
        "pose_map50_95": s.get("pose_map50_95"),
    })

# attach latency from results_table.json
with open(f"{ROOT}/experiments/results_table.json", encoding="utf-8") as f:
    rt = {r["exp_id"]: r for r in json.load(f)}
for r in rows:
    lat = rt.get(r["exp_id"], {}).get("gpu_latency_ms")
    r["gpu_latency_ms"] = lat

with open(f"{ROOT}/experiments/final_results.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

# Pretty table
hdr = f"{'exp':<26}{'size(MB)':>10}{'params':>11}{'GFLOPs':>8}{'lat(ms)':>9}{'mAP50':>8}{'mAP50-95':>10}{'pose50':>8}{'pose50-95':>10}"
print(hdr); print("-" * len(hdr))
for r in rows:
    lat = r["gpu_latency_ms"]
    lms = f"{lat['median_ms']:.3f}" if lat else "NA"
    print(f"{r['exp_id']:<26}{r['size_mb']:>10.3f}{r['params_fused']:>11,}{r['gflops_fused']:>8.1f}{lms:>9}"
          f"{r['map50']:>8.4f}{r['map50_95']:>10.4f}{r['pose_map50']:>8.4f}{r['pose_map50_95']:>10.4f}")
