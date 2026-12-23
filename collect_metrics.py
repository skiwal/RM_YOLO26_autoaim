#!/usr/bin/env python3
"""Collect uniform experiment metrics for baseline and pruned variants.

Metrics recorded per model (as required by the user):
  * model file size (MB)
  * parameter count / GFLOPs
  * GPU inference latency (fused model, batch 1, warmup + median/p95)
  * accuracy (box mAP50/50-95, pose mAP50/50-95) read from experiment_summary.json

Usage:
  /tmp/yolo26env/bin/python collect_metrics.py --out experiments/results_table.json
"""
import argparse
import glob
import json
import os
import time

import torch
from ultralytics import YOLO

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26/data.yaml"


def gpu_latency(w_path, imgsz=640, iters=100, warmup=20):
    m = YOLO(w_path).model.eval().cuda().fuse()
    for p in m.parameters():
        p.requires_grad_(False)
    x = torch.randn(1, 3, imgsz, imgsz, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            m(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {
        "mean_ms": round(sum(ts) / len(ts), 3),
        "median_ms": round(ts[len(ts) // 2], 3),
        "p95_ms": round(ts[int(len(ts) * 0.95)], 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/experiments/results_table.json")
    args = ap.parse_args()

    rows = []
    exp_dirs = sorted(glob.glob(f"{ROOT}/experiments/*"))
    for d in exp_dirs:
        summ = os.path.join(d, "experiment_summary.json")
        if not os.path.exists(summ):
            continue
        with open(summ, encoding="utf-8") as f:
            s = json.load(f)
        w = s.get("best_pt") or os.path.join(d, "weights/best.pt")
        if not os.path.exists(w):
            continue
        size_mb = round(os.path.getsize(w) / 1e6, 3)
        try:
            y = YOLO(w)
            info = y.info(verbose=False)
            params = int(info[0]) if isinstance(info, (tuple, list)) else None
            gflops = float(info[1]) if isinstance(info, (tuple, list)) and len(info) > 1 else None
        except Exception as e:
            params, gflops = None, None
        print(f"benchmarking {s.get('exp_id', os.path.basename(d))} ...", flush=True)
        try:
            lat = gpu_latency(w)
        except Exception as e:
            lat = {"error": str(e)}
        rows.append({
            "exp_id": s.get("exp_id", os.path.basename(d)),
            "type": s.get("type", "baseline" if "baseline" in d else "unknown"),
            "width_factor": s.get("width_factor"),
            "best_pt": w,
            "size_mb": size_mb,
            "params": params,
            "gflops": gflops,
            "gpu_latency_ms": lat,
            "map50": s.get("map50"),
            "map50_95": s.get("map50_95"),
            "pose_map50": s.get("pose_map50"),
            "pose_map50_95": s.get("pose_map50_95"),
        })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
