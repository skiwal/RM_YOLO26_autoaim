#!/usr/bin/env python3
"""Benchmark one YOLO26 checkpoint and append a row to experiments/results.csv.

Recorded metrics (one row per experiment, comparable across pruning runs):
  * parameters / GFLOPs / .pt file size / exported ONNX size
  * box mAP50, box mAP50-95, pose mAP50, pose mAP50-95 (from experiment_summary.json
    in the same run folder when present, otherwise a fresh model.val())
  * PyTorch GPU forward latency (batch 1, CUDA events, mean/median/p95) and FPS
  * end-to-end model.predict latency (preprocess + infer + NMS) and FPS
  * ONNX Runtime CPU latency and FPS (deployment reference; ORT here is CPU-only)

Usage:
  /tmp/yolo26env/bin/python benchmark.py \
      --weights experiments/b01_yolo26n_pose_baseline/weights/best.pt \
      --exp-id b01_yolo26n_pose_baseline --notes "baseline, 150 epochs"
"""
import argparse
import csv
import io
import json
import os
import time
from contextlib import redirect_stdout
from datetime import datetime

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26/data.yaml"
RESULTS = f"{ROOT}/experiments/results.csv"

FIELDS = [
    "exp_id", "weights", "imgsz", "params", "gflops", "pt_mb", "onnx_mb",
    "map50", "map50_95", "pose_map50", "pose_map50_95",
    "gpu_forward_ms_mean", "gpu_forward_ms_median", "gpu_forward_ms_p95",
    "gpu_fps", "e2e_predict_ms_mean", "e2e_fps", "ort_cpu_ms_mean",
    "ort_cpu_fps", "timestamp", "notes",
]


def mb(path):
    return round(os.path.getsize(path) / 1024 / 1024, 3) if path and os.path.isfile(path) else None


def get_accuracy(model, weights, data, imgsz, device, batch):
    """Reuse the training-time summary when available, else validate now."""
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(weights)))
    summary_path = os.path.join(run_dir, "experiment_summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            s = json.load(f)
        return {k: s.get(k) for k in ("map50", "map50_95", "pose_map50", "pose_map50_95")}
    m = model.val(data=data, imgsz=imgsz, device=device, split="val", batch=batch,
                  verbose=False, plots=False)
    return {
        "map50": float(m.box.map50), "map50_95": float(m.box.map),
        "pose_map50": float(m.pose.map50), "pose_map50_95": float(m.pose.map),
    }


def benchmark_forward(net, imgsz, device, iters, warmup):
    """Pure network forward with CUDA events (excludes preprocessing / NMS)."""
    use_cuda = device >= 0 and torch.cuda.is_available()
    dev = torch.device(f"cuda:{device}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
    net = net.eval().to(dev)
    x = torch.zeros((1, 3, imgsz, imgsz), device=dev, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        if use_cuda:
            torch.cuda.synchronize(dev)
        ts = []
        for _ in range(iters):
            if use_cuda:
                st = torch.cuda.Event(enable_timing=True)
                en = torch.cuda.Event(enable_timing=True)
                st.record()
                net(x)
                en.record()
                en.synchronize()
                ts.append(st.elapsed_time(en))
            else:
                t0 = time.perf_counter()
                net(x)
                ts.append((time.perf_counter() - t0) * 1000)
    return ts


def benchmark_predict(model, imgsz, device, iters, warmup):
    """End-to-end predict(): letterbox + forward + NMS, batch 1."""
    src = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(src, imgsz=imgsz, device=device, verbose=False)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(src, imgsz=imgsz, device=device, verbose=False)
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def benchmark_ort(onnx_path, imgsz, iters, warmup):
    if not onnx_path or not os.path.isfile(onnx_path):
        return []
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return ts


def stat(ts):
    if not ts:
        return None, None, None, None
    arr = np.asarray(ts, dtype=float)
    mean = float(arr.mean())
    return round(mean, 3), round(float(np.median(arr)), 3), round(float(np.percentile(arr, 95)), 3), round(1000.0 / mean, 2)


def append_row(row):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    existing = []
    if os.path.isfile(RESULTS):
        with open(RESULTS, newline="", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r.get("exp_id") != row["exp_id"]]
    existing.append(row)
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(existing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to a .pt checkpoint")
    ap.add_argument("--exp-id", required=True, help="unique experiment id (CSV key)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=int, default=0, help="-1 for CPU")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--notes", default="")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    args = ap.parse_args()

    weights = os.path.abspath(args.weights)
    assert os.path.isfile(weights), weights
    model = YOLO(weights)

    with redirect_stdout(io.StringIO()):
        _layers, params, _grads, gflops = model_info(model.model, verbose=True, imgsz=args.imgsz)

    acc = {} if args.skip_val else get_accuracy(model, weights, args.data, args.imgsz, args.device, args.batch)

    onnx_path = None
    if not args.skip_onnx:
        onnx_path = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, opset=17)

    fwd = stat(benchmark_forward(model.model, args.imgsz, args.device, args.iters, args.warmup))
    e2e = stat(benchmark_predict(model, args.imgsz, args.device, max(30, args.iters // 4), 5))
    ort = stat(benchmark_ort(onnx_path, args.imgsz, args.iters, args.warmup))

    row = {
        "exp_id": args.exp_id,
        "weights": os.path.relpath(weights, ROOT),
        "imgsz": args.imgsz,
        "params": int(params),
        "gflops": round(float(gflops), 3),
        "pt_mb": mb(weights),
        "onnx_mb": mb(str(onnx_path) if onnx_path else None),
        "map50": acc.get("map50"), "map50_95": acc.get("map50_95"),
        "pose_map50": acc.get("pose_map50"), "pose_map50_95": acc.get("pose_map50_95"),
        "gpu_forward_ms_mean": fwd[0], "gpu_forward_ms_median": fwd[1],
        "gpu_forward_ms_p95": fwd[2], "gpu_fps": fwd[3],
        "e2e_predict_ms_mean": e2e[0], "e2e_fps": e2e[3],
        "ort_cpu_ms_mean": ort[0], "ort_cpu_fps": ort[3],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "notes": args.notes,
    }
    append_row(row)
    print(json.dumps(row, indent=2, ensure_ascii=False))
    print(f"\nAppended to {RESULTS}")


if __name__ == "__main__":
    main()
