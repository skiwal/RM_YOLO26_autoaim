#!/usr/bin/env python3
"""CPU-only inference benchmark for the YOLO26n armor baseline.

Reports latency for:
  1) PyTorch CPU native forward (fp32), across thread counts
  2) PyTorch CPU end-to-end predict() (preprocess + infer + NMS)
  3) ONNX Runtime CPU, across thread counts
  4) OpenVINO CPU (if installed)
Results are saved to experiments/cpu_benchmark.json.
"""
import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import torch
from ultralytics import YOLO

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
PT = f"{ROOT}/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
ONNX = f"{ROOT}/experiments/b01_yolo26n_pose_baseline/weights/best.onnx"
IMGSZ = 640
WARMUP = 10
ITERS = 60


def summarize(ts):
    a = np.asarray(ts, dtype=float)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "median_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "fps": round(1000.0 / float(a.mean()), 2),
    }


def bench_torch_forward(net, x, threads):
    torch.set_num_threads(threads)
    with torch.no_grad():
        for _ in range(WARMUP):
            net(x)
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            net(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def bench_ort(threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)
    for _ in range(WARMUP):
        sess.run(None, {name: x})
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def main():
    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": PT,
        "imgsz": IMGSZ,
        "cpu_count": os.cpu_count(),
        "platform": platform.processor(),
        "iterations": ITERS,
        "warmup": WARMUP,
    }

    model = YOLO(PT)
    net = model.model.eval().cpu()
    x = torch.zeros((1, 3, IMGSZ, IMGSZ), dtype=torch.float32)
    threads_list = [t for t in (1, 2, 4, 8, os.cpu_count() or 4) if t <= (os.cpu_count() or 4)]
    threads_list = sorted(set(threads_list))

    print(f"CPU count: {result['cpu_count']} | threads tested: {threads_list}\n")
    print("== PyTorch CPU forward (fp32, batch 1) ==")
    pt_fwd = {}
    for t in threads_list:
        s = bench_torch_forward(net, x, t)
        pt_fwd[str(t)] = s
        print(f"  threads={t:>2}: {s['mean_ms']:8.3f} ms  ({s['fps']:7.2f} FPS)")
    result["pytorch_cpu_forward"] = pt_fwd

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    src = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(src, imgsz=IMGSZ, device="cpu", verbose=False)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        model.predict(src, imgsz=IMGSZ, device="cpu", verbose=False)
        ts.append((time.perf_counter() - t0) * 1000)
    result["pytorch_cpu_predict_e2e"] = summarize(ts)
    print(f"\n== PyTorch CPU end-to-end predict: {result['pytorch_cpu_predict_e2e']['mean_ms']:.3f} ms "
          f"({result['pytorch_cpu_predict_e2e']['fps']:.2f} FPS)")

    if os.path.isfile(ONNX):
        print("\n== ONNX Runtime CPU forward (fp32, batch 1) ==")
        ort_res = {}
        for t in threads_list:
            s = bench_ort(t)
            ort_res[str(t)] = s
            print(f"  threads={t:>2}: {s['mean_ms']:8.3f} ms  ({s['fps']:7.2f} FPS)")
        result["onnxruntime_cpu_forward"] = ort_res

    try:
        import openvino as ov
        print("\n== OpenVINO CPU ==")
        core = ov.Core()
        model_ov = core.compile_model(ONNX, "CPU")
        x_ov = np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)
        for _ in range(WARMUP):
            model_ov(x_ov)
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            model_ov(x_ov)
            ts.append((time.perf_counter() - t0) * 1000)
        result["openvino_cpu"] = summarize(ts)
        print(f"  OpenVINO CPU: {result['openvino_cpu']['mean_ms']:.3f} ms "
              f"({result['openvino_cpu']['fps']:.2f} FPS)")
    except Exception as e:
        result["openvino_cpu"] = f"unavailable: {e}"
        print(f"\nOpenVINO unavailable: {e}")

    out = f"{ROOT}/experiments/cpu_benchmark.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
