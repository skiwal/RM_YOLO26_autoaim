#!/usr/bin/env python3
"""Benchmark ArmorNet (task-specific lightweight model) on the same metrics as the YOLO baselines:
model size, parameters, FLOPs, GPU latency, CPU latency, accuracy (from best checkpoint metrics)."""
import json, os, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from armornet_model import ArmorNet

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
EXPS = ["armornet_a01", "armornet_a02_kd"]
IMGSZ = 320


def summarize(ts):
    a = np.asarray(ts, dtype=float)
    return {"mean_ms": round(float(a.mean()), 3), "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "fps": round(1000.0 / float(a.mean()), 2)}


def bench_gpu(model, iters=100, warmup=20):
    model = model.cuda().eval()
    x = torch.zeros(1, 3, IMGSZ, IMGSZ, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def bench_cpu(model, threads, iters=60, warmup=10):
    model = model.cpu().eval()
    torch.set_num_threads(threads)
    x = torch.zeros(1, 3, IMGSZ, IMGSZ)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def main():
    out = []
    for exp in EXPS:
        best = os.path.join(ROOT, "experiments", exp, "weights", "best.pt")
        ck = torch.load(best, map_location="cpu", weights_only=False)
        model = ArmorNet()
        model.load_state_dict(ck["model"]); model.eval()
        params = sum(p.numel() for p in model.parameters())
        n_state = sum(v.numel() for v in model.state_dict().values())
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        with FlopCounterMode(display=False) as fc:
            model(x)
        flops = int(fc.get_total_flops())
        size_mb = round(os.path.getsize(best) / 1e6, 3)

        lat_gpu = bench_gpu(model)
        cpu = {}
        for t in [1, 2, 4, 8, 14]:
            cpu[str(t)] = bench_cpu(model, t)

        m = ck.get("metrics", {})
        out.append({
            "exp_id": exp, "type": "armornet", "best_epoch": ck.get("epoch"),
            "size_mb": size_mb, "params": params, "state_tensors": n_state,
            "flops": flops, "gflops": round(flops / 1e9, 3),
            "gpu_latency_ms": lat_gpu, "cpu_latency_ms": cpu,
            "map50": m.get("map50"), "map50_95": m.get("map50_95"),
            "pose_map50": m.get("pose_map50"), "pose_map50_95": m.get("pose_map50_95"),
        })
        print(exp, json.dumps(out[-1], ensure_ascii=False), flush=True)

        # free GPU memory before next
        del model
        torch.cuda.empty_cache()

    p = os.path.join(ROOT, "experiments", "armornet_benchmark.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Saved", p)


if __name__ == "__main__":
    main()
