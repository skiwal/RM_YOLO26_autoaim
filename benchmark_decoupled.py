#!/usr/bin/env python3
"""Benchmark the two decoupled models (corner model + faction/type classifier)
with the same methodology as earlier ArmorNet benchmarks."""
import json, os, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from armor_corner_model import CornerNet, CROP
from armor_classifier import ArmorClsNet, W, H

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"


def summarize(ts):
    a = np.asarray(ts, float)
    return {"mean_ms": round(float(a.mean()), 3), "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "fps": round(1000.0 / float(a.mean()), 2)}


def bench_gpu(model, shape, iters=100, warmup=20):
    model = model.cuda().eval(); x = torch.zeros(1, *shape, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        torch.cuda.synchronize(); ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); model(x); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def bench_cpu(model, shape, threads, iters=60, warmup=10):
    model = model.cpu().eval(); torch.set_num_threads(threads); x = torch.zeros(1, *shape)
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def main():
    ck = torch.load(f"{ROOT}/experiments/armor_corner/best.pt", map_location="cpu", weights_only=False)
    corner = CornerNet(); corner.load_state_dict(ck["model"]); corner.eval()
    ck2 = torch.load(f"{ROOT}/experiments/armor_cls/best.pt", map_location="cpu", weights_only=False)
    cls = ArmorClsNet(); cls.load_state_dict(ck2["model"]); cls.eval()

    res = {}
    for name, m, shape in [("corner_model", corner, (3, CROP, CROP)), ("classifier", cls, (3, H, W))]:
        x = torch.zeros(1, *shape)
        with FlopCounterMode(display=False) as fc: m(x)
        flops = int(fc.get_total_flops())
        res[name] = {
            "params": sum(p.numel() for p in m.parameters()),
            "state_tensors": sum(v.numel() for v in m.state_dict().values()),
            "flops": flops, "gflops": round(flops / 1e9, 4),
            "size_mb": round(os.path.getsize(f"{ROOT}/experiments/armor_corner/best.pt" if name == "corner_model" else f"{ROOT}/experiments/armor_cls/best.pt") / 1e6, 3),
            "gpu_latency_ms": bench_gpu(m, shape),
            "cpu_latency_ms": {str(t): bench_cpu(m, shape, t) for t in [1, 8]},
            "best_epoch": ck["epoch"] if name == "corner_model" else ck2["epoch"],
        }
    res["total"] = {"params": res["corner_model"]["params"] + res["classifier"]["params"],
                    "gflops": round(res["corner_model"]["gflops"] + res["classifier"]["gflops"], 4),
                    "gpu_latency_sum_ms": round(res["corner_model"]["gpu_latency_ms"]["median_ms"] + res["classifier"]["gpu_latency_ms"]["median_ms"], 3)}
    json.dump(res, open(f"{ROOT}/experiments/armor_decoupled_benchmark.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
