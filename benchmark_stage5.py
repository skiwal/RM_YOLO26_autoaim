#!/usr/bin/env python3
"""Benchmark the stage-5 attempts: learned proposal, heatmap corner, patch refiner."""
import json, os, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from armor_proposal_model import ProposalNet
from armor_corner_heatmap import CornerHeatmapNet
from armor_corner_refine import CornerRefiner

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"


def summarize(ts):
    a = np.asarray(ts, float)
    return {"mean_ms": round(float(a.mean()), 3), "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3)}


def bench_gpu(model, shape, iters=60, warmup=10):
    model = model.cuda().eval(); x = torch.zeros(1, *shape, device="cuda")
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        torch.cuda.synchronize(); ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); model(x); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def bench_cpu(model, shape, threads=8, iters=30, warmup=5):
    model = model.cpu().eval(); torch.set_num_threads(threads); x = torch.zeros(1, *shape)
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); model(x); ts.append((time.perf_counter() - t0) * 1000)
    return summarize(ts)


def main():
    specs = [("proposal", ProposalNet, (4, 128, 128), f"{ROOT}/experiments/armor_proposal/best.pt", {}),
             ("corner_heatmap", CornerHeatmapNet, (3, 128, 128), f"{ROOT}/experiments/armor_corner_heatmap/best.pt", {}),
             ("corner_refine", CornerRefiner, (3, 24, 24), f"{ROOT}/experiments/armor_corner_refine/best.pt", {})]
    res = {}
    for name, cls, shape, ckpath, kw in specs:
        m = cls(**kw); sd = torch.load(ckpath, map_location="cpu", weights_only=False); m.load_state_dict(sd["model"]); m.eval()
        with FlopCounterMode(display=False) as fc: m(torch.zeros(1, *shape))
        res[name] = {"params": sum(p.numel() for p in m.parameters()), "flops": int(fc.get_total_flops()),
                     "gflops": round(int(fc.get_total_flops()) / 1e9, 4), "size_mb": round(os.path.getsize(ckpath) / 1e6, 3),
                     "gpu_latency_ms": bench_gpu(m, shape), "cpu8_latency_ms": bench_cpu(m, shape, 8),
                     "best_epoch": int(sd.get("epoch", -1))}
    json.dump(res, open(f"{ROOT}/experiments/stage5_benchmark.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
