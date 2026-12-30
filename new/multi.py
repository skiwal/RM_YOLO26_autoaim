"""Optional fixed-rate CPU replay, one OpenVINO thread and one request per stream."""
import argparse
import json
from pathlib import Path
import threading
import time
import numpy as np
import cv2
import openvino as ov
from concurrent.futures import ThreadPoolExecutor
from .bench import load
from .detector import Profile, PROFILES
from .assets import MODELS, verify


def measure(nets, inputs, rates, duration):
    ready = threading.Barrier(len(nets) + 1)
    start = threading.Event()

    def run(i):
        net = nets[i]
        data = inputs[int(i > 0)]
        hz = rates[i]
        scheduled = int(round(duration * hz))
        samples = []
        consumed = retry = 0
        ready.wait()
        start.wait()
        t = 0
        while t < scheduled:
            deadline = begin + t / hz
            ahead = deadline - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
            now = time.perf_counter()
            t = max(t, int((now - begin) * hz))
            if t >= scheduled:
                break
            img = data[(t + 13 * i) % len(data)]
            consumed += len(net(img))
            samples.append((time.perf_counter() - begin - t / hz) * 1000)
            retry += int(net.used_second)
            t += 1
        return dict(
            planned=scheduled,
            done=len(samples),
            dropped=scheduled - len(samples),
            late=sum(t > 1000 / hz for t in samples),
            detections=consumed,
            retries=retry,
            p50=float(np.median(samples)) if samples else None,
            p95=float(np.percentile(samples, 95)) if samples else None,
            p99=float(np.percentile(samples, 99)) if samples else None,
        )

    with ThreadPoolExecutor(max_workers=len(nets)) as pool:
        futures = [pool.submit(run, i) for i in range(len(nets))]
        ready.wait()
        cpu = time.process_time()
        begin = time.perf_counter()
        start.set()
        result = [f.result() for f in futures]
    wall = time.perf_counter() - begin
    cores = (time.process_time() - cpu) / wall
    return dict(cores=cores, wall=wall, streams=result)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m new multi", description=__doc__)
    ap.add_argument("main", type=Path)
    ap.add_argument("omni", type=Path)
    ap.add_argument("--models", type=Path, default=MODELS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", nargs="+", default=["main/retry", "main/omni"])
    ap.add_argument("--rates", nargs="+", type=float, default=[30, 15, 15, 15, 15])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--images", type=int, default=64)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("choose a new output file")
    if (
        min(args.rounds, args.seconds, args.images) < 1
        or len(args.rates) < 2
        or any(not np.isfinite(r) or r * args.seconds < 1 for r in args.rates)
    ):
        ap.error(
            "need main + at least one omni stream, positive counts and at least one frame per stream"
        )
    for pair in args.pairs:
        if pair.count("/") != 1 or not all(p in PROFILES for p in pair.split("/")):
            ap.error("expected two supported profiles e.g. main/retry")
    folder = args.models
    verify(folder, [p for pair in args.pairs for p in pair.split("/")])
    cv2.setNumThreads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = [load(p, args.images) for p in [args.main, args.omni]]
    inputs = [s[0] for s in source]
    core = ov.Core()
    info = dict(
        cpu=core.get_property("CPU", "FULL_DEVICE_NAME"),
        openvino=ov.__version__,
        rates=args.rates,
        seconds=args.seconds,
        images=[len(x) for x in inputs],
        files=[s[1] for s in source],
        runs=[],
    )
    for r in range(args.rounds):
        j = r % len(args.pairs)
        for pair in args.pairs[j:] + args.pairs[:j]:
            a, b = pair.split("/")
            nets = [Profile(core, a if i == 0 else b, folder) for i in range(len(args.rates))]
            for i, obj in enumerate(nets):
                for im in inputs[int(i > 0)][:6]:
                    obj(im)
            row = dict(round=r + 1, pair=pair, **measure(nets, inputs, args.rates, args.seconds))
            info["runs"].append(row)
            print(
                r + 1,
                pair,
                round(row["cores"], 3),
                sum(f["late"] for f in row["streams"]),
                flush=True,
            )
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
