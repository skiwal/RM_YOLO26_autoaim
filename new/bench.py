"""Single-stream, one-thread CPU comparisons. Reads shape-matched image directories before timing."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time
import cv2 as cv
import numpy as np
import openvino as ov
from .detector import Profile, PROFILES
from .assets import MODELS, verify


def work(core, path, width=None):
    if not path:
        return 0.0
    total = 0
    graph = core.read_model(str(path))
    if width is not None and graph.input().shape[-1] != width:
        graph.reshape([1, 3, width * 3 // 4, width])
    for op in graph.get_ordered_ops():
        if op.type_info.name in ("GroupConvolution", "Convolution"):
            b, _, h, w = op.get_output_shape(0)
            total += 2 * b * h * w * int(np.prod(op.get_input_shape(1)))
    return total / 1e9


def specs(core, net):
    out = {}
    for name, job in (
        ("search", net.search.net),
        ("corner", getattr(net.search, "corn", None)),
        ("classifier", getattr(net.search, "cls", None)),
        ("reader", net.read),
        ("point", net.fix.job if net.fix is not None else None),
    ):
        out[name] = work(core, job.path, job.w) if job else 0.0
    out["retry"] = work(core, net.retry.path, net.retry.w) if net.retry else 0.0
    return out


def cost(values, props, reads, fixes, retries=0.0):
    v = values
    return float(
        v["search"]
        + props * (v["corner"] + v["classifier"])
        + reads * v["reader"]
        + fixes * v["point"]
        + retries * v.get("retry", 0.0)
    )


def load(folder, n):
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".png", ".jpeg", ".bmp")
    )
    if not files:
        raise ValueError("No frames in " + str(folder))
    ids = np.linspace(0, len(files) - 1, min(n, len(files))).round().astype(int)
    images = []
    for i in ids:
        buf = np.fromfile(files[i], dtype=np.uint8)
        im = cv.imdecode(buf, cv.IMREAD_COLOR) if buf.size else None
        if im is None:
            raise ValueError(f"Cannot decode {files[i]}")
        images.append(im)
    if len({im.shape[:2] for im in images}) != 1:
        raise ValueError("One resolution per invocation")
    return images, hashlib.sha256("\n".join(files[i].name for i in ids).encode()).hexdigest()


def run(folder, images, tags, threads, rounds, warmup, limit):
    cv.setNumThreads(1)
    ims, digest = load(images, limit)
    core = ov.Core()
    models = {k: Profile(core, k, folder, threads) for k in tags}
    spec = {k: specs(core, obj) for k, obj in models.items()}
    records = {k: [] for k in tags}
    rng = random.Random(61)
    order = list(tags)
    for r in range(rounds):
        rng.shuffle(order)
        for k in order:
            obj = models[k]
            for i in range(warmup):
                obj(ims[i % len(ims)])
            jobs = []
            ms = []
            total = 0
            cpu = time.process_time_ns()
            begin = time.perf_counter_ns()
            for im in ims:
                t = time.perf_counter_ns()
                result = obj(im)
                ms.append((time.perf_counter_ns() - t) * 1e-6)
                jobs.append((*obj.jobs, int(obj.used_second)))
                total += len(result)
            elapsed = time.perf_counter_ns() - begin
            cpu = time.process_time_ns() - cpu
            amounts = np.mean(jobs, 0)
            row = dict(
                round=r + 1,
                outputs=total,
                avg_ms=float(np.mean(ms)),
                p50=float(np.median(ms)),
                p95=float(np.percentile(ms, 95)),
                p99=float(np.percentile(ms, 99)),
                max_ms=max(ms),
                cpu_ms=cpu / len(ims) / 1e6,
                elapsed_ms=elapsed / 1e6,
                inputs=len(ims),
                mean_jobs=amounts.tolist(),
                conv_gflops=cost(spec[k], *amounts),
            )
            records[k].append(row)
            print(r + 1, k, round(row["p50"], 3), round(row["p95"], 3), total, flush=True)
    env = dict(
        device=core.get_property("CPU", "FULL_DEVICE_NAME"),
        arch=platform.machine(),
        openvino=ov.__version__,
        opencv=cv.__version__,
        python=platform.python_version(),
        threads=threads,
        precision="f32",
        size=ims[0].shape[:2],
        images=len(ims),
        filelist=digest,
        warmup=warmup,
        rounds=rounds,
    )
    med = {
        k: {
            key: float(statistics.median(r[key] for r in rec))
            for key in ("outputs", "avg_ms", "p50", "p95", "p99", "cpu_ms", "conv_gflops")
        }
        for k, rec in records.items()
    }
    return dict(environment=env, spec=spec, median=med, trials=records)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m new bench", description=__doc__)
    ap.add_argument("images", type=Path)
    ap.add_argument("--models", type=Path, default=MODELS)
    ap.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--limit", type=int, default=96)
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error("choose a new output file")
    folder = a.models
    verify(folder, a.profiles)
    if min(a.limit, a.rounds, a.threads) < 1 or a.warmup < 0:
        raise ValueError("positive limits required")
    result = run(folder, a.images, a.profiles, a.threads, a.rounds, a.warmup, a.limit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
