"""Break down end-to-end CPU time. Rounds include exactly the same main and omni frames."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter as wall

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.deployment.bench import load_images
from rebuild_compare.deployment.runtime import Runner


def profile(core, tag, frames, threshold, n, main):
    net = Runner(core, tag, main, threshold)
    for x in frames[:6]:
        net(x)
    used = defaultdict(float)

    def watch(key, func):
        def timed(*args, **kwargs):
            st = wall()
            value = func(*args, **kwargs)
            used[key] += 1000 * (wall() - st)
            return value

        return timed

    keys = ("prep", "prop", "corn", "cls") if net.cascade else ("net",)
    for k in keys:
        setattr(net, k, watch(k, getattr(net, k)))
    rows = []
    for i in range(n):
        used.clear()
        x = frames[i % len(frames)]
        st = wall()
        out = net(x)
        total = 1000 * (wall() - st)
        rows.append(
            [total, *[used[k] for k in keys], total - sum(used.values()), net.jobs, len(out)]
        )
    a = np.asarray(rows)
    names = ["total_ms", *[k + "_ms" for k in keys], "other_ms", "jobs", "found"]
    avg = dict(zip(names, np.round(a.mean(0), 5).tolist()))
    return dict(
        mean=avg,
        p50=dict(zip(names, np.round(np.median(a, axis=0), 5).tolist())),
        p95=dict(zip(names, np.round(np.percentile(a, 95, axis=0), 5).tolist())),
    )


def main():
    p = argparse.ArgumentParser()
    from rebuild_compare.paths import NATIVE, ROOT

    home = NATIVE
    p.add_argument("--main", type=Path, default=home / "mixed_armor_1440/images/val")
    p.add_argument("--omni", type=Path, default=home / "mixed_armor_640/images/val")
    p.add_argument("--models", nargs="+", default=["c_k5", "t_k5", "t_ctx_k5"])
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--iters", type=int, default=90)
    p.add_argument("--out", type=Path, default=ROOT / "stages.json")
    a = p.parse_args()
    core = ov.Core()
    cv.setNumThreads(1)
    runs = []
    for main, folder in [(True, a.main), (False, a.omni)]:
        frames = load_images(folder, 30)
        for tag in a.models:
            d = profile(core, tag, frames, a.threshold, a.iters, main)
            runs.append(dict(camera="main" if main else "omni", tag=tag, **d))
            print(tag, main, d["mean"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            dict(
                cpu=core.get_property("CPU", "FULL_DEVICE_NAME"),
                threshold=a.threshold,
                n=a.iters,
                rows=runs,
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
