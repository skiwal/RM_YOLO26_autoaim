"""Replay preloaded camera frames with OpenVINO CPU. Works locally or on a board.
Runtime dependencies only. Excludes disk, camera, other controller logic and recording."""
import argparse
import json
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as wall
from time import process_time

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.deployment.runtime import Runner, TeamPort
from rebuild_compare.paths import NATIVE, V5


def load_images(folder, n):
    paths = sorted(
        [p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    )
    if not paths:
        raise FileNotFoundError(folder)
    images = [
        cv.imread(str(paths[i]))
        for i in np.linspace(0, len(paths) - 1, min(len(paths), n), dtype=int)
    ]
    if not all(im is not None for im in images):
        raise ValueError("Missing image")
    return images


def perc(times):
    return (
        {("p" + str(q) + "_ms"): round(float(np.percentile(times, q)), 4) for q in [50, 95, 99]}
        if times
        else {}
    )


def single(net, images, n):
    for x in images[:6]:
        net(x)
    t = []
    jobs = []
    total = 0
    cs = process_time()
    start = wall()
    for i in range(n):
        st = wall()
        out = net(images[i % len(images)])
        t.append((wall() - st) * 1000)
        total += len(out)
        jobs.append(net.jobs)
    return dict(
        frames=n,
        elapsed_s=wall() - start,
        cpu_ms_per_frame=(process_time() - cs) * 1000 / n,
        detections=total,
        local_calls=float(np.mean(jobs)),
        **perc(t)
    )


def concurrent(nets, images, fps, secs, power=None, temperature=None):
    barrier = threading.Barrier(len(nets) + 1)
    state = {}

    def worker(i):
        net = nets[i]
        rate = fps[i]
        frames = images[i > 0]
        n = round(secs * rate)
        for x in frames[:5]:
            net(x)
        barrier.wait()
        barrier.wait()
        start = state["start"]
        lat = []
        age = []
        rates = []
        j = 0
        late = 0
        while j < n:
            due = start + j / rate
            delay = due - wall()
            if delay > 0:
                time.sleep(delay)
            t = wall()
            j = max(j, int(max(0, t - start) * rate))
            if j >= n:
                break
            net(frames[(j + i * 3) % len(frames)])
            et = wall()
            rates.append(net.jobs)
            lat.append(1000 * (et - t))
            age.append(1000 * (et - start - j / rate))
            late += int(age[-1] > 1000 / rate)
            j += 1
        return dict(
            index=i,
            scheduled=n,
            done=len(lat),
            dropped=n - len(lat),
            late=late,
            local_calls=round(float(np.mean(rates)), 4) if rates else None,
            service=perc(lat),
            age=perc(age),
        )

    with ThreadPoolExecutor(len(nets)) as pool:
        futures = [pool.submit(worker, i) for i in range(len(nets))]
        try:
            barrier.wait(timeout=40)
        except threading.BrokenBarrierError:
            for f in futures:
                if f.done() and f.exception():
                    raise f.exception()
            raise
        state["start"] = wall() + 0.035
        barrier.wait()
        time.sleep(0.034)
        cpu = process_time()
        samples = []
        if power is not None or temperature is not None:
            while wall() < state["start"] + secs:
                # Only explicitly supplied, numeric read-only telemetry. Power in uW, temperature in mC.
                stamp = wall() - state["start"]
                p = float(power.read_text().strip()) / 1e6 if power else None
                t = float(temperature.read_text().strip()) / 1e3 if temperature else None
                samples.append([round(stamp, 4), p, t])
                wait_for = min(0.2, state["start"] + secs - wall())
                if wait_for > 0:
                    time.sleep(wait_for)
        rows = [f.result() for f in futures]
        remain = state["start"] + secs - wall()
        if remain > 0:
            time.sleep(remain)
        dt = wall() - state["start"]
        tt = process_time() - cpu
    for r in rows:
        r["fps"] = round(r["done"] / dt, 3)
    log = dict(elapsed_s=dt, cpu_seconds=tt, cores=round(tt / dt, 4), streams=rows)
    if samples:
        log["telemetry_s_w_c"] = samples
        if power:
            log["measured_W"] = float(np.mean([v[1] for v in samples]))
            log["gross_J_per_frame"] = (
                log["measured_W"] * secs / max(1, sum(r["done"] for r in rows))
            )
        if temperature:
            log["max_C"] = max(v[2] for v in samples)
    return log


def main():
    a = argparse.ArgumentParser()
    home = NATIVE
    a.add_argument("--main", type=Path, default=home / "mixed_armor_1440/images/val")
    a.add_argument("--omni", type=Path, default=home / "mixed_armor_640/images/val")
    a.add_argument("--v5", default=str(V5))
    a.add_argument("--reference-dir", type=Path)
    a.add_argument(
        "--team",
        action="store_true",
        help="Use 25200x22, 0.7, G/1/3, NMS, >0.8. Requires --threshold 0.7, 4:3 input, and an adapter.",
    )
    a.add_argument(
        "--power-uw",
        type=Path,
        help="Optional known total-board power sensor, numeric microwatts, five mode",
    )
    a.add_argument(
        "--temp-mc",
        type=Path,
        help="Optional known temperature sensor, numeric millidegrees Celsius, five mode",
    )
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--mode", choices=["single", "five"], default="single")
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--images", type=int, default=20)
    a.add_argument("--iters", type=int, default=60)
    a.add_argument("--seconds", type=float, default=10)
    a.add_argument("--threshold", type=float, default=0.25)
    a.add_argument("--zoom", type=float, default=1.0)
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    cv.setNumThreads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if (args.power_uw or args.temp_mc) and args.mode != "five":
        raise ValueError("Telemetry requires five mode")
    for sensor in [args.power_uw, args.temp_mc]:
        if sensor is not None:
            float(sensor.read_text().strip())
    if args.seconds <= 0 or min(args.iters, args.threads, args.images, args.rounds) <= 0:
        raise ValueError("positive durations required")
    core = ov.Core()
    data = [load_images(f, args.images) for f in [args.main, args.omni]]
    log = dict(
        machine=platform.machine(),
        os=platform.system(),
        cpu=core.get_property("CPU", "FULL_DEVICE_NAME"),
        ov=str(ov.__version__),
        cv=cv.__version__,
        images=[list(x[0].shape[:2]) for x in data],
        settings=vars(args),
        runs=[],
    )
    print(log["cpu"], log["machine"], log["ov"], log["images"], flush=True)
    for r in range(args.rounds):
        names = args.models[:] if r % 2 == 0 else args.models[::-1]
        if r >= 2:
            names = names[len(names) // 2 :] + names[: len(names) // 2]
        for k in names:

            def runner(i):
                parts = k.split("__")
                if len(parts) > 2:
                    raise ValueError("Choose MAIN__OMNI for a mixed run")
                name = parts[0] if i == 0 else parts[-1]
                net = Runner(
                    core,
                    name,
                    main=i == 0,
                    threads=args.threads,
                    threshold=args.threshold,
                    v5=args.v5,
                    zoom=args.zoom,
                    reference_dir=args.reference_dir,
                )
                return TeamPort(net) if args.team else net

            if args.mode == "single":
                s = [single(runner(i), frames, args.iters) for i, frames in enumerate(data)]
                row = dict(round=r + 1, tag=k, cams=s)
                print(
                    r + 1,
                    k,
                    [(p["p50_ms"], p["p95_ms"], round(p["cpu_ms_per_frame"], 2)) for p in s],
                    flush=True,
                )
            else:
                nets = [runner(i) for i in range(5)]
                row = dict(
                    round=r + 1,
                    tag=k,
                    **concurrent(
                        nets, data, [30, 15, 15, 15, 15], args.seconds, args.power_uw, args.temp_mc
                    )
                )
                print(
                    r + 1,
                    k,
                    row["cores"],
                    [(p["done"], p["late"], p["age"].get("p95_ms")) for p in row["streams"]],
                    flush=True,
                )
                del nets
            log["runs"].append(row)
            args.out.write_text(json.dumps(log, indent=2, default=str), encoding="utf8")


if __name__ == "__main__":
    main()
