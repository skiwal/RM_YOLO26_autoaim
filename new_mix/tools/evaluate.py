"""Offline RM 2027 evaluation. The input videos are supplied locally, never fetched."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
TESTS = PROJECT / "tests"
SIZE = (1280, 720)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(out, name, rows, fields=None):
    with (out / name).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifests():
    spec = json.loads((TESTS / "videos.json").read_text(encoding="utf-8"))
    plates = json.loads((TESTS / "plates.json").read_text(encoding="utf-8"))
    videos = {r["clip"]: r for r in spec["videos"]}
    groups = spec["groups"]
    require(spec["schema"] == plates["schema"] == 1, "Unsupported manifest version")
    require(tuple(spec["output_size"]) == SIZE, "Unexpected output dimensions")
    require(len(videos) == 38 and sum(r["frames"] for r in videos.values()) == 94877,
            "Incorrect video manifest")
    for name, n, length in (("all16", 16, 40544), ("both9", 9, 22290), ("far4", 4, 10920)):
        names = groups[name]
        require(len(names) == len(set(names)) == n and set(names) <= set(groups["all16"]),
                f"Incorrect {name} subset")
        require(sum(videos[k]["frames"] for k in names) == length, f"Incorrect {name} length")
    windows = spec["windows"]
    require(len(windows) == 8 and all(w["frames"] == 450 for w in windows)
            and spec["delay_frames"] == 6 and spec["window_fps"] == 60, "Bad window manifest")
    rows = plates["samples"]
    require(len(rows) == len({(r["clip"], r["frame"]) for r in rows}) == 50
            and sum(len(r["quads"]) for r in rows) == 76, "Bad plate sample count")
    for r in rows:
        v = videos[r["clip"]]
        require(v["scene"] == 5 and 0 <= r["frame"] < v["frames"], "Bad plate index")
        pts = np.asarray(r["quads"], dtype=np.float32)
        require(pts.shape[1:] == (4, 2) and np.isfinite(pts).all(), "Bad plate coordinates")
    return spec, videos, plates


def source_path(root, source, relative):
    # Accept the video folder itself and either outer extraction level.
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Unsafe video path in manifest")
    for folder in (root, root / source, root / source / source):
        candidate = folder / path
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Video not found under --root: {relative}")


def gpu_inputs(ffmpeg, path, info, indices=None, start=None, count=None):
    """NVDEC only prepares pixels, with the original timestamp filter for windows."""
    args = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start is not None:
        args += ["-ss", str(start)]
    args += ["-c:v", "hevc_cuvid", "-resize", "1280x720", "-i", str(path),
             "-map", "0:v:0", "-an"]
    if start is not None:
        args += ["-vf", "fps=60", "-frames:v", str(count)]
    else:
        args += ["-vsync", "0"]
        if indices is not None:
            expr = "+".join(f"eq(n\\,{i})" for i in indices)
            args += ["-vf", "select=" + expr, "-vframes", str(len(indices))]
        elif count is not None:
            args += ["-vframes", str(count)]
    args += ["-pix_fmt", "nv12", "-f", "rawvideo", "pipe:1"]
    expected = len(indices) if indices is not None else (count or info["frames"])
    buf = np.empty((1080, 1280), np.uint8)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with subprocess.Popen(args, stdout=subprocess.PIPE, bufsize=1048576, creationflags=flags) as proc:
        n = 0
        try:
            while True:
                size = proc.stdout.readinto(buf)
                if size == 0:
                    break
                require(size == buf.nbytes and n < expected, f"Decoder overflow in {info['clip']}")
                yield indices[n] if indices is not None else n, cv.cvtColor(buf, cv.COLOR_YUV2BGR_NV12)
                n += 1
            if proc.wait():
                raise RuntimeError("NVDEC failed. Check FFmpeg hevc_cuvid support or omit --ffmpeg.")
            require(n == expected, f"{info['clip']}: expected {expected} frames, got {n}")
        finally:
            if proc.poll() is None:
                proc.terminate()


def cpu_inputs(path, info, indices=None, start=None, count=None):
    """Sequential OpenCV fallback. Use the nominal rate for the 60 Hz window grid."""
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {info['clip']} with OpenCV")
    try:
        if start is not None:
            fps = float(cap.get(cv.CAP_PROP_FPS))
            require(math.isfinite(fps) and fps > 0, "Invalid source FPS")
            targets = [round((start + n / 60) * fps) for n in range(count)]
        else:
            targets = indices if indices is not None else range(count or info["frames"])
        source = -1
        last = -1
        for n, target in enumerate(targets):
            while source < target:
                if not cap.grab():
                    raise RuntimeError(f"Short video {info['clip']} at source frame {source+1}")
                source += 1
            if last != target:
                ok, raw = cap.retrieve()
                require(ok, f"Cannot decode {info['clip']} at source frame {target}")
                image = cv.resize(raw, SIZE, interpolation=cv.INTER_AREA)
                last = target
            yield n if start is not None else target, image
        if indices is None and count is None and cap.grab():
            raise ValueError(f"Unexpected extra frames in {info['clip']}")
    finally:
        cap.release()


def frames(args, info, **selection):
    path = source_path(args.root, args.spec["source"], info["path"])
    if args.ffmpeg:
        return gpu_inputs(args.ffmpeg, path, info, **selection)
    return cpu_inputs(path, info, **selection)


def pipeline(info, mode):
    from armor import Pipeline
    return Pipeline(scene=info["scene"], version=mode)


def detect(model, im):
    candidates, _ = model.detect(im)
    return [dict(cls=int(p[0]), score=float(p[1]),
                 q=np.asarray(p[2:], dtype=np.float32).reshape(4, 2)) for p in candidates]


def identity(args):
    """Count frames by any matching class, including unlit frames in the denominator."""
    names = args.spec["classes"]
    groups = args.spec["groups"]
    ids = groups["all16"][:1] if args.smoke else groups["all16"]
    fields = ["frames", "hit", "reported", "wrong", "multiple", "empty", "top"]
    by_clip = []
    with (args.out / "identity_frames.csv").open("x", encoding="utf-8-sig", newline="") as out:
        log = csv.writer(out)
        log.writerow(["clip", "frame", "hit", "reported", "wrong", "multiple", "empty",
                      "top", "identities", "scores"])
        for clip in ids:
            info = args.videos[clip]
            model = pipeline(info, args.mode)
            truth = names.index(info["identity"])
            total = np.zeros(len(fields), dtype=np.int64)
            for n, im in frames(args, info, count=24 if args.smoke else None):
                ps = detect(model, im)
                correct = sum(p["cls"] == truth for p in ps)
                counts = [1, int(correct > 0), len(ps), len(ps) - correct,
                          int(correct >= 2), int(not ps), int(bool(ps) and ps[0]["cls"] == truth)]
                total += counts
                log.writerow([clip, n, *counts[1:], " ".join(names[p["cls"]] for p in ps),
                              " ".join(f"{p['score']:.7f}" for p in ps)])
            row = dict(clip=clip, split=info["split"], version=args.mode,
                       **dict(zip(fields, total.tolist())))
            by_clip.append(row)
            print("identity", clip, row["hit"], "/", row["frames"], flush=True)
    summary = []
    for tag, members in ({"smoke": ids} if args.smoke else groups).items():
        data = [r for r in by_clip if r["clip"] in members]
        counts = {k: sum(r[k] for r in data) for k in fields}
        summary.append(dict(group=tag, version=args.mode, **counts,
                            rate=round(counts["hit"] / counts["frames"], 8)))
    write_csv(args.out, "clips.csv", by_clip)
    write_csv(args.out, "overall.csv", summary)
    return summary


def rect(q):
    return np.concatenate((q.min(0), q.max(0)))


def overlap(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter
    return float(inter / max(float(union), 1e-6))


def assign(gt, predictions):
    """Greedy, descending axis-aligned IoU, before class checks."""
    pairs = [(overlap(rect(g), rect(p["q"])), i, j)
             for i, g in enumerate(gt) for j, p in enumerate(predictions)]
    matched, used = {}, set()
    for iou, i, j in sorted(pairs, reverse=True):
        if iou >= .50 and i not in matched and j not in used:
            matched[i] = (j, iou)
            used.add(j)
    return matched, used


def plate_test(args):
    spec = args.plates
    reference_scale = np.float32(SIZE) / np.float32(spec["reference_size"])
    by_video = {}
    for r in spec["samples"][:1] if args.smoke else spec["samples"]:
        by_video.setdefault(r["clip"], {})[r["frame"]] = r
    names = args.spec["classes"]
    result = dict(version=args.mode, frames=0, frames_hit=0, gt=0, correct=0, outputs=0,
                  unmatched=0, misread=0, narrow=0, narrow_hit=0)
    detail, extras = [], []
    for clip, lookup in sorted(by_video.items()):
        info = args.videos[clip]
        truth = names.index(info["identity"])
        model = pipeline(info, args.mode)
        for n, im in frames(args, info, indices=sorted(lookup)):
            gt = (np.float32(lookup[n]["quads"]) + .5) * reference_scale - .5
            pred = detect(model, im)
            matched, used = assign(gt, pred)
            result["frames"] += 1
            result["outputs"] += len(pred)
            result["gt"] += len(gt)
            result["unmatched"] += len(pred) - len(used)
            for index, p in enumerate(pred):
                if index not in used:
                    extras.append(dict(clip=clip, frame=n, identity=names[p["cls"]], score=p["score"],
                                       quad=json.dumps(p["q"].tolist(), separators=(",", ":"))))
            frame_ok = False
            for i, q in enumerate(gt):
                l, bottom, right, top = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
                narrow = (bottom + top) / (l + right) < .50
                j, iou = matched.get(i, (-1, 0.0))
                hit = j >= 0 and pred[j]["cls"] == truth
                frame_ok |= hit
                result["correct"] += int(hit)
                result["misread"] += int(j >= 0 and not hit)
                result["narrow"] += int(narrow)
                result["narrow_hit"] += int(narrow and hit)
                detail.append(dict(clip=clip, frame=n, version=args.mode, board=i, narrow=int(narrow),
                                   hit=int(hit), iou=round(iou, 5), score=pred[j]["score"] if j >= 0 else ""))
            result["frames_hit"] += int(frame_ok)
        print("plates", clip, len(lookup), flush=True)
    result["precision"] = round(result["correct"] / result["outputs"], 8) if result["outputs"] else None
    result["recall"] = round(result["correct"] / result["gt"], 8)
    write_csv(args.out, "plates.csv", [result])
    write_csv(args.out, "plate_detail.csv", detail)
    write_csv(args.out, "unmatched.csv", extras, ["clip", "frame", "identity", "score", "quad"])
    return result


def forecast(args):
    windows = args.spec["windows"]
    step = args.spec["delay_frames"]
    log, pairs = [], []
    for w in (windows[:1] if args.smoke else windows):
        clip = w["clip"]
        info = args.videos[clip]
        count = 24 if args.smoke else w["frames"]
        model = pipeline(info, args.mode)
        baseline = pipeline(info, "A0") if args.mode != "A0" else None
        series, reference = [], []
        for n, im in frames(args, info, start=w["start_seconds"], count=count):
            x = model.step(im, 1/60)["model"]
            ref = baseline.step(im, 1/60)["model"] if baseline else x
            series.append(x)
            reference.append(ref)
            same = bool(x) == bool(ref)
            obs_max = future_max = 0.
            if x and ref:
                same = all(ref[k] == x[k] for k in ("epoch", "age", "key"))
                same &= ref["obs"].keys() == x["obs"].keys()
                same &= (ref["future"] is None) == (x["future"] is None)
                if same:
                    obs_max = max((float(np.max(np.abs(np.subtract(q, ref["obs"][k]))))
                                   for k, q in x["obs"].items()), default=0.)
                    if ref["future"] is not None:
                        diff = np.subtract(x["future"], ref["future"])
                        future_max = float(np.max(np.linalg.norm(diff, axis=1)))
            log.append(dict(clip=clip, version=args.mode, frame=n, same_slots=int(same),
                            obs_max_px=obs_max, future_max_px=future_max))
        for j, x in enumerate(series[:-step]):
            end = series[j + step]
            if not x or not end or x["epoch"] != end["epoch"] or x["future"] is None:
                continue
            start0, end0 = reference[j], reference[j + step]
            for k, q in end["obs"].items():
                y = np.mean(q, axis=0)
                same = bool(start0 and end0 and start0["future"] is not None
                            and start0["epoch"] == end0["epoch"] == x["epoch"]
                            and k in end0["obs"]
                            and np.max(np.abs(np.subtract(end0["obs"][k], q))) <= .01)
                predicted = x["future"][int(k)]
                err = float(np.linalg.norm(np.subtract(predicted, y)))
                held = float(np.linalg.norm(np.mean(x["q"][int(k)], axis=0) - y))
                delta = float(np.linalg.norm(np.subtract(predicted, start0["future"][int(k)]))) if same else ""
                pairs.append(dict(clip=clip, version=args.mode, start=j, end=j+step, slot="ABCD"[int(k)],
                                  emerging=int(k not in x["obs"]), common=int(same),
                                  hold_px=round(held, 5), forecast_px=round(err, 5), delta_px=delta))
        print("forecast", clip, len(series), flush=True)
    summary = []
    for group in ("all", "emerging"):
        subset = [p for p in pairs if group == "all" or p["emerging"]]
        valid = [p for p in subset if p["common"]]
        median = p95 = hold = None
        if valid:
            median, p95 = [round(float(v), 5) for v in np.percentile(
                [p["forecast_px"] for p in valid], [50, 95])]
            hold = round(float(np.median([p["hold_px"] for p in valid])), 5)
        summary.append(dict(version=args.mode, group=group, frames=len(log),
                            slot_changes=sum(1-r["same_slots"] for r in log), pairs=len(subset),
                            common=len(valid), median_px=median, p95_px=p95, hold_median=hold,
                            max_delta_px=max((p["delta_px"] for p in valid), default=None)))
    write_csv(args.out, "tracking_frames.csv", log)
    write_csv(args.out, "forecast_pairs.csv", pairs, ["clip", "version", "start", "end", "slot",
              "emerging", "common", "hold_px", "forecast_px", "delta_px"])
    write_csv(args.out, "forecast.csv", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Root directory of the extracted videos")
    parser.add_argument("--mode", choices=["A0", "A1", "A2", "A2QG", "A2QGS"], default="A2QGS")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--task", choices=["identity", "plates", "forecast", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Short input/interface check only")
    parser.add_argument("--ffmpeg", nargs="?", const="ffmpeg", metavar="EXECUTABLE",
                        help="Use FFmpeg hevc_cuvid in place of the default OpenCV CPU decoder")
    args = parser.parse_args()
    cv.setNumThreads(1)
    args.spec, args.videos, args.plates = manifests()
    require(args.root.is_dir(), "--root must point to a local video directory")
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(mode=args.mode, smoke=args.smoke, task=args.task,
               decoder="ffmpeg_nvdec" if args.ffmpeg else "opencv_cpu",
               python=sys.version.split()[0], opencv=cv.__version__, numpy=np.__version__,
               manifests={f: hashlib.sha256((TESTS / f).read_bytes()).hexdigest()
                          for f in ("videos.json", "plates.json")})
    for key, test in (("identity", identity), ("plates", plate_test), ("forecast", forecast)):
        if args.task in ("all", key):
            run[key] = test(args)
    result = json.dumps(run, indent=2, allow_nan=False)
    (args.out / "run.json").write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
