"""Re-run the six public clips against the recorded per-clip counts. No network access."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import openvino as ov

from ..detector import Profile


def replay(job):
    path, rows = job
    core = ov.Core()
    nets = {r["model"]: Profile(core, r["model"]) for r in rows}
    current = {name: 0 for name in nets}
    results = {r["model"]: {key: 0 for key in list(r)[3:]} for r in rows}
    cap = cv.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (1080, 1440):
                raise ValueError(f"Expected a 1440x1080 original: {path}")
            omni = cv.resize(frame, (640, 480), interpolation=cv.INTER_AREA)
            for name, net in nets.items():
                dets = net(frame if name == "main" else omni)
                labels = [int(d[1]) for d in dets]
                missing = 11 not in labels
                current[name] = current[name] + 1 if missing else 0
                counts = results[name]
                counts["decoded_frames"] += 1
                counts["no_output"] += int(not labels)
                counts["no_red_2"] += int(missing)
                counts["longest_no_red_2"] = max(counts["longest_no_red_2"], current[name])
                counts["retries"] += int(net.used_second)
                counts["detections"] += len(labels)
                counts["non_engineer_detections"] += sum(c % 9 != 2 for c in labels)
    finally:
        cap.release()
    records = []
    for row in rows:
        counts = results[row["model"]]
        differences = {k: int(row[k]) for k, v in counts.items() if v != int(row[k])}
        records.append(
            dict(
                clip=row["clip"],
                model=row["model"],
                observed=counts,
                expected_where_different=differences,
            )
        )
    print(rows[0]["clip"], "checked", flush=True)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, help="folder with all six original AVI files")
    ap.add_argument(
        "--profiles",
        nargs="+",
        choices=("main", "omni", "retry"),
        default=["main", "omni", "retry"],
    )
    ap.add_argument("--workers", type=int, default=1, help="parallel clips, not a timing benchmark")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    if args.out.exists():
        ap.error("choose a new output file")
    cv.setNumThreads(1)
    jobs = {}
    with Path(__file__).with_name("replay.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] not in args.profiles:
                continue
            source = args.directory / r["file"]
            if not source.is_file():
                source = args.directory / (r["clip"] + ".avi")
            if not source.is_file():
                ap.error(f"missing {r['file']} or {source.name}")
            jobs.setdefault(source, []).append(r)
    if len(jobs) != 6 or any(len(rows) != len(set(args.profiles)) for rows in jobs.values()):
        ap.error("incomplete replay.csv")
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        records = [r for group in pool.map(replay, jobs.items()) for r in group]
    different = sum(bool(r["expected_where_different"]) for r in records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                opencv=cv.__version__, openvino=ov.__version__, different=different, records=records
            ),
            f,
            indent=2,
        )
    if different:
        raise SystemExit(f"{different} results differ. See {args.out}")
    print(f"OK: {len(records)} clip/profile comparisons matched")


if __name__ == "__main__":
    main()
