"""Command line entry point for an extracted new/ directory or a full checkout."""
import argparse
import json
from pathlib import Path
import sys

from .assets import MODELS, REQUIRED, verify


def infer(argv):
    import cv2 as cv
    import numpy as np
    import openvino as ov
    from .detector import Profile

    parser = argparse.ArgumentParser(prog="python -m new infer")
    parser.add_argument("source", type=Path, help="local image, or a local video with --video")
    parser.add_argument("--profile", choices=tuple(REQUIRED), required=True)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--video", action="store_true", help="emit one JSON object per decoded video frame"
    )
    parser.add_argument("--limit", type=int, help="maximum decoded video frames")
    parser.add_argument("--out", type=Path, help="new JSON or JSONL file (default: stdout)")
    args = parser.parse_args(argv)
    if args.limit is not None and (not args.video or args.limit < 1):
        parser.error("--limit requires --video and a positive frame count")
    if not args.source.is_file():
        parser.error(f"local input file not found: {args.source}")
    cv.setNumThreads(1)
    net = Profile(ov.Core(), args.profile, args.models, args.threads, args.threshold)

    def records():
        if not args.video:
            buf = np.fromfile(args.source, dtype=np.uint8)
            img = cv.imdecode(buf, cv.IMREAD_COLOR) if buf.size else None
            if img is None:
                raise ValueError(f"Cannot decode image {args.source}. For a video use --video.")
            yield net.infer(img)
            return
        cap = cv.VideoCapture(str(args.source))
        try:
            n = 0
            while args.limit is None or n < args.limit:
                ok, img = cap.read()
                if not ok:
                    break
                n += 1
                yield dict(frame=n, **net.infer(img))
            if n == 0:
                raise ValueError(f"No decoded frames: {args.source}")
        finally:
            cap.release()

    def emit(stream):
        for record in records():
            print(json.dumps(record, allow_nan=False), file=stream)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as stream:
            emit(stream)
    else:
        emit(sys.stdout)


def main():
    actions = {
        "check": "verify model files using only the Python standard library",
        "smoke": "check CPU inference on synthetic frames",
        "infer": "recognize a local image or video",
        "bench": "benchmark one stream on preloaded frames",
        "multi": "replay main and omni streams together",
    }
    parser = argparse.ArgumentParser(
        prog="python -m new", description="OpenVINO CPU armor recognition"
    )
    parser.add_argument(
        "command", choices=list(actions), help=" | ".join(f"{k}: {v}" for k, v in actions.items())
    )
    cmd = parser.parse_args(sys.argv[1:2]).command
    argv = sys.argv[2:]
    if cmd == "check":
        sub = argparse.ArgumentParser(prog="python -m new check")
        sub.add_argument("--models", type=Path, default=MODELS)
        sub.add_argument("--profiles", choices=list(REQUIRED), nargs="+")
        args = sub.parse_args(argv)
        print(f"OK: {verify(args.models,args.profiles)} model files verified")
    elif cmd == "infer":
        infer(argv)
    elif cmd == "smoke":
        from . import smoke

        smoke.main(argv)
    elif cmd == "bench":
        from . import bench

        bench.main(argv)
    elif cmd == "multi":
        from . import multi

        multi.main(argv)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"new: {exc}") from exc
