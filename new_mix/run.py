"""Offline single-image and constant-frame-rate video inference."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from vision.overlay import CANVAS, draw


MODES = ('A0', 'A1', 'A2', 'A1QG', 'A2QG', 'A2QGS')
IMAGES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
CODECS = {'.mp4': 'mp4v', '.avi': 'MJPG'}
SIZE = (1280, 720)


def prepare(frame):
    """Preserve the field of view. No anisotropic resize or letterboxing."""
    h, w = frame.shape[:2]
    if w * 9 != h * 16:
        raise ValueError(f'Expected a 16:9 frame, got {w}x{h}. See vision/README.md.')
    if (w, h) == SIZE:
        return frame
    return cv.resize(frame, SIZE, interpolation=cv.INTER_AREA if w > SIZE[0] else cv.INTER_LINEAR)


@contextmanager
def source(path, still, limit):
    if still:
        im = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise ValueError(f'Cannot decode image: {path}')
        yield None, (im,)
        return

    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        fps = cap.get(cv.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < 5:
            raise ValueError(f'Expected constant frame rate of at least 5 FPS, got {fps}.')

        def read():
            n = 0
            while not limit or n < limit:
                ok, im = cap.read()
                if not ok:
                    break
                yield im
                n += 1

        yield fps, read()
    finally:
        cap.release()


def write_image(path, im):
    ok, encoded = cv.imencode(path.suffix.lower(), im)
    if not ok:
        raise ValueError(f'Cannot encode image: {path}')
    with path.open('xb') as f:
        f.write(encoded.tobytes())


def run(args):
    from armor import Pipeline

    cv.setNumThreads(1)
    still = args.input.suffix.lower() in IMAGES
    if not args.input.is_file():
        raise ValueError('Supply a local image or video file.')
    if args.output:
        allowed = {'.png', '.jpg', '.jpeg'} if still else set(CODECS)
        if args.output.suffix.lower() not in allowed:
            raise ValueError('Output extension must be one of ' + ', '.join(sorted(allowed)))
    paths = [p for p in (args.output, args.jsonl) if p is not None]
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError('Choose different paths for --output and --jsonl.')
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Choose a new output path: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)

    summary = dict(mode=args.mode, scene=args.scene, frames=0, with_detections=0,
                   with_model=0, with_forecast=0, detections=0, observed_plates=0)
    engine = Pipeline(scene=args.scene, version=args.mode)
    with source(args.input, still, args.limit) as (fps, frames):
        # A still image always starts a new track. dt is only a nominal first step.
        dt = 1 / fps if fps is not None else 1 / 60
        summary['fps'] = fps
        writer = log = None
        try:
            for i, im in enumerate(frames):
                bgr = prepare(im)
                result = engine.step(bgr, dt)
                dets, model = result['detections'], result['model']
                summary['frames'] += 1
                summary['with_detections'] += int(bool(dets))
                summary['detections'] += len(dets)
                if model is not None:
                    summary['with_model'] += 1
                    summary['observed_plates'] += len(model['obs'])
                    summary['with_forecast'] += int(model['future'] is not None)

                if args.jsonl:
                    if log is None:
                        log = args.jsonl.open('x', encoding='utf-8')
                    row = dict(frame=i, seconds=i * dt, dt=dt, fps=fps, mode=args.mode,
                               scene=args.scene, width=SIZE[0], height=SIZE[1],
                               input_width=im.shape[1], input_height=im.shape[0], **result)
                    log.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')

                if args.output:
                    panel = draw(bgr, result, frame=i, seconds=i * dt, mode=args.mode,
                                 scene=args.scene, still=still)
                    if still:
                        write_image(args.output, panel)
                    else:
                        if writer is None:
                            codec = CODECS[args.output.suffix.lower()]
                            writer = cv.VideoWriter(str(args.output), cv.VideoWriter_fourcc(*codec),
                                                    fps, CANVAS)
                            if not writer.isOpened():
                                raise ValueError(f'Cannot write {codec} video. Check the output directory and OpenCV codecs.')
                        writer.write(panel)
        finally:
            if writer is not None:
                writer.release()
            if log is not None:
                log.close()
        if not summary['frames']:
            raise ValueError('No decodable frames.')
    if args.output and (not args.output.exists() or not args.output.stat().st_size):
        raise ValueError('No output media was written.')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path, help='Local 16:9 image or constant-frame-rate video')
    ap.add_argument('--scene', type=int, choices=(2, 3, 5), default=2,
                    help='Approximate camera preset, in metres (default 2)')
    ap.add_argument('--mode', choices=MODES, default='A2QG')
    ap.add_argument('--limit', type=int, default=0, help='Maximum frames to process, 0 for all')
    ap.add_argument('--jsonl', type=Path, help='Write one result per decoded frame')
    ap.add_argument('--output', type=Path, help='Save a marked image (.png/.jpg) or movie (.mp4/.avi)')
    args = ap.parse_args()
    if args.limit < 0:
        ap.error('--limit must be non-negative')
    try:
        print(json.dumps(run(args), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError, cv.error) as exc:
        ap.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
