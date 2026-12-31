"""Recreate the original training cache from indexed JPGs or official clips."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / 'work' / 'training'
CACHE = WORK / 'cache'
CLASSES = 'B1 B3 B4 B7 R1 R3 R4 R7'.split()
SAMPLES = [624, 492, 432, 856, 3622]


def index():
    clips = json.loads((HERE / 'clips.json').read_text(encoding='utf8'))
    rows = json.loads((HERE / 'train.json').read_text(encoding='utf8'))
    groups = {k: [] for k in sorted(clips)}
    for row in rows:
        groups[row['clip']].append(row)
    if len(groups) != 20:
        raise ValueError('Expected the original 20 training clips.')
    for key, group in groups.items():
        if not re.fullmatch(r'[23][BR][1347]_[134]', key):
            raise ValueError(key)
        # Original sampling: zero-based, inclusive endpoints, NumPy round to nearest even.
        ids = np.rint(np.linspace(.01, .99, 96) * clips[key]['num_frames']).astype(int)
        paths = [f'frames/{key}/{i:05}.jpg' for i in ids]
        label = CLASSES.index(key[1:3])
        if paths != [r['file'] for r in group] or any(r['cls'] != label for r in group):
            raise ValueError(f'{key}: frame IDs or class mismatch')
    return clips, groups


def training_files():
    _, groups = index()
    files = sorted(CACHE.glob('*.npz'))
    if [p.stem for p in files] != list(groups):
        raise ValueError('Incomplete cache. Prepare it with tools/training/cache.py first.')
    return files


def check_args():
    parser = argparse.ArgumentParser(description='Train on the original cache using CUDA.')
    parser.add_argument('--check', action='store_true', help='load samples and check counts only')
    return parser.parse_args().check


def locate(root, key, clip):
    rel = Path(clip['path'])
    # Accept either level of the unpacked folder, or files renamed to the clip IDs.
    for p in (root / rel, root.joinpath(*rel.parts[1:]), root / (key + '.mp4')):
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing {key}: expected {rel.as_posix()} or {key}.mp4')


def encoded_frames(args, key, clip, rows):
    if args.frames:
        for row in rows:
            yield (args.frames / key / Path(row['file']).name).read_bytes()
        return
    video = locate(args.videos, key, clip)
    cap = cv.VideoCapture(str(video), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 4])
    try:
        if not cap.isOpened() or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != clip['num_frames']:
            raise ValueError(f'{key}: cannot open with FFmpeg or frame count mismatch')
        selected = {int(Path(r['file']).stem) for r in rows}
        for i in range(max(selected) + 1):
            if not cap.grab():
                raise ValueError(f'{key}: missing frame {i}')
            if i not in selected:
                continue
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != (2160, 3840):
                raise ValueError(f'{key}/{i}: expected 3840x2160')
            pic = cv.resize(image, (1920, 1080), interpolation=cv.INTER_AREA)
            ok, buf = cv.imencode('.jpg', pic, [cv.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError(f'{key}/{i}: JPEG encoding failed')
            yield buf.tobytes()
    finally:
        cap.release()


def images(rows, stream, digest):
    for row, raw in zip(rows, stream, strict=True):
        digest.update(raw)
        im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
        if im is None or im.shape != (1080, 1920, 3):
            raise ValueError(row['file'] + ': expected 1920x1080 BGR')
        yield row, im


def crop(im,ctr,side,n=128):
    a=side/n
    m=np.float32([[a,0,ctr[0]-.5*side+.5*a],[0,a,ctr[1]-.5*side+.5*a]])
    return cv.warpAffine(im,m,(n,n),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_CONSTANT,borderValue=(114,)*3)


def build(items):
    rng=np.random.default_rng(9721)
    x=[];q=[];c=[];patch=[];local=[];labels=[]
    for row, im in items:
        cls=row['cls']
        boxes=np.float32(row['quads']).reshape(-1,4,2)
        keep=[]
        for quad in boxes:
            # Filter malformed contours. Do not use missed-positive frames as empty negatives.
            lower=quad.min(0); upper=quad.max(0); wh=upper-lower
            ctr=(lower+upper)*.5
            if wh[1]<30 or wh[0]<.24*wh[1] or len(keep)>=3:continue
            side=wh.max()*2.12
            patch.append(crop(im,ctr,side))
            local.append((quad-ctr)/side)
            labels.append(cls)
            keep.append(quad)
        if not keep: continue
        # Local negatives independent from the tag. Reject windows around known positives.
        for t in range(2):
            neg=rng.uniform([110,130],[1810,980])
            if t==0:
                neg=np.mean(keep[0],axis=0)-[rng.uniform(-80,80),rng.uniform(108,190)]
            if any(np.linalg.norm(neg-k.mean(0))<100 for k in keep):continue
            patch.append(crop(im,neg,rng.uniform(85,245)))
            labels.append(-1);local.append(np.zeros((4,2)))
        x.append(cv.resize(im,(768,432),interpolation=cv.INTER_AREA))
        q.append(np.pad(np.float32(keep)*.4,((0,3-len(keep)),(0,0),(0,0))))
        c.append([cls]*len(keep)+[-1]*(3-len(keep)))
    return dict(x=np.array(x),q=np.float32(q),c=np.int64(c),patch=np.array(patch),
                local=np.float32(local),labels=np.int64(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--frames', type=Path, help='directory containing <clip>/<frame>.jpg')
    src.add_argument('--videos', type=Path, help='official recordings or <clip>.mp4 directory')
    parser.add_argument('--check', action='store_true', help='check all frame hashes without writing')
    args = parser.parse_args()
    cv.setNumThreads(1)
    clips, groups = index()
    if not args.check:
        CACHE.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, rows in groups.items():
        clip = clips[key]
        digest = hashlib.sha256()
        stream = encoded_frames(args, key, clip, rows)
        if args.check:
            for _, raw in zip(rows, stream, strict=True):
                digest.update(raw)
        else:
            views = build(images(rows, stream, digest))
        match = digest.hexdigest() == clip['jpg_sha256']
        report[key] = dict(jpg_sha256=digest.hexdigest(), match=match)
        print(key, len(rows), 'JPG OK' if match else 'WARNING: JPG mismatch', flush=True)
        if not args.check:
            tmp = CACHE / (key + '.npz.tmp')
            with tmp.open('wb') as f:
                np.savez(f, **views)
            tmp.replace(CACHE / (key + '.npz'))
            del views
    if not args.check:
        (CACHE / 'sources.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if not all(c['match'] for c in report.values()):
        message = 'JPG hashes differ. Check the source clip, decoder and JPEG encoder.'
        if args.check:
            raise SystemExit(message)
        print('WARNING:', message)


if __name__ == '__main__':
    main()
