"""Shared data, metrics and deterministic initialization. Paths are relative to the repository configuration."""
import hashlib
import json
import random
from pathlib import Path

import cv2 as cv
import numpy as np

from rebuild_compare.paths import DATA, NATIVE, C, R, prepare_work

prepare_work()
cv.setNumThreads(1)


def setup(seed=26):
    import torch

    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.63)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dump(p, obj):
    Path(p).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
        ),
        encoding="utf8",
    )


def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def data_paths(group):
    split = group if group in ("train", "val") else "val"
    base = DATA if group in ("train", "val") else NATIVE / group
    paths = sorted((base / "images" / split).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f'Missing images in {base / "images" / split}')
    return paths, base / "labels" / split


def labrows(p):
    return np.array(
        [
            [float(n) for n in row.split()]
            for row in p.read_text(encoding="utf8").splitlines()
            if row.strip()
        ],
        np.float32,
    ).reshape(-1, 13)


def raw_data(group):
    paths, ldir = data_paths(group)
    for p in paths:
        im = cv.imread(str(p))
        assert im is not None
        lab = labrows(ldir / (p.stem + ".txt"))
        yield im, lab


def split_data(group):
    path = C / (group + "_info.npz")
    if not path.exists():
        from rebuild_compare.preparation.prepare import prepare

        prepare(group, labels_only=True)
    with np.load(path, allow_pickle=False) as a:
        return a["lab"], a["shape"]


def paired_mean(A, B):
    common = set(A) & set(B)
    return [float(np.mean([d[i] for i in common])) if common else None for d in (A, B)]


def ap101(tp, ng):
    if ng == 0 or not len(tp):
        return 0.0
    cum = np.cumsum(tp)
    rec = cum / ng
    prec = cum / np.arange(1, 1 + len(tp))
    p = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean(np.r_[p, 0.0][np.searchsorted(rec, np.arange(101) / 100, side="left")]))


def bounds(q):
    return np.concatenate((q.min(-2), q.max(-2)), -1)


def measure(group, preds, threshold=0.25, nms=0.3, large=96, save=None, ignore_cls=False):
    """Class-aware IoU >= .5 greedy match. Original-image TL,BL,BR,TR. Scores already filtered and NMS'ed."""
    from rebuild_compare.evaluation.metrics import match, summarize, truth

    paths, ldir = data_paths(group)
    lab, shapes = split_data(group)
    assert len(preds) == len(paths)
    sizes = []
    rec = []
    cids = []
    gcls = []
    fmt = []
    for i, (pred, p, (h, w)) in enumerate(zip(preds, paths, shapes)):
        gt = truth(ldir / (p.stem + ".txt"), h, w)
        pred = sorted(pred, key=lambda z: -z[0])
        ignore = ldir.parent.parent / "ignore" / ldir.name / (p.stem + ".json")
        out = match(
            pred, gt, require_class=not ignore_cls, ignore=load(ignore) if ignore.is_file() else []
        )
        keep = [j for j, r in enumerate(out) if r[1] != -2]
        pred = [pred[j] for j in keep]
        out = [out[j] for j in keep]
        rec.extend((sc, j + len(sizes) if j >= 0 else -1, e, mx) for sc, j, e, mx in out)
        cids.extend(int(e[1]) for e in pred)
        gcls.extend(int(g[0]) for g in gt)
        sizes.extend(g[-1] for g in gt)
        if save:
            fmt.extend(
                [i, float(sc), int(c), *[float(a) for a in q.reshape(-1)]] for sc, c, b, q in pred
            )
    if save:
        np.savez_compressed(
            R / (str(save) + "_" + group + ".npz"),
            detections=np.array(fmt, np.float32).reshape(-1, 11),
        )
    gtclasses = np.array(gcls)
    cid = np.array(cids)
    tp = np.array([j >= 0 for s, j, e, m in rec], bool)
    scores = np.array([s for s, j, e, m in rec])
    order = np.argsort(-scores, kind="stable")
    classap = {
        str(c): ap101(tp[order[cid[order] == c]], int((gtclasses == c).sum()))
        for c in np.unique(gtclasses)
    }
    summary = dict(
        group=group,
        images=len(paths),
        objects=len(sizes),
        unique_classes=len(classap),
        ap50=float(np.mean(list(classap.values()))),
        per_class=classap,
    )
    if len(rec):
        first = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
        ok = first[np.flatnonzero(np.cumsum(tp[order])[first] / (first + 1) >= 0.90)]
        if len(ok):
            summary["descriptive90"] = summarize(sizes, rec, float(scores[order[ok[-1]]]))
    for thr in sorted({0.0, 0.25, 0.7, 0.8, threshold}):
        summary[str(thr)] = summarize(sizes, rec, thr)
    return summary


def compact(res, key="0.25"):
    a = res[key]
    return dict(
        ap50=round(res["ap50"], 5),
        pr=a["precision"],
        gt=a["overall"]["gt"],
        tp=a["overall"]["tp"],
        n=a["predictions"],
        small=a["small"]["tp"],
        smallgt=a["small"]["gt"],
        mean=a["overall"]["mean_px"],
        p95=a["overall"]["p95_px"],
        s5=a["overall"]["success5_n"],
    )


def nms(conf, cls, pts, limit=100, th=0.3, floor=0.001):
    ids = np.nonzero(np.isfinite(conf) & (conf >= floor) & np.isfinite(pts).all((1, 2)))[0]
    if not len(ids):
        return []
    boxes = bounds(pts[ids])
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    js = np.asarray(cv.dnn.NMSBoxes(xywh.tolist(), conf[ids].tolist(), 0.0, th)).ravel()[:limit]
    return [(float(conf[ids[j]]), int(cls[ids[j]]), boxes[j], pts[ids[j]]) for j in js]


def save_metrics(tag, group, pr, threshold=0.25):
    m = measure(group, pr, threshold, save=tag)
    dump(R / (tag + "_" + group + ".json"), m)
    print(tag, group, compact(m), flush=True)
    return m
