"""Match in original pixels. One prediction per GT, class-aware unless explicitly disabled."""
from itertools import groupby

import numpy as np


def truth(label, h, w):
    """Read normalized class, xywh, then TL BL BR TR. Each side uses a common 640-long-edge scale."""
    objects = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = np.asarray(line.split(), dtype=float)
        if row.size != 13 or not np.isfinite(row).all() or row[0] not in range(36):
            raise ValueError(f"Invalid pose label in {label}")
        q = row[5:].reshape(4, 2) * (w, h)
        lo, hi = q.min(axis=0), q.max(axis=0)
        side = np.sqrt(np.prod(hi - lo)) * 640 / max(h, w)
        objects.append((int(row[0]), np.concatenate([lo, hi]), q, float(side)))
    return objects


def intersection(a, b):
    extent = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    return np.clip(extent, 0, None).prod()


def area(box):
    return np.prod(box[2:] - box[:2])


def iou(a, b):
    common = intersection(a, b)
    return float(common / max(1e-9, area(a) + area(b) - common))


def match(predictions, targets, require_class=True, ignore=()):
    """Return (score, gt_index, mean_error, worst_error). -1 is an FP, -2 is ignored."""
    records, taken = [], set()
    for score, category, box, points in sorted(predictions, key=lambda d: -d[0]):
        eligible = [
            (iou(box, b), j)
            for j, (c, b, _, _) in enumerate(targets)
            if j not in taken and (c == category or not require_class)
        ]
        overlap, index = max(eligible, default=(0, -1))
        if overlap >= 0.5:
            taken.add(index)
            distances = np.linalg.norm(points - targets[index][2], axis=1)
            records.append((score, index, float(distances.mean()), float(distances.max())))
        else:
            # Overlap with a real GT always takes priority, including wrong classes and duplicates.
            masked = area(box) > 0 and any(intersection(box, r) >= 0.5 * area(box) for r in ignore)
            skip = masked and all(iou(box, obj[1]) < 0.5 for obj in targets)
            records.append((score, -2 if skip else -1, np.inf, np.inf))
    return records


def fraction(count, total):
    return round(float(count / total), 6) if total else None


def summarize(sides, records, threshold):
    """Error statistics condition on matches. S5 and recall both use all annotated objects."""
    sizes = np.asarray(sides)
    if not len(sizes):
        raise ValueError("Cannot score a set with zero targets.")
    selected = [r for r in records if r[0] >= threshold and r[1] != -2]
    true = [r for r in selected if r[1] >= 0]
    indices = np.asarray([r[1] for r in true], dtype=int)
    errors = np.asarray([r[2:] for r in true], dtype=float).reshape(-1, 2)

    def bucket(mask):
        count = int(mask.sum())
        mean_err, worst = errors[mask[indices]].T
        n = len(mean_err)
        under5 = int(np.count_nonzero(mean_err < 5))
        return dict(
            gt=count,
            tp=n,
            recall=fraction(n, count),
            mean_px=round(float(mean_err.mean()), 4) if n else None,
            median_px=round(float(np.median(mean_err)), 4) if n else None,
            p95_px=round(float(np.percentile(mean_err, 95)), 4) if n else None,
            success5_n=under5,
            success5=fraction(under5, count),
            success2=fraction(np.count_nonzero(mean_err < 2), count),
            all_four_under5=fraction(np.count_nonzero(worst < 5), count),
        )

    return dict(
        threshold=threshold,
        predictions=len(selected),
        precision=fraction(len(true), len(selected)),
        overall=bucket(sizes >= 0),
        tiny=bucket(sizes < 16),
        small=bucket(sizes < 32),
        medium=bucket((sizes >= 32) & (sizes < 96)),
        large=bucket(sizes >= 96),
    )


def at_precision(sides, records, minimum=0.90):
    """Maximum-recall operating point. Ties in score are inseparable."""
    ranked = sorted((r for r in records if r[1] != -2), key=lambda d: -d[0])
    count = correct = 0
    best = -1
    threshold = None
    for score, tied in groupby(ranked, key=lambda d: d[0]):
        for _, idx, _, _ in tied:
            count += 1
            correct += int(idx >= 0)
        if correct >= minimum * count and correct > best:
            threshold, best = float(score), correct
    return None if threshold is None else summarize(sides, records, threshold)
