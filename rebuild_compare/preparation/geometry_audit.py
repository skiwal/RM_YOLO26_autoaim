"""Audit the archival training geometry without changing archived code."""

import csv
import json
import random

import cv2 as cv
import numpy as np

from armor_corner_model import make_crop
from armornet_data import ArmorDataset
from rebuild_compare.paths import DATA, R, prepare_work

cv.setNumThreads(1)


def corrected(im, x, y, side, n=128):
    mat = np.array([[side / n, 0, x - side * 0.5], [0, side / n, y - side * 0.5]], np.float32)
    return cv.warpAffine(
        im,
        mat,
        (n, n),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def audit():
    val = DATA
    summary = {}
    for sub in ("val", "train"):
        paths = sorted((val / "images" / sub).glob("*.jpg"))
        if sub == "train":
            paths = paths[::7]
        rec = []
        dummy = ArmorDataset.__new__(ArmorDataset)
        dummy.rng = random.Random(26)
        for path in paths:
            labels = np.asarray(
                [
                    [float(n) for n in line.split()]
                    for line in (val / "labels" / sub / (path.stem + ".txt"))
                    .read_text()
                    .splitlines()
                ],
                np.float32,
            ).reshape(-1, 13)
            if not len(labels):
                continue
            im = cv.imread(str(path))
            h, w = im.shape[:2]
            ratio = 320 / max(w, h)
            pts = labels[:, 5:].reshape(-1, 4, 2) * [w, h]
            _, aug = dummy._augment(im, pts.reshape(-1, 2))
            aug = aug.reshape(-1, 4, 2)
            for row, q, r in zip(labels, pts, aug):
                cx, cy, bw, bh = row[1:5] * [w, h, w, h]
                side = max(bw, bh) * 1.6
                old = make_crop(im, cx, cy, side)
                new = corrected(im, cx, cy, side)
                shifted = (r.max(0) + r.min(0)) * 0.5
                err = float(np.linalg.norm([cx, cy] - shifted) * ratio)
                rec.append(
                    (
                        path.name,
                        int(row[0]),
                        int(np.all(old == 114)),
                        int(np.all(new == 114)),
                        float(old.std()),
                        float(new.std()),
                        err,
                        int(np.any(np.abs(shifted - [cx, cy]) > [bw / 2, bh / 2])),
                        int(np.all((r >= [0, 0]) & (r < [w, h]))),
                    )
                )
        with open(R / ("geom_" + sub + ".csv"), "w", encoding="utf8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "file",
                    "label",
                    "old_blank",
                    "fixed_blank",
                    "old_std",
                    "fixed_std",
                    "aug_error_px320",
                    "center_miss",
                    "inside",
                ]
            )
            wr.writerows(rec)
        a = np.array([v[2:] for v in rec])
        v = a[a[:, -1] == 1]
        summary[sub] = dict(
            frames=len(paths),
            instances=len(rec),
            before_blank=int(a[:, 0].sum()),
            after_blank=int(a[:, 1].sum()),
            before_std_median=float(np.median(a[:, 2])),
            after_std_median=float(np.median(a[:, 3])),
            fully_visible_after_augmentation=len(v),
            center_error_p50_p95=np.percentile(v[:, 4], [50, 95]).tolist(),
            center_misses=int(v[:, 5].sum()),
        )
        print(sub, summary[sub])
    im = np.zeros((560, 720, 3), np.uint8)
    im[320, 384] = 255
    assert corrected(im, 384, 320, 128)[64, 64].min() == 255
    (R / "geometry.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    prepare_work()
    audit()
