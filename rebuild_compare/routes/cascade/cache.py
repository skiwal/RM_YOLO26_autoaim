"""Matched training crops and validation diagnostics. Never feed matches to the full pipeline."""
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from armor_classifier import rectify
from armor_corner_model import make_crop
from rebuild_compare.common import data_paths, dump, split_data
from rebuild_compare.paths import C, R
from rebuild_compare.preparation.geometry_audit import corrected
from rebuild_compare.routes.cascade.proposal import hits


def make(s):
    paths, ldir = data_paths(s)
    lab, hw = split_data(s)
    b = np.load(C / (s + "_peaks.npy"))
    ii, jj, ok, rank = hits(lab, b)
    g = lab[ii, jj]
    wh = hw[ii, ::-1]
    k = g[:, 5:].reshape(-1, 4, 2) * wh[:, None, :]
    pk = b[ii, rank]
    xy = pk[:, :2] * wh
    side = np.maximum(4, 1.6 * (pk[:, 2:4] * wh).max(1))
    meta = np.c_[xy, side].astype("float32")
    true_meta = np.c_[g[:, 1:3] * wh, 1.6 * (g[:, 3:5] * wh).max(1)].astype("float32")
    all_cls = g[:, 0].astype("int64")
    n = len(g)
    ids = np.flatnonzero(ok)
    crops = {
        name: np.lib.format.open_memmap(
            C / (s + "_" + name + ".npy"), mode="w+", dtype="uint8", shape=(len(ids), 128, 128, 3)
        )
        for name in ["old", "fixed"]
    }
    rect = np.lib.format.open_memmap(
        C / (s + "_rect.npy"), mode="w+", dtype="uint8", shape=(n, 64, 96, 3)
    )
    byimg = [[] for _ in paths]
    for j, i in enumerate(ii):
        byimg[i].append(j)
    seq = np.cumsum(ok) - 1

    def chunk(i):
        im = cv.imread(str(paths[i]))
        cnt = [0, 0]
        for j in byimg[i]:
            rect[j] = rectify(im, k[j])[:, :, ::-1]
            if ok[j]:
                for a, (name, func) in enumerate([("old", make_crop), ("fixed", corrected)]):
                    crop = func(im, *meta[j])
                    cnt[a] += int(np.all(crop == 114))
                    crops[name][seq[j]] = crop[:, :, ::-1]
        return cnt

    with ThreadPoolExecutor(3) as pool:
        totals = np.sum(list(pool.map(chunk, range(len(paths)))), axis=0)
    for arr in [rect, *crops.values()]:
        arr.flush()
    np.savez_compressed(
        C / (s + "_cm.npz"),
        ids=ids,
        frames=ii[ids],
        rank=rank[ids],
        meta=meta[ids],
        true_meta=true_meta[ids],
        pts=k[ids].astype("float32"),
        cls=all_cls[ids],
        all_cls=all_cls,
    )
    q = (k[ids] - meta[ids, None, :2]) / side[ids, None, None] + 0.5
    r = dict(
        images=len(paths),
        gt=n,
        hits=len(ids),
        old_blank=int(totals[0]),
        fixed_blank=int(totals[1]),
        points_outside=int(((q < 0) | (q > 1)).any(axis=(1, 2)).sum()),
    )
    print(s, r, flush=True)
    dump(R / ("c_cache_" + s + ".json"), r)


if __name__ == "__main__":
    for s in ("val", "train"):
        make(s)
