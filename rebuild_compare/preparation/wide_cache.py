"""Temporary 4:3 cache for A and D, from the repository training split only."""
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from rebuild_compare.common import data_paths, dump
from rebuild_compare.paths import C


def cache():
    paths, _ = data_paths("train")
    n = len(paths)
    out = C / "main_input.npy"
    if out.is_file() and (C / "main_input_ok.json").is_file():
        return
    x = np.lib.format.open_memmap(out, mode="w+", shape=(n, 480, 640, 3), dtype=np.uint8)

    def worker(i):
        im = cv.imread(str(paths[i]))
        h, w = im.shape[:2]
        r = min(640 / w, 480 / h)
        a = round(w * r)
        b = round(h * r)
        l = (640 - a) // 2
        t = (480 - b) // 2
        x[i].fill(114)
        x[i, t : t + b, l : l + a, :] = cv.resize(im, (a, b), interpolation=cv.INTER_LINEAR)[
            :, :, ::-1
        ]
        return (w, h, a, b, l, t)

    st = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as workers:
        meta = list(workers.map(worker, range(n)))
    x.flush()
    np.save(C / "main_shape.npy", np.asarray(meta))
    dump(C / "main_input_ok.json", {"n": n, "size": list(x.shape)})
    print("cached", n, "images", round(time.perf_counter() - st, 1))


if __name__ == "__main__":
    cache()
