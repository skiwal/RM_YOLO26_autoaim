"""One pass over the existing dataset. Cache only transformed input arrays in the laboratory."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from PIL import Image

from armor_color_prior import colour_energy
from armornet_data import letterbox_image
from rebuild_compare.common import data_paths, labrows
from rebuild_compare.paths import C


def one(arg):
    path, ldir, full = arg
    label = labrows(ldir / (path.stem + ".txt"))
    if not full:
        with Image.open(path) as p:
            w, h = p.size
        return label, (h, w), None, None
    im = cv.imread(str(path))
    h, w = im.shape[:2]
    x = letterbox_image(im, 320)[0][:, :, ::-1].copy()
    p = cv.resize(im, (256, 256), interpolation=cv.INTER_AREA)
    e = cv.resize(colour_energy(im), (256, 256), interpolation=cv.INTER_AREA)
    z = np.dstack([p, (e * 255.0 / 128.0).clip(0, 255).astype("uint8")])
    return label, (h, w), x, z


def prepare(group, labels_only=False):
    imgs, ldir = data_paths(group)
    N = len(imgs)
    full = not labels_only and group in ["train", "val"]
    if (C / (group + "_info.npz")).is_file() and (
        not full or all((C / (group + "_" + k + ".npy")).is_file() for k in ("b", "prop"))
    ):
        return
    if full:
        b = (
            None
            if (C / (group + "_b.npy")).is_file() and (C / (group + "_info.npz")).is_file()
            else np.lib.format.open_memmap(
                C / (group + "_b.npy"), mode="w+", dtype="uint8", shape=(N, 320, 320, 3)
            )
        )
        p = np.lib.format.open_memmap(
            C / (group + "_prop.npy"), mode="w+", dtype="uint8", shape=(N, 256, 256, 4)
        )
    labs = []
    shapes = []
    st = time.time()
    with ThreadPoolExecutor(3) as pool:
        for start in range(0, N, 80):
            for i, (l, shape, x, z) in enumerate(
                pool.map(one, [(path, ldir, full) for path in imgs[start : start + 80]]), start
            ):
                labs.append(l)
                shapes.append(shape)
                if full:
                    if b is not None:
                        b[i] = x
                    p[i] = z
            if start % 1600 == 0:
                print(group, start, N, round(time.time() - st, 1), flush=True)
    if full:
        if b is not None:
            b.flush()
        p.flush()
    t = np.full((N, max(1, max(map(len, labs))), 13), -1, np.float32)
    for i, a in enumerate(labs):
        t[i, : len(a)] = a
    np.savez_compressed(
        C / (group + "_info.npz"), lab=t, shape=np.array(shapes), names=[x.name for x in imgs]
    )
    print(group, N, "objects", int((t[:, :, 0] >= 0).sum()), "seconds", round(time.time() - st, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["val", "mixed_armor_1440", "mixed_armor_640", "qdu_damo_1440", "train"],
    )
    parser.add_argument("--labels-only", action="store_true")
    args = parser.parse_args()
    for g in args.groups:
        prepare(g, args.labels_only)
