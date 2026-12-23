"""Build an extra ProposalNet training dataset from the downloaded TAber RobomasterDataset.

The TAber dataset is four-point format: `cls x1 y1 x2 y2 x3 y3 x4 y4` (normalised).
We only need centre+size for ProposalNet, so convert the 4 points to their
axis-aligned bounding box: cx=(minx+maxx)/2, cy=..., w=maxx-minx, h=maxy-miny.
Outputs per resolution: extra_imgs_{img}.npy  (N,4,img,img uint8) and extra_boxes.json.
"""
import glob
import json
import os

import cv2
import numpy as np

from armor_color_prior import colour_energy

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
TABER = f"{ROOT}/data/yolo_四点格式"


def load_boxes():
    byfile = {}
    for lp in sorted(glob.glob(f"{TABER}/*record*/labels/*.txt")):
        imgp = lp.replace("/labels/", "/images/").replace(".txt", ".jpg")
        rows = []
        for line in open(lp).read().splitlines():
            p = line.split()
            if len(p) < 9:
                continue
            v = list(map(float, p[1:9]))
            xs, ys = v[0::2], v[1::2]
            rows.append([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                         max(xs) - min(xs), max(ys) - min(ys)])
        if rows and os.path.exists(imgp):
            byfile[imgp] = rows
    return byfile


def build(img, outdir):
    os.makedirs(outdir, exist_ok=True)
    byfile = load_boxes()
    files = sorted(byfile)
    arr = np.empty((len(files), 4, img, img), np.uint8)
    for i, f in enumerate(files):
        im = cv2.imread(f)
        small = cv2.resize(im, (img, img), interpolation=cv2.INTER_AREA)
        e = cv2.resize(colour_energy(im), (img, img), interpolation=cv2.INTER_AREA)
        arr[i, :3] = small.transpose(2, 0, 1)
        arr[i, 3] = np.clip(e / 128.0 * 255.0, 0, 255).astype(np.uint8)
    np.save(f"{outdir}/extra_imgs_{img}.npy", arr)
    json.dump({"files": files, "boxes": [byfile[f] for f in files]},
              open(f"{outdir}/extra_boxes.json", "w"))
    print("extra", img, len(files), arr.shape, "boxes", sum(len(v) for v in byfile.values()), flush=True)


if __name__ == "__main__":
    for im in (128, 192):
        build(im, f"{ROOT}/experiments/armor_proposal_extra")
