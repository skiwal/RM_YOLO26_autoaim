#!/usr/bin/env python3
"""Convert the two RoboMaster armor datasets into YOLO26-pose training format.

Both source datasets use 4 normalized corner points in this order:
    class x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr
Ultralytics pose format requires:
    class cx cy w h k1x k1y k2x k2y k3x k3y k4x k4y   (all normalized, 13 cols)

Train = TAber (3 groups) + GKD _train.  Val = GKD _test (official held-out split).
Images are hard-linked to avoid duplicating 1.5 GB.
"""
import os
import glob
import shutil
from collections import Counter

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
OUT = os.path.join(ROOT, "datasets", "armor26")

SOURCES = [
    # (prefix, image dir, label dir, split)
    ("taber_out", f"{ROOT}/data/yolo_四点格式/outside_record_group_1/images",
     f"{ROOT}/data/yolo_四点格式/outside_record_group_1/labels", "train"),
    ("taber_in1", f"{ROOT}/data/yolo_四点格式/inside_record_group_1/images",
     f"{ROOT}/data/yolo_四点格式/inside_record_group_1/labels", "train"),
    ("taber_in2", f"{ROOT}/data/yolo_四点格式/inside_record_group_2/images",
     f"{ROOT}/data/yolo_四点格式/inside_record_group_2/labels", "train"),
    ("gkd_train", f"{ROOT}/data/GKD_FivePoint/_train/images",
     f"{ROOT}/data/GKD_FivePoint/_train/labels", "train"),
    ("gkd_test", f"{ROOT}/data/GKD_FivePoint/_test/images",
     f"{ROOT}/data/GKD_FivePoint/_test/labels", "val"),
]

# 36 classes: sticker(row) x color(column B,R,N,P), identical in both source datasets
STICKERS = ["G", "1", "2", "3", "4", "5", "O", "Bs", "Bb"]
COLORS = ["B", "R", "N", "P"]
# The SJTU table is colour-major: class = colour_index * 9 + sticker_index
NAMES = {j * 9 + i: f"{c}_{s}" for i, s in enumerate(STICKERS) for j, c in enumerate(COLORS)}


def convert_label(src_lab, dst_lab):
    """Return number of kept instances; write YOLO-pose lines."""
    kept = 0
    with open(src_lab, encoding="utf-8") as f, open(dst_lab, "w", encoding="utf-8") as out:
        for line in f:
            v = line.strip().split()
            if len(v) != 9:
                continue
            try:
                cls = int(float(v[0]))
                pts = [float(x) for x in v[1:9]]
            except ValueError:
                continue
            if not (0 <= cls <= 35) or min(pts) < 0 or max(pts) > 1.001:
                continue
            xs, ys = pts[0::2], pts[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            if x1 - x0 < 1e-5 or y1 - y0 < 1e-5:
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            out.write(f"{cls} {cx:.6f} {cy:.6f} {x1-x0:.6f} {y1-y0:.6f} "
                      + " ".join(f"{p:.6f}" for p in pts) + "\n")
            kept += 1
    return kept


def main():
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            os.makedirs(f"{OUT}/{sub}/{split}", exist_ok=True)

    counts = {s: Counter() for s in ("train", "val")}
    n_img = {s: 0 for s in ("train", "val")}
    n_obj = {s: 0 for s in ("train", "val")}

    for prefix, imgdir, labdir, split in SOURCES:
        imgs = sorted(glob.glob(os.path.join(imgdir, "*")))
        for p in imgs:
            stem = os.path.splitext(os.path.basename(p))[0]
            newstem = f"{prefix}_{stem}"
            src_lab = os.path.join(labdir, stem + ".txt")
            if not os.path.isfile(src_lab):
                continue
            dst_img = f"{OUT}/images/{split}/{newstem}.jpg"
            dst_lab = f"{OUT}/labels/{split}/{newstem}.txt"
            if not os.path.exists(dst_img):
                try:
                    os.link(p, dst_img)  # hard link, same filesystem
                except OSError:
                    shutil.copy2(p, dst_img)
            k = convert_label(src_lab, dst_lab)
            n_img[split] += 1
            n_obj[split] += k
            with open(dst_lab, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        counts[split][int(line.split()[0])] += 1

    # data.yaml
    yaml_lines = [
        f"path: {OUT}",
        "train: images/train",
        "val: images/val",
        "kpt_shape: [4, 2]",           # TL, BL, BR, TR
        "flip_idx: [3, 2, 1, 0]",      # horizontal flip: TL<->TR, BL<->BR
        "names:",
    ]
    yaml_lines += [f"  {i}: {NAMES[i]}" for i in range(36)]
    with open(f"{OUT}/data.yaml", "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    print("=== dataset conversion done ===")
    for split in ("train", "val"):
        print(f"{split}: images={n_img[split]} objects={n_obj[split]}")
        print("  per-class:", " ".join(f"{NAMES[c]}:{counts[split][c]}" for c in range(36)))
    print(f"data.yaml -> {OUT}/data.yaml")


if __name__ == "__main__":
    main()
