"""Feasibility experiment: colour / light-bar prior as a cheap candidate filter.

The RoboMaster armour plate has two bright, saturated light bars (blue or red)
on its left and right edges.  This script measures how much of the ground-truth
light-bar signal a parameter-free colour score can recover, before any learned
corner model is involved.

Outputs: experiments/color_prior_results.json and a visualisation jpg.
"""
import cv2
import glob
import json
import os
import numpy as np

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26"


def colour_energy(im_bgr):
    """Return a uint8-ish float32 lightbar colour score map.

    score = max(R - max(G,B), B - max(R,G))  (chromatic excess)
    gated by saturation and brightness so grey/dark sky is not rewarded.
    """
    b, g, r = [im_bgr[:, :, i].astype(np.float32) for i in range(3)]
    excess = np.maximum(r - np.maximum(g, b), b - np.maximum(r, g)).clip(0)
    hsv = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    gate = np.clip((sat - 40.0) / 80.0, 0, 1) * np.clip((val - 60.0) / 80.0, 0, 1)
    return excess * gate


def band_mask(shape, pts, thick_ratio=0.06):
    """Approximate GT light-bar pixel band from the 4 corner keypoints.

    Keypoint order: TL, BL, BR, TR.  Left edge = 0-1, right edge = 3-2.
    """
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    bw = max(1.0, float(np.linalg.norm(pts[2] - pts[1]) if hasattr(pts, "shape") else 0))
    # use mean side length as scale reference
    side = max(1.0, float(np.linalg.norm(pts[2] - pts[1])))
    thick = max(2, int(side * thick_ratio))
    cv2.line(m, tuple(np.int32(pts[0])), tuple(np.int32(pts[1])), 255, thick)
    cv2.line(m, tuple(np.int32(pts[3])), tuple(np.int32(pts[2])), 255, thick)
    return m > 0


def topk_peak_recall(im_bgr, boxes, ks=(20, 50, 100)):
    """Object recall@K: take K highest local peaks of the blurred colour score."""
    e = colour_energy(im_bgr)
    blur = cv2.GaussianBlur(e, (0, 0), max(2.0, im_bgr.shape[1] / 320.0 * 2.0))
    dil = cv2.dilate(blur, np.ones((9, 9), np.uint8))
    ys, xs = np.where((blur >= dil - 1e-3) & (blur > 15))
    vals = blur[ys, xs]
    order = np.argsort(-vals)[: max(ks)]
    out = {}
    for k in ks:
        px, py = xs[order[:k]], ys[order[:k]]
        hit = 0
        for x0, y0, x1, y1 in boxes:
            if len(px) and ((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)).any():
                hit += 1
        out[k] = hit / max(1, len(boxes))
    return out


def main():
    split = "val"
    files = sorted(glob.glob(f"{DATA}/images/{split}/*"))
    cov = []
    per_color = {"B": [], "R": [], "N": [], "P": []}
    n = 0
    boxn = 0
    peak_hits = {20: 0, 50: 0, 100: 0}
    area_frac = []

    for f in files:
        im = cv2.imread(f)
        h, w = im.shape[:2]
        e = colour_energy(im)
        m = ((e >= 15) & (cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1] >= 70) &
             (cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2] >= 100)).astype(np.uint8)
        area_frac.append(m.mean())
        boxes = []
        for s in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")).read().splitlines():
            p = s.split()
            if len(p) != 13:
                continue
            a = np.array(p[1:], float)
            cls = int(p[0])
            cx, cy, bw, bh = a[0] * w, a[1] * h, a[2] * w, a[3] * h
            pts = (a[4:12].reshape(4, 2) * [w, h]).astype(np.float32)
            bm = band_mask(im.shape, pts)
            c = float((e[bm] >= 15).mean()) if bm.any() else 0.0
            cov.append(c)
            cname = "B" if cls < 9 else "R" if cls < 18 else "N" if cls < 27 else "P"
            per_color[cname].append(c)
            boxes.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
            n += 1
        if boxes:
            # only compute peaks if boxes exist
            _ = None
        # topk outside per-image (same image-level scoring)
        vals = topk_peak_recall(im, boxes)
        for k in peak_hits:
            peak_hits[k] += int(round(vals[k] * len(boxes)))

    res = {
        "split": split,
        "images": len(files),
        "instances": n,
        "pixel_band_coverage": {
            "definition": "fraction of GT light-bar-banded pixels with colour energy >=15 on validation images",
            "mean": round(float(np.mean(cov)), 4),
            "median": round(float(np.median(cov)), 4),
            "p10": round(float(np.percentile(cov, 10)), 4),
            "object_frac_gt_2pct": round(float(np.mean(np.array(cov) > 0.02)), 4),
        },
        "per_colour_mean_coverage": {k: round(float(np.mean(v)), 4) if v else None for k, v in per_color.items()},
        "mask_area_frac_mean": round(float(np.mean(area_frac)), 4),
        "topk_peak_recall": {str(k): round(v / max(1, n), 4) for k, v in peak_hits.items()},
        "notes": "Parameter-free colour score is only a soft prior: pixel-level recall is high but top-K peaks include arena clutter, so a learned corner model is still needed for precise localisation.",
    }
    os.makedirs(f"{ROOT}/experiments", exist_ok=True)
    with open(f"{ROOT}/experiments/color_prior_results.json", "w") as fp:
        json.dump(res, fp, indent=2)
    print(json.dumps(res, indent=2))

    # visualisation: first 4 val images with energy map + GT boxes
    vis = []
    for f in files[:4]:
        im = cv2.imread(f)
        e = colour_energy(im)
        heat = cv2.applyColorMap(np.uint8(np.clip(e / max(1, e.max()) * 255, 0, 255)), cv2.COLORMAP_JET)
        over = cv2.addWeighted(im, 0.55, heat, 0.45, 0)
        for s in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")).read().splitlines():
            p = s.split()
            a = np.array(p[1:5], float); h, w = im.shape[:2]
            cv2.rectangle(over, (int((a[0]-a[2]/2)*w), int((a[1]-a[3]/2)*h)),
                          (int((a[0]+a[2]/2)*w), int((a[1]+a[3]/2)*h)), (0, 255, 0), 2)
        cv2.imwrite(f"{ROOT}/experiments/color_prior_vis_{len(vis)}.jpg", over)
        vis.append(over)

if __name__ == "__main__":
    main()
