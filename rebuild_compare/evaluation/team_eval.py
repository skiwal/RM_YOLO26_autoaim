"""Model-only replay of selected YOLOv5 team parse steps, excluding traditional refinement.
Only 4:3 native frames. Compare the same three sticker types, map N/P to extinguished."""
import argparse

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.common import data_paths, dump
from rebuild_compare.deployment.runtime import Runner, fit, sig
from rebuild_compare.evaluation.metrics import match, summarize, truth
from rebuild_compare.paths import R


def label(cls):
    return min(2, int(cls) // 9) * 9 + int(cls) % 9


def parse(im, net):
    if net.tag in ("v5", "slim"):
        x = fit(im, net.h, net.w, True)[0]
        raw = net.net(x)[0]
    else:
        raw = net.as22(im)[0]
    scores = sig(raw[:, 8].astype("float64"))
    ids = np.flatnonzero(scores >= 0.70)
    allow = raw[ids, 13:22].argmax(1)
    idx = ids[np.isin(allow, [0, 1, 3])]
    probs = scores[idx]
    a = raw[idx]
    labels = a[:, 9:13].argmax(1) * 9 + a[:, 13:22].argmax(1)
    scale = 640 / im.shape[1]
    # Keep TL,BL,BR,TR for the label metric. Rectangles do not depend on point order.
    pts = a[:, :8].reshape(-1, 4, 2) / scale
    lo = pts.min(1)
    hi = pts.max(1)
    boxes = np.concatenate([lo, hi - lo], axis=1).astype("int32")
    keep = np.asarray(cv.dnn.NMSBoxes(boxes.tolist(), probs.tolist(), 0.7, 0.3), int).ravel()
    # In the no-ROI constructor, 1 is big and 0/3 are small by definition. All pass check_type.
    pred = [(float(probs[j]), label(labels[j]), np.r_[lo[j], hi[j]], pts[j]) for j in keep]
    return pred, [len(ids), len(idx), len(keep), sum(a[0] > 0.8 for a in pred)]


def evaluate(tag, group, core):
    files, ldir = data_paths(group)
    net = Runner(core, tag, main=group == "mixed_armor_1440", threads=1, threshold=0.7)
    sizes = []
    rec = []
    v = []
    calls = []
    clsstat = {}
    all_objects = 0
    for p in files:
        im = cv.imread(str(p))
        h, w = im.shape[:2]
        assert h * 4 == w * 3
        y, cnt = parse(im, net)
        gt = truth(ldir / (p.stem + ".txt"), h, w)
        all_objects += len(gt)
        gt = [(label(c), b, q, z) for c, b, q, z in gt if c % 9 in (0, 1, 3)]
        matches = match(y, gt)
        for a, b, c, d in gt:
            key = ["G", "1", "other", "3"][a % 9]
            clsstat.setdefault(key, [0, 0])
            clsstat[key][0] += 1
        for score, j, e, m in matches:
            if j >= 0 and score > 0.80:
                clsstat[["G", "1", "other", "3"][gt[j][0] % 9]][1] += 1
            rec.append((score, len(sizes) + j if j >= 0 else -1, e, m))
        sizes.extend(g[-1] for g in gt)
        v.append(cnt)
        calls.append(net.jobs)
    out = dict(
        tag=tag,
        group=group,
        frames=len(files),
        all_objects=all_objects,
        objects=len(sizes),
        funnel=np.sum(v, axis=0).tolist(),
        funnel_names=["score_ge_070", "name_filter", "nms_030", "score_gt_080"],
        by_sticker_gt_tp=clsstat,
        mean_local_calls=float(np.mean(calls)),
        before_final=summarize(sizes, rec, 0.7),
        final=summarize(sizes, rec, float(np.nextafter(0.80, 1.0))),
    )
    dump(R / ("team_" + tag + "_" + group + ".json"), out)
    print(
        tag,
        group,
        out["funnel"],
        len(sizes),
        out["final"]["overall"]["tp"],
        out["final"]["precision"],
        clsstat,
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    tags = ap.parse_args().tags
    core = ov.Core()
    for tag in tags:
        for g in ["mixed_armor_1440", "mixed_armor_640"]:
            evaluate(tag, g, core)
