"""Audit the classification funnel and physical span of G, without supplying labels to inference."""
from collections import Counter

import numpy as np

from rebuild_compare.common import bounds, data_paths, dump, split_data
from rebuild_compare.evaluation.metrics import match, truth
from rebuild_compare.paths import C, R


def diagnostic():
    group = "mixed_armor_1440"
    lab, shape = split_data(group)
    files, ldir = data_paths(group)
    peak = np.load(C / (group + "_tiny_peaks.npy"))[:, :5]
    v = np.load(C / ("t_z100_" + group + "_raw.npz"))["predictions"][:, :5]
    i, j = np.where(lab[:, :, 0] >= 0)
    g = lab[i, j]
    wh = shape[i, ::-1]
    inside = (abs(peak[i, :, :2] - g[:, None, 1:3]) <= g[:, None, 3:5] / 2).all(2)
    ok = inside.any(1)
    rank = inside.argmax(1)
    p = v[i, rank]
    q = g[:, 5:].reshape(-1, 4, 2) * wh[:, None, :]
    est = p[:, 2:].reshape(-1, 4, 2)
    pa = est.min(1)
    pb = est.max(1)
    ga = q.min(1)
    gb = q.max(1)
    inter = np.maximum(np.minimum(gb, pb) - np.maximum(ga, pa), 0).prod(1)
    iou = inter / ((gb - ga).prod(1) + (pb - pa).prod(1) - inter)
    use = ok & (p[:, 0] >= 0.25) & (iou >= 0.5)
    a = p[use, 1].astype(int)
    b = g[use, 0].astype(int)
    diag = dict(
        targets=len(g),
        inside=int(ok.sum()),
        score_and_iou=len(a),
        colour_error=int((a // 9 != b // 9).sum()),
        marking_error=int((a % 9 != b % 9).sum()),
        correct=int((a == b).sum()),
    )
    print(diag)
    dims = {}
    for s in ["train", group]:
        t, hw = split_data(s)
        ii, jj = np.where((t[:, :, 0] >= 0) & (t[:, :, 0] % 9 == 0))
        q = t[ii, jj, 5:].reshape(-1, 4, 2) * hw[ii, None, ::-1]
        span = (q[:, 0] + q[:, 1] - q[:, 2] - q[:, 3]) * 0.5
        ratio = np.linalg.norm(span, axis=1) / np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
        dims[s] = dict(gt=len(ratio), ratio_p10_50_90=np.percentile(ratio, [10, 50, 90]))
    table = {}
    for tag in [
        "ov_u_ctx_k5_1",
        "ov_q_u_ctx_k5_1",
        "ov_q_u_flip_k5_1",
        "ov_q_u_shape_k5_1",
        "ov_q_u_shape_fine_g25_k5_1",
    ]:
        z = np.load(R / (tag + "_" + group + ".npz"))["detections"]
        hist = Counter()
        for k, path in enumerate(files):
            rows = z[z[:, 0] == k]
            pts = rows[:, 3:].reshape(-1, 4, 2)
            gt = truth(ldir / (path.stem + ".txt"), *shape[k])
            pr = list(zip(rows[:, 1], rows[:, 2], bounds(pts), pts))
            for one, (_, idx, err, _) in zip(pr, match(pr, gt, False)):
                if idx >= 0 and gt[idx][0] % 9 == 0:
                    hist[str(int(one[1] % 9))] += 1
        table[tag] = dict(total=sum(hist.values()), sticker=hist)
    dump(R / "classification_audit.json", dict(first_hit=diag, span=dims, marking_on_G=table))


if __name__ == "__main__":
    diagnostic()
