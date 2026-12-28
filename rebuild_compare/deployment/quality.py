"""Fit a 15-variable reliability readout from train candidates only.
No label, filename, sequence or class index is an input at deployment."""
from pathlib import Path

import numpy as np


def components(tile, side, cx, cy, prob, q, vals):
    # All four corners in units of the crop side. Simple shape and appearance evidence.
    p = (q - np.array([cx, cy], np.float32)) / float(side)
    a, b, c, d = p
    dx, dy = (d - a + c - b) * 0.5, (b - a + c - d) * 0.5
    avg = (a + b + c + d) * 0.25

    def l2(v):
        return float(np.sqrt(max(1e-10, v[0] * v[0] + v[1] * v[1])))

    ht = l2(dy)
    wd = l2(dx)
    r = l2(b - a)
    s = l2(c - d)
    width1 = l2(d - a)
    width2 = l2(c - b)
    f, t = vals[:4], vals[4:]
    f = np.sort(f)
    t = np.sort(t)
    col = float(f[-1] - f[-2])
    num = float(t[-1] - t[-2])
    dxerr = abs(float(dy[0]) / ht)
    dyerr = abs(float(dx[1]) / wd)
    # Brightness of predicted bars vs their neighbouring background.
    uv = np.clip(np.rint(((p + 0.5) * 64)), 1, 62).astype("int32")
    roi = tile[uv[:, 1], uv[:, 0]]
    inten = float(roi.max(-1).mean()) / 255.0
    return [
        min(1.0, max(0.0, float(prob))),
        min(col / 12, 1.0),
        min(num / 12, 1.0),
        min(abs(float(avg[0])), 0.5),
        min(abs(float(avg[1])), 0.5),
        min(abs(np.log((wd + 1e-4) / 0.60)), 3),
        min(abs(np.log((ht + 1e-4) / 0.28)), 3),
        min(abs(np.log((r + 0.0001) / (s + 0.0001))), 2),
        min(abs(np.log((width1 + 0.0001) / (width2 + 0.0001))), 2),
        dxerr,
        dyerr,
        float(dx[0] < 0 or dy[1] < 0),
        min(abs(float(np.dot(dx, dy)) / (ht * wd)), 1.0),
        inten,
        min(1.0, float(tile.std()) / 80),
    ]


class Quality:
    def __init__(self, root):
        t = np.load(Path(root) / "quality.npz")
        self.w = t["w"]
        self.b = float(t["b"])

    def __call__(self, *args):
        x = np.asarray(components(*args))
        return float(1.0 / (1.0 + np.exp(-np.clip(x @ self.w + self.b, -24.0, 24.0))))
