"""Rerank the same label-free top five. Evaluate thresholds without repeated neural inference."""
import argparse

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.common import compact, data_paths, dump, load, measure
from rebuild_compare.deployment.runtime import Runner, finish, peakmap, sig
from rebuild_compare.paths import C, R


def rows(core, tag, group):
    path = C / (tag + "_" + group + "_proposals.npz")
    if path.is_file():
        return np.load(path)["a"]
    net = Runner(core, tag, main=group != "mixed_armor_640", threshold=0.01)
    assert net.k == 5 and net.quality
    old = net.prop

    def capture(x):
        ans = old(x)
        h = sig(ans[0, 0])
        y, x = peakmap(h, 5, 0.12)
        net.scores = h[y, x]
        return ans

    net.prop = capture
    files, _ = data_paths(group)
    a = np.zeros((len(files), 5, 23), np.float32)
    for i, path_in in enumerate(files):
        im = cv.imread(str(path_in))
        h, w = im.shape[:2]
        z = net.run3(im, port=True)[0, :5]
        a[i, :, :22] = z
        a[i, :, :8] *= np.tile([w / 640, h / 480], 4)
        a[i, : net.jobs, 22] = net.scores
    np.savez_compressed(path, a=a)
    return a


def run(tag, groups):
    core = ov.Core()
    result = {}
    for g in groups:
        a = rows(core, tag, g)
        result[g] = {}
        sc = sig(a[:, :, 8])
        cid = a[:, :, 9:13].argmax(2) * 9 + a[:, :, 13:22].argmax(2)
        q = a[:, :, :8].reshape(len(a), 5, 4, 2)
        for k, gate in [
            (5, 0.12),
            (4, 0.12),
            (3, 0.12),
            (2, 0.12),
            (1, 0.12),
            (5, 0.25),
            (3, 0.25),
            (3, 0.35),
            (3, 0.50),
            (3, 0.70),
        ]:
            key = f"k{k}g{round(100*gate)}"
            keep = (a[:, :, 22] >= gate) & (np.arange(5)[None, :] < k)
            pred = [finish(s[ix], c[ix], p[ix], 0.01) for s, c, p, ix in zip(sc, cid, q, keep)]
            m = measure(g, pred)
            rep = dict(
                jobs=float(keep.sum() / len(a)),
                p95=float(np.percentile(keep.sum(1), 95)),
                p80=compact(m, "0.8"),
                p70=compact(m, "0.7"),
                p25=compact(m),
            )
            result[g][key] = rep
            if k == 5 and gate == 0.12:
                old = load(R / ("ov_" + tag + "_1_" + g + ".json"))
                assert abs(rep["p80"]["tp"] - old["0.8"]["overall"]["tp"]) <= 1
            if k in [5, 3] and gate in [0.12, 0.25, 0.7]:
                print(
                    g,
                    key,
                    round(rep["jobs"], 3),
                    rep["p80"]["tp"],
                    rep["p80"]["small"],
                    rep["p80"]["s5"],
                    flush=True,
                )
        dump(R / ("sweep_" + tag + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="q_u_shape_k5")
    p.add_argument(
        "--groups",
        nargs="+",
        default=["mixed_armor_640", "mixed_armor_1440", "val", "qdu_damo_1440"],
    )
    run(**vars(p.parse_args()))
