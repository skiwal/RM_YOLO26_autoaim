"""Validate adapters on original camera-sized frames exclusively. Does not write source/weights."""
import argparse

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.common import data_paths, dump
from rebuild_compare.deployment.runtime import Runner, finish, sig
from rebuild_compare.paths import R


def run(tags):
    core = ov.Core()
    tests = {}
    for tag in tags:
        seen = 0
        err = []
        for g in ("mixed_armor_1440", "mixed_armor_640"):
            files, _ = data_paths(g)
            net = Runner(core, tag, g.endswith("1440"), threshold=0.25)
            for j in np.linspace(0, len(files) - 1, 19, dtype=int):
                image = cv.imread(str(files[j]))
                h, w = image.shape[:2]
                val = net(image)
                raw = net.as22(image)
                assert raw.shape == (1, 25200, 22) and np.isfinite(raw).all()
                v = raw[0]
                assert (v[net.jobs :, 8] == -80.0).all()
                q = v[:, :8].reshape(-1, 4, 2)
                ref = finish(
                    sig(v[:, 8]),
                    v[:, 9:13].argmax(1) * 9 + v[:, 13:].argmax(1),
                    q,
                    0.25,
                    0,
                    np.array([640 / w, 480 / h]),
                )
                assert len(val) == len(ref), (tag, g, j)
                for a, b in zip(val, ref):
                    assert a[1] == b[1] and abs(a[0] - b[0]) < 1.5e-6
                    err.append(float(np.abs(a[-1] - b[-1]).max()))
                seen += 1
        assert err and max(err) < 0.001
        tests[tag] = dict(frames=seen, detections=len(err), max_px=max(err))
        print(tag, tests[tag])
    dump(R / "ports.json", tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    run(p.parse_args().tags)
