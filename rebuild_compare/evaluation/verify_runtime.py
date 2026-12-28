"""Cross-check real OpenVINO paths at a given threshold on the same frames. Every GT enters the denominator."""
import argparse
import time

import cv2 as cv
import numpy as np
import openvino as ov

from rebuild_compare.common import compact, data_paths, dump, measure
from rebuild_compare.deployment.runtime import Runner
from rebuild_compare.paths import R


def run(tags, groups, threshold):
    core = ov.Core()
    cv.setNumThreads(1)
    for group in groups:
        main = group != "mixed_armor_640"
        for tag in tags:
            st = time.perf_counter()
            net = Runner(core, tag, main=main, threads=1, threshold=threshold)
            pred = []
            jobs = []
            for path in data_paths(group)[0]:
                y = net(cv.imread(str(path)))
                pred.append(y)
                jobs.append(net.jobs)
            key = "ov_" + tag + "_" + str(round(100 * threshold))
            metrics = measure(group, pred, threshold, save=key)
            metrics["processing"] = dict(
                threshold=threshold,
                local_calls_per_frame=float(np.mean(jobs)),
                p95=float(np.percentile(jobs, 95)),
                max_jobs=max(jobs),
                seconds=round(time.perf_counter() - st, 2),
            )
            dump(R / (key + "_" + group + ".json"), metrics)
            print(key, group, compact(metrics, str(threshold)), metrics["processing"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["val", "mixed_armor_1440", "mixed_armor_640"])
    ap.add_argument("--threshold", type=float, default=0.25)
    run(**vars(ap.parse_args()))
