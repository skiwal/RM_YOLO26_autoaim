"""Share one dense-pass and one decode to compare two interventions on identical, unlabelled inputs."""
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
    for tag in tags:
        for group in groups:
            st = time.perf_counter()
            net = Runner(core, "ref_" + tag, main=group != "mixed_armor_640", threshold=threshold)
            pred = [[], [], []]
            jobs = []
            for path in data_paths(group)[0]:
                x = cv.imread(str(path))
                p = net.dense(x)
                pred[0].append(p[:5])
                for j in [1, 2]:
                    net.refine = j == 2
                    pred[j].append(net.second(x, p))
                jobs.append(net.jobs)
            for mode, y in zip(["base", "aux", "ref"], pred):
                key = "ab_" + mode + "_" + tag
                metrics = measure(group, y, threshold, save=key)
                metrics["processing"] = dict(
                    threshold=threshold,
                    local_calls_per_frame=float(np.mean(jobs)),
                    p95=float(np.percentile(jobs, 95)),
                    max_jobs=max(jobs),
                )
                dump(R / (key + "_" + group + ".json"), metrics)
                print(key, group, compact(metrics, "0.25"), flush=True)
            print("shared seconds", round(time.perf_counter() - st, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["a_5", "b_fixed", "d"])
    ap.add_argument("--groups", nargs="+", default=["val", "mixed_armor_1440", "mixed_armor_640"])
    ap.add_argument("--threshold", type=float, default=0.25)
    run(**vars(ap.parse_args()))
