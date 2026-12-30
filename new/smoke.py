"""End-to-end CPU checks on original synthetic frames. No camera or external data."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import openvino as ov

from .assets import MODELS, verify
from .detector import Profile, PROFILES


def fixture():
    image = np.full((480, 640, 3), 15, np.uint8)
    for x in (284, 356):
        for width, color in ((11, (0, 0, 85)), (7, (0, 0, 255)), (4, (200, 200, 255))):
            cv.line(image, (x, 225), (x, 255), color, width)
    cv.putText(image, "2", (305, 256), cv.FONT_HERSHEY_SIMPLEX, 1.5, (225,) * 3, 4, cv.LINE_AA)
    return cv.GaussianBlur(image, (5, 5), 1)


def frames():
    image = fixture()
    tiny = np.full_like(image, 15)
    tiny[234:246, 310:326] = cv.resize(
        image[204:276, 270:370], (16, 12), interpolation=cv.INTER_AREA
    )
    return {
        "main/red2": cv.resize(image, (1440, 1080)),
        "omni/red2": image,
        "omni/tiny": tiny,
        "omni/empty": np.zeros_like(image),
    }


def check_target(output, scale):
    detections = output["detections"]
    if len(detections) != 1 or detections[0]["class_id"] != 11 or output["retry_at_448"]:
        raise RuntimeError(f"Expected one red 2 at the first pass. Got {output}")
    corners = np.array(detections[0]["corners"]) / scale
    expected = np.array([[284, 222], [284, 258], [356, 258], [356, 222]])
    if not np.allclose(corners, expected, atol=9, rtol=0):
        raise RuntimeError(f"Unexpected corner order or coordinates: {output}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m new smoke", description=__doc__)
    ap.add_argument("--models", type=Path, default=MODELS)
    ap.add_argument("--save", type=Path, help="save synthetic main/ and omni/ inputs here")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="also require the tiny fixture to match the reference decision",
    )
    a = ap.parse_args(argv)
    verify(a.models)
    cv.setNumThreads(1)
    core = ov.Core()
    ims = frames()
    if a.save:
        for name, im in ims.items():
            path = a.save / (name + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(cv.imencode(".png", im)[1].tobytes())
    report = dict(
        cpu=core.get_property("CPU", "FULL_DEVICE_NAME"),
        openvino=ov.__version__,
        opencv=cv.__version__,
        numpy=np.__version__,
        scores={},
    )
    for profile in PROFILES:
        net = Profile(core, profile, a.models)
        is_main = profile in ("main", "slim")
        image = ims["main/red2" if is_main else "omni/red2"]
        output = net.infer(image)
        check_target(output, 2.25 if is_main else 1.0)
        report["scores"][profile] = output["detections"][0]["score"]
        if profile == "retry":
            blank = net.infer(ims["omni/empty"])
            if not blank["retry_at_448"] or blank["detections"]:
                raise RuntimeError(f"Invalid retry on empty input: {blank}")
            report["blank_retried"] = True
            tiny = net.infer(ims["omni/tiny"])
            report["tiny_recovered"] = tiny["retry_at_448"] and [
                d["class_id"] for d in tiny["detections"]
            ] == [11]
            if a.strict and not report["tiny_recovered"]:
                raise RuntimeError(f"Tiny reference case differed: {tiny}")
            check_target(net.infer(image), 1.0)
    print(json.dumps(dict(status="ok", **report), indent=2))
