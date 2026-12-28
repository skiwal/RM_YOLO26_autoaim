"""Repository inputs and disposable outputs. Importing this module does not touch the filesystem."""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent


def path_env(name, fallback):
    return Path(os.environ.get(name) or fallback).expanduser().resolve()


SOURCE = path_env("RM_SOURCE", REPO)
ROOT = path_env("RM_WORK", PACKAGE / "work")
DATA = path_env("RM_DATA", SOURCE / "datasets" / "armor26")
NATIVE = path_env("RM_NATIVE", SOURCE / "runs" / "p34" / "native")
REFERENCE = path_env("RM_REFERENCE_DIR", SOURCE / "runs" / "p34" / "deploy")
TEAM = path_env("RM_TEAM_ASSETS", ROOT / "reference")
V5 = TEAM / "yolov5.xml"
G = path_env("RM_GRAPHS", ROOT / "graphs")
W = path_env("RM_WEIGHTS", ROOT / "weights")
R = ROOT / "results"
C = ROOT / "cache"
L = ROOT / "logs"
DEFAULT_TEACHER = SOURCE / "runs/p34/w75_e20_s0/weights/best.pt"
TEACHER = path_env("RM_TEACHER", DEFAULT_TEACHER)
ORIGINAL_SHA = "51aa706486040b0435dbe0ac4edf64c5a63299853c1a9d9c10e9500969a27ebb"


def prepare_work():
    for folder in [R, W, C, G, L, ROOT / ".cfg"]:
        folder.mkdir(parents=True, exist_ok=True)
    for key, val in {
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": str(ROOT / ".cfg"),
        "OPENVINO_TELEMETRY_DISABLED": "1",
        "MPLCONFIGDIR": str(ROOT / ".cfg/mpl"),
        "TORCH_HOME": str(ROOT / ".cfg/torch"),
    }.items():
        os.environ.setdefault(key, val)
