#!/usr/bin/env python3
"""Width-pruned YOLO26n-pose variant (width_multiple scaled down).

This is a structured "remove part of the model" optimization: shrink every
convolution channel count by a width factor, keep the C3k2/C2PSA topology and
the detection head structure (nc=36, kpt_shape=(4,2)). Train from scratch on
the same armor26 dataset and benchmark vs the full-width baseline.

Usage:
  /tmp/yolo26env/bin/python prune_width.py --width-factor 0.75 --exp-id p_w75
"""
import argparse
import copy
import json
import os
import time

import yaml

from ultralytics import YOLO

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26/data.yaml"
PROJECT = f"{ROOT}/experiments"
BASE_W = f"{ROOT}/experiments/b01_yolo26n_pose_baseline/weights/best.pt"


def build_scaled_yaml(width_factor):
    """Return a model yaml dict with the 'n' width scale multiplied by factor."""
    base = YOLO(BASE_W).model.yaml
    y = copy.deepcopy(base)
    scale = list(y["scales"]["n"])  # [depth, width, max_channels]
    scale[1] = round(scale[1] * width_factor, 6)
    y["scales"]["n"] = scale
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-factor", type=float, default=0.75)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--exp-id", default="p_w75")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    y = build_scaled_yaml(args.width_factor)
    print("scaled 'n' scale:", y["scales"]["n"], "nc:", y["nc"], "kpt:", y["kpt_shape"], flush=True)

    # Write scaled yaml to a temp file, then build the model from it.
    yml_path = f"{ROOT}/yolo26n-pose_w{int(args.width_factor*100)}.yaml"
    with open(yml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(y, f, sort_keys=False, allow_unicode=True)
    model = YOLO(yml_path)

    cfg = dict(
        data=DATA,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,
        workers=8,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        nbs=64,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        degrees=5.0, translate=0.05, scale=0.35, shear=2.0,
        flipud=0.0, fliplr=0.0,  # keep flip off (digit-sticker label noise)
        mosaic=1.0, mixup=0.05,
        copy_paste=0.0,
        close_mosaic=15,
        patience=50,
        seed=0,
        deterministic=True,
        project=PROJECT,
        name=args.exp_id,
        exist_ok=True,
        verbose=False,
    )
    t0 = time.time()
    model.train(**cfg)
    elapsed = time.time() - t0

    # Validate
    val = model.val(data=DATA, imgsz=args.imgsz, device=0, verbose=False)
    summary = {
        "exp_id": args.exp_id,
        "type": "width_pruning",
        "width_factor": args.width_factor,
        "scale_n": y["scales"]["n"],
        "elapsed_sec": round(elapsed, 1),
        "map50": float(val.box.map50),
        "map50_95": float(val.box.map),
        "pose_map50": float(val.pose.map50) if hasattr(val, "pose") else None,
        "pose_map50_95": float(val.pose.map) if hasattr(val, "pose") else None,
        "best_pt": f"{PROJECT}/{args.exp_id}/weights/best.pt",
        "last_pt": f"{PROJECT}/{args.exp_id}/weights/last.pt",
    }
    os.makedirs(f"{PROJECT}/{args.exp_id}", exist_ok=True)
    with open(f"{PROJECT}/{args.exp_id}/experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("summary:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
