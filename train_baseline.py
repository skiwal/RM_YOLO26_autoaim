#!/usr/bin/env python3
"""Train the YOLO26n-pose BASELINE for 2026 RoboMaster armor detection.

Design decisions (baseline is the reference for ALL later pruning experiments):
  * Architecture: YOLO26n-pose, 4 keypoints (TL, BL, BR, TR) + 36 combined
    color/sticker classes.  Keeps the corner geometry the C++ PnP solver needs.
  * Pretrained: official yolo26n-pose.pt (COCO pose transfer), NOT from scratch.
  * Train split : TAber (1264) + GKD _train (5497) = 6761 images / 11236 objects
  * Val split   : GKD _test (607 images / 1039 objects), official held-out data.
  * Augmentation: moderate geometry + HSV; horizontal flip DISABLED because it
    mirrors the digit sticker (label noise).  Mosaic + light MixUp for the
    small-object regime; mosaic closed for the last 15 epochs.
  * Optimizer   : AdamW + cosine LR, 150 epochs, early stopping patience 50,
    effective batch 64 (nbs=64).  Deterministic seed for fair pruning studies.

Usage:
    /tmp/yolo26env/bin/python train_baseline.py            # full 150 epochs
    /tmp/yolo26env/bin/python train_baseline.py --epochs 1 --name smoke
"""
import argparse
import json
import os
import time

from ultralytics import YOLO

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA = f"{ROOT}/datasets/armor26/data.yaml"
PRETRAINED = f"{ROOT}/yolo26n-pose.pt"
PROJECT = f"{ROOT}/experiments"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="b01_yolo26n_pose_baseline")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    os.makedirs(PROJECT, exist_ok=True)
    cfg = dict(
        data=DATA,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        device=0,
        workers=8,
        # optimizer / schedule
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
        # loss gains (pose defaults)
        pose=12.0,
        kobj=1.0,
        dfl=1.5,
        # augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=1.0,
        perspective=0.0005,
        fliplr=0.0,          # never mirror a digit
        flipud=0.0,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.0,
        erasing=0.0,
        close_mosaic=15,
        # reproducibility / validation / saving
        seed=0,
        deterministic=True,
        val=True,
        plots=True,
        save=True,
        save_period=0,
        project=PROJECT,
        name=args.name,
        exist_ok=False,
        verbose=True,
    )

    t0 = time.time()
    if args.resume:
        model = YOLO(args.resume)
        cfg.pop("exist_ok")
        cfg["exist_ok"] = True
        model.train(resume=True, **cfg)
    else:
        model = YOLO(PRETRAINED)
        model.train(**cfg)

    # Final standalone validation on the held-out GKD test split
    metrics = model.val(data=DATA, imgsz=640, device=0, split="val", batch=args.batch, plots=True)

    run_dir = f"{PROJECT}/{args.name}"
    with open(f"{run_dir}/experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "pose_map50": float(metrics.pose.map50),
        "pose_map50_95": float(metrics.pose.map),
        "best_pt": f"{run_dir}/weights/best.pt",
        "last_pt": f"{run_dir}/weights/last.pt",
    }
    with open(f"{run_dir}/experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== BASELINE TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
