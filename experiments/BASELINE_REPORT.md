# YOLO26n Baseline Experiment — b01_yolo26n_pose_baseline

Date: 2026-12-17 (Asia/Shanghai). GPU: RTX 2080 Ti 22 GB. Code: `/tmp/yolo26env`, ultralytics 8.4.243, torch 2.15.0+cu132.

## Purpose
Best-practice baseline for the 2026 RoboMaster armor板的视觉识别; this is the **reference point for later pruning / model-removal experiments**, not a parallel strategy comparison.

## Data
- Train: TAber (`data/yolo_四点格式/*`) + GKD `_train` → 6761 images / 11236 objects.
- Val: GKD `_test` (official held-out split) → 607 images / 1039 objects.
- Converted to `datasets/armor26/` (YOLO26 pose format, 13 columns: `cls cx cy w h k1x k1y k2x k2y k3x k3y k4x k4y`, normalized keypoints TL/BL/BR/TR).
- 36 classes = 4 colors (B, R, N, P) × 9 sticker types (G, 1, 2, 3, 4, 5, O, Bs, Bb). `kpt_shape=[4,2]`, `flip_idx=[3,2,1,0]`.

## Training configuration (`train_baseline.py`)
- Model: `yolo26n-pose.pt` (official COCO pose pretrained), imgsz 640, 150 epochs, batch 32, effective batch 64 (`nbs=64`).
- Optimizer AdamW, lr0 0.001 → lrf 0.01, cosine LR, warmup 3 epochs, momentum 0.937, weight_decay 0.0005.
- Loss gains: pose 12.0, kobj 1.0, dfl 1.5.
- Augmentation: HSV (0.015/0.7/0.4), degrees 10, translate 0.1, scale 0.5, shear 1.0, perspective 0.0005, mosaic 1.0 (closed last 15 epochs), mixup 0.1. **fliplr=0** (mirrors sticker digits → label noise).
- seed=0, deterministic=True, val/plots/save on.
- Wall time 4269.4 s (~71 min).

## Results (final standalone validation on `best.pt`)

| Metric | Value |
|---|---|
| Box mAP50 | 0.7973 |
| Box mAP50-95 | 0.6647 |
| Pose mAP50 | 0.7977 |
| Pose mAP50-95 | 0.7923 |

## Efficiency (imgsz 640, batch 1)

| Metric | Value |
|---|---|
| Parameters (unfused / fused) | 2,716,488 / 2,453,784 |
| GFLOPs (unfused / fused) | 6.466 / 5.6 |
| `.pt` size | 5.62 MB |
| ONNX size (opset 17, simplified) | 9.747 MB |
| PyTorch GPU forward (mean / median / p95) | 3.740 / 3.711 / 3.784 ms |
| PyTorch GPU forward FPS | 267.4 |
| End-to-end `predict()` mean | 3.387 ms (295.3 FPS) |
| ONNX Runtime CPU mean | 9.171 ms (109.0 FPS) |

## Artifacts
- `experiments/b01_yolo26n_pose_baseline/weights/best.pt` / `last.pt` / `best.onnx`
- `experiments/b01_yolo26n_pose_baseline/experiment_config.json` (full training config)
- `experiments/b01_yolo26n_pose_baseline/experiment_summary.json` (metrics + elapsed time)
- `experiments/b01_yolo26n_pose_baseline/results.csv` (per-epoch curves)
- `experiments/results.csv` (cross-experiment benchmark ledger; `benchmark.py` appends one row per experiment)
- `training_baseline.log` (full training log)

## Reproduction
```
cd /home/ubuntu/code/RM_YOLO26_autoaim
/tmp/yolo26env/bin/python train_baseline.py
/tmp/yolo26env/bin/python benchmark.py \
  --weights experiments/b01_yolo26n_pose_baseline/weights/best.pt \
  --exp-id b01_yolo26n_pose_baseline --notes "baseline, 150 epochs"
```
