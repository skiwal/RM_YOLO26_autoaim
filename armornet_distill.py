#!/usr/bin/env python3
"""ArmorNet distillation: extract YOLO26n-pose teacher knowledge.

Two artifacts (both on the 640x640 teacher letterbox grid):
  teacher_soft.pt   - for every GT object (same order as its label rows), the
                      teacher's 36-class one2one score distribution at the
                      anchor nearest to the GT centre (softmax of logits).
  teacher_preds.pt  - teacher model.predict() detections on all train images
                      (boxes xyxy, conf, cls, keypoints xy; original image px).

Usage:
  python armornet_distill.py gen-soft
  python armornet_distill.py gen-preds
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
IMGDIR = f"{ROOT}/datasets/armor26/images/train"
LBLDIR = f"{ROOT}/datasets/armor26/labels/train"
TEACHER = f"{ROOT}/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
OUTDIR = f"{ROOT}/distill"


def _anchor_centers():
    """YOLO 8400 anchor centres at 640 input (stride 8,16,32; xy pairs)."""
    pts = []
    for stride, gs in ((8, 80), (16, 40), (32, 20)):
        yy, xx = np.mgrid[0:gs, 0:gs]
        pts.append(np.stack([(xx.reshape(-1) + 0.5) * stride, (yy.reshape(-1) + 0.5) * stride], 1))
    return np.concatenate(pts).astype(np.float32)


def gen_soft(max_images=0):
    from ultralytics import YOLO
    from armornet_data import letterbox_image

    os.makedirs(OUTDIR, exist_ok=True)
    files = sorted(os.listdir(IMGDIR))
    if max_images:
        files = files[:max_images]
    model = YOLO(TEACHER)
    mm = model.model.cuda().eval()
    centers = _anchor_centers()
    softs = []
    # also remember how often the teacher's argmax agrees with the GT class
    agree = total = 0
    t0 = time.time()
    for k, fn in enumerate(files):
        im = cv2.imread(f"{IMGDIR}/{fn}")
        h, w = im.shape[:2]
        lb = np.loadtxt(f"{LBLDIR}/{fn.rsplit('.', 1)[0]}.txt", ndmin=2)
        if lb.size == 0:
            softs.append(np.zeros((0, 36), np.float16)); continue
        im640, r, dw, dh = letterbox_image(im, 640)
        x = torch.from_numpy(im640[..., ::-1].transpose(2, 0, 1).copy()).float().unsqueeze(0).cuda() / 255
        with torch.no_grad():
            out = mm(x)
        scores = out[1]["one2one"]["scores"][0].float()  # 36,8400
        arr = np.zeros((len(lb), 36), np.float16)
        for i in range(len(lb)):
            cx = lb[i, 1] * w * r + dw
            cy = lb[i, 2] * h * r + dh
            j = int(np.argmin(((centers - np.array([cx, cy], np.float32)) ** 2).sum(1)))
            p = torch.softmax(scores[:, j], 0).cpu().numpy()
            arr[i] = p.astype(np.float16)
            agree += int(scores[:, j].argmax().item() == int(lb[i, 0]))
            total += 1
        softs.append(arr)
        if (k + 1) % 500 == 0:
            print(f"{k+1}/{len(files)} agree {agree}/{total} ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"files": files, "soft": softs, "agree": agree, "total": total}, f"{OUTDIR}/teacher_soft.pt")
    print("saved", f"{OUTDIR}/teacher_soft.pt", "agree", agree, "/", total)


def gen_preds(max_images=0, conf=0.25, iou=0.7):
    from ultralytics import YOLO
    os.makedirs(OUTDIR, exist_ok=True)
    files = sorted(os.listdir(IMGDIR))
    if max_images:
        files = files[:max_images]
    paths = [f"{IMGDIR}/{f}" for f in files]
    model = YOLO(TEACHER)
    out = {}
    n = 0
    for i, r in enumerate(model.predict(paths, imgsz=640, conf=conf, iou=iou, device=0, stream=True, verbose=False)):
        b = r.boxes.xyxy.cpu().numpy().astype(np.float32) if r.boxes is not None else np.zeros((0, 4), np.float32)
        c = r.boxes.conf.cpu().numpy().astype(np.float32) if r.boxes is not None else np.zeros(0, np.float32)
        cl = r.boxes.cls.cpu().numpy().astype(np.int64) if r.boxes is not None else np.zeros(0, np.int64)
        kp = r.keypoints.xy.cpu().numpy().astype(np.float32) if r.keypoints is not None else np.zeros((0, 4, 2), np.float32)
        out[files[i]] = {"boxes": b, "conf": c, "cls": cl, "kpts": kp}
        n += len(c)
        if (i + 1) % 500 == 0:
            print(f"{i+1}/{len(files)} preds={n}", flush=True)
    torch.save(out, f"{OUTDIR}/teacher_preds.pt")
    print("saved", f"{OUTDIR}/teacher_preds.pt", "total preds", n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen-soft", "gen-preds"])
    ap.add_argument("--max_images", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "gen-soft":
        gen_soft(a.max_images)
    else:
        gen_preds(a.max_images)
