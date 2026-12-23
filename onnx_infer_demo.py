#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RM_Vision_2027/assets 中的模型加载与离线图像推理演示
=====================================================

资产清单（先说清楚，避免找错模型）：
  * yolov5.xml  + yolov5.bin   -> 真正的 YOLOv5 装甲板检测器（OpenVINO IR 格式，不是 ONNX）
                                  输入 [1,3,640,640] float32 NCHW
                                  输出 [1,25200,22]，22 = 4个角点(8) + 置信度(1) + 颜色(4) + 类别(9)
  * best2-sim.onnx             -> Ultralytics YOLOv8n-pose，训练在 my_buff.yaml（风车/能量机关）
                                  输入 [1,3,640,640]，输出 [1,15,8400]
                                  (4框 + 1置信度 + 5关键点*2 = 15)
  * tiny_resnet.onnx           -> 数字分类器，输入 [batch,1,32,32]，输出 [batch,9]
  * yolov8.xml / yolo11.xml    -> 另外两个 YOLO 检测器的 OpenVINO IR

本脚本做三件事：
  1) 用 onnxruntime 加载 best2-sim.onnx 并推理几张图像（真正的 ONNX 权重推理）
  2) 用 onnxruntime 加载 tiny_resnet.onnx 做一次分类推理演示
  3) 用 OpenVINO Python 加载 yolov5.xml（真正的 YOLOv5），按 C++ YOLOV5::detect 完全一致的
     预处理/后处理逻辑推理几张装甲板图像，并画出角点框

依赖（已安装在 /tmp/onnxenv 虚拟环境）：
  /tmp/onnxenv/bin/pip install onnx onnxruntime openvino opencv-python-headless numpy

运行：
  /tmp/onnxenv/bin/python onnx_infer_demo.py
结果图片保存在 ./inference_output/
"""

import os
import sys

import cv2
import numpy as np

ASSETS = "/home/ubuntu/code/RM_Vision_2027/assets"
DATA = "/home/ubuntu/code/RM_YOLO26_autoaim/data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_output")
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------
# 通用预处理：保持长宽比缩放到 640x640，黑边填充（与 C++ YOLOV5::detect 一致）
# ----------------------------------------------------------------------------
def letterbox(bgr, size=640, color=(0, 0, 0)):
    h, w = bgr.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


def bgr_to_nchw_float(bgr):
    """BGR -> RGB -> float32 [0,1] -> NCHW [1,3,H,W]，与 C++ OpenVINO 预处理一致"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x[None, ...])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------
# 1) ONNX 推理：best2-sim.onnx (YOLOv8n-pose, 能量机关)
# ----------------------------------------------------------------------------
def run_onnx_pose(session, img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("  [skip] cannot read", img_path)
        return
    canvas, scale = letterbox(img, 640)
    x = bgr_to_nchw_float(canvas)
    outputs = session.run(None, {session.get_inputs()[0].name: x})
    pred = outputs[0]                       # [1, 15, 8400]
    print(f"  ONNX output shape: {pred.shape}")

    # YOLOv8-pose 解码：4 box(cx,cy,w,h) + 1 conf + 5*2 keypoints
    p = pred[0].T                           # [8400, 15]
    conf = p[:, 4]
    keep = np.where(conf > 0.25)[0]
    vis = img.copy()
    boxes, kpts = [], []
    for i in keep:
        row = p[i]
        cx, cy, bw, bh = row[:4]
        x1, y1 = (cx - bw / 2) / scale, (cy - bh / 2) / scale
        x2, y2 = (cx + bw / 2) / scale, (cy + bh / 2) / scale
        boxes.append([float(x1), float(y1), float(x2), float(y2), float(conf[i])])
        pts = (row[5:15].reshape(5, 2) / scale).astype(int)
        kpts.append(pts.tolist())
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        for px, py in pts:
            cv2.circle(vis, (int(px), int(py)), 3, (0, 0, 255), -1)
    # 简单 NMS
    if boxes:
        idx = cv2.dnn.NMSBoxes([b[:4] for b in boxes], [b[4] for b in boxes], 0.25, 0.45)
        idx = np.array(idx).flatten()
        print(f"  detected {len(idx)} pose box(es), conf: "
              f"{[round(boxes[i][4], 3) for i in idx[:5]]}")
    else:
        print("  detected 0 pose boxes (这张图可能没有能量机关，属正常)")
    cv2.imwrite(os.path.join(OUT, "onnx_pose_" + os.path.basename(img_path)), vis)


# ----------------------------------------------------------------------------
# 2) ONNX 推理：tiny_resnet.onnx (32x32 灰度数字分类)
# ----------------------------------------------------------------------------
def run_onnx_classifier(session, img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("  [skip] cannot read", img_path)
        return
    crop = cv2.resize(img, (32, 32))
    x = crop.astype(np.float32)[None, None, :, :] / 255.0
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    cls = int(np.argmax(out))
    print(f"  classifier output: {np.round(out,3).tolist()} -> class {cls}, "
          f"score {float(out[cls]):.3f}")


# ----------------------------------------------------------------------------
# 3) YOLOv5 推理：yolov5.xml (OpenVINO IR)，复刻 C++ YOLOV5 的解析逻辑
# ----------------------------------------------------------------------------
def run_yolov5_ir(compiled, img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("  [skip] cannot read", img_path)
        return
    canvas, scale = letterbox(img, 640)
    x = bgr_to_nchw_float(canvas)

    out = compiled(x)[compiled.output(0)]     # [1, 25200, 22]
    p = out[0]
    print(f"  YOLOv5 output shape: {p.shape}")

    CLASS_KEEP = {0, 1, 3}                    # C++ 源码：只保留 0/1/3 类
    SCORE_TH, NMS_TH = 0.7, 0.3
    boxes, confs, keypoints = [], [], []
    for r in p:
        score = sigmoid(float(r[8]))
        if score < SCORE_TH:
            continue
        color_id = int(np.argmax(r[9:13]))
        class_id = int(np.argmax(r[13:22]))
        if class_id not in CLASS_KEEP:
            continue
        # 与 C++ 相同的四点顺序：0,1 / 6,7 / 4,5 / 2,3
        pts = np.array([[r[0], r[1]], [r[6], r[7]],
                        [r[4], r[5]], [r[2], r[3]]], dtype=np.float32) / scale
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        boxes.append([float(x1), float(y1), float(x2), float(y2)])
        confs.append(score)
        keypoints.append(pts)

    vis = img.copy()
    if boxes:
        idx = cv2.dnn.NMSBoxes(boxes, confs, SCORE_TH, NMS_TH)
        idx = np.array(idx).flatten()
        for i in idx:
            pts = keypoints[i].astype(int)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
            cv2.putText(vis, f"conf {confs[i]:.2f}",
                        (int(pts[0][0]), int(pts[0][1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        print(f"  kept {len(idx)} armor(s) after score/NMS filter "
              f"(conf: {[round(confs[i],3) for i in idx[:6]]})")
    else:
        print("  kept 0 armors (置信度阈值 0.7 较严格，属正常)")
    cv2.imwrite(os.path.join(OUT, "yolov5_" + os.path.basename(img_path)), vis)


def main():
    import onnxruntime as ort
    import openvino as ov

    providers = ["CPUExecutionProvider"]
    print("=" * 70)
    print("STEP 1  加载 ONNX 权重: assets/best2-sim.onnx (YOLOv8n-pose)")
    print("=" * 70)
    sess_pose = ort.InferenceSession(os.path.join(ASSETS, "best2-sim.onnx"), providers=providers)
    print("  inputs :", [(i.name, i.shape) for i in sess_pose.get_inputs()])
    print("  outputs:", [(o.name, o.shape) for o in sess_pose.get_outputs()])
    for f in ["standard_fanblade.jpg"]:
        print("  image:", f)
        run_onnx_pose(sess_pose, os.path.join(ASSETS, f))

    print("=" * 70)
    print("STEP 2  加载 ONNX 权重: assets/tiny_resnet.onnx (数字分类器)")
    print("=" * 70)
    sess_cls = ort.InferenceSession(os.path.join(ASSETS, "tiny_resnet.onnx"), providers=providers)
    print("  inputs :", [(i.name, i.shape) for i in sess_cls.get_inputs()])
    print("  outputs:", [(o.name, o.shape) for o in sess_cls.get_outputs()])
    for f in ["0001.jpg", "0002.jpg"]:
        print("  image:", f)
        run_onnx_classifier(sess_cls, os.path.join(DATA, "GKD_FivePoint/_train/images", f))

    print("=" * 70)
    print("STEP 3  加载 YOLOv5: assets/yolov5.xml (OpenVINO IR) 并推理装甲板图像")
    print("=" * 70)
    core = ov.Core()
    model = core.read_model(os.path.join(ASSETS, "yolov5.xml"))
    compiled = core.compile_model(model, "CPU")
    print("  inputs :", [(i.get_any_name(), i.shape) for i in model.inputs])
    print("  outputs:", [(o.get_any_name(), o.shape) for o in model.outputs])
    sample_dir = os.path.join(DATA, "GKD_FivePoint/_train/images")
    for f in ["0001.jpg", "0002.jpg", "0003.jpg"]:
        print("  image:", f)
        run_yolov5_ir(compiled, os.path.join(sample_dir, f))

    print("=" * 70)
    print("完成。可视化结果保存在:", OUT)
    print("目录内容:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
