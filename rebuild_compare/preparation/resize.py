"""Preserve the training evaluator's float32 division and exact per-axis geometry."""
import cv2
import numpy as np


def letterbox(im, height, width, legacy=False):
    h, w = im.shape[:2]
    scale = min(width / w, height / h)
    nearest = int if legacy else round
    x, y = max(1, nearest(w * scale)), max(1, nearest(h * scale))
    left, top = (0, 0) if legacy else ((width - x) // 2, (height - y) // 2)
    canvas = np.full((height, width, 3), 0 if legacy else 114, dtype=np.uint8)
    canvas[top : top + y, left : left + x] = cv2.resize(im, (x, y))
    batch = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    batch /= 255.0
    return batch, np.array([left, top]), np.array([x / w, y / h])
