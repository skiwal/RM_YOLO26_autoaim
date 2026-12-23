"""Dataset for ArmorNet: load armor26 YOLO-pose labels -> center-based targets."""
import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
DATA_ROOT = f"{ROOT}/datasets/armor26"
IMGSZ = 320
STRIDE = 8

# 36 class names: "COLOR_STICKER", COLOR in B,R,N,P ; STICKER in G,1,2,3,4,5,O,Bs,Bb
STICKERS = ["G", "1", "2", "3", "4", "5", "O", "Bs", "Bb"]
COLORS = ["B", "R", "N", "P"]
NAMES = [f"{c}_{s}" for c in COLORS for s in STICKERS]

FACTION_MAP = {"B": 0, "R": 1, "N": 2, "P": 2}  # N/P merged into "other" faction (3-way task)
TYPE_MAP = {s: i for i, s in enumerate(STICKERS)}


def class_to_faction_type(cls):
    """36-class index -> (faction 0..3 / merged 0..2, type 0..8)."""
    ci, si = divmod(int(cls), 9)
    name = COLORS[ci] + "_" + STICKERS[si]
    fac = FACTION_MAP[COLORS[ci]]
    return fac, si


def letterbox_image(im, size=IMGSZ):
    """Resize with aspect ratio preserved + centre padding. return img, (r, pw, ph)."""
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    dw, dh = (size - nw) // 2, (size - nh) // 2
    out[dh:dh + nh, dw:dw + nw] = resized
    return out, r, dw, dh


class ArmorDataset(Dataset):
    """Returns (img float CxSxS, objects tensor N x 14: cx,cy,w,h,kx1..ky4,fac,typ)."""

    def __init__(self, split="train", imgsz=IMGSZ, augment=False, seed=0):
        self.imgsz = imgsz
        self.augment = augment
        self.files = sorted(glob.glob(f"{DATA_ROOT}/images/{split}/*"))
        self.labs = [f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt" for f in self.files]
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.files)

    def _load_label(self, path):
        rows = []
        with open(path) as f:
            for line in f:
                v = line.strip().split()
                if len(v) != 13:
                    continue
                rows.append([float(x) for x in v])
        return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 13), np.float32)

    def _augment(self, im, pts):
        """random scale / shift / rotation / HSV. pts = pixel coords (N,4,2)."""
        h, w = im.shape[:2]
        ang = self.rng.uniform(-8, 8)
        sc = self.rng.uniform(0.85, 1.25)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[0, 2] += self.rng.uniform(-0.04, 0.04) * w
        M[1, 2] += self.rng.uniform(-0.04, 0.04) * h
        im = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        # transform points
        pts2 = pts @ M[:, :2].T + M[:, 2]
        # colour jitter (HSV)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + self.rng.uniform(-8, 8)) % 180
        hsv[..., 1] *= self.rng.uniform(0.7, 1.3)
        hsv[..., 2] *= self.rng.uniform(0.7, 1.3)
        im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        return im, pts2

    def __getitem__(self, idx):
        im = cv2.imread(self.files[idx])
        h, w = im.shape[:2]
        lab = self._load_label(self.labs[idx])
        objs = []
        if len(lab):
            cls = lab[:, 0].astype(int)
            cx, cy, bw, bh = lab[:, 1] * w, lab[:, 2] * h, lab[:, 3] * w, lab[:, 4] * h
            kpts = lab[:, 5:13].reshape(-1, 4, 2).copy()
            kpts[..., 0] *= w
            kpts[..., 1] *= h
            if self.augment:
                im, kpts = self._augment(im, kpts.reshape(-1, 2))
                kpts = kpts.reshape(len(lab), 4, 2)
        # letterbox (always, also for images whose label file is empty)
        im, r, dw, dh = letterbox_image(im, self.imgsz)
        if len(lab):
            cx2 = cx * r + dw
            cy2 = cy * r + dh
            bw2 = bw * r
            bh2 = bh * r
            kpts2 = kpts * r + np.array([dw, dh], dtype=np.float32)
            for i in range(len(lab)):
                if not (0 <= cx2[i] < self.imgsz and 0 <= cy2[i] < self.imgsz):
                    continue
                fac, typ = class_to_faction_type(cls[i])
                objs.append(np.concatenate([[cx2[i], cy2[i], bw2[i], bh2[i]],
                                            kpts2[i].reshape(-1), [fac, typ]]))
        objs = np.array(objs, dtype=np.float32) if objs else np.zeros((0, 14), np.float32)
        img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        return img, torch.from_numpy(objs)


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch])
    objs = [b[1] for b in batch]
    return imgs, objs
