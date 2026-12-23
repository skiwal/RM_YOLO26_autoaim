"""Parameterised ProposalNet experiments: resolution and data augmentation.

Reuses the baseline `armor_proposal_model.py` definitions, but fixes the
device (CPU now; cuda unavailable) and supports changing IMG/OUT globally.
Run from the repo root with /tmp/yolo26env/bin/python.
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import armor_proposal_model as M

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
PM = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/armor_proposal"


def set_scale(img, outdir):
    """Point M's module-level geometry at one resolution + one output dir."""
    M.IMG = img
    M.OUT = img // 4
    M.PROP_DIR = outdir


def build_cache(img, outdir):
    set_scale(img, outdir)
    os.makedirs(outdir, exist_ok=True)
    for split in ("train", "val"):
        path = f"{outdir}/proposal_imgs_{split}.npy"
        if os.path.exists(path):
            print("exists", path, flush=True)
            continue
        files = sorted(__import__("glob").glob(f"{M.DATA}/images/{split}/*"))
        arr = np.empty((len(files), 4, img, img), np.uint8)
        for i, f in enumerate(files):
            im = cv2.imread(f)
            small = cv2.resize(im, (img, img), interpolation=cv2.INTER_AREA)
            e = M.colour_energy(im)
            e = cv2.resize(e, (img, img), interpolation=cv2.INTER_AREA)
            arr[i, :3] = small.transpose(2, 0, 1)
            arr[i, 3] = np.clip(e / 128.0 * 255.0, 0, 255).astype(np.uint8)
        np.save(path, arr)
        print(split, len(files), arr.shape, flush=True)


class AugProposalDataset(M.ProposalDataset):
    """ProposalDataset + random geometric/photometric augmentation, 128 only."""

    def __init__(self, split="train", seed=0):
        super().__init__(split)
        self.rng = np.random.RandomState(seed)
        self.NO_GEOM = os.environ.get("AUG_NO_GEOM", "0") == "1"
        self.NO_PHOTO = os.environ.get("AUG_NO_PHOTO", "0") == "1"

    def _aug(self, arr):
        r = self.rng
        arr = arr.astype(np.float32)  # 4,H,W
        sx = 1.0
        sy = 1.0
        dx = 0.0
        dy = 0.0
        do_geom = not self.NO_GEOM
        flipx = do_geom and r.rand() < 0.5
        flipy = do_geom and r.rand() < 0.25
        if do_geom and r.rand() < 0.8:
            sx = sy = float(r.uniform(0.75, 1.25))
            dx = float(r.uniform(-0.08, 0.08))
            dy = float(r.uniform(-0.08, 0.08))
        if flipx:
            arr = arr[:, :, ::-1].copy()
        if flipy:
            arr = arr[:, ::-1, :].copy()
        if (sx != 1.0) or dx != 0.0 or dy != 0.0:
            mat = np.float32([[sx, 0, (1 - sx) * M.IMG / 2 + dx * M.IMG],
                               [0, sy, (1 - sy) * M.IMG / 2 + dy * M.IMG]])
            a = arr.transpose(1, 2, 0).copy()
            a = cv2.warpAffine(a, mat, (M.IMG, M.IMG), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            arr = a.transpose(2, 0, 1)
        if not self.NO_PHOTO:
            if r.rand() < 0.7:
                arr[:3] = arr[:3] * float(r.uniform(0.7, 1.3)) + float(r.uniform(-20, 20))
            if r.rand() < 0.3:
                arr[:3] += r.normal(0, 3.0, arr[:3].shape).astype(np.float32)
            arr = np.clip(arr, 0, 255)
        return arr

    @staticmethod
    def _warp_xy(x, y, flipx, flipy, sx, sy, dx, dy):
        # Must match _aug's sequence: flip -> affine around centre.
        # We reverse-apply: the affine is applied to already flipped coords.
        if flipx:
            x = 1.0 - x
        if flipy:
            y = 1.0 - y
        return (x - 0.5) * sx + 0.5 + dx, (y - 0.5) * sy + 0.5 + dy

    def __getitem__(self, i):
        f = self.files[i]
        arr = np.asarray(self.arr[i]).astype(np.float32) / 255.0
        # Re-derive the exact same random choices as in _aug by replaying via a
        # state-seeded deterministic sequence is hard here; instead use a small
        # object and record choices inside a dedicated instance copy.
        # We simply re-seed from (seed, i) for reproducibility.
        st = np.random.RandomState((self.rng.randint(0, 1 << 30) + i) & 0x7fffffff)
        # Draw same sequence as _aug
        flipx = (not self.NO_GEOM) and st.rand() < 0.5
        flipy = (not self.NO_GEOM) and st.rand() < 0.25
        do_scale = (not self.NO_GEOM) and st.rand() < 0.8
        sx = sy = 1.0; dx = dy = 0.0
        if do_scale:
            sx = sy = float(st.uniform(0.75, 1.25)); dx = float(st.uniform(-0.08, 0.08)); dy = float(st.uniform(-0.08, 0.08))
        arr = arr.astype(np.float32)
        if flipx: arr = arr[:, :, ::-1].copy()
        if flipy: arr = arr[:, ::-1, :].copy()
        if (sx != 1.0) or dx != 0.0 or dy != 0.0:
            mat = np.float32([[sx, 0, (1 - sx) * M.IMG / 2 + dx * M.IMG], [0, sy, (1 - sy) * M.IMG / 2 + dy * M.IMG]])
            a = arr.transpose(1, 2, 0).copy()
            a = cv2.warpAffine(a, mat, (M.IMG, M.IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            arr = a.transpose(2, 0, 1)
        if not self.NO_PHOTO:
            if st.rand() < 0.7: arr[:3] = arr[:3] * float(st.uniform(0.7, 1.3)) + float(st.uniform(-20, 20))
            if st.rand() < 0.3: arr[:3] += st.normal(0, 3.0, arr[:3].shape).astype(np.float32)
            arr = np.clip(arr, 0, 255)

        hm = np.zeros((M.OUT, M.OUT), np.float32); sz = np.zeros((2, M.OUT, M.OUT), np.float32); mask = np.zeros((M.OUT, M.OUT), np.float32)
        yy, xx = np.mgrid[0:M.OUT, 0:M.OUT].astype(np.float32)
        for it in self.byfile[f]:
            cx, cy = self._warp_xy(it["cx"], it["cy"], flipx, flipy, sx, sy, dx, dy)
            w, h = it["w"] * sx, it["h"] * sy
            if not (0 <= cx < 1 and 0 <= cy < 1):
                continue
            gx = cx * M.OUT - 0.5; gy = cy * M.OUT - 0.5
            g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * M.SIGMA * M.SIGMA))
            hm = np.maximum(hm, g)
            ix = int(round(gx)); iy = int(round(gy)); ix = min(max(ix, 0), M.OUT - 1); iy = min(max(iy, 0), M.OUT - 1)
            hm[iy, ix] = 1.0; mask[iy, ix] = 1.0; sz[0, iy, ix] = w; sz[1, iy, ix] = h
        return torch.from_numpy(arr), torch.from_numpy(hm), torch.from_numpy(sz), torch.from_numpy(mask)


class ExtraProposalDataset(Dataset):
    """ProposalNet dataset from the downloaded TAber images (bbox-only labels)."""

    def __init__(self, img=128):
        d = json.load(open(f"{ROOT}/experiments/armor_proposal_extra/extra_boxes.json"))
        self.files = d["files"]
        self.boxes = d["boxes"]
        self.arr = np.load(f"{ROOT}/experiments/armor_proposal_extra/extra_imgs_{img}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        arr = np.asarray(self.arr[i]).astype(np.float32) / 255.0
        hm = np.zeros((M.OUT, M.OUT), np.float32)
        sz = np.zeros((2, M.OUT, M.OUT), np.float32)
        mask = np.zeros((M.OUT, M.OUT), np.float32)
        yy, xx = np.mgrid[0:M.OUT, 0:M.OUT].astype(np.float32)
        for cx, cy, w, h in self.boxes[i]:
            gx = cx * M.OUT - 0.5; gy = cy * M.OUT - 0.5
            g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * M.SIGMA * M.SIGMA))
            hm = np.maximum(hm, g)
            ix = min(max(int(round(gx)), 0), M.OUT - 1); iy = min(max(int(round(gy)), 0), M.OUT - 1)
            hm[iy, ix] = 1.0; mask[iy, ix] = 1.0; sz[0, iy, ix] = w; sz[1, iy, ix] = h
        return torch.from_numpy(arr), torch.from_numpy(hm), torch.from_numpy(sz), torch.from_numpy(mask)


def train(img=128, outdir=PM, epochs=20, batch=32, lr=1e-3, aug=False, init=None,
          seed=0, eval_every=2, threads=8, workers=4, train_limit=0, extra=False):
    set_scale(img, outdir)
    torch.set_num_threads(threads)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    tr = AugProposalDataset("train", seed=seed) if aug else M.ProposalDataset("train")
    if extra:
        tr = torch.utils.data.ConcatDataset([tr, ExtraProposalDataset(img)])
    if train_limit and not extra: tr.files = tr.files[:train_limit]
    va = M.ProposalDataset("val")
    print("data", len(tr), len(va), "img", img, "out", M.OUT, "aug", aug, flush=True)
    model = M.ProposalNet(in_ch=4).to("cpu")
    if init and os.path.exists(init):
        ck = torch.load(init, map_location="cpu"); sd = ck.get("model", ck); print("init", init, "ep", ck.get("epoch"), flush=True); model.load_state_dict(sd)
    print("params", sum(q.numel() for q in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ldr = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers)
    best = 0.0; hist = []; t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); tl = 0.0; nb = 0
        for x, hm, sz, mask in ldr:
            out = model(x)
            loss = M.focal_heatmap_loss(out[:, 0], hm)
            pm = out[:, 1:3].sigmoid() * mask.unsqueeze(1)
            tm = sz * mask.unsqueeze(1)
            loss = loss + (F.smooth_l1_loss(pm, tm, reduction="sum") / mask.sum().clamp(min=1))
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss); nb += 1
        sched.step()
        if ep % eval_every == 0 or ep == epochs:
            ev = M.evaluate(model, va, device="cpu"); ev["ep"] = ep; ev["loss"] = tl / nb; hist.append(ev)
            print(ep, round(tl / nb, 4), {k: round(v, 3) for k, v in ev.items() if k != "n"}, flush=True)
            if ev["recall@20"] > best:
                best = ev["recall@20"]; torch.save({"model": model.state_dict(), "epoch": ep, "ev": ev}, f"{outdir}/best.pt")
        if ep % 10 == 0: torch.save({"model": model.state_dict(), "epoch": ep}, f"{outdir}/last.pt")
    json.dump({"history": hist, "best_recall20": best, "elapsed_s": round(time.time() - t0, 1),
               "args": {"img": img, "epochs": epochs, "batch": batch, "lr": lr, "aug": aug, "init": init, "seed": seed}},
              open(f"{outdir}/train_results.json", "w"), indent=2)
    print("DONE", best, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build-cache", action="store_true"); p.add_argument("--img", type=int, default=128)
    p.add_argument("--outdir", default=PM)
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--aug", action="store_true")
    p.add_argument("--init", default=None); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=2); p.add_argument("--threads", type=int, default=8)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    if a.build_cache: build_cache(a.img, a.outdir); raise SystemExit
    train(a.img, a.outdir, a.epochs, a.batch, a.lr, a.aug, a.init, a.seed, a.eval_every, a.threads, a.workers, a.train_limit, a.extra)
