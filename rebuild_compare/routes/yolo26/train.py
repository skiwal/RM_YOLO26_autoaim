"""A. Preserve high-resolution layers 0–4 of the available w75 network; distil only deeper features.
Two alternatives trained with the same frozen predictor. Native labels are never read in training."""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

from armornet_model import ConvBNAct, DSBlock
from rebuild_compare.common import dump, save_metrics, setup, sha, split_data
from rebuild_compare.paths import ORIGINAL_SHA
from rebuild_compare.paths import TEACHER as CK
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.armornet.train import neural_eval
from rebuild_compare.routes.yolo26.head import CornerHead


def load_teacher():
    if not CK.is_file():
        raise FileNotFoundError(f"Missing teacher {CK}. See docs/reproduce.md.")
    actual = sha(CK)
    expected = os.environ.get("RM_TEACHER_SHA256", ORIGINAL_SHA)
    if actual != expected:
        raise ValueError(
            f"Teacher SHA-256 mismatch ({actual}). Only opt into a retrained checkpoint after verifying its provenance."
        )
    net = YOLO(str(CK), task="pose").model.float().eval()
    net.end2end = False
    net.fuse(verbose=False)
    m = net.model
    assert len(m) == 24 and m[-1].f == [16, 19, 22]
    m[-1] = CornerHead(m[-1]).eval()
    return m.requires_grad_(False)


class Thin5(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvBNAct(96, 96, 3, 2), DSBlock(96, 96), DSBlock(96, 96))
        self.blend = nn.Sequential(
            ConvBNAct(192, 128, 1), DSBlock(128, 128), nn.Conv2d(128, 192, 1)
        )

    def forward(self, x):
        x = self.stem(x)
        return self.blend(torch.cat((x, F.max_pool2d(x, 5, 1, 2)), 1))


class Thin4(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(
            ConvBNAct(96, 64, 3, 2),
            DSBlock(64, 64),
            DSBlock(64, 64),
            ConvBNAct(64, 96, 1),
            nn.Conv2d(96, 96, 1),
        )

    def forward(self, x):
        return self.a(x)


class AModel(nn.Module):
    def __init__(self, tag="a_w75", layers=None):
        super().__init__()
        m = load_teacher() if layers is None else layers
        self.prefix = m[:5]
        self.block4 = Thin4() if tag == "a_45" else m[5:7]
        self.block5 = m[7:11] if tag == "a_w75" else Thin5()
        self.neck = m[11:23]
        self.head = m[23]
        self.tag = tag

    def neck_out(self, x, a, b):
        n = self.neck
        f = n[2](n[1]([n[0](b), a]))
        p = n[5](n[4]([n[3](f), x]))
        q = n[8](n[7]([n[6](p), f]))
        r = n[11](n[10]([n[9](q), b]))
        return [p, q, r]

    def forward(self, im):
        x = self.prefix(im)
        a = self.block4(x)
        b = self.block5(a)
        return self.head(self.neck_out(x, a, b))

    def weights(self):
        return {
            k: v
            for k, v in self.state_dict().items()
            if k.startswith("block5.") or (k.startswith("block4.") and self.tag == "a_45")
        }


def load_a(tag, device):
    n = AModel(tag)
    if tag != "a_w75":
        w = torch.load(W / (tag + ".pt"), map_location="cpu", weights_only=True)
        assert w.keys() == n.weights().keys()
        n.load_state_dict(w, strict=False)
    return n.eval().to(device)


def adecode(y):
    m, c = y[:, :36, :].max(1)
    v, idx = m.topk(100, dim=1)
    return (
        v,
        c.gather(1, idx),
        y[:, 36:, :]
        .gather(2, idx[:, None, :].expand(-1, 8, -1))
        .transpose(1, 2)
        .reshape(len(y), -1, 4, 2),
    )


def eval_a(net, tag, device, group="val"):
    return save_metrics(tag, group, neural_eval(net, group, device, (480, 640), adecode, batch=16))


@torch.no_grad()
def cache_features(t, device, N, seed):
    src = np.load(C / "main_input.npy", mmap_mode="c")
    meta = np.load(C / "main_shape.npy")
    labs = split_data("train")[0]
    take = np.random.default_rng(seed).choice(len(src), size=N, replace=False)
    dims = [(96, 60, 80), (96, 30, 40), (192, 15, 20)]
    feat = [
        torch.empty((N, *x), device=device, dtype=torch.float16, memory_format=torch.channels_last)
        for x in dims
    ]
    for i in range(0, N, 24):
        x = (
            torch.as_tensor(src[take[i : i + 24]], device=device).permute(0, 3, 1, 2).float()
            / 255.0
        )
        a = t.prefix(x)
        b = t.block4(a)
        c = t.block5(b)
        for o, v in zip(feat, (a, b, c)):
            o[i : i + len(x)].copy_(v)
    mask = np.zeros((N, 1, 60, 80), np.float32)
    for i, key in enumerate(take):
        about = labs[key]
        valid = about[about[:, 0] >= 0]
        _, _, w, h, l, k = meta[key]
        for cx, cy, bw, bh in valid[:, 1:5]:
            x = int((cx * w + l) / 8)
            y = int((cy * h + k) / 8)
            rx = max(1, int(bw * w / 16) + 1)
            ry = max(1, int(bh * h / 16) + 1)
            mask[i, 0, max(y - ry, 0) : y + ry + 1, max(0, x - rx) : x + rx + 1] = 1
    m = torch.as_tensor(mask, device=device)
    return feat, [1 + 8 * m, 1 + 8 * F.max_pool2d(m, 2), 1 + 8 * F.max_pool2d(m, 4)]


def fit(x, y, w):
    return ((x.float() - y.float()).square() * w).mean() / (
        (y.float().square() * w).mean().detach() + 1.0e-5
    )


def run(n, device, tag, epn, bs, seed, feat, weights):
    torch.manual_seed(seed)
    student = AModel(tag).to(device, memory_format=torch.channels_last).eval()
    torch.manual_seed(seed + 1)
    student.block5.train()
    if tag == "a_45":
        student.block4.train()
    opt = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=0.003,
        weight_decay=0.0001,
        fused=device.type == "cuda",
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epn, eta_min=0.00005)
    hist = []
    for ep in range(epn):
        st = time.perf_counter()
        epoch = []
        for ids in torch.randperm(len(feat[0]), device=device).split(bs):
            x, t4, t5 = [t[ids].float() for t in feat]
            ws = [w[ids] for w in weights]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                s4 = student.block4(x) if tag == "a_45" else t4
                s5 = student.block5(s4)
                loss = fit(s4, t4, ws[1]) + fit(s5, t5, ws[2])
                if ep >= max(1, epn // 5):
                    with torch.no_grad():
                        truth = n.neck_out(x, t4, t5)
                    now = student.neck_out(x, s4, s5)
                    loss = loss + sum(fit(z, h, w) for z, h, w in zip(now, truth, ws)) * 0.6
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad], 5.0
            )
            opt.step()
            epoch.append(loss.detach())
        sched.step()
        row = dict(
            epoch=ep + 1,
            distill=float(torch.stack(epoch).mean()),
            seconds=round(time.perf_counter() - st, 2),
        )
        assert np.isfinite(row["distill"])
        hist.append(row)
        dump(R / (tag + "_history.json"), hist)
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == epn:
            print(tag, row, flush=True)
    torch.save(student.weights(), W / (tag + ".pt"))
    eval_a(student.eval(), tag, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--tags", nargs="+", default=["a_5", "a_45"])
    a = ap.parse_args()
    dev = setup(a.seed)
    t = AModel("a_w75").eval().to(dev, memory_format=torch.channels_last)
    print("teacher", sha(CK))
    eval_a(t, "a_w75", dev)
    feat, weights = cache_features(t, dev, a.n, a.seed)
    print("cached", a.n, "items, allocated GB", round(torch.cuda.memory_allocated() / 1e9, 2))
    for tag in a.tags:
        run(t, dev, tag, a.epochs, a.batch, a.seed, feat, weights)


if __name__ == "__main__":
    main()
