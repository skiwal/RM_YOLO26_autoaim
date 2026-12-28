"""Resolution transfer: start from the same B model with repaired targets. Test a low-rank space/channel factorization."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from rebuild_compare.common import dump, save_metrics, setup
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.armornet.train import Bnet, b_decode, b_loss, center_box, neural_eval
from rebuild_compare.routes.independent.model import augment, load_xy


def wide_model(tag, init=True):
    net = Bnet("fixed")
    if init:
        net.load_state_dict(torch.load(W / "b_fixed.pt", map_location="cpu", weights_only=True))
    if tag == "b_sep":
        c = 64
        conv = net.head[0][0]
        dw = nn.Conv2d(c, c * 2, 3, padding=1, groups=c, bias=False)
        pw = nn.Conv2d(c * 2, c, 1, bias=False)
        if init:
            with torch.no_grad():
                # For each input channel retain the two most energetic spatial filters.
                k = conv.weight.permute(1, 0, 2, 3).reshape(c, c, 9).double()
                u, s, v = torch.linalg.svd(k, full_matrices=False)
                spatial = (s[:, :2, None].sqrt() * v[:, :2, :]).reshape(c * 2, 1, 3, 3)
                mixing = (
                    (u[:, :, :2] * s[:, None, :2].sqrt()).permute(1, 0, 2).reshape(c, 2 * c, 1, 1)
                )
                dw.weight.copy_(spatial)
                pw.weight.copy_(mixing)
        net.head[0][0] = nn.Sequential(dw, pw)
    return net


def evaluate(net, tag, dev, group):
    preds = neural_eval(net.eval(), group, dev, (480, 640), b_decode, batch=24)
    return save_metrics(tag, group, preds)


def run(tag, dev, epochs, batch, seed):
    torch.manual_seed(seed)
    net = wide_model(tag).to(dev, memory_format=torch.channels_last)
    x = np.load(C / "main_input.npy", mmap_mode="c")
    q, c = load_xy(dev)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0014, weight_decay=0.0005, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    rng = np.random.default_rng(seed + 1)
    torch.manual_seed(seed + 1)
    hist = []
    for ep in range(epochs):
        st = time.perf_counter()
        net.train()
        parts = []
        order = rng.permutation(len(x))
        for j in range(0, len(x), batch):
            ids = order[j : j + batch]
            im = torch.as_tensor(x[ids], device=dev).permute(0, 3, 1, 2).float() / 255
            im, gt = augment(im, q[ids])
            xy, wh = center_box(gt)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = net(im.contiguous(memory_format=torch.channels_last))
            l, p = b_loss(out, xy, wh, gt, c[ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            parts.append(p)
        sch.step()
        v = torch.stack(parts).mean(0).tolist()
        row = dict(epoch=ep + 1, losses=v, seconds=round(time.perf_counter() - st, 2))
        hist.append(row)
        print(tag, row, flush=True)
        dump(R / (tag + "_history.json"), hist)
    torch.save(net.state_dict(), W / (tag + ".pt"))
    evaluate(net, tag, dev, "val")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["b_wide", "b_sep"])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    dev = setup()
    for tag in a.tags:
        run(tag, dev, a.epochs, a.batch, 26)
