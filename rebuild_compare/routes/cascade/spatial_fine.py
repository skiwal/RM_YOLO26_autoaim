"""Test a second corner checkpoint without additional inference layers.
Fine tune the spatial head on TRAIN proposals. Resample from 128 pixels before averaging.
Bright, darker, blurred and colour-exchanged lamps are simulated during this stage only."""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from rebuild_compare.common import dump, setup
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.cascade.train import restore, test


def train(ep):
    dev = setup(106)
    net = restore("spatial", dev).to(memory_format=torch.channels_last)
    data = torch.as_tensor(np.load(C / "train_fixed.npy", mmap_mode="c"), device=dev)
    info = np.load(C / "train_cm.npz")
    m = info["meta"]
    coord = (info["pts"] - m[:, None, :2]) / m[:, None, 2:] + 0.5
    gt = torch.as_tensor(coord, device=dev)
    w = torch.as_tensor(m[:, 2], device=dev).div(82.0).clamp(0.5, 3.0).sqrt()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00065, weight_decay=0.00015, fused=dev.type == "cuda"
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=0.00001)
    hist = []
    for it in range(ep):
        st = time.perf_counter()
        losses = []
        net.train()
        for j in torch.randperm(len(gt), device=dev).split(128):
            x = data[j].permute(0, 3, 1, 2).float() / 255
            u = torch.rand(len(x), 11, device=dev)
            sc = 0.90 + 0.23 * u[:, :1]
            tr = (u[:, 1:3] - 0.5) * 0.17
            th = torch.cat((torch.eye(2, device=dev)[None] * sc[:, :, None], tr[:, :, None]), 2)
            x = F.grid_sample(
                x,
                F.affine_grid(th, x.shape, align_corners=False),
                align_corners=False,
                padding_mode="border",
            )
            x = torch.where(u[:, 3:4, None, None] < 0.5, x.flip(1), x)
            y = 0.5 + (gt[j] - 0.5 - 0.5 * tr[:, None, :]) / sc[:, None, :]
            a = F.avg_pool2d(x, 2)
            z = a.clamp(0.0001, 1).pow(0.73 + u[:, 4:5, None, None] * 0.73)
            z = z * (0.78 + 0.67 * u[:, 5:6, None, None]) * (0.88 + 0.24 * u[:, 6:9, None, None])
            # Adjust exposure and blur to vary apparent lamp size for a fixed geometry target.
            z = z.clamp(0, 1)
            a = z + (F.avg_pool2d(z, 3, 1, 1) - z) * (u[:, 9:10, None, None] - 0.46) * 1.10
            a = a + torch.randn_like(a) * u[:, 10:11, None, None] * 0.012
            a = a.clamp_(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = net.heat(a.contiguous(memory_format=torch.channels_last))
            d = (net.coords - y[:, :, None, :]) * 16
            p = (-d.square().sum(-1) / (2 * 0.74**2)).softmax(-1)
            ce = -(p * F.log_softmax(o.float(), -1)).sum(-1)
            err = F.smooth_l1_loss(
                net.convert(o).reshape(-1, 4, 2), y, beta=0.012, reduction="none"
            ).mean(2)
            valid = ((y > 0.008) & (y < 0.992)).all(-1)
            loss = ((ce + 21 * err) * valid * w[j, None]).sum() / valid.float().sum().clamp(min=1)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sched.step()
        r = dict(
            epoch=it + 1,
            loss=float(torch.stack(losses).mean()),
            seconds=round(time.perf_counter() - st, 3),
        )
        if it in (0, ep - 1):
            r.update(test(net, "spatial", dev))
            print(r, flush=True)
        hist.append(r)
        dump(R / "c_fine_history.json", hist)
    torch.save(net.state_dict(), W / "c_fine.pt")


def get_fine(dev):
    from rebuild_compare.routes.cascade.train import Spatial

    n = Spatial()
    n.load_state_dict(torch.load(W / "c_fine.pt", weights_only=True, map_location="cpu"))
    return n.eval().to(dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=22)
    train(p.parse_args().epochs)
    from rebuild_compare.deployment.export import export

    export("c_fine")
