"""Can old examples of the G marking transfer when its orientation and relative width change?
Use only training crops and labels. Do not read any evaluation image or label in train()."""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from rebuild_compare.common import dump, setup
from rebuild_compare.paths import C, R, W
from rebuild_compare.routes.cascade.context_cls import make_cache, perturb, restore


def alter(x, y, mode):
    n = len(x)
    d = x.device
    u = torch.rand(n, 6, device=d)
    only = (y % 9 == 0).view(-1, 1, 1, 1)
    selected = only & (u[:, 0, None, None, None] < 0.76)
    z = torch.where((u[:, 1, None, None, None] < 0.60), x.flip(2), x)
    z = torch.where((u[:, 2, None, None, None] < 0.5), z.flip(3), z)
    if mode == "shape":
        # Vary symbol width without changing the reference locations of the two light bars.
        p = torch.linspace(-1, 1, x.shape[3], device=d)
        yy = torch.linspace(-1, 1, x.shape[2], device=d)
        b, a = torch.meshgrid(yy, p, indexing="ij")
        factor = 1.13 + 0.90 * u[:, 3, None, None]
        grid = torch.stack((a[None] / factor, b[None].expand(n, -1, -1)), 3)
        sym = F.grid_sample(z, grid, padding_mode="border", align_corners=True)
        mix = ((0.78 - p.abs()) * 14).clamp(0, 1).view(1, 1, 1, -1)
        z = z * (1 - mix) + sym * mix
    return torch.where(selected, z, x)


def run(mode, ep, dev):
    torch.manual_seed(73)
    net = restore("ctx", dev).train().to(memory_format=torch.channels_last)
    x = torch.as_tensor(np.load(C / "train_context.npy", mmap_mode="c"), device=dev)
    y = torch.as_tensor(np.load(C / "train_cm.npz")["all_cls"], device=dev)
    w = torch.bincount(y % 9, minlength=9)[y % 9].float().clamp(min=50) ** -0.60
    w = torch.where(y % 9 == 0, w * 1.8, w)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00075, weight_decay=0.0002, fused=dev.type == "cuda"
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=2.0e-5)
    hist = []
    for i in range(ep):
        st = time.perf_counter()
        stat = []
        for ix in torch.multinomial(w, len(y), replacement=True).split(128):
            image = x[ix].permute(0, 3, 1, 2).float() / 255
            v = alter(image, y[ix], mode)
            a, t = perturb(v, y[ix])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                color, mark = net(a.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(color.float(), t // 9) + 1.5 * F.cross_entropy(
                mark.float(), t % 9
            )
            loss.backward()
            opt.step()
            stat.append(loss.detach())
        sch.step()
        row = dict(
            epoch=i + 1,
            loss=float(torch.stack(stat).mean()),
            seconds=round(time.perf_counter() - st, 2),
        )
        hist.append(row)
        dump(R / (mode + "_history.json"), hist)
        if i in [0, ep - 1]:
            print(mode, row, flush=True)
    torch.save(net.state_dict(), W / (mode + "_cls.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["flip", "shape"])
    p.add_argument("--epochs", type=int, default=18)
    a = p.parse_args()
    make_cache()
    dev = setup()
    for m in a.modes:
        run(m, a.epochs, dev)
    from rebuild_compare.deployment.export import export

    for m in a.modes:
        export(m + "_cls")
