"""C. Train the original full-size 256 proposal stage, without using validation boxes to generate peaks."""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

import armor_proposal_model as old
from rebuild_compare.common import dump, setup, split_data
from rebuild_compare.paths import C, R, W


def get_cache(s, dev):
    a = np.load(C / (s + "_prop.npy"), mmap_mode="c")
    return torch.from_numpy(a).to(dev)


def targets(labs, device):
    n = len(labs)
    L = torch.as_tensor(labs, device=device)
    out = torch.zeros(n, 4, 64, 64, device=device)
    yy, xx = torch.meshgrid(*([torch.arange(64, device=device)] * 2), indexing="ij")
    for i in range(0, n, 64):
        q = L[i : i + 64]
        valid = q[:, :, 0] >= 0
        xy = q[:, :, 1:3] * 64 - 0.5
        x, y = xy.unbind(-1)
        d2 = (xx - x[..., None, None]) ** 2 + (yy - y[..., None, None]) ** 2
        out[i : i + 64, 0] = ((-d2 / 2).exp() * valid[..., None, None]).amax(1)
        b, j = torch.where(valid)
        ix, iy = xy[b, j].round().long().clamp(0, 63).T
        out[b + i, 0, iy, ix] = 1
        out[b + i, 1:3, iy, ix] = q[b, j, 3:5]
        out[b + i, 3, iy, ix] = 1
    return out


def peaks(pred, k=20):
    s = pred.float().sigmoid()
    h = s[:, 0:1]
    a = h * (F.max_pool2d(h, 5, 1, 2) == h)
    sc, idx = a.flatten(1).topk(k, dim=1)
    wh = s[:, 1:3].flatten(2).gather(2, idx[:, None, :].expand(-1, 2, -1)).transpose(1, 2)
    xy = torch.stack(((idx % 64 + 0.5) / 64, (idx // 64 + 0.5) / 64), -1)
    return torch.cat((xy, wh, sc[..., None]), -1)


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat(
        [peaks(net(b.permute(0, 3, 1, 2).float() / 255)).cpu() for b in x.split(64)]
    ).numpy()


def hits(labs, boxes):
    idx, obj = np.where(labs[:, :, 0] >= 0)
    gt = labs[idx, obj, :]
    ex = boxes[idx]
    inside = np.all(np.abs(gt[:, None, 1:3] - ex[:, :, :2]) <= gt[:, None, 3:5] / 2, axis=-1)
    ok = inside.any(1)
    rank = np.argmax(inside, axis=1)
    return idx, obj, ok, rank


def assess(s, b):
    lab, sh = split_data(s)
    fr, ob, ok, rank = hits(lab, b)
    xy = sh[fr[ok], ::-1]
    q = lab[fr[ok], ob[ok]]
    u = b[fr[ok], rank[ok]]
    e = np.linalg.norm((q[:, 1:3] - u[:, :2]) * xy, axis=1)
    r = (u[:, 2:4] * xy).max(1) / (q[:, 3:5] * xy).max(1)
    return {
        "objects": len(ok),
        **{"hit" + str(k): int((ok & (rank < k)).sum()) for k in [1, 3, 5, 10, 20]},
        "center_px": float(e.mean()),
        "center_p90": float(np.quantile(e, 0.9)),
        "size_ratio_median": float(np.median(r)),
    }


def run(epochs, batch, seed):
    dev = setup(seed)
    print("proposal", epochs, batch, dev)
    net = old.ProposalNet().to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-4, fused=dev.type == "cuda")
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00001)
    x = get_cache("train", dev)
    y = targets(split_data("train")[0], dev)
    val = get_cache("val", dev)
    hist = []
    for ep in range(epochs):
        net.train()
        st = time.perf_counter()
        losses = []
        for ids in torch.randperm(len(x), device=dev).split(batch):
            im = x[ids].permute(0, 3, 1, 2).float() / 255
            target = y[ids]
            mask = target[:, 3:]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = net(im)
            p = p.float()
            loc = old.focal_heatmap_loss(p[:, 0], target[:, 0])
            size = F.smooth_l1_loss(
                p[:, 1:3].sigmoid() * mask, target[:, 1:3] * mask, reduction="sum"
            ) / mask.sum().clamp(min=1)
            loss = loc + size
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sch.step()
        l = float(torch.stack(losses).mean())
        assert np.isfinite(l)
        row = dict(epoch=ep + 1, loss=l, seconds=round(time.perf_counter() - st, 2))
        if ep in [0, 3, 7] or ep + 1 == epochs:
            row.update(assess("val", predict(net, val)))
        hist.append(row)
        print(row, flush=True)
        dump(R / "c_proposal_history.json", hist)
    torch.save(net.cpu().state_dict(), W / "c_proposal.pt")
    net.to(dev)
    for s, xx in [("val", val), ("train", x)]:
        b = predict(net, xx)
        np.save(C / (s + "_peaks.npy"), b)
        metrics = assess(s, b)
        dump(R / ("c_proposal_" + s + ".json"), metrics)
        print(s, metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=26)
    run(**vars(p.parse_args()))
