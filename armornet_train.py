#!/usr/bin/env python3
"""ArmorNet training: CenterNet-style heatmap loss + lightweight task head.

Loss pieces (all normalized by number of positive centres):
  L_hm   CenterNet Gaussian focal loss on the 1-channel center heatmap
  L_off  L1 sub-cell centre offset
  L_wh   L1 log-size (in stride units)
  L_kpt  L1 four-corner offsets from centre (in stride units)
  L_fac  cross-entropy faction (4-way: B, R, N, P)
  L_typ  cross-entropy sticker type (9-way)
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from armornet_data import ArmorDataset, collate_fn, IMGSZ, STRIDE
from armornet_model import ArmorNet, decode_armornet, NUM_FACTIONS, NUM_TYPES

THRESHOLDS = np.linspace(0.5, 0.95, 10)


# --------------------------------------------------------------------------- #
# target construction
# --------------------------------------------------------------------------- #
def _gaussian_radius(h, w, min_overlap=0.7):
    """CornerNet gaussian radius (feature-map units)."""
    h, w = float(h), float(w)
    a1, b1, c1 = 1.0, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - math.sqrt(max(0.0, b1 * b1 - 4 * a1 * c1))) / 2
    a2, b2, c2 = 4.0, 2.0 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 - math.sqrt(max(0.0, b2 * b2 - 4 * a2 * c2))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 4 * a3 * c3))) / 2
    return min(r1, r2, r3)


def _draw_gaussian(hm, cx, cy, radius):
    """Write one gaussian blob into hm (H,W) in-place (torch)."""
    sigma = (2 * radius + 1) / 6.0
    r = int(radius)
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
    g = torch.exp(-(xx * xx + yy * yy).float() / (2 * sigma * sigma))
    H, W = hm.shape
    x0, x1 = max(0, cx - r), min(W, cx + r + 1)
    y0, y1 = max(0, cy - r), min(H, cy + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    sub = g[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
    hm[y0:y1, x0:x1] = torch.maximum(hm[y0:y1, x0:x1], sub)


def build_targets(objs_list, imgsz=IMGSZ, stride=STRIDE):
    """objs_list: list of (N,14) tensors [cx,cy,w,h,kx1..ky4,fac,typ] (letterbox px)."""
    B = len(objs_list)
    H = W = imgsz // stride
    hm = torch.zeros((B, 1, H, W))
    off = torch.zeros((B, 2, H, W))
    wh = torch.zeros((B, 2, H, W))
    kpt = torch.zeros((B, 8, H, W))
    fac = torch.zeros((B, H, W), dtype=torch.long)
    typ = torch.zeros((B, H, W), dtype=torch.long)
    pos = torch.zeros((B, H, W), dtype=torch.bool)

    for b, objs in enumerate(objs_list):
        if objs.numel() == 0:
            continue
        for o in objs:
            cx, cy, w, h = float(o[0]), float(o[1]), float(o[2]), float(o[3])
            k = o[4:12].reshape(4, 2)
            gx, gy = cx / stride, cy / stride
            ix = min(max(int(gx), 0), W - 1)
            iy = min(max(int(gy), 0), H - 1)
            pos[b, iy, ix] = True
            off[b, 0, iy, ix] = gx - ix
            off[b, 1, iy, ix] = gy - iy
            wh[b, 0, iy, ix] = math.log(max(w, 1e-3) / stride)
            wh[b, 1, iy, ix] = math.log(max(h, 1e-3) / stride)
            kpt[b, :, iy, ix] = ((k - torch.tensor([cx, cy]).reshape(1, 2)) / stride).reshape(-1)
            fac[b, iy, ix] = int(o[12])
            typ[b, iy, ix] = int(o[13])
            r = max(1, int(round(_gaussian_radius(max(h, 1) / stride, max(w, 1) / stride))))
            _draw_gaussian(hm[b, 0], ix, iy, min(r, 12))

    return {"hm": hm, "off": off, "wh": wh, "kpt": kpt, "fac": fac, "typ": typ, "pos": pos}


# --------------------------------------------------------------------------- #
# loss
# --------------------------------------------------------------------------- #
def armornet_loss(out, tgt, w_hm=1.0, w_off=1.0, w_wh=1.0, w_kpt=1.0, w_cls=1.0):
    hm_pred = out["hm"][:, 0].float()
    hm_t = tgt["hm"][:, 0]
    p = torch.sigmoid(hm_pred)
    pos = hm_t == 1.0
    neg_w = (1 - hm_t).pow(4)
    eps = 1e-6
    pos_loss = (-(1 - p).pow(2) * torch.log(p.clamp_min(eps)) * pos).sum()
    neg_loss = (-(p.pow(2)) * torch.log((1 - p).clamp_min(eps)) * neg_w * (~pos)).sum()
    npos = max(int(pos.sum()), 1)
    l_hm = (pos_loss + neg_loss) / npos

    pm = tgt["pos"]
    n = pm.sum()
    if n == 0:
        zero = hm_pred.sum() * 0
        return zero, {"hm": float(l_hm), "off": 0.0, "wh": 0.0, "kpt": 0.0, "cls": 0.0}

    o_off = out["off"].permute(0, 2, 3, 1)[pm]      # (n,2)
    o_wh = out["wh"].permute(0, 2, 3, 1)[pm]
    o_kpt = out["kpt"].permute(0, 2, 3, 1)[pm].reshape(-1, 4, 2)
    o_fac = out["faction"].permute(0, 2, 3, 1)[pm]
    o_typ = out["type"].permute(0, 2, 3, 1)[pm]

    t_off = tgt["off"].permute(0, 2, 3, 1)[pm]
    t_wh = tgt["wh"].permute(0, 2, 3, 1)[pm]
    t_kpt = tgt["kpt"].permute(0, 2, 3, 1)[pm].reshape(-1, 4, 2)
    t_fac = tgt["fac"][pm]
    t_typ = tgt["typ"][pm]

    l_off = F.l1_loss(o_off, t_off, reduction="sum") / n
    l_wh = F.l1_loss(o_wh, t_wh, reduction="sum") / n
    l_kpt = F.l1_loss(o_kpt, t_kpt, reduction="sum") / n
    l_cls = F.cross_entropy(o_fac, t_fac) + F.cross_entropy(o_typ, t_typ)

    total = w_hm * l_hm + w_off * l_off + w_wh * l_wh + w_kpt * l_kpt + w_cls * l_cls
    parts = {"hm": float(l_hm), "off": float(l_off), "wh": float(l_wh), "kpt": float(l_kpt), "cls": float(l_cls)}
    return total, parts


# --------------------------------------------------------------------------- #
# evaluation (box mAP + pose OKS mAP, COCO-style)
# --------------------------------------------------------------------------- #
def _match_tp(sim, pred_cls, gt_cls, pred_score, thresholds=THRESHOLDS):
    """sim (Npred, Mgt): similarity matrix. Returns tp bool (Npred, 10)."""
    n = len(pred_score)
    tp = np.zeros((n, len(thresholds)), dtype=bool)
    order = np.argsort(-pred_score, kind="stable")
    for ti, thr in enumerate(thresholds):
        used = np.zeros(len(gt_cls), dtype=bool)
        for i in order:
            cand = (gt_cls == pred_cls[i]) & (~used)
            if not cand.any():
                continue
            j = int(np.argmax(np.where(cand, sim[i], -1)))
            if sim[i, j] >= thr:
                used[j] = True
                tp[i, ti] = True
    return tp


def _ap_from(tp, conf, pred_cls, target_cls):
    from ultralytics.utils.metrics import ap_per_class
    if len(tp) == 0:
        return 0.0, 0.0
    out = ap_per_class(tp, conf.astype(np.float64), pred_cls.astype(np.int64),
                       target_cls.astype(np.int64), plot=False)
    # (tp, fp, p, r, f1, ap, unique_classes)
    ap = out[5]  # (nc, 10)
    if ap.size == 0:
        return 0.0, 0.0
    return float(ap[:, 0].mean()), float(ap.mean())


@torch.no_grad()
def evaluate(model, dataset, device="cuda", imgsz=IMGSZ, stride=STRIDE, batch_size=128,
             conf_thr=0.01, topk=100, workers=4):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                        num_workers=workers, pin_memory=True)
    boxes_pos, boxes_sim, box_conf, box_cls = [], [], [], []
    pose_sim = []
    gt_cls_all = []
    n_pred = 0
    for imgs, objs in loader:
        out = model(imgs.to(device))
        dec = decode_armornet(out, stride=stride, topk=topk, conf_thr=conf_thr)
        for i in range(len(imgs)):
            g = objs[i].numpy()
            gcls = (g[:, 12].astype(int) * NUM_TYPES + g[:, 13].astype(int)) if len(g) else np.zeros(0, int)
            gt_cls_all.append(gcls)
            d = dec[i]
            b = d["boxes"].detach().cpu().numpy()
            k = d["kpts"].detach().cpu().numpy()
            c = d["conf"].detach().cpu().numpy()
            cl = d["cls"].detach().cpu().numpy()
            n_pred += len(c)

            if len(g):
                gb = np.stack([g[:, 0] - g[:, 2] / 2, g[:, 1] - g[:, 3] / 2,
                               g[:, 0] + g[:, 2] / 2, g[:, 1] + g[:, 3] / 2], axis=1)
            else:
                gb = np.zeros((0, 4))
            gk = g[:, 4:12].reshape(-1, 4, 2) if len(g) else np.zeros((0, 4, 2))
            if len(c) > 0 and len(gb):
                # --- box IoU
                ix1 = np.maximum(b[:, None, 0], gb[None, :, 0]); iy1 = np.maximum(b[:, None, 1], gb[None, :, 1])
                ix2 = np.minimum(b[:, None, 2], gb[None, :, 2]); iy2 = np.minimum(b[:, None, 3], gb[None, :, 3])
                inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                a1 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); a2 = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
                iou = inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-9)
                # --- OKS (sigma=0.25 for kpt_shape [4,2], as in PoseValidator)
                d2 = ((k[:, None, :, :] - gk[None, :, :, :]) ** 2).sum(-1)     # N,M,4
                area = np.maximum((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]), 1e-9)
                oks = np.exp(-d2 / (2 * area[None, :, None] * 0.25 ** 2)).mean(-1)
            else:
                iou = np.zeros((len(c), len(gb)))
                oks = np.zeros((len(c), len(gb)))

            boxes_sim.append(iou); pose_sim.append(oks)
            if len(c) > 0:
                box_conf.append(c); box_cls.append(cl)

    if len(box_conf) == 0:
        return {"map50": 0.0, "map50_95": 0.0, "pose_map50": 0.0, "pose_map50_95": 0.0, "n_pred": 0}
    conf = np.concatenate(box_conf); pcls = np.concatenate(box_cls)
    gcls = np.concatenate(gt_cls_all) if len(gt_cls_all) else np.zeros(0, int)
    # sim matrices need global GT indexing. Rebuild with offset list (we stored per-image; simply concatenate columns).
    sim_box = _concat_sims(boxes_sim); sim_pose = _concat_sims(pose_sim)

    tp_box = _match_tp(sim_box, pcls, gcls, conf)
    map50, map5095 = _ap_from(tp_box, conf, pcls, gcls)
    tp_pose = _match_tp(sim_pose, pcls, gcls, conf)
    p50, p5095 = _ap_from(tp_pose, conf, pcls, gcls)
    return {"map50": map50, "map50_95": map5095,
            "pose_map50": p50, "pose_map50_95": p5095, "n_pred": int(n_pred)}


def _concat_sims(parts):
    """Parts are per-image (N_i, M_i) arrays -> one global (sum N_i, sum M_i) block-diagonal."""
    if not parts:
        return np.zeros((0, 0))
    ns = [p.shape[0] for p in parts]; ms = [p.shape[1] for p in parts]
    big = np.zeros((sum(ns), sum(ms)), dtype=np.float32)
    a = b = 0
    for p in parts:
        big[a:a + p.shape[0], b:b + p.shape[1]] = p
        a += p.shape[0]; b += p.shape[1]
    return big


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ubuntu/code/RM_YOLO26_autoaim/experiments/armornet_a01")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    outdir = Path(args.out); (outdir / "weights").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = ArmorDataset("train", augment=True)
    val_ds = ArmorDataset("val", augment=False)
    if args.limit:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, list(range(min(args.limit, len(train_ds)))))

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn,
                        num_workers=args.workers, pin_memory=True, drop_last=True)

    model = ArmorNet(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    start_ep = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_ep = ck.get("epoch", 0)

    with open(outdir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    csv_path = outdir / "results.csv"
    header = ["epoch", "lr", "loss", "loss_hm", "loss_off", "loss_wh", "loss_kpt", "loss_cls",
              "map50", "map50_95", "pose_map50", "pose_map50_95", "epoch_sec"]
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(header)

    best = -1.0
    for ep in range(start_ep + 1, args.epochs + 1):
        t0 = time.time()
        model.train()
        sums = {"loss": 0.0, "hm": 0.0, "off": 0.0, "wh": 0.0, "kpt": 0.0, "cls": 0.0}
        nb = 0
        for imgs, objs in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            tgt = build_targets(objs)
            tgt = {k: v.to(device) for k, v in tgt.items()}
            loss, parts = armornet_loss(out, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sums["loss"] += float(loss); sums["hm"] += parts["hm"]; sums["off"] += parts["off"]
            sums["wh"] += parts["wh"]; sums["kpt"] += parts["kpt"]; sums["cls"] += parts["cls"]
            nb += 1
        sched.step()
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], **{k: v / max(nb, 1) for k, v in sums.items()}}
        for _k in ("hm", "off", "wh", "kpt", "cls"):
            row[f"loss_{_k}"] = row.pop(_k)
        if ep % args.val_every == 0 or ep == args.epochs:
            m = evaluate(model, val_ds, device=device)
            row.update({k: m[k] for k in ("map50", "map50_95", "pose_map50", "pose_map50_95")})
            print(f"[ep {ep}] loss {row['loss']:.4f} map50 {m['map50']:.4f} map50-95 {m['map50_95']:.4f} "
                  f"pose50 {m['pose_map50']:.4f} pose50-95 {m['pose_map50_95']:.4f}")
            if m["map50_95"] > best:
                best = m["map50_95"]
                torch.save({"model": model.state_dict(), "epoch": ep, "metrics": m}, outdir / "weights" / "best.pt")
        row["epoch_sec"] = round(time.time() - t0, 1)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(h, "") for h in header])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep}, outdir / "weights" / "last.pt")
        print(f"[ep {ep}] loss {row['loss']:.4f} ({row['epoch_sec']}s)")

    print("DONE. best map50_95:", best)


if __name__ == "__main__":
    main()
