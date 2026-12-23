#!/usr/bin/env python3
"""ArmorNet distillation fine-tuning (a02): add YOLO26n-pose soft-label KD loss.

Teacher soft labels: distill/teacher_soft.pt (from armornet_distill.py gen-soft)
  list per train image, (n_gt, 36) float16 softmax distribution over the
  4-colour x 9-sticker teacher head at the anchor nearest each GT centre.
Student: ArmorNet (3-way faction + 9-way type) initialised from a01 best.pt.

KD loss = KL(student faction softmax || teacher faction-marginal) +
          KL(student type softmax || teacher type-marginal), mean over objects.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from armornet_data import ArmorDataset, collate_fn, IMGSZ, STRIDE
from armornet_model import ArmorNet
from armornet_train import build_targets, armornet_loss, evaluate


class ArmorDatasetKD(ArmorDataset):
    def __init__(self, split="train", imgsz=IMGSZ, augment=False, seed=0,
                 soft_path="/home/ubuntu/code/RM_YOLO26_autoaim/distill/teacher_soft.pt"):
        super().__init__(split, imgsz=imgsz, augment=augment, seed=seed)
        d = torch.load(soft_path, map_location="cpu", weights_only=False)
        assert d["files"] == [f.split("/")[-1] for f in self.files], "soft files order mismatch"
        self.soft = [np.asarray(s, dtype=np.float32) for s in d["soft"]]

    def __getitem__(self, idx):
        img, objs = super().__getitem__(idx)
        return img, objs, torch.from_numpy(self.soft[idx])


def collate_kd(batch):
    imgs = torch.stack([b[0] for b in batch])
    objs = [b[1] for b in batch]
    softs = [b[2] for b in batch]
    return imgs, objs, softs


def kd_loss(out, objs_list, soft_list):
    """KL(teacher marginals || student) over the positive object cells."""
    kl = 0.0
    n = 0
    for b, objs in enumerate(objs_list):
        for i in range(len(objs)):
            o = objs[i]
            ix = min(max(int(float(o[0]) / STRIDE), 0), IMGSZ // STRIDE - 1)
            iy = min(max(int(float(o[1]) / STRIDE), 0), IMGSZ // STRIDE - 1)
            q = soft_list[b][i].to(out["faction"].device)
            if q.numel() != 36:
                continue
            qfac = torch.stack([q[0:9].sum(), q[9:18].sum(), q[18:36].sum()])
            qtyp = q.view(4, 9).sum(0)
            lf = torch.log_softmax(out["faction"][b, :, iy, ix].float(), 0)
            lt = torch.log_softmax(out["type"][b, :, iy, ix].float(), 0)
            kl = kl + F.kl_div(lf, qfac, reduction="sum") + F.kl_div(lt, qtyp, reduction="sum")
            n += 1
    return kl / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ubuntu/code/RM_YOLO26_autoaim/experiments/armornet_a02_kd")
    ap.add_argument("--init", default="/home/ubuntu/code/RM_YOLO26_autoaim/experiments/armornet_a01/weights/best.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=2)
    ap.add_argument("--w_kd", type=float, default=1.0)
    args = ap.parse_args()

    outdir = Path(args.out); (outdir / "weights").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = ArmorDatasetKD("train", augment=False)
    val_ds = ArmorDataset("val", augment=False)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_kd,
                        num_workers=args.workers, pin_memory=True, drop_last=True)

    model = ArmorNet(width=args.width).to(device)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd)
    print("loaded init", args.init, "epoch", ck.get("epoch") if isinstance(ck, dict) else None, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    with open(outdir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    header = ["epoch", "lr", "loss", "loss_base", "loss_kd", "map50", "map50_95",
              "pose_map50", "pose_map50_95", "epoch_sec"]
    with open(outdir / "results.csv", "w", newline="") as f:
        csv.writer(f).writerow(header)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train()
        s = {"loss": 0.0, "base": 0.0, "kd": 0.0}; nb = 0
        for imgs, objs, softs in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            tgt = {k: v.to(device) for k, v in build_targets(objs).items()}
            base, _ = armornet_loss(out, tgt)
            kd = kd_loss(out, objs, softs)
            loss = base + args.w_kd * kd
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            s["loss"] += float(loss); s["base"] += float(base); s["kd"] += float(kd); nb += 1
        sched.step()
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "loss": s["loss"]/nb,
               "loss_base": s["base"]/nb, "loss_kd": s["kd"]/nb}
        if ep % args.val_every == 0 or ep == args.epochs:
            m = evaluate(model, val_ds, device=device)
            row.update({k: m[k] for k in ("map50", "map50_95", "pose_map50", "pose_map50_95")})
            print(f"[ep {ep}] loss {row['loss']:.3f} base {row['loss_base']:.3f} kd {row['loss_kd']:.3f} "
                  f"map50 {m['map50']:.4f} map50-95 {m['map50_95']:.4f} pose50 {m['pose_map50']:.4f}", flush=True)
            if m["map50_95"] > best:
                best = m["map50_95"]
                torch.save({"model": model.state_dict(), "epoch": ep, "metrics": m}, outdir / "weights" / "best.pt")
        row["epoch_sec"] = round(time.time() - t0, 1)
        with open(outdir / "results.csv", "a", newline="") as f:
            csv.writer(f).writerow([row.get(h, "") for h in header])
        print(f"[ep {ep}] loss {row['loss']:.3f} ({row['epoch_sec']}s)", flush=True)
    print("DONE. best map50_95:", best)


if __name__ == "__main__":
    main()
