"""Stage-4 corner refinement: local patch network on top of CornerNet.

For each predicted corner (from experiments/armor_corner/best.pt), crop a
24x24 patch around the prediction and regress a small (dx,dy) correction.
"""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from armor_corner_model import CornerNet, CornerDataset, CROP

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
OUT = f"{ROOT}/experiments/armor_corner_refine"
P = 24
SCALE = 16.0


class PatchDS(Dataset):
    def __init__(self, split):
        self.crops = np.load(f"{ROOT}/experiments/armor_corner/crops_{split}.npy", mmap_mode="r")
        self.tgt = torch.from_numpy(np.load(f"{ROOT}/experiments/armor_corner/tgts_{split}.npy")).float()
        self.pred = torch.from_numpy(np.load(f"{OUT}/preds_{split}.npy")).float()

    def __len__(self):
        return len(self.pred) * 4

    def __getitem__(self, i):
        j, k = divmod(i, 4)
        img = torch.from_numpy(np.asarray(self.crops[j]).astype(np.float32).transpose(2, 0, 1) / 255.0)
        px, py = float(self.pred[j, 2 * k] * CROP), float(self.pred[j, 2 * k + 1] * CROP)
        ys = torch.arange(P, dtype=torch.float32) - P // 2 + py
        xs = torch.arange(P, dtype=torch.float32) - P // 2 + px
        gy = (ys / (CROP - 1) * 2 - 1).view(1, P).expand(P, P)
        gx = (xs / (CROP - 1) * 2 - 1).view(P, 1).expand(P, P)
        grid = torch.stack([gx, gy], -1)[None]
        patch = F.grid_sample(img[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        dt = (self.tgt[j].view(4, 2)[k] - self.pred[j].view(4, 2)[k]) * CROP
        return patch, dt


def conv(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class CornerRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(3, 24), conv(24, 48, 2), conv(48, 64, 2), conv(64, 64, 2), conv(64, 96, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Linear(64, 2),
        )

    def forward(self, x):
        return torch.tanh(self.net(x)) * SCALE


@torch.no_grad()
def predict_stage4(split):
    sd = torch.load(f"{ROOT}/experiments/armor_corner/best.pt", map_location="cuda", weights_only=False)
    m = CornerNet().cuda(); m.load_state_dict(sd["model"]); m.eval()
    crops = np.load(f"{ROOT}/experiments/armor_corner/crops_{split}.npy", mmap_mode="r")
    out = []
    for i in range(0, len(crops), 256):
        x = torch.from_numpy(np.asarray(crops[i:i + 256]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0).cuda()
        out.append(m(x).cpu())
    p = torch.cat(out).numpy()
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/preds_{split}.npy", p)
    return p


def errs(pred, tgt):
    e = ((torch.as_tensor(pred) - torch.as_tensor(tgt)).view(-1, 4, 2).norm(dim=-1)).mean(1) * CROP
    return float(e.mean()), float(e.median()), float((e < 2).float().mean()), float((e < 5).float().mean()), float((e < 10).float().mean())


@torch.no_grad()
def eval_refine(model, split):
    p = np.load(f"{OUT}/preds_{split}.npy"); t = np.load(f"{ROOT}/experiments/armor_corner/tgts_{split}.npy")
    ds = PatchDS(split); dl = DataLoader(ds, batch_size=512, num_workers=4)
    outs = []
    for x, _ in dl:
        outs.append(model(x.cuda()).cpu().numpy())
    d = np.concatenate(outs).reshape(-1, 4, 2)
    p2 = p + d.reshape(len(p), 8) / CROP
    return {"before": errs(p, t), "after": errs(p2, t), "n": len(p)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stage", default="all", choices=["all", "pred", "train"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage in ("all", "pred"):
        for s in ["train", "val"]:
            predict_stage4(s)
            print("pred", s, flush=True)
    if args.stage == "pred": return
    torch.manual_seed(0); np.random.seed(0)
    tr = PatchDS("train"); va = PatchDS("val")
    print("patches", len(tr), len(va), flush=True)
    model = CornerRefiner().cuda(); print("params", sum(q.numel() for q in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    dl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=8)
    hist = []; t0 = time.time(); best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for x, d in dl:
            o = model(x.cuda()); l = F.smooth_l1_loss(o, d.cuda(), beta=0.2)
            opt.zero_grad(); l.backward(); opt.step(); tl += float(l); nb += 1
        sched.step()
        if ep % 2 == 0 or ep == args.epochs:
            r = eval_refine(model, "val"); hist.append({"ep": ep, "loss": tl / nb, **r})
            print(ep, round(tl / nb, 4), r["before"], r["after"], flush=True)
            if r["after"][0] < best:
                best = r["after"][0]; torch.save({"model": model.state_dict(), "epoch": ep, "ev": r}, f"{OUT}/best.pt")
    json.dump({"history": hist, "elapsed_s": round(time.time() - t0, 1)}, open(f"{OUT}/train_results.json", "w"), indent=2)
    print("DONE", best)


if __name__ == "__main__":
    main()
