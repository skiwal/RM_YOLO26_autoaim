#!/usr/bin/env python3
"""Stage 10: fine-tune CornerNet on 256-ProposalNet candidate-centred crops."""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from armor_corner_model import CornerNet, CornerDataset, evaluate as oracle_evaluate, CROP

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
D = f"{ROOT}/experiments/armor_corner_256"


class Cand256Dataset(Dataset):
    def __init__(self):
        d = torch.load(f"{D}/cand_train.pt", map_location="cpu")
        self.x = d["x"]; self.gt = d["gt"]; self.meta = d["meta"]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i].float() / 255.0
        m = self.meta[i]
        kk = (self.gt[i] - m[:2] + m[2] / 2) / m[2]
        return img, kk.reshape(-1).float(), i


def eval_cand(model):
    d = torch.load(f"{D}/cand_val.pt", map_location="cpu")
    x = d["x"].float() / 255.0; gt = d["gt"].numpy(); meta = d["meta"].numpy()
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            outs.append(model(x[i:i + 128]).numpy().reshape(-1, 4, 2) * CROP)
    pr = np.concatenate(outs)
    pts = pr / CROP * meta[:, 2][:, None, None] + (meta[:, :2][:, None, :] - meta[:, 2][:, None, None] / 2)
    e = np.linalg.norm(pts - gt, axis=-1).mean(1)
    return {"n": int(len(e)), "mean_corner_err_orig_px": float(e.mean()), "median_err_orig_px": float(np.median(e)),
            "pck_2px_orig": float((e < 2).mean()), "pck_5px_orig": float((e < 5).mean()),
            "pck_10px_orig": float((e < 10).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init", default=f"{ROOT}/experiments/armor_corner/best.pt")
    ap.add_argument("--out", default=f"{D}/corner_256_ft1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(14)
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    ck = torch.load(args.init, map_location="cpu")
    model = CornerNet(); model.load_state_dict(ck["model"])
    print("init", args.init, "epoch", ck.get("epoch"), "ev", ck.get("ev"), flush=True)
    b_c = eval_cand(model); b_o = oracle_evaluate(model, CornerDataset("val"), device="cpu")
    print("BASELINE candidate", b_c, "oracle", b_o, flush=True)

    ds = Cand256Dataset()
    if args.limit: ds = torch.utils.data.Subset(ds, range(args.limit))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    hist = []; best = 1e9; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tl = 0; nb = 0
        for img, tgt, _ in loader:
            out = model(img)
            loss = F.smooth_l1_loss(out, tgt, beta=0.01)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss.detach()); nb += 1
        sched.step()
        cv = eval_cand(model); ov = oracle_evaluate(model, CornerDataset("val"), device="cpu")
        rec = {"ep": ep, "loss": tl / nb, **cv, "oracle_mean": ov["mean_corner_err_crop_px"],
               "oracle_pck5": ov["pck5_crop_px"], "elapsed_s": round(time.time() - t0, 1)}
        hist.append(rec)
        print(ep, round(tl / nb, 4), "cand", round(cv["mean_corner_err_orig_px"], 2), round(cv["pck_5px_orig"], 3),
              "oracle", round(ov["mean_corner_err_crop_px"], 2), round(ov["pck5_crop_px"], 3), flush=True)
        if cv["mean_corner_err_orig_px"] < best:
            best = cv["mean_corner_err_orig_px"]
            torch.save({"model": model.state_dict(), "epoch": ep, "cand": cv, "oracle": ov}, f"{args.out}/best.pt")
        if ep == args.epochs:
            torch.save({"model": model.state_dict(), "epoch": ep}, f"{args.out}/last.pt")

    res = {"args": vars(args), "baseline_candidate": b_c, "baseline_oracle": b_o,
           "best_candidate_mean": best, "history": hist, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(res, open(f"{args.out}/train_results.json", "w"), indent=2)
    print("DONE", json.dumps(res)[-800:], flush=True)


if __name__ == "__main__":
    main()
