#!/usr/bin/env python3
"""CoordConv CornerNet: add normalized x/y coordinate channels.

The baseline CornerNet ends with AdaptiveAvgPool2d, which discards where in the
crop the content is; a shifted candidate crop cannot be corrected without
absolute-position information.  Add 2 coordinate channels to the first conv.
"""
import argparse, json, time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from armor_corner_model import CornerNet, CornerDataset, CROP, load_split

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"
RDIR = f"{ROOT}/experiments/armor_corner_robust"


def add_coord(x):
    B, C, H, W = x.shape
    yy = torch.linspace(-1, 1, H, dtype=x.dtype)[None, None, :, None].expand(B, 1, H, W)
    xx = torch.linspace(-1, 1, W, dtype=x.dtype)[None, None, None, :].expand(B, 1, H, W)
    return torch.cat([x, xx, yy], 1)


class CoordCornerNet(CornerNet):
    def __init__(self):
        super().__init__()
        old = self.f[0][0]
        new = nn.Conv2d(5, 32, 3, 1, 1, bias=False)
        with torch.no_grad():
            new.weight[:, :3] = old.weight
            new.weight[:, 3:] = 0.0
        self.f[0][0] = new
    def forward(self, x):
        return self.head(self.f(add_coord(x))).sigmoid()


def eval_candidate_coord(model, ce):
    model.eval(); x = ce["x"]; gt = ce["gt"].numpy(); meta = ce["meta"].numpy()
    with torch.no_grad(): pr = model(x).numpy().reshape(-1, 4, 2) * CROP
    pts = np.stack([pr[q] / CROP * float(meta[q, 2]) + np.array([float(meta[q, 0]) - float(meta[q, 2]) / 2,
                                                                  float(meta[q, 1]) - float(meta[q, 2]) / 2]) for q in range(len(pr))])
    e = np.linalg.norm(pts - gt, axis=-1).mean(1)
    return {"mean_corner_err_orig_px": float(e.mean()), "median_err_orig_px": float(np.median(e)),
            "pck_5px_orig": float((e < 5).mean()), "pck_10px_orig": float((e < 10).mean()), "n": int(len(e))}


def eval_oracle(model, ds):
    model.eval(); errs=[]; p5=0
    with torch.no_grad():
      for i in range(0, len(ds), 128):
        im = torch.stack([ds[j][0] for j in range(i, min(i+128, len(ds)))])
        t = torch.stack([ds[j][1] for j in range(i, min(i+128, len(ds)))])
        pr = model(im).numpy().reshape(-1,4,2); e = np.linalg.norm((pr-t.numpy().reshape(-1,4,2))*CROP, axis=-1).mean(1)
        errs.append(e)
    e=np.concatenate(errs); return {"mean_corner_err_crop_px":float(e.mean()), "pck5_crop_px":float((e<5).mean()), "n":len(e)}


class CoordCandDataset(torch.utils.data.Dataset):
    def __init__(self):
        from armor_corner_robust_train import CandidateTrainDataset
        self.d = CandidateTrainDataset()
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        return self.d[i]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=4); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--out',default=f'{RDIR}/r4_coord'); args=ap.parse_args()
    import os; os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(14); torch.manual_seed(0); random.seed(0)
    import numpy as np; np.random.seed(0)
    from armor_corner_robust_train import eval_candidate
    ce=torch.load(f'{RDIR}/cand_eval.pt')
    model=CoordCornerNet(); ck=torch.load(f'{ROOT}/experiments/armor_corner/best.pt',map_location='cpu')
    sd=ck['model']; sd={k:v for k,v in sd.items() if not k.startswith('f.0.0.')}
    print('load missing',model.load_state_dict(sd,strict=False),flush=True)
    with torch.no_grad(): model.f[0][0].weight[:, :3] = ck['model']['f.0.0.weight']
    print('baseline coordcand',eval_candidate_coord(model,ce), 'oracle', eval_oracle(model,CornerDataset('val')),flush=True)
    tr=CoordCandDataset(); ldr=DataLoader(tr,batch_size=args.batch,shuffle=True,num_workers=4)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    hist=[]; t0=time.time()
    for ep in range(1,args.epochs+1):
      model.train(); tl=0; nb=0
      for x,tg,_ in ldr:
        loss=F.smooth_l1_loss(model(x),tg,beta=.01); opt.zero_grad(); loss.backward(); opt.step(); tl+=float(loss); nb+=1
      sched.step(); cv=eval_candidate_coord(model,ce); ov=eval_oracle(model,CornerDataset('val'))
      rec={'ep':ep,'loss':tl/nb,**cv,'oracle_mean':ov['mean_corner_err_crop_px'],'oracle_pck5':ov['pck5_crop_px'],'elapsed_s':round(time.time()-t0,1)}; hist.append(rec); print(rec,flush=True)
      torch.save({'model':model.state_dict(),'epoch':ep,'cand':cv,'oracle':ov},f'{args.out}/best.pt')
    json.dump(hist,open(f'{args.out}/train_results.json','w')); print('DONE')

if __name__=='__main__': main()
