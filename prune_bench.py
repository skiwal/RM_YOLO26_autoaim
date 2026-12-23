#!/usr/bin/env python3
"""Benchmark per-channel get_pruning_group speed (official torch-pruning style)."""
import time, torch, torch.nn as nn, torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
m = YOLO(PT).model.eval().cuda()
save = set(getattr(m, "save", []) or [])

class T(nn.Module):
    def __init__(self, base):
        super().__init__(); self.layers = base.model; self.save = save
    def forward(self, x):
        y = []
        for idx, mod in enumerate(self.layers):
            f = getattr(mod, "f", -1)
            x = y[f] if (isinstance(f, int) and f != -1) else ([x if j == -1 else y[j] for j in f] if not isinstance(f, int) else x)
            x = mod(x)
            if isinstance(x, tuple): x = x[0]
            y.append(x if idx in self.save else None)
        return x

w = T(m).eval().cuda()
for p in w.parameters(): p.requires_grad_(True)
dummy = torch.randn(1,3,640,640,device="cuda")
dg = tp.DependencyGraph(); t=time.time()
dg.build_dependency(w, example_inputs=dummy, verbose=False)
print(f"build_dependency: {time.time()-t:.1f}s, nodes={len(dg.module2node)}")

bns = [bn for bn in w.modules() if isinstance(bn, nn.modules.batchnorm._BatchNorm) and bn in dg.module2node]
# time 20 single-idx group builds (no pruning) across first 20 BNs
t = time.time()
for bn in bns[:20]:
    g = dg.get_pruning_group(bn, tp.prune_batchnorm_out_channels, [0])
print(f"20 single-idx get_pruning_group: {time.time()-t:.2f}s")
# time 20 update_index_mapping calls alone
t = time.time()
from torch_pruning.dependency import index_mapping
for _ in range(20):
    index_mapping.update_index_mapping(dg)
print(f"20 update_index_mapping: {time.time()-t:.2f}s")
