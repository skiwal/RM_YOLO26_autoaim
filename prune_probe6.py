#!/usr/bin/env python3
"""Verify BNScalePruner works with the StaticTrace wrapper."""
import torch
import torch.nn as nn
import torch_pruning as tp
from torch_pruning.pruner.algorithms.batchnorm_scale_pruner import BNScalePruner
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
model = YOLO(PT)
net = model.model.eval().cuda()
save_set = set(getattr(net, "save", []) or [])

class StaticTrace(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.layers = base.model
        self.save = save_set
    def forward(self, x):
        y = []
        for idx, m in enumerate(self.layers):
            f = getattr(m, "f", -1)
            if isinstance(f, int):
                if f != -1:
                    x = y[f]
            else:
                x = [x if j == -1 else y[j] for j in f]
            x = m(x)
            if isinstance(x, tuple):
                x = x[0]
            y.append(x if idx in self.save else None)
        return x

wrapper = StaticTrace(net).eval().cuda()
for p in wrapper.parameters():
    p.requires_grad_(True)
dummy = torch.randn(1, 3, 640, 640, device="cuda")

imp = tp.importance.MagnitudeImportance(p=2, group_reduction="mean",
        normalizer="std", target_types=[nn.modules.batchnorm._BatchNorm])

# forward_fn: run the wrapper forward (already a module, so just call it)
pruner = BNScalePruner(
    model=wrapper,
    example_inputs=dummy,
    importance=imp,
    global_pruning=True,
    pruning_ratio=0.2,
    ignored_layers=[wrapper.layers[-1]],  # ignore final Detect/pose head
    round_to=8,
)
print("pruner built; groups:", len(pruner._groups))
n0 = sum(1 for _ in wrapper.modules() if isinstance(_, nn.Conv2d))
pruner.step()
n1 = sum(1 for _ in wrapper.modules() if isinstance(_, nn.Conv2d))
print("Conv2d before/after:", n0, n1)
with torch.no_grad():
    out = wrapper(dummy)
print("forward after prune:", out.shape)
