#!/usr/bin/env python3
"""Probe: can torch-pruning DepGraph parse the YOLO26n-pose model?"""
import torch
import torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"

model = YOLO(PT)
net = model.model.eval().cuda()
dummy = torch.randn(1, 3, 640, 640, device="cuda")

# sanity: forward works
with torch.no_grad():
    out = net(dummy)
print("forward OK, outputs:", type(out), len(out) if isinstance(out, (list, tuple)) else "n/a")

dg = tp.DependencyGraph()
dg.build_dependency(net, example_inputs=dummy, verbose=False)
print("DepGraph built OK")
print("total groups:", len(dg._groups) if hasattr(dg, "_groups") else "n/a")

# count prunable convs / bns with a group
convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
print("Conv2d:", len(convs), "BatchNorm2d:", len(bns))

ok_conv = 0
for c in convs:
    try:
        g = dg.get_pruning_group(c, tp.prune_conv_out_channels, idxs=[0])
        if g is not None and len(g) > 0:
            ok_conv += 1
    except Exception:
        pass
print("convs with a valid pruning group:", ok_conv, "/", len(convs))
