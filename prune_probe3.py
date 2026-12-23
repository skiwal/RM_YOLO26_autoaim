#!/usr/bin/env python3
"""Check what DepGraph actually traced."""
import torch
import torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
model = YOLO(PT)
net = model.model.eval().cuda()
dummy = torch.randn(1, 3, 640, 640, device="cuda")

dg = tp.DependencyGraph()
dg.build_dependency(net, example_inputs=dummy, verbose=False)

print("module2node size:", len(dg.module2node))
print("ops size:", len(dg.ops) if hasattr(dg, 'ops') else 'n/a')

# sample module names in graph
if hasattr(dg, '_module2name'):
    names = list(dg._module2name.values())
    print("sample modules in graph:", names[:20])

# node types
if dg.module2node:
    types = {}
    for m, n in dg.module2node.items():
        t = type(m).__name__
        types[t] = types.get(t, 0) + 1
    print("module types in graph:", sorted(types.items(), key=lambda x: -x[1])[:20])
