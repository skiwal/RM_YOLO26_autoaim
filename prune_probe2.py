#!/usr/bin/env python3
"""Deeper probe into torch-pruning DepGraph on YOLO26n-pose."""
import torch
import torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
model = YOLO(PT)
net = model.model.eval().cuda()
dummy = torch.randn(1, 3, 640, 640, device="cuda")

dg = tp.DependencyGraph()
dg.build_dependency(net, example_inputs=dummy, verbose=False)

# Inspect internal structures
print("attrs:", [a for a in dir(dg) if not a.startswith('__')])
if hasattr(dg, "_module2group"):
    print("module2group size:", len(dg._module2group))
if hasattr(dg, "_groups"):
    print("_groups size:", len(dg._groups))

convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
print("total Conv2d:", len(convs))

# Try each conv with several pruning fn types
fn_types = [
    ("out", tp.prune_conv_out_channels),
    ("in", tp.prune_conv_in_channels),
]
import inspect
for name, c in list(net.named_modules()):
    if isinstance(c, torch.nn.Conv2d):
        for fnname, fn in fn_types:
            try:
                g = dg.get_pruning_group(c, fn, idxs=[0])
                print(f"{name:45} {fnname} group_size={len(g) if g else 0}")
                break
            except Exception as e:
                pass
        break  # just first conv for now

# Count how many modules are in module2group
if hasattr(dg, "_module2group"):
    counted = 0
    for name, c in net.named_modules():
        if c in dg._module2group:
            counted += 1
    print("modules registered in module2group:", counted)

# Look at a known straight conv (first stem conv)
first = convs[0]
print("first conv:", first, "in", first.in_channels, "out", first.out_channels)
g = dg.get_pruning_group(first, tp.prune_conv_out_channels, idxs=[0])
print("first conv out group:", g)
