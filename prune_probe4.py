#!/usr/bin/env python3
"""Try building DepGraph on the inner model body instead of the wrapper."""
import torch
import torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
model = YOLO(PT)
net = model.model.eval().cuda()
dummy = torch.randn(1, 3, 640, 640, device="cuda")

print("net type:", type(net).__name__)
if hasattr(net, "model"):
    print("net.model type:", type(net.model).__name__)

# Try candidate submodules as the tracing root
candidates = []
if hasattr(net, "model"):
    candidates.append(("net.model", net.model))
    if hasattr(net.model, "model"):
        candidates.append(("net.model.model", net.model.model))

for cname, cmod in candidates:
    print(f"\n=== Trying root: {cname} ({type(cmod).__name__}) ===")
    dg = tp.DependencyGraph()
    try:
        dg.build_dependency(cmod, example_inputs=dummy, verbose=False)
        n = len(dg.module2node)
        print("module2node size:", n)
        convs_in = sum(1 for m in dg.module2node if isinstance(m, torch.nn.Conv2d))
        print("Conv2d in graph:", convs_in)
        if n > 5:
            # test a pruning group
            convs = [m for m in cmod.modules() if isinstance(m, torch.nn.Conv2d)]
            c = convs[0]
            try:
                g = dg.get_pruning_group(c, tp.prune_conv_out_channels, idxs=[0])
                print("first conv group size:", len(g) if g else 0)
            except Exception as e:
                print("group error:", e)
    except Exception as e:
        print("build error:", repr(e)[:300])
