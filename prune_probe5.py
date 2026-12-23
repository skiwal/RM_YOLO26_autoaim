#!/usr/bin/env python3
"""Build a static-expansion trace wrapper so DepGraph can parse YOLO26."""
import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO

PT = "/home/ubuntu/code/RM_YOLO26_autoaim/experiments/b01_yolo26n_pose_baseline/weights/best.pt"
model = YOLO(PT)
net = model.model.eval().cuda()
seq = net.model  # nn.Sequential-like layers

print("net.save:", getattr(net, "save", None))
print("seq len:", len(seq))

save_set = set(getattr(net, "save", []) or [])


class StaticTrace(nn.Module):
    """Statically unroll the YOLO layer list with static skip connections."""
    def __init__(self, base):
        super().__init__()
        self.layers = base.model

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
            y.append(x if idx in save_set else None)
        return x


wrapper = StaticTrace(net).eval().cuda()
for p in wrapper.parameters():
    p.requires_grad_(True)  # DepGraph relies on autograd; YOLO inference mode freezes grads
dummy = torch.randn(1, 3, 640, 640, device="cuda")
with torch.no_grad():
    out = wrapper(dummy)
print("wrapper forward OK:", out.shape)

dg = tp.DependencyGraph()
dg.build_dependency(wrapper, example_inputs=dummy, verbose=False)
print("module2node size:", len(dg.module2node))
convs_in = sum(1 for m in dg.module2node if isinstance(m, torch.nn.Conv2d))
print("Conv2d in graph:", convs_in)
print("--- all nodes ---")
for m, n in dg.module2node.items():
    nm = dg._module2name.get(m, "?")
    print(" node:", type(m).__name__, "| name:", nm, "| node.type:", getattr(n, "type", "?"))

# Inspect the raw autograd graph of one forward (grad ON)
o = wrapper(dummy)
gf = o.grad_fn
chain = []
for _ in range(12):
    if gf is None:
        break
    chain.append(gf.name() if hasattr(gf, "name") else type(gf).__name__)
    gf = getattr(gf, "next_functions", [(None,)] )[0][0] if gf.next_functions else None
print("grad_fn chain:", chain)

# test a pruning group on a big conv
convs = [m for m in wrapper.modules() if isinstance(m, torch.nn.Conv2d)]
tested = 0
for c in convs:
    try:
        g = dg.get_pruning_group(c, tp.prune_conv_out_channels, idxs=[0])
        if g and len(g) > 1:
            print("sample group on", c, "size", len(g))
            tested += 1
            if tested >= 3:
                break
    except Exception:
        pass
print("convs with multi-node group (sampled):", tested)
