#!/usr/bin/env python3
"""Structured channel pruning of YOLO26n-pose via BN-gamma + DepGraph group pruning.

Strategy (Network Slimming style):
  * Importance = |BN gamma| (the learnable scale of each BN layer).
  * Globally rank every BN channel; remove lowest-importance ones up to `ratio`.
  * torch-pruning DependencyGraph resolves residual/Concat/C3k2/C2PSA couplings so
    every coupled Conv/BN channel is removed together (real FLOP reduction, not
    just zeroing weights).
  * Final Detect/Pose head is kept intact (its output width = #classes + kpts).

Usage:
  /tmp/yolo26env/bin/python prune_model.py --ratio 0.2 --exp-id p20_bn_gamma
"""
import argparse
import faulthandler
import itertools
import json
import math
import os
import time
from collections import defaultdict

faulthandler.dump_traceback_later(45, repeat=True)  # dump stack every 45s to locate stalls

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics.utils.torch_utils import model_info

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"


class StaticTrace(nn.Module):
    """Statically unroll YOLO's dynamic layer list so DepGraph can trace it."""

    def __init__(self, base):
        super().__init__()
        self.layers = base.model
        self.save = set(getattr(base, "save", []) or [])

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


def fix_split_sizes(dg):
    """Correct SPLIT node channel sizes in the DepGraph.

    torch-pruning 1.6.1's init_shape_information reads grad_fn._saved_split_sizes /
    _saved_self_sizes, but PyTorch 2.15 exposes _saved_split_size (chunk) and
    _saved_self_sym_sizes instead. The library therefore falls back to legacy
    recursive inference on this YOLO26 graph, producing WRONG / NEGATIVE split
    sizes (e.g. [96,96,-32,32]) which break downstream Conv in_channels coupling
    and cause shape mismatches after pruning. Reconstruct from grad_fn directly.
    """
    from torch_pruning.dependency import index_mapping
    nfix = 0
    for mod, node in dg.module2node.items():
        if node.type != tp.ops.OPTYPE.SPLIT:
            continue
        gf = node.grad_fn
        dim = getattr(gf, "_saved_dim", None)
        ss = None
        if hasattr(gf, "_saved_split_sizes") and dim == 1:
            ss = list(gf._saved_split_sizes)
        elif hasattr(gf, "_saved_split_size") and dim == 1:
            total = gf._saved_self_sym_sizes[1]
            chunk = gf._saved_split_size
            n = math.ceil(total / chunk)
            ss = [chunk] * (n - 1) + [total - chunk * (n - 1)]
        if ss is None:
            continue
        old = list(mod.split_sizes or [])
        mod.split_sizes = ss
        mod.offsets = [0] + list(itertools.accumulate(ss))
        if old != ss:
            nfix += 1
            print(f"  [split-fix] {node.name}: {old} -> {ss}")
    index_mapping.update_index_mapping(dg)
    print(f"[split-fix] corrected {nfix} SPLIT nodes")
    return nfix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=f"{ROOT}/experiments/b01_yolo26n_pose_baseline/weights/best.pt")
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--exp-id", default="p20_bn_gamma")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    yolo = YOLO(args.weights)
    net = yolo.model.eval().cuda()
    save_set = set(getattr(net, "save", []) or [])

    print("=== model info BEFORE pruning ===")
    _l0, params_before, _g0, gflops_before = model_info(net, verbose=True, imgsz=args.imgsz)

    # Build a statically-traceable wrapper; enable grad so autograd tracing works.
    wrapper = StaticTrace(net).eval().cuda()
    for p in wrapper.parameters():
        p.requires_grad_(True)
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device="cuda")

    dg = tp.DependencyGraph()
    dg.build_dependency(wrapper, example_inputs=dummy, verbose=False)
    print(f"DepGraph nodes: {len(dg.module2node)}")
    fix_split_sizes(dg)  # PyTorch 2.15 compatibility: correct SPLIT channel sizes

    head = wrapper.layers[-1]
    head_mods = set(head.modules())

    # EXCLUDE attention-block BNs (attn.qkv/pe/proj in C2PSA/PSA layers 10 & 22).
    # Their qkv/pe projections feed RESHAPE/SPLIT ops with huge stride; torch-pruning's
    # _FlattenIndexMapping explodes (verified: only these 4 BNs hang get_pruning_group).
    all_bns = [bn for bn in wrapper.modules()
               if isinstance(bn, nn.modules.batchnorm._BatchNorm)
               and bn in dg.module2node and bn not in head_mods]
    safe_bns = []
    excluded = []
    for bn in all_bns:
        name = dg.module2node[bn].name
        if ".attn." in name:
            excluded.append(name.split('(')[0])
            continue
        safe_bns.append(bn)
    print(f"Safe BNs: {len(safe_bns)}/{len(all_bns)} (attn excluded: {len(excluded)})")
    for n in excluded:
        print(f"  excluded: {n}")

    # Map each BN to its paired Conv2d (Conv-BN in the same parent module).
    # Pruning via the CONV root is the canonical torch-pruning path and couples
    # downstream in_channels correctly (BN root left a split-branch conv unpruned).
    parent_of = {}
    for parent in wrapper.modules():
        for child in parent.children():
            parent_of[child] = parent
    paired_conv = {}
    no_pair = []
    for bn in safe_bns:
        parent = parent_of.get(bn)
        conv = getattr(parent, "conv", None) if parent is not None else None
        if isinstance(conv, nn.modules.conv._ConvNd) and conv.out_channels == bn.num_features:
            paired_conv[bn] = conv
        else:
            no_pair.append(dg.module2node[bn].name.split('(')[0])
    print(f"Paired convs: {len(paired_conv)}/{len(safe_bns)} (no pair: {len(no_pair)})")
    for n in no_pair[:10]:
        print(f"  no-pair: {n}")

    # Rank paired conv out-channels by |gamma| of the paired BN.
    candidates = []
    for bn, conv in paired_conv.items():
        gamma = bn.weight.data.abs()
        for i in range(conv.out_channels):
            candidates.append((float(gamma[i]), conv, i))
    candidates.sort(key=lambda t: t[0])

    total_channels = len(candidates)
    target = int(total_channels * args.ratio)
    print(f"Conv channels (prunable): {total_channels}, target prune: {target} ({args.ratio:.0%})")

    # Cap: never prune more than 45% of any single conv's out_channels.
    max_per_conv = {}
    for bn, conv in paired_conv.items():
        max_per_conv[conv] = max(1, int(conv.out_channels * 0.45))
    pruned_per_conv = {}

    pruned = 0
    skipped = 0
    t0 = time.time()
    for step, (imp, conv, idx) in enumerate(candidates[:target]):
        if pruned_per_conv.get(conv, 0) >= max_per_conv[conv]:
            skipped += 1
            continue
        try:
            group = dg.get_pruning_group(conv, tp.prune_conv_out_channels, [idx])
            if group is None or not dg.check_pruning_group(group):
                skipped += 1
                continue
            n_before = conv.out_channels
            group.prune()
            removed = n_before - conv.out_channels
            pruned += removed
            pruned_per_conv[conv] = pruned_per_conv.get(conv, 0) + removed
        except Exception as e:
            skipped += 1
            if skipped <= 10:
                print(f"  [warn] skip: {type(e).__name__}: {e}")
        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{target}: pruned={pruned} skipped={skipped} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    dt = time.time() - t0
    print(f"Pruning done in {dt:.1f}s: skipped={skipped}, channels actually removed={pruned}")

    # Verify forward on the ORIGINAL net (net.model === wrapper.layers, same objects).
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    # Diagnose channel mismatches with hooks if forward fails.
    conv_in = {}
    def mk_hook(name):
        def h(mod, inp):
            conv_in[name] = (tuple(inp[0].shape) if isinstance(inp, (tuple,list)) and len(inp)>0 else None,
                             tuple(mod.weight.shape), mod.groups)
        return h
    hooks = []
    for name, mod in net.named_modules():
        if isinstance(mod, nn.modules.conv._ConvNd):
            hooks.append(mod.register_forward_pre_hook(mk_hook(name)))
    try:
        with torch.no_grad():
            out = net(dummy)
        print("forward after prune OK:", tuple(out.shape))
    except RuntimeError as e:
        print("FORWARD FAILED:", e)
        print("--- Conv input/weight mismatches ---")
        for name, (ish, wsh, grp) in conv_in.items():
            if ish and len(ish) > 1 and ish[1] != wsh[1]:
                print(f"  MISMATCH {name}: input ch={ish[1]} weight in ch={wsh[1]} weight={wsh} groups={grp}")
        for h in hooks:
            h.remove()
        raise
    for h in hooks:
        h.remove()

    print("=== model info AFTER pruning ===")
    _l1, params_after, _g1, gflops_after = model_info(net, verbose=True, imgsz=args.imgsz)

    outdir = f"{ROOT}/experiments/{args.exp_id}/weights"
    os.makedirs(outdir, exist_ok=True)
    save_path = f"{outdir}/pruned.pt"
    torch.save(net, save_path)
    print("saved:", save_path)

    summary = {
        "exp_id": args.exp_id,
        "base_weights": args.weights,
        "ratio": args.ratio,
        "prunable_bn_channels": total_channels,
        "target_prune": target,
        "actually_pruned": pruned,
        "skipped_groups": skipped,
        "params_before": int(params_before),
        "params_after": int(params_after),
        "gflofs_before": float(gflops_before),
        "gflofs_after": float(gflops_after),
        "forward_shape": list(out.shape),
        "note": "BN-gamma global structured pruning; head kept; needs finetune recovery",
    }
    with open(f"{ROOT}/experiments/{args.exp_id}/prune_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
