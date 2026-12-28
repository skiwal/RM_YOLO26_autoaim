"""Classify and measure the tiny cascade at an unassisted fixed threshold, using ground truth only for scoring."""
import argparse

import numpy as np
import torch

from rebuild_compare.common import setup
from rebuild_compare.paths import C
from rebuild_compare.routes.cascade.evaluate import full, images, score
from rebuild_compare.routes.cascade.proposal import assess
from rebuild_compare.routes.cascade.tiny import decode, get_net, small_input
from rebuild_compare.routes.cascade.train import restore


@torch.no_grad()
def get_b(group, net, dev):
    out = C / (group + "_tiny_peaks.npy")
    if out.is_file():
        return np.load(out)
    batch = []
    raw = []

    def one():
        tensor = torch.as_tensor(np.stack(batch), device=dev).permute(0, 3, 1, 2).float() / 255
        raw.append(decode(net(tensor)).cpu().numpy())
        batch.clear()

    for im in images(group):
        batch.append(small_input(im))
        if len(batch) == 32:
            one()
    if batch:
        one()
    b = np.concatenate(raw)
    np.save(out, b)
    return b


def report(group, prefix, b, y):
    np.savez_compressed(C / (prefix + "_" + group + "_raw.npz"), predictions=y)
    score(group, b, y, prefix)


def run(args):
    dev = setup()
    prop = get_net("prop", dev)
    cl = get_net("cls", dev)
    cn = restore("spatial", dev)
    for group in args.groups:
        b = get_b(group, prop, dev)
        print(group, assess(group, b))
        for z in args.zooms:
            tag = "t_z" + str(round(100 * z))
            y = full(group, b, "spatial", cn, cl, dev, z)
            report(group, tag, b, y)
        if args.cross:
            report(
                group, "t_fullcls", b, full(group, b, "spatial", cn, restore("cls", dev), dev, 1.0)
            )
            bold = np.load(C / (group + "_peaks.npy"))
            report(group, "t_fullprop", bold, full(group, bold, "spatial", cn, cl, dev, 1.0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["val"])
    p.add_argument("--zooms", nargs="+", type=float, default=[1.0])
    p.add_argument("--cross", action="store_true")
    run(p.parse_args())
