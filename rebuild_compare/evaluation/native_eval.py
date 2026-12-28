"""Out-of-source replays for all finished one-stage models. Val results are saved during training."""
import argparse

import torch

from rebuild_compare.common import setup
from rebuild_compare.paths import W


def run(tags, groups):
    dev = setup()
    for tag in tags:
        if tag in ("b_wide", "b_sep"):
            from rebuild_compare.routes.armornet.wide import evaluate as wide_eval
            from rebuild_compare.routes.armornet.wide import wide_model

            net = wide_model(tag, False)
            net.load_state_dict(
                torch.load(W / (tag + ".pt"), map_location="cpu", weights_only=True)
            )
            net.eval().to(dev)
            for group in groups:
                wide_eval(net, tag, dev, group)
        elif tag.startswith("b_"):
            from rebuild_compare.routes.armornet.train import Bnet, eval_one

            net = Bnet(tag[2:])
            net.load_state_dict(
                torch.load(W / (tag + ".pt"), map_location="cpu", weights_only=True)
            )
            net.eval().to(dev)
            for group in groups:
                eval_one(net, tag, dev, group)
        elif tag.startswith("a_"):
            from rebuild_compare.routes.yolo26.train import eval_a, load_a

            model = load_a(tag, dev)
            for group in groups:
                eval_a(model, tag, dev, group)
        elif tag.startswith("d"):
            from rebuild_compare.routes.independent.model import evaluate, read_net

            model = read_net(dev, tag)
            for group in groups:
                sizes = [(480, 640)] if group == "mixed_armor_1440" else [(480, 640), (240, 320)]
                for size in sizes:
                    evaluate(model, tag, dev, group, size)
        else:
            raise ValueError(tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["mixed_armor_1440", "mixed_armor_640"])
    p.add_argument(
        "--tags", nargs="+", default=["a_w75", "a_5", "a_45", "b_fixed", "b_detail", "d"]
    )
    run(**vars(p.parse_args()))
