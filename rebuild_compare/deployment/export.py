"""Export test models to ONNX and validate numerical output in OpenVINO 2024.6 FP32."""
import argparse
import warnings

import numpy as np
import onnx
import openvino as ov
import torch
import torch.nn as nn

from rebuild_compare.common import dump, sha
from rebuild_compare.deployment.graph import compile_cpu, graph_stats
from rebuild_compare.paths import G, W


class BPort(nn.Module):
    """Single anchor. Adapts the 26 training outputs to four corners and 22 values per row."""

    def __init__(self, model, h, w, fill=False):
        super().__init__()
        self.model = model
        yy, xx = torch.meshgrid(torch.arange(h // 8), torch.arange(w // 8), indexing="ij")
        self.register_buffer("grid", torch.stack((xx, yy), -1).reshape(1, -1, 2).float())
        self.fill = fill
        if fill:
            blank = torch.zeros(1, 25200 - xx.numel(), 22)
            blank[:, :, 8] = -80
            self.register_buffer("blank", blank)

    def forward(self, x):
        row = self.model(x).flatten(2).transpose(1, 2)
        center = row[:, :, 1:3] + self.grid
        q = (row[:, :, 5:13] + center.repeat(1, 1, 4)) * 8
        y = torch.cat((q, row[:, :, :1], row[:, :, 13:26]), -1)
        if self.fill:
            y = torch.cat([y, self.blank], 1)
        return y


class APort(nn.Module):
    """Convert a joint 36-score predictor to an inference adapter. Marginals keep the winning label."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        buf = torch.zeros(1, 25200 - 6300, 22)
        buf[:, :, 8] = -80
        self.register_buffer("blank", buf)

    def forward(self, x):
        z = self.model(x).transpose(1, 2)
        scores = z[:, :, :36].reshape(1, 6300, 4, 9)
        color = scores.amax(3)
        sticker = scores.amax(2)
        prob = color.amax(2, keepdim=True).clamp(1e-8, 1 - 1e-6)
        obj = torch.log(prob / (1 - prob))
        return torch.cat([torch.cat([z[:, :, 36:], obj, color, sticker], -1), self.blank], 1)


class ClsPort(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.cat(self.net(x), 1)


def get_model(name):
    port = name.endswith("_port")
    tag = name[:-5] if port else name
    if tag.startswith("a_"):
        from rebuild_compare.routes.yolo26.train import load_a

        a = load_a(tag, "cpu")
        return (APort(a) if port else a), (3, 480, 640)
    if tag.startswith("b_"):
        from rebuild_compare.routes.armornet.train import Bnet

        sz = (320, 320)
        if tag in ["b_wide", "b_sep"]:
            from rebuild_compare.routes.armornet.wide import wide_model

            net = wide_model(tag, False)
            sz = (480, 640)
        else:
            net = Bnet(tag[2:])
        net.load_state_dict(torch.load(W / (tag + ".pt"), map_location="cpu", weights_only=True))
        return BPort(net, *sz, fill=port), (3, *sz)
    if tag.startswith("d"):
        from rebuild_compare.routes.independent.model import Dport, read_net

        base, w = tag.rsplit("_", 1)
        w = int(w)
        h = 3 * w // 4
        return Dport(read_net("cpu", base), h, w, pad=port), (3, h, w)
    if tag == "u_prop":
        from rebuild_compare.routes.cascade.u_train import get_u

        return get_u("cpu"), (3, 240, 320)
    if tag in ("ctx_cls", "reb_cls", "shape_cls", "flip_cls"):
        from rebuild_compare.routes.cascade.context_cls import restore as restore_context

        return ClsPort(restore_context(tag.split("_")[0], "cpu")), (3, 64, 96)
    if tag in ["t_prop", "t_cls"]:
        from rebuild_compare.routes.cascade.tiny import get_net

        n = get_net(tag[2:], "cpu")
        if tag == "t_cls":
            return ClsPort(n), (3, 64, 96)
        return n, (4, 256, 256)
    if tag == "c_fine":
        from rebuild_compare.routes.cascade.spatial_fine import get_fine

        return get_fine("cpu"), (3, 64, 64)
    if tag == "c_proposal":
        from armor_proposal_model import ProposalNet

        net = ProposalNet()
        net.load_state_dict(torch.load(W / "c_proposal.pt", map_location="cpu", weights_only=True))
        return net, (4, 256, 256)
    if tag.startswith("c_"):
        from rebuild_compare.routes.cascade.train import restore

        net = restore(tag[2:], "cpu")
        if tag == "c_cls":
            return ClsPort(net), (3, 64, 96)
        if tag == "c_spatial":
            return net, (3, 64, 64)
        return net, (3, 128, 128)
    raise KeyError(tag)


@torch.no_grad()
def export(tag):
    torch.manual_seed(26)
    net, shape = get_model(tag)
    net.eval()
    x = torch.rand(1, *shape)
    y = net(x).numpy()
    p = G / (tag + ".onnx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            net,
            x,
            p,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(p))
    core = ov.Core()
    m = core.read_model(str(p))
    fwd = compile_cpu(core, m, 1)
    a = fwd([x.numpy()])[0]
    delta = float(np.max(np.abs(a - y)))
    close = np.allclose(a, y, atol=0.004, rtol=0.0002)
    report = dict(
        file=p.name,
        sha256=sha(p),
        params=sum(q.numel() for q in net.parameters()),
        **graph_stats(m),
        input=list(x.shape),
        output=list(y.shape),
        max_delta=delta,
        close=bool(close)
    )
    print(tag, report, flush=True)
    dump(G / (tag + ".json"), report)
    if not close or not np.isfinite(a).all():
        raise ValueError("OpenVINO mismatch: " + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(2)
    for tag in a.tags:
        export(tag)
