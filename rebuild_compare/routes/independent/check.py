import torch
from torch.nn import Conv2d

from rebuild_compare.common import dump
from rebuild_compare.paths import R
from rebuild_compare.routes.independent.model import Dnet, Dport, loss


def audit():
    torch.set_num_threads(2)
    torch.manual_seed(26)
    m = Dnet().eval()
    results = {}
    for h, w in [(480, 640), (240, 320)]:
        x = torch.rand(1, 3, h, w)
        stats = []
        hooks = [
            u.register_forward_hook(
                lambda layer, inputs, output: stats.append(
                    layer.weight.numel() * output.shape[-1] * output.shape[-2]
                )
            )
            for u in m.modules()
            if isinstance(u, Conv2d)
        ]
        port = Dport(m, h, w, pad=True)
        with torch.no_grad():
            y = port(x)
        for hook in hooks:
            hook.remove()
        assert list(y.shape) == [1, 25200, 22] and y.isfinite().all()
        if h == 240:
            assert (y[:, 6300:, 8] == -80).all()
        results[str(w)] = {
            "output_shape": list(y.shape),
            "mac": int(sum(stats)),
            "conv_weights": sum(v.weight.numel() for v in m.modules() if isinstance(v, Conv2d)),
            "params": sum(p.numel() for p in m.parameters()),
        }
        print(w, results[str(w)])
        a = torch.tensor(
            [
                [
                    [[40.0, 40.0], [40.0, 60.0], [64.0, 60.0], [64.0, 40.0]],
                    [[120.0, 30.0], [120.0, 114.0], [231.0, 114.0], [231.0, 30.0]],
                ]
            ]
        )
        label = torch.tensor([[1, 14]])
        o = m(x)
        l, _ = loss(o, a, label)
        l.backward()
        assert torch.isfinite(l) and all(
            t.grad is None or t.grad.isfinite().all() for t in m.parameters()
        )
        print("gradcheck finite", float(l))
    dump(R / "d_spec.json", results)


if __name__ == "__main__":
    audit()
