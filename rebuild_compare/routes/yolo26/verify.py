import numpy as np
import torch

from rebuild_compare.common import dump, sha
from rebuild_compare.deployment.graph import compile_cpu, ov
from rebuild_compare.paths import C, R
from rebuild_compare.routes.yolo26.train import AModel

torch.set_num_threads(2)


def check():
    from rebuild_compare.paths import REFERENCE

    path = REFERENCE / "w75_kpt_480x640_trained.onnx"
    core = ov.Core()
    ref = compile_cpu(core, core.read_model(str(path)), 1)
    x = (
        np.asarray(np.load(C / "main_input.npy", mmap_mode="c")[23:24])
        .transpose(0, 3, 1, 2)
        .astype("float32")
        / 255
    )
    z = ref([x])[0]
    with torch.no_grad():
        m = AModel("a_w75").eval()
        y = m(torch.as_tensor(x))
        delta = float(np.max(np.abs(z - y.numpy())))
        print("ref", tuple(y.shape), delta)
        assert np.allclose(z, y.numpy(), rtol=2e-4, atol=0.003)
        for k in ["a_5", "a_45"]:
            u = AModel(k).eval()
            print(
                k,
                u(torch.as_tensor(x)).shape,
                sum(p.numel() for p in u.parameters()),
                sum(p.numel() for p in u.parameters() if p.requires_grad),
            )
    dump(
        R / "a_teacher_check.json",
        dict(file=path.name, refsha=sha(path), max_error=delta, close=True),
    )


if __name__ == "__main__":
    check()
