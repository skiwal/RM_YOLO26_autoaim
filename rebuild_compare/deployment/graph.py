"""Count static convolutions only. Each multiply-add counts as two FLOPs."""
import math

import openvino as ov


def graph_stats(model):
    macs = weights = layers = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() not in ("GroupConvolution", "Convolution"):
            continue
        count = math.prod(op.input(1).get_shape())
        batch, _, h, w = op.get_output_shape(0)
        macs += batch * h * w * count
        weights += count
        layers += 1
    return dict(conv_gflops=round(2 * macs / 1e9, 6), conv_weights=weights, conv_layers=layers)


def compile_cpu(core, graph, threads):
    return core.compile_model(
        graph,
        "CPU",
        dict(
            NUM_STREAMS=1,
            PERFORMANCE_HINT="LATENCY",
            INFERENCE_NUM_THREADS=threads,
            INFERENCE_PRECISION_HINT="f32",
        ),
    )


__all__ = ["graph_stats", "compile_cpu", "ov"]
