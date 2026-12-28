"""Summaries for raw CPU end-to-end runs and neural convolution counts."""
from statistics import median

from rebuild_compare.common import dump, load, sha
from rebuild_compare.paths import ROOT, G, R


def allrows(source):
    d = load(ROOT / source)
    groups = {}
    for item in d["runs"]:
        groups.setdefault(item["tag"], []).append(item)
    assert all(len(v) == d["settings"]["rounds"] for v in groups.values())
    return d, groups


def rounds():
    d, items = allrows("five.json")
    assert d["settings"]["team"] and d["settings"]["threshold"] == 0.7
    result = {}
    for tag, runs in items.items():
        by = []
        for ids in [(0,), (1, 2, 3, 4)]:
            cam = [r["streams"][j] for r in runs for j in ids]
            cnt = {k: sum(r[k] for r in cam) for k in ["scheduled", "done", "dropped", "late"]}
            assert cnt["scheduled"] == cnt["dropped"] + cnt["done"]
            cnt["on_time"] = cnt["done"] - cnt["late"]
            cnt["worst_age95"] = max(r["age"]["p95_ms"] for r in cam)
            cnt["worst_service95"] = max(r["service"]["p95_ms"] for r in cam)
            cnt["median_age95"] = median(r["age"]["p95_ms"] for r in cam)
            cnt["fps_per_stream"] = cnt["done"] / sum(v["elapsed_s"] for v in runs) / len(ids)
            by.append(cnt)
        result[tag] = dict(
            main=by[0],
            omni=by[1],
            median_cores=median(r["cores"] for r in runs),
            cores=[r["cores"] for r in runs],
            scheduled=sum(o["scheduled"] for o in by),
            done=sum(o["done"] for o in by),
            late=sum(o["late"] for o in by),
            cpu_seconds_per_completed_frame=sum(r["cpu_seconds"] for r in runs)
            / sum(o["done"] for o in by),
        )
    for k, r in result.items():
        r["median_cpu_saved_vs_v5"] = 1 - r["median_cores"] / result["v5"]["median_cores"]
    dump(R / "five_summary.json", result)
    return result


def singles():
    d, items = allrows("single.json")
    out = {}
    for tag, rows in items.items():
        pair = {}
        for j, g in enumerate(["main", "omni"]):
            v = [r["cams"][j] for r in rows]
            pair[g] = {
                k: median(a[k] for a in v)
                for k in ["p50_ms", "p95_ms", "cpu_ms_per_frame", "local_calls"]
            }
        out[tag] = pair
    dump(R / "single_summary.json", out)
    return out


def models():
    import openvino as ov

    from rebuild_compare.deployment.graph import graph_stats
    from rebuild_compare.paths import REFERENCE, V5

    core = ov.Core()
    deploy = REFERENCE
    paths = {"v5": V5, "slim": deploy / "v5_slim80ft_480x640.xml"}
    for key, p in [("m26", "m"), ("n26", "n"), ("w75", "w75")]:
        paths[key] = deploy / (p + "_480x640_trained.onnx")
    info = {}
    for key, p in paths.items():
        m = core.read_model(str(p))
        info[key] = dict(
            **graph_stats(m),
            input=list(m.input().shape),
            output=list(m.output().shape),
            sha256=sha(p)
        )
        if p.suffix == ".xml":
            info[key]["sha256_bin"] = sha(p.with_suffix(".bin"))
    for p in G.glob("*.json"):
        meta = load(p)
        if "conv_gflops" in meta:
            assert meta["close"] and sha(p.with_suffix(".onnx")) == meta["sha256"]
            info[p.stem] = meta

    def g(tag):
        return info[tag]["conv_gflops"]

    cost = g("u_prop")
    local = g("c_fine") + g("shape_cls")
    calls = load(R / "ov_q_u_shape_fine_g25_k5_1_mixed_armor_640.json")["processing"][
        "local_calls_per_frame"
    ]
    main_calls = load(R / "ov_q_u_shape_fine_g25_k5_1_mixed_armor_1440.json")["processing"][
        "local_calls_per_frame"
    ]
    rates = {k: g(k) * 90 for k in ("v5", "m26", "n26", "slim", "w75")}
    for k in ("slim", "v5"):
        rates[k + "_mix"] = 30 * g(k) + 60 * (cost + local * calls)
        rates[k + "_mix_upper"] = 30 * g(k) + 60 * (cost + local * 5)
    rates["u_all"] = 90 * cost + local * (30 * main_calls + 60 * calls)
    summary = dict(
        main_mean_calls=main_calls,
        omni_mean_calls=calls,
        base=cost,
        local=local,
        mean_omni_gflops=cost + calls * local,
        max_gflops=cost + local * 5,
        conv_gflops_s=rates,
        saved_vs_v5=1 - rates["slim_mix"] / rates["v5"],
        saved_vs_m=1 - rates["slim_mix"] / rates["m26"],
    )
    dump(R / "graphs.json", info)
    dump(R / "model_budget.json", summary)
    print("Model budget", summary)


if __name__ == "__main__":
    f = rounds()
    s = singles()
    models()
    for k, r in f.items():
        print(
            k,
            r["median_cores"],
            r["done"],
            r["late"],
            r["main"]["worst_age95"],
            r["omni"]["worst_age95"],
        )
