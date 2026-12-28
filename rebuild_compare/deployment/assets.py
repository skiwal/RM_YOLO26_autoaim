"""Check external artifacts against this run's SHA-256 manifest. Never fetch or modify files."""
import argparse
import hashlib
import json
from pathlib import Path

from rebuild_compare.paths import ORIGINAL_SHA, PACKAGE, REFERENCE, TEACHER, V5, G, W

REFERENCES = {
    "v5": V5,
    "slim": REFERENCE / "v5_slim80ft_480x640.xml",
    **{
        key: REFERENCE / (name + "_480x640_trained.onnx")
        for key, name in [("m26", "m"), ("n26", "n"), ("w75", "w75")]
    },
}
U_MODELS = ("u_prop", "c_fine", "shape_cls")


def read(name):
    return json.loads((PACKAGE / "results" / name).read_text(encoding="utf-8"))


def expected(group):
    graphs = read("graphs.json")
    extras = read("artifacts.json")
    keys = {
        "u": U_MODELS,
        "board": (*U_MODELS, "v5", "slim"),
        "reference": tuple(REFERENCES),
        "graphs": tuple(k for k in graphs if k not in REFERENCES),
        "weights": (),
        "all": tuple(graphs),
    }[group]
    for name in keys:
        item = graphs[name]
        path = REFERENCES[name] if name in REFERENCES else G / item["file"]
        yield path, item["sha256"]
        if path.suffix == ".xml":
            yield path.with_suffix(".bin"), item["sha256_bin"]
    if group in ("u", "board", "graphs", "all"):
        yield G / "quality.npz", extras["graphs/quality.npz"]["sha256"]
    if group in ("weights", "all"):
        yield TEACHER, ORIGINAL_SHA
        for rel, meta in extras.items():
            if rel.startswith("weights/"):
                yield W / Path(rel).name, meta["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=("u", "board", "reference", "weights", "graphs", "all"),
        nargs="?",
        default="board",
    )
    parser.add_argument(
        "--existence-only",
        action="store_true",
        help="For local retrains, skip the archived hash comparison.",
    )
    args = parser.parse_args()
    errors = 0
    pairs = list(expected(args.group))
    for path, signature in pairs:
        if not path.is_file():
            print("Missing", path)
            errors += 1
        elif not args.existence_only:
            with path.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            if signature != digest.hexdigest():
                print("Different SHA-256", path)
                errors += 1
    if errors:
        raise SystemExit(
            f"{errors} of {len(pairs)} artifacts unavailable or different. See rebuild_compare/docs/reproduce.md."
        )
    print(
        len(pairs), "files verified", "by existence only" if args.existence_only else "by SHA-256"
    )


if __name__ == "__main__":
    main()
