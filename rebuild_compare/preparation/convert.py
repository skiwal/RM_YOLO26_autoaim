"""Adapt the original 9-column converter to a configurable data root, preserving the split."""
import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import prepare_dataset as original
from rebuild_compare.paths import DATA, SOURCE


def convert(source, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty RM_DATA directory. Found existing files in {output}")
    groups = []
    for prefix, images, labels, split in original.SOURCES:
        paths = [source / Path(p).relative_to(original.ROOT) for p in (images, labels)]
        for d in paths:
            if not d.is_dir():
                raise FileNotFoundError(d)
        groups.append((prefix, *paths, split))
    counts = Counter()
    for prefix, images, labels, split in groups:
        imout, lbout = (output / d / split for d in ("images", "labels"))
        for folder in [imout, lbout]:
            folder.mkdir(parents=True, exist_ok=True)
        for p in sorted(images.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            annotation = labels / (p.stem + ".txt")
            if not annotation.is_file():
                continue
            stem = prefix + "_" + p.stem
            dst = imout / (stem + ".jpg")
            if dst.exists():
                raise ValueError(f"Two source images yield {dst}")
            try:
                os.link(p, dst)
            except OSError:
                shutil.copyfile(p, dst)
            counts[split + "_images"] += 1
            counts[split + "_objects"] += original.convert_label(
                annotation, lbout / (stem + ".txt")
            )
    if not all(counts[key + "_images"] for key in ("train", "val")):
        raise ValueError("Missing training or validation images with labels")
    import yaml

    config = dict(
        path=output.resolve().as_posix(),
        train="images/train",
        val="images/val",
        kpt_shape=[4, 2],
        flip_idx=[3, 2, 1, 0],
        names=original.NAMES,
    )
    (output / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(output, dict(counts))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    convert(SOURCE, DATA)
