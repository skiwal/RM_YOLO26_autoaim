"""Build evaluation groups from two local rmcv/armor archives. No downloading or archive extraction."""
import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter

import numpy as np
from PIL import Image

from rebuild_compare.paths import DATA, NATIVE, PACKAGE, SOURCE

COLORS = ("blue", "red", "gray", "purple")
MARKS = ("sentry", "1", "2", "3", "4", "5", "outpost", "base_small", "base_large")


def labels_for(row):
    image = row["image"]
    size = np.array([image["width"], image["height"]])
    text, ignored, negative, truncated = [], [], 0, 0
    for obj in row["objects"]:
        role = obj.get("role") or "positive"
        if role == "negative":
            negative += 1
            continue
        if role == "ignore":
            x, y, w, h = obj["bbox"]
            ignored.append([x, y, x + w, y + h])
            continue
        if role != "positive" or obj["corner_def"] != "sjtu4":
            raise ValueError("Expected positive sjtu4 annotations")
        sticker = obj["sticker"]
        if sticker == "base":
            sticker += "_" + obj["size"]
        category = 9 * COLORS.index(obj["color"]) + MARKS.index(sticker)
        points = np.asarray(obj["corners"], dtype=np.float64) / size
        if (
            points.shape != (4, 2)
            or not np.isfinite(points).all()
            or min(np.ptp(points, axis=0)) <= 0
        ):
            raise ValueError("Invalid annotation")
        # Preserve inferred points beyond the border. Do not clamp to an easier target.
        truncated += int(0 in (obj.get("visibility") or []))
        lo, hi = points.min(0), points.max(0)
        coords = np.concatenate([(lo + hi) * 0.5, hi - lo, points.ravel()])
        text.append(str(category) + " " + " ".join(f"{value:.10f}" for value in coords) + "\n")
    return text, ignored, negative, truncated


def read_member(archive, member, limit):
    if not member.isfile() or member.size > limit:
        raise ValueError(f"Invalid member {member.name}")
    with archive.extractfile(member) as f:
        return f.read()


def build():
    manifest = json.loads((PACKAGE / "results" / "datasets.json").read_text(encoding="utf-8"))
    seen = {}
    if NATIVE.exists() and any(NATIVE.iterdir()):
        raise FileExistsError(f"Set RM_NATIVE to an empty directory first. Found {NATIVE}")
    for split in ("train", "val"):
        files = sorted((DATA / "images" / split).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"Cannot deduplicate without {split} data")
        for path in files:
            seen[hashlib.sha256(path.read_bytes()).digest()] = split
    stats = {}
    for group in manifest["groups"]:
        for kind in ("images", "labels", "ignore"):
            (NATIVE / group / kind / "val").mkdir(parents=True, exist_ok=True)
        stats[group] = dict(
            images=0,
            instances=0,
            ignored=0,
            negative_regions=0,
            truncated=0,
            classes=Counter(),
            sequences=Counter(),
            overlaps=Counter(),
        )
    for source, digest in manifest["sha256"].items():
        archive_path = SOURCE / "data_downloads" / (source + ".tar")
        with archive_path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"File differs from experiment manifest {archive_path}")
        with tarfile.open(archive_path, "r:") as archive:
            for record in archive.getmembers():
                if not record.isfile() or not record.name.endswith(".json"):
                    continue
                row = json.loads(read_member(archive, record, 1_000_000))
                meta = row["image"]
                size = (meta["width"], meta["height"])
                group = f"{source}_{size[0]}"
                if size not in ((1440, 1080), (640, 480)) or group not in stats:
                    continue
                if meta["source"] != source:
                    raise ValueError(record.name)
                raw = read_member(
                    archive, archive.getmember(record.name[:-5] + ".jpg"), 16 * 1024**2
                )
                key = hashlib.sha256(raw).digest()
                report = stats[group]
                if key in seen:
                    report["overlaps"][seen[key]] += 1
                    continue
                seen[key] = group
                with Image.open(io.BytesIO(raw)) as picture:
                    if picture.size != size:
                        raise ValueError(record.name)
                lines, ignore, negative, truncated = labels_for(row)
                # Paths are constructed only from known group names and content hashes.
                stem = key.hex()[:24]
                root = NATIVE / group
                (root / "images" / "val" / (stem + ".jpg")).write_bytes(raw)
                (root / "labels" / "val" / (stem + ".txt")).write_text(
                    "".join(lines), encoding="utf8"
                )
                if ignore:
                    (root / "ignore" / "val" / (stem + ".json")).write_text(
                        json.dumps(ignore), encoding="utf8"
                    )
                report["images"] += 1
                report["instances"] += len(lines)
                report["ignored"] += len(ignore)
                report["negative_regions"] += negative
                report["truncated"] += truncated
                report["sequences"][meta["sequence"]] += 1
                report["classes"].update(int(line.split()[0]) for line in lines)
    snapshot = dict(sha256=manifest["sha256"], groups=stats)
    (NATIVE / "native.json").write_text(json.dumps(snapshot, indent=2), encoding="utf8")
    for name, actual in stats.items():
        print(name, actual["images"], actual["instances"], "overlaps", dict(actual["overlaps"]))
        if json.loads(json.dumps(actual)) != manifest["groups"][name]:
            raise ValueError(f"Split {name} differs from the experiment. Check training sources.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
