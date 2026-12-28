"""Paired scoring at 0.80. Same images, same GT indices. Disaggregate the dominant sequences."""
import hashlib
import json
import tarfile
from collections import Counter

import numpy as np

from rebuild_compare.common import bounds, data_paths, dump, load, split_data
from rebuild_compare.evaluation.metrics import match, truth
from rebuild_compare.paths import NATIVE, SOURCE, C, R


def sequences():
    path = C / "native_sequences.json"
    if path.is_file():
        return load(path)
    src = SOURCE / "data_downloads" / "mixed_armor.tar"
    wanted = {p.stem for g in ("mixed_armor_640", "mixed_armor_1440") for p in data_paths(g)[0]}
    out = {}
    # Only read in-memory records, no archive extraction to disk.
    with tarfile.open(src, "r:") as f:
        for e in f.getmembers():
            if not e.isfile() or not e.name.endswith(".json") or e.size > 1000000:
                continue
            meta = json.load(f.extractfile(e))["image"]
            if (meta["width"], meta["height"]) not in [(1440, 1080), (640, 480)]:
                continue
            img = f.getmember(e.name[:-5] + ".jpg")
            if not img.isfile() or img.size > 16000000:
                continue
            stem = hashlib.sha256(f.extractfile(img).read()).hexdigest()[:24]
            if stem in wanted:
                if stem not in out:
                    out[stem] = meta["sequence"]
    assert set(out) == wanted
    for g in ["mixed_armor_640", "mixed_armor_1440"]:
        assert Counter(out[p.stem] for p in data_paths(g)[0]) == Counter(
            load(NATIVE / "native.json")["groups"][g]["sequences"]
        )
    dump(path, out)
    return out


def check(g, ref, trial, seq, t=0.80):
    files, ldir = data_paths(g)
    _, hw = split_data(g)
    truth_rows = [truth(ldir / (p.stem + ".txt"), *s) for p, s in zip(files, hw)]
    cats = Counter(seq[p.stem] for p in files)
    big = {s for s, n in cats.items() if n >= 100}
    cid = np.array([j[0] for row in truth_rows for j in row])
    small = np.array([j[-1] < 32 for row in truth_rows for j in row])
    classes = ["G", "1", "2", "3", "4", "5", "O", "Bs", "Bb"]
    seqid = np.array([seq[p.stem] for p, row in zip(files, truth_rows) for one in row])

    def stats(model):
        a = np.load(R / (model + "_" + g + ".npz"))["detections"]
        a = a[a[:, 1] >= t]
        loc = np.searchsorted(a[:, 0], np.arange(len(files) + 1))
        e = np.full(len(cid), np.inf)
        n = 0
        for i, gt in enumerate(truth_rows):
            d = a[loc[i] : loc[i + 1]]
            q = d[:, 3:].reshape(-1, 4, 2).astype(float)
            y = list(zip(d[:, 1], d[:, 2], bounds(q), q))
            for score, j, err, _ in match(y, gt):
                if j >= 0:
                    e[n + j] = err
            n += len(gt)
        return e

    a = stats(ref)
    b = stats(trial)
    masks = {"all": cid >= 0, "small": small, "other_sequences": ~np.isin(seqid, list(big))}
    masks.update({s: seqid == s for s in sorted(big)})
    masks.update(
        {
            "small_" + s: v & small
            for s, v in list(masks.items())
            if s in big or s == "other_sequences"
        }
    )
    masks.update({"label_" + classes[k]: (cid % 9) == k for k in sorted(set(cid % 9))})

    def sub(use):
        av = a[use]
        bv = b[use]
        am = np.isfinite(av)
        bm = np.isfinite(bv)
        shared = am & bm
        return dict(
            gt=len(av),
            tp=[int(x.sum()) for x in [am, bm]],
            new=int((~am & bm).sum()),
            lost=int((am & ~bm).sum()),
            shared=int(shared.sum()),
            mean_px_if_both=[float(x[shared].mean()) for x in [av, bv]] if shared.any() else None,
            success5=[int((x < 5).sum()) for x in [av, bv]],
        )

    return {k: sub(v) for k, v in masks.items() if v.any()}


if __name__ == "__main__":
    seq = sequences()
    output = {}
    for g in ("mixed_armor_1440", "mixed_armor_640"):
        output[g] = {}
        for t in ["ov_slim_25", "ov_q_u_shape_g25_k5_1", "ov_q_u_shape_fine_g25_k5_1"]:
            r = check(g, "ov_v5_25", t, seq)
            output[g][t] = r
            print(g, t, r["all"], r["small"]["tp"], flush=True)
    dump(R / "paired.json", output)
