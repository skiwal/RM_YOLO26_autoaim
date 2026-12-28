"""Run all proposal peaks without GT access. Only after predictions are fixed, evaluate the old first-hit diagnostic."""
import argparse
import time

import cv2 as cv
import numpy as np
import torch

from armor_classifier import rectify
from armor_color_prior import colour_energy
from armor_corner_model import make_crop
from armor_proposal_model import ProposalNet
from rebuild_compare.common import compact, data_paths, dump, nms, save_metrics, setup, split_data
from rebuild_compare.paths import C, R, W
from rebuild_compare.preparation.geometry_audit import corrected
from rebuild_compare.routes.cascade.proposal import assess, hits, peaks
from rebuild_compare.routes.cascade.train import restore


def make_prop(x):
    y = cv.resize(x, (256, 256), interpolation=cv.INTER_AREA)
    e = cv.resize(colour_energy(x), (256, 256), interpolation=cv.INTER_AREA)
    return np.dstack([y, (e * 255 / 128).clip(0, 255).astype("uint8")])


def images(group):
    for path in data_paths(group)[0]:
        yield cv.imread(str(path))


@torch.no_grad()
def make_peaks(group, model, dev):
    if (C / (group + "_peaks.npy")).is_file():
        return np.load(C / (group + "_peaks.npy"))
    x = []
    out = []

    def push():
        z = torch.as_tensor(np.stack(x), device=dev).permute(0, 3, 1, 2).float() / 255
        out.append(peaks(model(z)).cpu().numpy())
        x.clear()

    for im in images(group):
        x.append(make_prop(im))
        if len(x) == 32:
            push()
    if x:
        push()
    result = np.concatenate(out)
    np.save(C / (group + "_peaks.npy"), result)
    return result


def crop_func(im, box, tag, zoom=1.0):
    h, w = im.shape[:2]
    x, y, bw, bh = box[:4] * [w, h, w, h]
    side = max(4.0, 1.6 * max(bw, bh)) * zoom
    im = (make_crop if tag == "old" else corrected)(im, x, y, side)
    if tag == "spatial":
        im = cv.resize(im, (64, 64), interpolation=cv.INTER_AREA)
    return im[:, :, ::-1], (x, y, side)


@torch.no_grad()
def full(group, b, tag, cn, cl, dev, zoom=1.0):
    ims = []
    out = []

    def push():
        crops = []
        meta = []
        begin = len(out)
        for j, im in enumerate(ims):
            for box in b[begin + j]:
                x, z = crop_func(im, box, tag, zoom)
                crops.append(x)
                meta.append(z)
        x = torch.tensor(np.stack(crops), device=dev).permute(0, 3, 1, 2).float() / 255
        k = cn(x).cpu().numpy().reshape(-1, 4, 2)
        m = np.array(meta, dtype=np.float32)
        q = (k - 0.5) * m[:, None, 2:] + m[:, None, :2]
        crops2 = [rectify(ims[j // 20], pts)[:, :, ::-1] for j, pts in enumerate(q)]
        u = torch.as_tensor(np.stack(crops2), device=dev).permute(0, 3, 1, 2).float() / 255
        a, c = cl(u)
        prob, ci = a.softmax(-1).max(-1)
        num, ti = c.softmax(-1).max(-1)
        sc = (prob * num).cpu().numpy() * b[begin : begin + len(ims), :, 4].reshape(-1)
        cls = (9 * ci + ti).cpu().numpy()
        out.extend(np.c_[sc, cls, q.reshape(-1, 8)].reshape(-1, 20, 10))
        ims.clear()

    for im in images(group):
        ims.append(im)
        if len(ims) == 8:
            push()
    if ims:
        push()
    return np.stack(out)


def score(group, b, p, tag):
    lab, shape = split_data(group)
    idx, obj, ok, rank = hits(lab, b)
    g = lab[idx, obj]
    gt = g[:, 5:].reshape(-1, 4, 2) * shape[idx, None, ::-1]
    # Legacy diagnostic only, not used for actual detection selection.
    pr = p[idx, rank]
    e = np.linalg.norm(pr[:, 2:].reshape(-1, 4, 2) - gt, axis=-1).mean(1)
    correct = g[:, 0].astype(int) == pr[:, 1].astype(int)
    rows = []
    for k in (1, 3, 5, 10, 20):
        sim = p[:, :k]
        pred = [nms(z[:, 0], z[:, 1].astype(int), z[:, 2:].reshape(-1, 4, 2)) for z in sim]
        metric = save_metrics(tag + "_k" + str(k), group, pred)
        use = ok & (rank < k)
        row = dict(
            tag=tag,
            k=k,
            objects=len(idx),
            hits=int(use.sum()),
            hit_mean=float(e[use].mean()),
            hit_pck5=int((use & (e < 5)).sum()),
            hit_cls5=int((use & correct & (e < 5)).sum()),
            hit_cls10=int((use & correct & (e < 10)).sum()),
            actual=compact(metric),
            all_scores=compact(metric, "0.0"),
        )
        rows.append(row)
        print("diag", tag, k, row["hit_cls5"], row["hit_mean"], flush=True)
    dump(R / (tag + "_" + group + "_funnel.json"), rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["val"])
    ap.add_argument("--tasks", nargs="+", default=["old", "fixed", "spatial"])
    ap.add_argument("--zoom", default=1.0, type=float)
    a = ap.parse_args()
    dev = setup()
    prop = ProposalNet()
    prop.load_state_dict(torch.load(W / "c_proposal.pt", map_location="cpu", weights_only=True))
    prop = prop.eval().to(dev)
    cl = restore("cls", dev)
    for group in a.groups:
        b = make_peaks(group, prop, dev)
        print("proposal", group, assess(group, b))
        for tag in a.tasks:
            st = time.perf_counter()
            prefix = "c_" + tag + ("_z" + str(round(a.zoom * 100)) if a.zoom != 1 else "")
            p = full(group, b, tag, restore(tag, dev), cl, dev, a.zoom)
            np.savez_compressed(C / (prefix + "_" + group + "_raw.npz"), predictions=p)
            score(group, b, p, prefix)
            print("seconds", round(time.perf_counter() - st, 2))


if __name__ == "__main__":
    main()
