"""End-to-end evaluation of the decoupled pipeline:
  GT/oracle range -> 4-corner model -> perspective rectification -> faction/type classifier.

Also converts corner errors from crop pixels to original-image pixels and stores
`experiments/armor_pipeline_results.json`.
"""
import cv2
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from armor_corner_model import CornerNet, CornerDataset, CROP, CTX
from armor_classifier import ArmorClsNet, ClsDataset, rectify, W, H, evaluate as cls_evaluate

ROOT = "/home/ubuntu/code/RM_YOLO26_autoaim"


@torch.no_grad()
def main():
    ck = torch.load(f"{ROOT}/experiments/armor_corner/best.pt", map_location="cpu")
    corner = CornerNet().cuda().eval(); corner.load_state_dict(ck["model"])
    cck = torch.load(f"{ROOT}/experiments/armor_cls/best.pt", map_location="cpu")
    cls = ArmorClsNet().cuda().eval(); cls.load_state_dict(cck["model"])

    ds = CornerDataset("val")
    errs_crop = []
    for img, tgt, i in DataLoader(ds, batch_size=256, num_workers=2):
        pred = corner(img.cuda()).cpu().numpy().reshape(-1, 4, 2)
        t = tgt.numpy().reshape(-1, 4, 2)
        e = np.linalg.norm((pred - t) * CROP, axis=2).mean(1)
        errs_crop.extend(e.tolist())
    errs_crop = np.array(errs_crop)

    # scale crop px -> original image px
    orig_sides = []
    for f, cls_i, cx, cy, bw, bh, k in ds.items:
        im = cv2.imread(f); h, w = im.shape[:2]
        orig_sides.append(max(bw * w, bh * h) * CTX)  # = side_px
    orig_sides = np.array(orig_sides); errs_orig = errs_crop * orig_sides / CROP

    # Build classifier inputs from predicted corners
    predcrops = []
    p_f = []; p_t = []
    # Recompute predicted corners per item (same as above loop)
    idx = 0
    for i in range(len(ds)):
        img, tgt, _ = ds[i]
        p = corner(img.unsqueeze(0).cuda())[0].cpu().numpy().reshape(4, 2)
        f, cls_i, cx, cy, bw, bh, k = ds.items[i]
        im = cv2.imread(f); h, w = im.shape[:2]
        side = max(bw * w, bh * h) * CTX
        x0 = cx * w - side / 2; y0 = cy * h - side / 2
        pts = p * side + np.array([x0, y0])
        crop = cv2.cvtColor(rectify(im, pts), cv2.COLOR_BGR2RGB).astype(np.float32)
        predcrops.append(crop)
    predcrops = np.stack(predcrops).astype(np.uint8)

    # use a temporary dataset-like object for eval
    class _PD:
        def __len__(self): return len(predcrops)
        def __getitem__(self, i):
            im = torch.from_numpy(np.ascontiguousarray(predcrops[i].transpose(2, 0, 1))).float() / 255.0
            return im, torch.tensor(int(ds.facs[i]) if hasattr(ds, "facs") else 0), torch.tensor(0)

    # easier evaluate manually in batches
    from armor_classifier import labels_of
    gt_f = []; gt_t = []
    for f, cls_i, cx, cy, bw, bh, k in ds.items:
        a, b = labels_of(cls_i); gt_f.append(a); gt_t.append(b)
    gt_f = np.array(gt_f); gt_t = np.array(gt_t)
    p_f = []; p_t = []
    with torch.no_grad():
        for i in range(0, len(predcrops), 256):
            x = torch.from_numpy(predcrops[i:i+256].transpose(0,3,1,2)).float().div(255).cuda()
            of, ot = cls(x); p_f.append(of.argmax(1).cpu().numpy()); p_t.append(ot.argmax(1).cpu().numpy())
    p_f = np.concatenate(p_f); p_t = np.concatenate(p_t)
    n = len(p_f)
    cls_metrics = {
        "faction_top1": float((p_f == gt_f).mean()), "type_top1": float((p_t == gt_t).mean()),
        "joint_top1": float(((p_f == gt_f) & (p_t == gt_t)).mean()), "n": n,
    }

    # classifer with GT corners (sanity)
    gt_cls = cls_evaluate(cls, ClsDataset("val"))

    out = {
        "corner_model": {
            "n": int(n),
            "mean_corner_err_crop_px": float(errs_crop.mean()),
            "median_err_crop_px": float(np.median(errs_crop)),
            "mean_corner_err_orig_px": float(errs_orig.mean()),
            "median_err_orig_px": float(np.median(errs_orig)),
            "pck_2px_orig": float((errs_orig < 2).mean()),
            "pck_5px_orig": float((errs_orig < 5).mean()),
            "pck_10px_orig": float((errs_orig < 10).mean()),
            "pck5_crop_px": float((errs_crop < 5).mean()),
            "pck10_crop_px": float((errs_crop < 10).mean()),
        },
        "classifier_with_gt_corners": gt_cls,
        "classifier_with_predicted_corners": cls_metrics,
        "notes": "Range is the GT box (= oracle candidate range); the colour prior stage is measured separately (color_prior_results.json).",
    }
    json.dump(out, open(f"{ROOT}/experiments/armor_pipeline_results.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
