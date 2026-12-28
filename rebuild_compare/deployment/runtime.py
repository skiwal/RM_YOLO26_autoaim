"""Portable OpenVINO CPU reference. Requirements: Python 3, NumPy, OpenCV and OpenVINO.
No PyTorch, training source, device node, camera SDK or network access is needed."""
from pathlib import Path

import cv2 as cv
import numpy as np

from rebuild_compare.paths import REFERENCE, V5, G


def probs(z):
    u = np.exp(z - z.max(axis=-1, keepdims=True))
    return u / u.sum(-1, keepdims=True)


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -60.0, 60.0)))


def energy(x):
    b, g, r = cv.split(x.astype(np.float32))
    excess = np.maximum(r - np.maximum(g, b), b - np.maximum(r, g)).clip(0)
    hsv = cv.cvtColor(x, cv.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    return excess * np.clip((s - 40) / 80, 0, 1) * np.clip((v - 60) / 80, 0, 1)


def as_input(im):
    a = np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32)
    a *= np.float32(1.0 / 255)
    return a


def fit(im, h, w, legacy=False):
    ih, iw = im.shape[:2]
    r = min(w / iw, h / ih)
    rounding = int if legacy else round
    sw, sh = max(1, rounding(iw * r)), max(1, rounding(ih * r))
    x, y = (0, 0) if legacy else ((w - sw) // 2, (h - sh) // 2)
    out = np.full((h, w, 3), 0 if legacy else 114, np.uint8)
    cv.resize(im, (sw, sh), dst=out[y : y + sh, x : x + sw])
    return as_input(out[:, :, ::-1]), np.array([x, y]), np.array([sw / iw, sh / ih])


def finish(s, c, pts, threshold, offset=0, scale=1, boxes=None):
    mask = (s >= threshold) & np.isfinite(s)
    s, c, pts = s[mask], c[mask], pts[mask]
    if not len(s):
        return []
    lo = pts.min(1)
    hi = pts.max(1)
    if boxes is not None:
        lo = boxes[mask, :2]
        hi = boxes[mask, 2:]
    xywh = np.concatenate([lo, hi - lo], 1)
    keep = np.asarray(cv.dnn.NMSBoxes(xywh.tolist(), s.tolist(), 0.0, 0.3)).ravel()[:100]
    pts = (pts - offset) / scale
    outboxes = np.concatenate([(lo - offset) / scale, (hi - offset) / scale], 1)
    return [(float(s[j]), int(c[j]), outboxes[j], pts[j]) for j in keep]


def rect(im, q, context=False):
    p = np.float32(
        [[6, 16], [6, 47], [89, 47], [89, 16]] if context else [[0, 0], [0, 63], [95, 63], [95, 0]]
    )
    return cv.warpPerspective(
        im,
        cv.getPerspectiveTransform(q.astype("float32"), p),
        (96, 64),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def crop(im, x, y, side):
    a = side / 128
    m = np.array([[a, 0, x - 0.5 * side], [0, a, y - 0.5 * side]], np.float32)
    return cv.warpAffine(
        im,
        m,
        (128, 128),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def peakmap(h, k=20, threshold=0):
    pp = h * (cv.dilate(h, np.ones((5, 5), np.uint8)) == h)
    ids = np.flatnonzero(pp > max(-1.0, threshold - 1e-7))
    if not len(ids):
        return ids, ids
    ids = ids[np.argsort(-pp.ravel()[ids], kind="stable")[:k]]
    return np.divmod(ids, h.shape[-1])


class Job:
    def __init__(self, core, name, threads=1):
        p = Path(name) if Path(name).suffix else G / (name + ".onnx")
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing model {p}. Run python -m rebuild_compare assets --help"
            )
        m = core.read_model(str(p))
        self.shape = tuple(m.input().shape)
        self.cm = core.compile_model(
            m,
            "CPU",
            dict(
                NUM_STREAMS=1,
                INFERENCE_NUM_THREADS=threads,
                PERFORMANCE_HINT="LATENCY",
                INFERENCE_PRECISION_HINT="f32",
                ENABLE_CPU_PINNING=False,
            ),
        )
        self.req = self.cm.create_infer_request()

    def __call__(self, x):
        return self.req.infer([x], share_inputs=True, share_outputs=True)[0]


class Runner:
    """Returns (score, class_id, xyxy, TL BL BR TR original pixels), no whitelist or optical refinement."""

    def __init__(
        self, core, tag, main=True, threshold=0.25, threads=1, v5=V5, zoom=1.0, reference_dir=None
    ):
        self.quality = None
        if tag.startswith("q_"):
            from rebuild_compare.deployment.quality import Quality

            tag = tag[2:]
            if not tag.startswith(
                ("ref_", "u_ctx_", "t_ctx_", "u_flip_", "u_shape_", "t_shape_", "t_flip_")
            ):
                raise ValueError("Use q_ with a refined model")
            self.quality = Quality(G)
        self.gate = 0.12 if self.quality else threshold
        gates = [f for f in tag.split("_") if f.startswith("g") and f[1:].isdigit()]
        if self.quality and gates:
            self.gate = int(gates[0][1:]) / 100.0
        self.aux = tag.startswith(("ref_", "aux_"))
        self.refine = tag.startswith("ref_")
        if self.aux:
            tag = tag[4:]
            self.read_cls = Job(core, "ctx_cls", threads)
            if self.refine:
                self.read_kp = Job(core, "c_spatial", threads)
        self.tag = tag
        self.th = threshold
        self.main = main
        self.zoom = zoom
        self.jobs = 0
        self.cascade = tag.startswith(("t_", "c_", "u_"))
        if self.cascade:
            self.tiny = tag.startswith(("t_", "u_"))
            self.rgb = tag.startswith("u_")
            self.k = int(tag.rsplit("k", 1)[-1])
            self.prop = Job(
                core, "u_prop" if self.rgb else "t_prop" if self.tiny else "c_proposal", threads
            )
            pick = next((n for n in ["ctx", "reb", "flip", "shape"] if "_" + n + "_" in tag), None)
            self.with_context = pick in ("ctx", "flip", "shape")
            self.corn = Job(core, "c_fine" if "_fine_" in tag else "c_spatial", threads)
            cls_name = (
                (pick + "_cls")
                if pick
                else ("t_cls" if self.tiny and "bigcls" not in tag else "c_cls")
            )
            self.cls = Job(core, cls_name, threads)
        else:
            model = tag
            if tag == "v5":
                model = v5
            refs = {
                "slim": "v5_slim80ft_480x640.xml",
                "m26": "m_480x640_trained.onnx",
                "n26": "n_480x640_trained.onnx",
                "w75": "w75_480x640_trained.onnx",
            }
            if tag in refs:
                folder = Path(reference_dir) if reference_dir else REFERENCE
                model = folder / refs[tag]
            if tag in ("d", "dfull"):
                model = "d_640" if main or tag == "dfull" else "d_320"
            self.net = Job(core, model, threads)
            self.h, self.w = self.net.shape[2:]

    def __call__(self, im):
        if self.cascade:
            return self.run3(im)
        out = self.dense(im)
        if self.aux:
            return self.second(im, out)
        return out

    def as22(self, im):
        """Dense compatibility buffer for a 4:3 input, in 640 x 480 pixel coordinates, before final NMS."""
        h, w = im.shape[:2]
        if 4 * h != 3 * w:
            raise ValueError("as22 requires a 4:3 image")
        if self.tag in ("slim", "v5"):
            y = self.net(fit(im, self.h, self.w, True)[0])
            if y.shape[1] == 25200:
                return y
            raw = np.zeros((1, 25200, 22), dtype=np.float32)
            raw[:, :, 8] = -80
            raw[:, : y.shape[1]] = y
            return raw
        if self.cascade:
            return self.run3(im, port=True)
        if self.aux:
            return self.second(im, self.dense(im), port=True)
        raise ValueError(
            "Use --team only for v5, slim or a cascade/refinement with a 4:3 input. Benchmark other heads without --team."
        )

    def second(self, im, out, port=False):
        # Top-five coarse results after class-agnostic NMS. No GT data or temporal hints.
        self.jobs = min(5, len(out))
        if port:
            h, w = im.shape[:2]
            raw = np.zeros((1, 25200, 22), dtype=np.float32)
            raw[:, :, 8] = -80
        if not self.jobs:
            return raw if port else []
        scores = []
        pts = []
        cls = []
        for prob, baseid, box, q in out[:5]:
            if self.refine:
                cx, cy = (box[:2] + box[2:]) * 0.5
                side = max(4.0, 1.6 * max(box[2:] - box[:2]))
                tile = cv.resize(crop(im, cx, cy, side), (64, 64), interpolation=cv.INTER_AREA)
                q = (self.read_kp(as_input(tile[:, :, ::-1])).reshape(4, 2) - 0.5) * np.float32(
                    side
                ) + np.array([cx, cy], np.float32)
            vals = self.read_cls(as_input(rect(im, q, True)[:, :, ::-1]))[0]
            c, t = probs(vals[:4]), probs(vals[4:])
            pts.append(q)
            cls.append(c.argmax() * 9 + t.argmax())
            scores.append(
                self.quality(tile, side, cx, cy, prob, q, vals)
                if self.quality
                else prob * c.max() * t.max()
            )
            if port:
                row = raw[0, len(scores) - 1]
                # Pixel coordinates for an explicitly resized 640 x 480 stream.
                row[:8] = (q * np.array([640 / w, 480 / h], np.float32)).ravel()
                ps = float(np.clip(scores[-1], 1.0e-8, 1 - 1.0e-6))
                row[8] = np.log(ps / (1 - ps))
                row[9:22] = vals
        if port:
            return raw
        return finish(np.array(scores), np.array(cls), np.stack(pts), self.th)

    def dense(self, im):
        x, pad, sc = fit(im, self.h, self.w, self.tag in ("v5", "slim"))
        raw = self.net(x)[0]
        if self.tag in ("n26", "m26", "w75"):
            prob = raw[4:40, :].max(0)
            ids = np.flatnonzero(prob >= self.gate)
            z = raw[:, ids].T
            boxes = np.c_[z[:, :2] - z[:, 2:4] * 0.5, z[:, :2] + z[:, 2:4] * 0.5]
            return finish(
                prob[ids],
                z[:, 4:40].argmax(1),
                z[:, 40:].reshape(-1, 4, 2),
                self.gate,
                pad,
                sc,
                boxes,
            )
        if self.tag.startswith("a_") and not self.tag.endswith("port"):
            prob = raw[:36, :].max(0)
            ids = np.flatnonzero(prob >= self.gate)
            ids = ids[np.argsort(-prob[ids], kind="stable")[:100]]
            return finish(
                prob[ids],
                raw[:36, ids].argmax(0),
                raw[36:, ids].T.reshape(-1, 4, 2),
                self.gate,
                pad,
                sc,
            )
        conf = sig(raw[:, 8])
        if self.tag.startswith("b_"):
            h, w = self.h // 8, self.w // 8
            v = conf[: h * w].reshape(h, w)
            conf = conf[: h * w] * (cv.dilate(v, np.ones((3, 3), np.uint8)) == v).ravel()
        ids = np.flatnonzero(conf >= self.gate)
        if not len(ids):
            return []
        if self.tag.startswith(("b_", "d")):
            ids = ids[
                np.argsort(-conf[ids], kind="stable")[: 100 if self.tag.startswith("b_") else 200]
            ]
        rows = raw[ids]
        u = rows[:, 9:13]
        v = rows[:, 13:22]
        s = conf[ids]
        if not self.aux and self.tag.startswith(("b_", "d")):
            s = s * probs(u).max(1) * probs(v).max(1)
        return finish(
            s, u.argmax(1) * 9 + v.argmax(1), rows[:, :8].reshape(-1, 4, 2), self.gate, pad, sc
        )

    def prep(self, im):
        if self.rgb:
            x, self.xyoff, self.scale = fit(im, 240, 320)
            return x
        if self.tiny:
            x = cv.resize(im, (256, 256), interpolation=cv.INTER_LINEAR)
            e = energy(x)
        else:
            x = cv.resize(im, (256, 256), interpolation=cv.INTER_AREA)
            e = cv.resize(energy(im), (256, 256), interpolation=cv.INTER_AREA) * (255.0 / 128.0)
        return as_input(np.dstack((x, e.clip(0, 255).astype("uint8"))))

    def run3(self, im, port=False):
        h, w = im.shape[:2]
        z = self.prop(self.prep(im))[0]
        hm = sig(z[0])
        iy, ix = peakmap(hm, self.k, self.gate)
        self.jobs = len(iy)
        if port:
            raw = np.zeros((1, 25200, 22), dtype=np.float32)
            raw[:, :, 8] = -80
        if not self.jobs:
            return raw if port else []
        s = hm[iy, ix]
        reg = z[:, iy, ix].T
        xy = np.stack((ix, iy), -1) + 0.5
        if self.tiny:
            xy += np.tanh(reg[:, 3:5]) * 0.5
            wh = np.exp(reg[:, 1:3].clip(-2.5, 2.5)) / 16
        else:
            wh = sig(reg[:, 1:3])
        if self.rgb:
            ctr = (xy * 4 - self.xyoff) / self.scale
            sp = np.maximum(4.0, 1.6 * (wh * [320, 240] / self.scale).max(1)) * self.zoom
        else:
            ctr = xy / 64 * [w, h]
            sp = np.maximum(4.0, 1.6 * (wh * [w, h]).max(1)) * self.zoom
        pts = []
        cls = []
        scores = []
        for (cx, cy), side, prob in zip(ctr, sp, s):
            tile = crop(im, cx, cy, side)
            tile = cv.resize(tile, (64, 64), interpolation=cv.INTER_AREA)
            q = (self.corn(as_input(tile[:, :, ::-1])).reshape(4, 2) - 0.5) * np.float32(
                side
            ) + np.array([cx, cy], np.float32)
            vals = self.cls(as_input(rect(im, q, self.with_context)[:, :, ::-1]))[0]
            c, t = probs(vals[:4]), probs(vals[4:])
            pts.append(q)
            cls.append(c.argmax() * 9 + t.argmax())
            scores.append(
                self.quality(tile, side, cx, cy, prob, q, vals)
                if self.quality
                else prob * c.max() * t.max()
            )
            if port:
                row = raw[0, len(scores) - 1]
                # Pixel coordinates for an explicitly resized 640 x 480 stream.
                row[:8] = (q * np.array([640 / w, 480 / h], np.float32)).ravel()
                ps = float(np.clip(scores[-1], 1.0e-8, 1 - 1.0e-6))
                row[8] = np.log(ps / (1 - ps))
                row[9:22] = vals
        if port:
            return raw
        return finish(np.array(scores), np.array(cls), np.stack(pts), self.th)


class TeamPort:
    """Timed C++-style score/ID selection on one 4:3 image. Corner refinement and tracking excluded."""

    def __init__(self, inner):
        self.inner = inner
        self.jobs = 0
        if abs(self.inner.th - 0.7) > 0.00001:
            raise ValueError("--team requires --threshold 0.7")

    def __call__(self, im):
        v = self.inner.as22(im)[0]
        self.jobs = self.inner.jobs
        # The port emits an object logit in column 8. Score threshold of 0.70.
        scores = sig(v[:, 8].astype(np.float64))
        ids = np.flatnonzero(scores >= 0.70)
        sel = ids[np.isin(v[ids, 13:22].argmax(1), [0, 1, 3])]
        a = v[sel]
        s = scores[sel]
        pts = a[:, :8].reshape(-1, 4, 2) / (640 / im.shape[1])
        lo = pts.min(1)
        hi = pts.max(1)
        boxes = np.concatenate([lo, hi - lo], axis=1).astype("int32")
        keep = np.asarray(cv.dnn.NMSBoxes(boxes.tolist(), s.tolist(), 0.7, 0.3), int).ravel()
        labels = np.minimum(2, a[:, 9:13].argmax(1)) * 9 + a[:, 13:22].argmax(1)
        return [
            (float(s[j]), int(labels[j]), np.r_[lo[j], hi[j]], pts[j]) for j in keep if s[j] > 0.8
        ]
