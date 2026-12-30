"""Offline FP32 reference for sparse search + geometric readout. No labels or temporal hints."""
from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def box(q):
    return np.r_[q.min(0), q.max(0)]


def rgb(im):
    return np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) * np.float32(
        1 / 255
    )


def nms(s, b, k):
    if not len(s):
        return []
    xywh = np.c_[b[:, :2], b[:, 2:] - b[:, :2]]
    return np.asarray(cv.dnn.NMSBoxes(xywh.tolist(), s.tolist(), 0.0, 0.3), int).ravel()[:k]


def suppression(dets):
    if len(dets) < 2:
        return dets
    ids = nms(np.array([x[0] for x in dets]), np.stack([x[2] for x in dets]), 100)
    return [dets[j] for j in ids]


def prep(im, h, w, direct=False):
    ih, iw = im.shape[:2]
    ratio = min(h / ih, w / iw)
    how = int if direct else round
    sh, sw = max(1, how(ih * ratio)), max(1, how(iw * ratio))
    x, y = (0, 0) if direct else ((w - sw) // 2, (h - sh) // 2)
    if (sh, sw) == (h, w) and (ih, iw) == (h, w):
        dst = im
    else:
        dst = np.full((h, w, 3), 0 if direct else 114, np.uint8)
        cv.resize(im, (sw, sh), dst=dst[y : y + sh, x : x + sw])
    return rgb(dst), np.array([x, y]), np.array([sw / iw, sh / ih])


class Job:
    def __init__(self, core, path, threads=1, width=None):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m new check first.")
        model = core.read_model(str(path))
        if width is not None:
            if width % 64:
                raise ValueError("search width must be divisible by 64")
            model.reshape([1, 3, width * 3 // 4, width])
        self.h, self.w = tuple(model.input().shape)[-2:]
        config = dict(
            NUM_STREAMS=1,
            INFERENCE_NUM_THREADS=threads,
            PERFORMANCE_HINT="LATENCY",
            INFERENCE_PRECISION_HINT="f32",
            ENABLE_CPU_PINNING=False,
        )
        self.cm = core.compile_model(model, "CPU", config)
        self.req = self.cm.create_infer_request()

    def __call__(self, x):
        return self.req.infer([x], share_inputs=True, share_outputs=True)[0]


@dataclass
class Proposal:
    score: float
    center: np.ndarray
    side: float
    loc: np.ndarray
    detail: object = None


def unpack(z, pad, scale, k, gate, kind):
    if kind == "slim":
        v = z[:, 8]
        ids = np.flatnonzero(v >= np.log(gate / (1 - gate)))
        if not len(ids):
            return []
        ids = ids[np.argsort(-v[ids], kind="stable")[:200]]
        conf = sigmoid(v[ids])
        q = z[ids, :8].reshape(-1, 4, 2)
        xyxy = np.c_[q.min(1), q.max(1)]
        out = []
        for i in nms(conf, xyxy, k):
            orig = (q[i] - pad) / scale
            b = box(orig)
            out.append(
                Proposal(
                    float(conf[i]),
                    (b[:2] + b[2:]) / 2,
                    max(4.0, 1.6 * max(b[2:] - b[:2])),
                    b,
                    (orig, z[ids[i], 9:].copy()),
                )
            )
        return out
    hm = sigmoid(z[0])
    ids = np.flatnonzero((hm >= gate) & (cv.dilate(hm, np.ones((5, 5), np.uint8)) == hm))
    if not len(ids):
        return []
    ids = ids[np.argsort(-hm.ravel()[ids], kind="stable")[:k]]
    y, x = np.divmod(ids, hm.shape[1])
    reg = z[:, y, x].T
    centers = ((np.stack([x, y], 1) + 0.5 + 0.5 * np.tanh(reg[:, 3:5])) * 4 - pad) / scale
    wh = np.exp(reg[:, 1:3].clip(-3.0, 3.0)) * 16.0 / scale
    return [
        Proposal(float(p), xy, max(4.0, 1.6 * max(size)), np.r_[xy - size / 2, xy + size / 2])
        for p, xy, size in zip(hm[y, x], centers, wh)
    ]


def crop(im, center, side):
    m = np.float32(
        [[side / 128, 0, center[0] - 0.5 * side], [0, side / 128, center[1] - 0.5 * side]]
    )
    a = cv.warpAffine(
        im,
        m,
        (128, 128),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return cv.resize(a, (64, 64), interpolation=cv.INTER_AREA)


def rectify(im, q):
    dest = np.float32([[6, 16], [6, 47], [89, 47], [89, 16]])
    m = cv.getPerspectiveTransform(q.astype(np.float32), dest)
    return cv.warpPerspective(
        im,
        m,
        (96, 64),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def features(tile, a, q, vals):
    """Same 15 training features and order as the side experiment's quality.py."""
    p = (q - np.float32(a.center)) / float(a.side)
    tl, bl, br, tr = p
    dx, dy = 0.5 * (tr - tl + br - bl), 0.5 * (bl - tl + br - tr)
    mid = p.mean(0)

    def length(d):
        return float(np.sqrt(max(1e-10, d[0] * d[0] + d[1] * d[1])))

    ht, wd = length(dy), length(dx)
    h1, h2, w1, w2 = map(length, (bl - tl, br - tr, tr - tl, br - bl))
    f, t = np.sort(vals[:4]), np.sort(vals[4:])
    uv = np.clip(np.rint((p + 0.5) * 64), 1, 62).astype(int)
    val = float(tile[uv[:, 1], uv[:, 0]].max(-1).mean()) / 255
    return np.array(
        [
            a.score,
            min(1.0, float(f[-1] - f[-2]) / 12.0),
            min(1.0, float(t[-1] - t[-2]) / 12.0),
            min(0.5, abs(mid[0])),
            min(0.5, abs(mid[1])),
            min(3.0, abs(np.log((wd + 0.0001) / 0.60))),
            min(3.0, abs(np.log((ht + 0.0001) / 0.28))),
            min(2.0, abs(np.log((h1 + 0.0001) / (h2 + 0.0001)))),
            min(2.0, abs(np.log((w1 + 0.0001) / (w2 + 0.0001)))),
            abs(dy[0] / ht),
            abs(dx[1] / wd),
            float(dx[0] < 0 or dy[1] < 0),
            min(1.0, abs(float(dx @ dy) / (ht * wd))),
            val,
            min(1.0, float(tile.std()) / 80),
        ]
    )


SIGN = np.float32([[1, 1], [1, -1], [-1, -1], [-1, 1]])


def height(q):
    return 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))


class Refine:
    def __init__(self, core, file, threads=1):
        self.job = Job(core, file, threads)

    def __call__(self, im, q):
        side = max(15.0, 1.45 * height(q))
        step = side / 24
        buf = np.empty((4, 24, 24, 3), np.uint8)
        for patch, (x, y), (dx, dy) in zip(buf, q, SIGN):
            m = np.float32(
                [[dx * step, 0, x - dx * step * 11.5], [0, dy * step, y - dy * step * 11.5]]
            )
            cv.warpAffine(
                im,
                m,
                (24, 24),
                dst=patch,
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
        x = np.ascontiguousarray(buf[:, :, :, ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255
        off = self.job(x)
        return q + off[:, :2] * side * SIGN, off[:, 2].copy()


class Detector:
    def __init__(self, core, kind, folder, threads=1):
        self.kind, self.gate, self.k = kind, 0.25, 5
        self.direct = kind == "slim"
        if self.direct:
            self.net = Job(core, folder / "v5_slim80ft_480x640.xml", threads)
        else:
            self.net = Job(
                core, folder / "search_noaux.onnx", threads, width=kind if kind != 320 else None
            )
            self.corn = Job(core, folder / "c_fine.onnx", threads)
            self.cls = Job(core, folder / "shape_cls.onnx", threads)
            with np.load(folder / "quality.npz", allow_pickle=False) as z:
                self.w, self.b = z["w"], float(z["b"].item())

    def search(self, im, net=None):
        net = self.net if net is None else net
        x, pad, scale = prep(im, net.h, net.w, self.direct)
        return unpack(net(x)[0], pad, scale, self.k, self.gate, self.kind)

    def local(self, im, a):
        tile = crop(im, a.center, a.side)
        q = (self.corn(rgb(tile)).reshape(4, 2) - 0.5) * np.float32(a.side) + np.float32(a.center)
        vals = self.cls(rgb(rectify(im, q)))[0]
        feat = features(tile, a, q, vals)
        return float(sigmoid(feat @ self.w + self.b)), q, vals.copy(), feat

    def candidates(self, im, net=None):
        found = []
        for a in self.search(im, net):
            if self.direct:
                q, vals = a.detail
                s, f = a.score, None
            else:
                s, q, vals, f = self.local(im, a)
            label = int(vals[:4].argmax() * 9 + vals[4:].argmax())
            found.append((s, label, box(q), q, a, vals, f))
        return found
