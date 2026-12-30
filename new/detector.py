"""Frame API. Pass an OpenCV BGR uint8 array, keeping one Profile per stream."""
from pathlib import Path

import numpy as np

from .assets import MODELS, verify
from .runtime import Detector, Job, Refine, box, suppression, rectify, rgb

# Search input (slim = v5 IR, number = search width), final score, corner displacement gain.
PROFILES = {
    "slim": ("slim", 0.8, 0.0),
    "main": ("slim", 0.8, 0.5),
    "omni": (320, 0.25, 1.0),
    "omni384": (384, 0.4, 1.0),
    "omni448": (448, 0.4, 1.0),
    "retry": (320, 0.25, 1.0),
}
COLORS = ("blue", "red", "gray", "purple")
STICKERS = ("G", "1", "2", "3", "4", "5", "O", "Bs", "Bb")


class Profile:
    """Compile once, then call .infer(frame) for each decoded frame, serially."""

    def __init__(self, core, name, folder=MODELS, threads=1, threshold=None):
        if name not in PROFILES:
            raise ValueError(f"unknown profile: {name}")
        if threads < 1:
            raise ValueError("threads must be positive")
        self.name = name
        kind, default, self.alpha = PROFILES[name]
        self.th = default if threshold is None else threshold
        if not 0 < self.th < 1 or (kind == "slim" and self.th < 0.25):
            raise ValueError("threshold must be in (0, 1), at least 0.25 for v5")
        folder = Path(folder)
        verify(folder, [name])
        self.search = Detector(core, kind, folder, threads)
        self.retry = (
            Job(core, folder / "search_noaux.onnx", threads, width=448) if name == "retry" else None
        )
        self.used_second = False
        self.fix = Refine(core, folder / "point24.onnx", threads) if self.alpha > 0 else None
        self.read = Job(core, folder / "shape_cls.onnx", threads) if name == "main" else None
        self.jobs = (0, 0, 0)

    def __call__(self, im):
        if (
            not isinstance(im, np.ndarray)
            or im.ndim != 3
            or im.shape[2] != 3
            or im.dtype != np.uint8
            or not im.size
        ):
            raise ValueError("expected a non-empty H x W x 3 BGR uint8 frame")
        self.used_second = False
        result = self._predict(im, self.th)
        if self.retry is None or result:
            return result
        jobs = self.jobs
        self.used_second = True
        result = self._predict(im, 0.4, self.retry)
        self.jobs = tuple(a + b for a, b in zip(jobs, self.jobs))
        return result

    def _predict(self, im, threshold, search_net=None):
        found = self.search.candidates(im, search_net)
        reads, fixes = 0, 0
        results = []
        for s, label, _, q, *_rest in found:
            if s < threshold:
                continue
            if self.read:
                vals = self.read(rgb(rectify(im, q)))[0, 4:]
                reads += 1
                if 1.0 / np.exp(vals - vals.max()).sum() >= 0.90:
                    label = (label // 9) * 9 + int(vals.argmax())
            if self.fix:
                refined, _ = self.fix(im, q)
                q = q + self.alpha * (refined - q)
                fixes += 1
            results.append((s, label, box(q), q))
        self.jobs = (len(found), reads, fixes)
        return suppression(results)

    def infer(self, im):
        """Return a JSON-serializable mapping with original-pixel corners."""
        result = [
            dict(
                score=round(float(s), 6),
                class_id=int(c),
                color=COLORS[c // 9],
                sticker=STICKERS[c % 9],
                corners=q.astype(float).round(4).tolist(),
            )
            for s, c, _, q in self(im)
        ]
        return dict(
            profile=self.name,
            shape=list(im.shape[:2]),
            threshold=self.th,
            retry_at_448=self.used_second,
            active_threshold=0.4 if self.used_second else self.th,
            order=["TL", "BL", "BR", "TR"],
            detections=result,
        )
