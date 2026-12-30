"""Deployment regressions. Run with python -B -m unittest new.verification.test_deploy."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2 as cv
import numpy as np
import openvino as ov

from .. import bench, multi
from ..assets import MODELS, REQUIRED, verify
from ..detector import PROFILES, Profile
from ..smoke import frames, check_target


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        cls.core = ov.Core()
        cls.inputs = frames()

    def test_model_sets(self):
        self.assertEqual(set(PROFILES), set(REQUIRED))
        self.assertEqual(verify(), 7)
        for p, n in (("slim", 2), ("main", 4), ("omni", 5), ("retry", 5)):
            self.assertEqual(verify(MODELS, [p]), n)

    def test_incomplete_models(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "missing"):
                verify(folder, ["slim"])
            (Path(folder) / "point24.onnx").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify(folder, ["main"])

    def test_frames(self):
        for name in PROFILES:
            with self.subTest(profile=name):
                main = name in ("main", "slim")
                im = self.inputs["main/red2" if main else "omni/red2"]
                out = Profile(self.core, name).infer(im)
                check_target(out, 2.25 if main else 1)
                self.assertEqual(out["order"], ["TL", "BL", "BR", "TR"])
                self.assertEqual(out["shape"], list(im.shape[:2]))
                json.dumps(out, allow_nan=False)

    def test_retry_resets(self):
        net = Profile(self.core, "retry")
        first = net.infer(self.inputs["omni/red2"])
        empty = net.infer(self.inputs["omni/empty"])
        self.assertEqual(empty["detections"], [])
        self.assertTrue(empty["retry_at_448"])
        self.assertEqual(empty["active_threshold"], 0.40)
        self.assertEqual(net.infer(self.inputs["omni/red2"]), first)
        self.assertFalse(
            Profile(self.core, "omni").infer(self.inputs["omni/empty"])["retry_at_448"]
        )

    def test_reject_invalid_input(self):
        for args in (dict(threads=0), dict(threshold=0.1), dict(threshold=np.nan)):
            with self.assertRaises(ValueError):
                Profile(self.core, "main", **args)
        net = Profile(self.core, "slim")
        for bad in (
            None,
            np.empty((2, 2)),
            np.zeros((1, 1, 4), np.uint8),
            np.zeros((2, 2, 3), np.float32),
        ):
            with self.assertRaises(ValueError):
                net.infer(bad)

    def test_results_never_replace_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result"
            path.write_bytes(b"keep")
            for mod, args in ((bench, [folder, "--profiles", "slim"]), (multi, [folder, folder])):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    mod.main([*args, "--out", str(path)])
                self.assertEqual(path.read_bytes(), b"keep")
