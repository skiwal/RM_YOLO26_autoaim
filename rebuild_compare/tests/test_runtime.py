import unittest

import numpy as np

from rebuild_compare.deployment.runtime import TeamPort, crop, fit, peakmap
from rebuild_compare.preparation.geometry_audit import corrected


class Runtime(unittest.TestCase):
    def test_inverse_sampling_and_deploy_agree(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[209, 380] = 255
        patch = corrected(image, 380, 209, 128)
        self.assertEqual(int(patch[64, 64].min()), 255)
        np.testing.assert_array_equal(patch, crop(image, 380, 209, 128))

    def test_43_resize_and_legacy_padding(self):
        image = np.full((1080, 1440, 3), 255, np.uint8)
        filled, offset, scale = fit(image, 480, 640)
        np.testing.assert_allclose(offset, [0, 0])
        np.testing.assert_allclose(scale, [640 / 1440, 480 / 1080])
        self.assertTrue(np.all(filled == 1.0))
        padded, _, _ = fit(image, 640, 640, True)
        self.assertTrue(np.all(padded[:, :, 480:] == 0.0))

    def test_candidate_budget(self):
        heat = np.zeros((60, 80), np.float32)
        heat[6, 0:40:5] = [0.1, 0.2, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
        y, x = peakmap(heat, k=5, threshold=0.25)
        np.testing.assert_array_equal(x, [35, 30, 25, 20, 15])
        self.assertEqual(len(y), 5)

    def test_team_filters_and_original_pixels(self):
        class Fake:
            th = 0.70
            jobs = 3

            def as22(self, im):
                rows = np.zeros((1, 25200, 22), np.float32)
                rows[:, :, 8] = -80.0
                for j, (score, sticker) in enumerate([(0.79, 1), (0.95, 2), (0.91, 3)]):
                    rows[0, j, :8] = np.array([2, 2, 2, 12, 15, 12, 15, 2]) + j * 50
                    rows[0, j, 8] = np.log(score / (1 - score))
                    rows[0, j, 10] = 2.0
                    rows[0, j, 13 + sticker] = 1.0
                return rows

        runner = TeamPort(Fake())
        output = runner(np.zeros((1080, 1440, 3), np.uint8))
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0][1], 12)
        self.assertEqual(runner.jobs, 3)
        np.testing.assert_allclose(output[0][3][0], np.array([102, 102]) * 2.25)
