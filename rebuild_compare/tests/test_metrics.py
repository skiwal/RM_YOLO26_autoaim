"""Synthetic geometric and scoring tests. No training or private datasets required."""
import unittest

import numpy as np

from rebuild_compare.evaluation.metrics import at_precision, match, summarize
from rebuild_compare.preparation.native import labels_for


class Scoring(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[4.0, 4.0], [4.0, 14.0], [18.0, 14.0], [18.0, 4.0]])
        self.box = np.array([4, 4, 18, 14])
        self.targets = [(3, self.box, self.points, 20.0)]

    def test_wrong_label_takes_no_target_and_duplicates_are_false_positives(self):
        detections = [
            (0.76, 3, self.box, self.points),
            (0.96, 4, self.box, self.points),
            (0.81, 3, self.box, self.points + 1),
        ]
        rec = match(detections, self.targets, ignore=[self.box])
        self.assertEqual([r[1] for r in rec], [-1, 0, -1])
        self.assertAlmostEqual(rec[1][2], np.sqrt(2))
        self.assertEqual(match(detections, [], ignore=[self.box])[0][1], -2)

    def test_recall_and_s5_use_every_target(self):
        rec = [(0.80, 0, 4.0, 6.0), (0.90, 2, 5.0, 5.0), (0.95, -2, np.inf, np.inf)]
        metrics = summarize([15, 32, 96, 31], rec, 0.8)
        self.assertEqual(metrics["predictions"], 2)
        self.assertEqual(metrics["overall"]["recall"], 0.5)
        self.assertEqual(metrics["overall"]["success5"], 0.25)
        self.assertEqual(metrics["overall"]["all_four_under5"], 0.0)
        self.assertEqual(metrics["small"]["gt"], 2)
        self.assertEqual(metrics["tiny"]["gt"], 1)
        self.assertEqual(metrics["medium"]["gt"], 1)
        self.assertEqual(metrics["large"]["gt"], 1)
        self.assertIsNone(summarize([15], [], 0.25)["precision"])

    def test_precision_does_not_split_equal_scores(self):
        rows = [(0.9, 0, 1.0, 1.0), (0.9, -1, np.inf, np.inf)]
        self.assertIsNone(at_precision([30], rows, 0.92))
        self.assertEqual(at_precision([30], rows, 0.5)["threshold"], 0.9)

    def test_native_label_order(self):
        obj = dict(corner_def="sjtu4", sticker="3", color="red", corners=self.points.tolist())
        labels, ignore, negative, _ = labels_for(
            dict(
                image=dict(width=20, height=20),
                objects=[obj, dict(role="ignore", bbox=[2, 4, 5, 6]), dict(role="negative")],
            )
        )
        values = np.array(labels[0].split(), dtype=float)
        self.assertEqual(values[0], 12)
        np.testing.assert_allclose(values[5:].reshape(4, 2) * 20, self.points)
        self.assertEqual(ignore, [[2, 4, 7, 10]])
        self.assertEqual(negative, 1)
