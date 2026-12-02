"""Run with python -m unittest discover -s tests from the repository root."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model" / "pa_msp_deployment"))
from fusion_score import THRESHOLD, predicted_subtype, score_modalities


class FrozenFusionTest(unittest.TestCase):
    def test_modality_order(self):
        for inputs, expected in [((1, 0, 0), 0.2), ((0, 1, 0), 0.4), ((0, 0, 1), 0.4)]:
            self.assertAlmostEqual(score_modalities(*inputs), expected)

    def test_decision_uses_unrounded_threshold(self):
        self.assertEqual(predicted_subtype(THRESHOLD), "UPA")
        self.assertEqual(predicted_subtype(THRESHOLD - 1e-10), "BPA")
        self.assertEqual(predicted_subtype(score_modalities(0.2, 0.6, 0.7)), "UPA")

    def test_invalid_branch_cannot_be_used_as_zero(self):
        for invalid in (float("nan"), float("inf"), -0.1, 1.01, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                score_modalities(0.3, invalid, 0.4)
