from __future__ import annotations

import unittest

import numpy as np

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import FACTORS
from eafd_raw_synthesis.evidence import (
    classify_visible_evidence,
    evaluate_connected_microcrack,
)


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_config()["evidence"]

    def test_diagonal_eight_connected_crack_passes(self) -> None:
        mask = np.zeros((128, 128), dtype=bool)
        indices = np.arange(20, 75)
        mask[indices, indices] = True
        result = evaluate_connected_microcrack(mask, self.policy)
        self.assertTrue(result["passed"])
        self.assertEqual(result["component_count"], 1)

    def test_isolated_pixel_fails(self) -> None:
        mask = np.zeros((128, 128), dtype=bool)
        mask[64, 64] = True
        self.assertFalse(evaluate_connected_microcrack(mask, self.policy)["passed"])

    def test_noncrack_only_is_possible(self) -> None:
        masks = {factor: np.zeros((128, 128), dtype=bool) for factor in FACTORS}
        masks["granulation_powdering"][20:40, 20:40] = True
        result = classify_visible_evidence(
            masks, source_verified_clean=False, policy=self.policy
        )
        self.assertEqual(result["early_freeze_evidence_level"], "possible")
        self.assertIsNone(result["damage_classification_target"])

    def test_failed_definite_is_not_downgraded(self) -> None:
        masks = {factor: np.zeros((128, 128), dtype=bool) for factor in FACTORS}
        masks["granulation_powdering"][20:40, 20:40] = True
        result = classify_visible_evidence(
            masks,
            source_verified_clean=False,
            policy=self.policy,
            requested_level="definite",
        )
        self.assertEqual(result["early_freeze_evidence_level"], "unknown")


if __name__ == "__main__":
    unittest.main()

