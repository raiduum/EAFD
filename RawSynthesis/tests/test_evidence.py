from __future__ import annotations

import math
import unittest

import numpy as np

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.evidence import (
    aggregate_score,
    area_score,
    evaluate_connected_microcrack,
    score_level,
    score_synthetic_masks,
)


class FourFactorScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_config()["scoring"]["c_geometry"]

    def test_level_boundaries(self) -> None:
        self.assertIsNone(score_level(0.249999999))
        self.assertEqual(score_level(0.25), "L")
        self.assertEqual(score_level(0.50), "M")
        self.assertEqual(score_level(0.75), "H")

    def test_subthreshold_factors_are_zeroed_before_aggregate(self) -> None:
        score = aggregate_score({"C": 0.24, "F": 0.24, "G": 0.24, "D": 0.24})
        self.assertAlmostEqual(score, 1.0 / (1.0 + math.exp(1.28)), places=15)
        self.assertIsNone(score_level(score))

    def test_fgd_can_be_high_without_c(self) -> None:
        score = aggregate_score({"C": 0.0, "F": 0.95, "G": 0.85, "D": 0.75})
        self.assertEqual(score_level(score), "H")

    def test_area_knots_map_to_level_boundaries(self) -> None:
        for factor, ratios in {
            "F": (0.18, 0.42, 0.525),
            "G": (0.18, 0.425, 0.53),
            "D": (0.07, 0.235, 0.34),
        }.items():
            self.assertAlmostEqual(area_score(ratios[0], factor), 0.25)
            self.assertAlmostEqual(area_score(ratios[1], factor), 0.50)
            self.assertAlmostEqual(area_score(ratios[2], factor), 0.75)

    def test_eafd_is_exact_union_of_retained_factors(self) -> None:
        masks = np.zeros((4, 100, 100), dtype=bool)
        masks[1, 10:70, 10:70] = True
        masks[2, 40:95, 40:95] = True
        surface = np.ones((100, 100), dtype=bool)
        result = score_synthetic_masks(
            masks,
            surface,
            c_source_score=0.0,
            c_geometry_policy=self.policy,
        )
        self.assertTrue(
            np.array_equal(
                result["eafd_mask"], result["retained_factor_masks"].any(axis=0)
            )
        )
        self.assertIsNotNone(result["eafd_level"])

    def test_c_source_score_requires_visible_connected_geometry(self) -> None:
        masks = np.zeros((4, 100, 100), dtype=bool)
        masks[0, 20:22, 10:70] = True
        surface = np.ones((100, 100), dtype=bool)
        result = score_synthetic_masks(
            masks,
            surface,
            c_source_score=0.80,
            c_geometry_policy=self.policy,
        )
        self.assertEqual(result["factor_scores"]["C"], 0.80)
        self.assertEqual(result["factor_levels"]["C"], "H")

    def test_compact_c_geometry_uses_full_output_reference_shape(self) -> None:
        compact = np.zeros((64, 64), dtype=bool)
        compact[30:32, 10:45] = True
        local = evaluate_connected_microcrack(compact, self.policy)
        full_frame = evaluate_connected_microcrack(
            compact,
            self.policy,
            reference_shape=(1024, 1024),
        )
        self.assertTrue(local["passed"])
        self.assertFalse(full_frame["passed"])
        self.assertAlmostEqual(
            full_frame["largest_component_span_fraction_diagonal"],
            math.hypot(2, 35) / math.hypot(1024, 1024),
        )
        self.assertEqual(full_frame["reference_height"], 1024)
        self.assertEqual(full_frame["reference_width"], 1024)

    def test_retained_d_keeps_containing_f_plane(self) -> None:
        masks = np.zeros((4, 100, 100), dtype=bool)
        masks[3, 10:40, 10:40] = True
        result = score_synthetic_masks(
            masks,
            np.ones((100, 100), dtype=bool),
            c_source_score=0.0,
            c_geometry_policy=self.policy,
        )
        self.assertIsNotNone(result["factor_levels"]["D"])
        self.assertEqual(result["factor_levels"]["F"], "L")
        self.assertFalse(
            bool(
                np.any(
                    result["retained_factor_masks"][3]
                    & ~result["retained_factor_masks"][1]
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
