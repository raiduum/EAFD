from __future__ import annotations

import unittest

import numpy as np

from eafd_dataset.evidence import evaluate_connected_microcrack


class ConnectedMicrocrackEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.policy = {
            "policy_id": "connected_microcrack_gate_v1",
            "connectivity": 8,
            "min_component_pixels_at_1024": 24,
            "min_component_pixels_floor": 8,
            "min_component_span_fraction_diagonal": 0.025,
            "min_components": 1,
        }

    def test_empty_mask_has_no_component_and_fails(self):
        result = evaluate_connected_microcrack(
            np.zeros((192, 192), dtype=np.uint8), self.policy
        )
        self.assertEqual(result["component_count"], 0)
        self.assertEqual(result["qualifying_component_count"], 0)
        self.assertEqual(result["largest_component_pixel_count"], 0)
        self.assertFalse(result["passed"])

    def test_isolated_pixels_are_components_but_not_maskable_cracks(self):
        mask = np.zeros((192, 192), dtype=np.uint8)
        mask[10, 10] = 1
        mask[80, 120] = 1
        result = evaluate_connected_microcrack(mask, self.policy)
        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["largest_component_pixel_count"], 1)
        self.assertEqual(result["qualifying_component_count"], 0)
        self.assertFalse(result["passed"])

    def test_diagonal_eight_connected_path_qualifies(self):
        mask = np.zeros((192, 192), dtype=np.uint8)
        indices = np.arange(20, 60)
        mask[indices, indices] = 1
        result = evaluate_connected_microcrack(mask, self.policy)
        self.assertEqual(result["connectivity"], 8)
        self.assertEqual(result["component_count"], 1)
        self.assertEqual(result["qualifying_component_count"], 1)
        self.assertEqual(result["largest_component_pixel_count"], 40)
        self.assertTrue(result["passed"])

    def test_component_pixel_count_and_span_use_the_same_component(self):
        mask = np.zeros((192, 192), dtype=np.uint8)
        mask[10:13, 10:13] = 1
        mask[np.arange(80, 120), np.arange(80, 120)] = 1
        result = evaluate_connected_microcrack(mask, self.policy)

        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["largest_component_pixel_count"], 40)
        self.assertEqual(result["qualifying_component_count"], 1)
        self.assertTrue(result["passed"])

    def test_pixel_threshold_scales_with_image_area_and_respects_floor(self):
        small = evaluate_connected_microcrack(
            np.zeros((512, 512), dtype=np.uint8), self.policy
        )
        reference = evaluate_connected_microcrack(
            np.zeros((1024, 1024), dtype=np.uint8), self.policy
        )
        large = evaluate_connected_microcrack(
            np.zeros((2048, 2048), dtype=np.uint8), self.policy
        )
        self.assertEqual(small["minimum_component_pixels"], 8)
        self.assertEqual(reference["minimum_component_pixels"], 24)
        self.assertEqual(large["minimum_component_pixels"], 96)

    def test_contract_contains_only_stable_evidence_fields(self):
        result = evaluate_connected_microcrack(
            np.zeros((32, 48), dtype=np.uint8), self.policy
        )
        self.assertEqual(
            set(result),
            {
                "policy_id",
                "connectivity",
                "component_count",
                "qualifying_component_count",
                "largest_component_pixel_count",
                "largest_component_span_fraction_diagonal",
                "minimum_components",
                "minimum_component_pixels",
                "minimum_component_span_fraction_diagonal",
                "passed",
            },
        )

    def test_rejects_non_two_dimensional_masks_and_non_eight_connectivity(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            evaluate_connected_microcrack(
                np.zeros((8, 8, 1), dtype=np.uint8), self.policy
            )
        invalid_policy = {**self.policy, "connectivity": 4}
        with self.assertRaisesRegex(ValueError, "8-connectivity"):
            evaluate_connected_microcrack(
                np.zeros((8, 8), dtype=np.uint8), invalid_policy
            )


if __name__ == "__main__":
    unittest.main()
