from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from eafd_dataset.config import load_config
from eafd_dataset.randomization import build_scenario, encode_output, randomize_image


class RandomizationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        self.config["synthesis"]["min_long_side"] = 128
        self.config["synthesis"]["max_long_side"] = 128
        yy, xx = np.mgrid[0:128, 0:128]
        pattern = np.stack(
            [
                (xx * 2) % 256,
                (yy * 2) % 256,
                ((xx // 8 + yy // 8) % 2) * 180 + 30,
            ],
            axis=2,
        ).astype(np.uint8)
        self.image = Image.fromarray(pattern, mode="RGB")

    def test_scenario_and_output_are_deterministic(self):
        first_scenario = build_scenario(3, "X", self.config)
        second_scenario = build_scenario(3, "X", self.config)
        self.assertEqual(first_scenario, second_scenario)
        first = randomize_image(self.image, "source_abc", first_scenario)
        second = randomize_image(self.image, "source_abc", second_scenario)
        self.assertEqual(
            encode_output(first.image, first_scenario, "jpg"),
            encode_output(second.image, second_scenario, "jpg"),
        )

    def test_profile_bank_is_stratified(self):
        counts = Counter(
            build_scenario(index, "X", self.config)["profile"] for index in range(20)
        )
        self.assertEqual(counts, {"mild": 3, "field": 14, "stress": 3})

    def test_scenario_bank_is_source_label_independent(self):
        scenario = build_scenario(7, "Y", self.config)
        positive = randomize_image(self.image, "source_positive", scenario)
        negative = randomize_image(self.image, "source_negative", scenario)
        self.assertEqual(positive.scenario["scenario_id"], negative.scenario["scenario_id"])
        self.assertEqual(positive.scenario["severity"], negative.scenario["severity"])
        self.assertNotEqual(positive.scenario["sample_seed"], negative.scenario["sample_seed"])

    def test_surface_patch_removes_laboratory_frame_and_records_roi(self):
        specimen = Image.new("RGB", (128, 128), "white")
        draw = ImageDraw.Draw(specimen)
        draw.ellipse((7, 7, 121, 121), fill=(90, 100, 105))
        scenario = build_scenario(0, "X", self.config)
        scenario["geometry"]["surface_patch"] = True
        scenario["geometry"]["surface_patch_scale"] = 0.45
        randomized = randomize_image(specimen, "source_circle", scenario)
        roi_trace = randomized.transform_trace[0]
        self.assertTrue(roi_trace["applied"])
        self.assertGreaterEqual(roi_trace["roi_coverage"], 0.90)
        self.assertLess(roi_trace["source_area_fraction"], 0.50)


if __name__ == "__main__":
    unittest.main()
