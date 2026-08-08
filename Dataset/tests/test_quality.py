from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_dataset.config import load_config
from eafd_dataset.quality import evaluate_quality


class QualityTests(unittest.TestCase):
    def test_nonempty_procedural_hard_negative_requires_a_render_effect(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        yy, xx = np.mgrid[0:128, 0:128]
        texture = np.stack(
            [
                (xx * 3 + yy) % 255,
                (xx + yy * 2) % 255,
                (xx * 2 + yy * 3) % 255,
            ],
            axis=2,
        ).astype(np.uint8)
        image = Image.fromarray(texture, mode="RGB")
        rough = np.zeros((128, 128), dtype=np.uint8)
        rough[40:88, 40:88] = 1

        metrics, status, reasons, _ = evaluate_quality(
            image,
            image,
            1.0,
            config,
            pre_encode_reference=image,
            base_geometry_reference=image,
            hard_negative_reference=image,
            damage_masks={},
            hard_negative_masks={"rough_finish": rough},
            hard_negative_effect_masks={"rough_finish": rough},
            valid_surface_mask=np.ones((128, 128), dtype=np.uint8),
            occlusion_mask=np.zeros((128, 128), dtype=np.uint8),
            sample_role="injected_hard_negative",
        )

        self.assertEqual(
            metrics[
                "procedural_hard_negative_changed_pixel_recall_inside_mask"
            ],
            0.0,
        )
        self.assertEqual(status, "review")
        self.assertIn("hard_negative_render_effect_below_minimum", reasons)


if __name__ == "__main__":
    unittest.main()
