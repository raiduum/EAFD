from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.assets import asset_bank_fingerprint
from eafd_raw_synthesis.color import (
    apply_relative_log_appearance,
    extract_relative_log_appearance,
    linear_luminance,
)
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.constants import FACTORS, SPECIMEN_ROI_POLICY
from eafd_raw_synthesis.compositor import AssetTensorStore, BatchCompositor
from eafd_raw_synthesis.errors import ConfigurationError, InputContractError
from eafd_raw_synthesis.pipeline import _validate_asset_manifest
from eafd_raw_synthesis.recipe import PlacementRecipe, SampleRecipe
from eafd_raw_synthesis.records import AssetRecord
from eafd_raw_synthesis.utils import stable_digest

try:
    import torch
except ImportError:
    torch = None


class RelativeColorHarmonizationTests(unittest.TestCase):
    epsilon = 1e-6

    def _extract(
        self, damaged: np.ndarray, healthy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return extract_relative_log_appearance(
            damaged,
            healthy,
            np.ones(damaged.shape[:-1], dtype=bool),
            epsilon=self.epsilon,
            shadow_chroma_floor=0.01,
        )

    def _apply(
        self,
        target: np.ndarray,
        log_luminance: np.ndarray,
        log_chroma: np.ndarray,
        alpha: np.ndarray,
        *,
        strength: float = 1.0,
    ) -> np.ndarray:
        return apply_relative_log_appearance(
            target,
            log_luminance,
            log_chroma,
            alpha,
            residual_strength=strength,
            epsilon=self.epsilon,
            luminance_log_ratio_clip=(-3.0, 1.0),
            chroma_log_ratio_clip=(-1.0, 1.0),
            chroma_strength=1.0,
        )

    def test_donor_absolute_brightness_and_color_do_not_transfer(self) -> None:
        healthy_a = np.full((3, 4, 3), (0.30, 0.30, 0.30), dtype=np.float32)
        damaged_a = healthy_a * np.asarray((1.20, 0.90, 0.90), dtype=np.float32)
        healthy_b = healthy_a * 2.0
        damaged_b = damaged_a * 2.0
        luminance_a, chroma_a = self._extract(damaged_a, healthy_a)
        luminance_b, chroma_b = self._extract(damaged_b, healthy_b)
        np.testing.assert_allclose(luminance_a, luminance_b, atol=3e-6)
        np.testing.assert_allclose(chroma_a, chroma_b, atol=5e-6)

        target = np.broadcast_to(
            np.asarray((0.18, 0.33, 0.52), dtype=np.float32), (3, 4, 3)
        ).copy()
        alpha = np.ones((3, 4), dtype=np.float32)
        output_a = self._apply(target, luminance_a, chroma_a, alpha)
        output_b = self._apply(target, luminance_b, chroma_b, alpha)
        np.testing.assert_allclose(output_a, output_b, atol=6e-6)

    def test_relative_darkening_keeps_target_chromaticity(self) -> None:
        healthy = np.full((2, 3, 3), 0.50, dtype=np.float32)
        damaged = healthy * 0.50
        log_luminance, log_chroma = self._extract(damaged, healthy)
        target = np.broadcast_to(
            np.asarray((0.20, 0.40, 0.60), dtype=np.float32), (2, 3, 3)
        ).copy()
        output = self._apply(
            target,
            log_luminance,
            log_chroma,
            np.ones((2, 3), dtype=np.float32),
        )
        target_luminance = linear_luminance(target)
        output_luminance = linear_luminance(output)
        np.testing.assert_allclose(
            output_luminance / target_luminance, 0.50, atol=5e-6
        )
        np.testing.assert_allclose(
            output / output_luminance[..., None],
            target / target_luminance[..., None],
            atol=2e-5,
        )

    def test_zero_alpha_and_zero_strength_are_bit_exact_identity(self) -> None:
        target = np.asarray(
            [
                [[0.10, 0.30, 0.70], [0.80, 0.20, 0.10]],
                [[0.20, 0.20, 0.20], [0.95, 0.90, 0.85]],
            ],
            dtype=np.float32,
        )
        log_luminance = np.full((2, 2), -1.0, dtype=np.float32)
        log_chroma = np.full((2, 2, 3), 0.5, dtype=np.float32)
        zero_alpha = self._apply(
            target, log_luminance, log_chroma, np.zeros((2, 2), dtype=np.float32)
        )
        zero_strength = self._apply(
            target,
            log_luminance,
            log_chroma,
            np.ones((2, 2), dtype=np.float32),
            strength=0.0,
        )
        self.assertTrue(np.array_equal(zero_alpha, target))
        self.assertTrue(np.array_equal(zero_strength, target))

    def test_dark_and_saturated_edge_cases_remain_finite_and_in_gamut(self) -> None:
        target = np.asarray(
            [
                [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.01, 0.80, 0.03]],
            ],
            dtype=np.float32,
        )
        output = self._apply(
            target,
            np.asarray([[-8.0, 4.0], [-4.0, 3.0]], dtype=np.float32),
            np.asarray(
                [
                    [[5.0, -5.0, 2.0], [-5.0, 5.0, -2.0]],
                    [[5.0, 5.0, -5.0], [-5.0, 5.0, 5.0]],
                ],
                dtype=np.float32,
            ),
            np.ones((2, 2), dtype=np.float32),
            strength=1.25,
        )
        self.assertTrue(np.isfinite(output).all())
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)


class HarmonizationConfigurationTests(unittest.TestCase):
    def test_invalid_harmonization_policy_is_rejected(self) -> None:
        config = load_config()
        invalid_mode = copy.deepcopy(config)
        invalid_mode["harmonization"]["mode"] = "absolute_rgb"
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_mode)

        invalid_clip = copy.deepcopy(config)
        invalid_clip["harmonization"]["luminance_log_ratio_clip"] = [0.1, 1.0]
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_clip)

    def test_asset_bank_color_encoding_and_raw_identity_must_match(self) -> None:
        config = load_config()
        raw_fingerprint = "a" * 64
        annotation_sha256 = "b" * 64
        raw = {
            "schema_version": "eafd.raw_manifest.v3",
            "dataset_fingerprint": raw_fingerprint,
            "annotation_manifest_sha256": annotation_sha256,
            "factor_order": list(FACTORS),
            "index_config_fingerprint": stable_digest(config["index"]),
            "scoring_policy": copy.deepcopy(config["scoring"]),
            "scoring_policy_fingerprint": stable_digest(config["scoring"]),
            "specimen_roi_policy": copy.deepcopy(SPECIMEN_ROI_POLICY),
            "specimen_roi_policy_fingerprint": stable_digest(
                SPECIMEN_ROI_POLICY
            ),
        }
        asset = {
            "schema_version": "eafd.factor_asset_bank.v4",
            "raw_dataset_fingerprint": raw_fingerprint,
            "source_annotation_manifest_sha256": annotation_sha256,
            "asset_config_fingerprint": stable_digest(
                {
                    "assets": config["assets"],
                    "appearance_encoding": {
                        "mode": config["harmonization"]["mode"],
                        "epsilon": config["harmonization"]["epsilon"],
                        "shadow_chroma_floor": config["harmonization"][
                            "shadow_chroma_floor"
                        ],
                    },
                    "scoring": config["scoring"],
                    "specimen_roi": SPECIMEN_ROI_POLICY,
                }
            ),
            "factor_order": list(FACTORS),
            "normalized_size": config["assets"]["normalized_size"],
            "source_scoring_policy": copy.deepcopy(config["scoring"]),
            "source_specimen_roi_policy": copy.deepcopy(SPECIMEN_ROI_POLICY),
            "appearance_encoding": {
                "mode": config["harmonization"]["mode"],
                "epsilon": config["harmonization"]["epsilon"],
                "shadow_chroma_floor": config["harmonization"][
                    "shadow_chroma_floor"
                ],
            },
            "assets": [],
        }
        asset["asset_bank_fingerprint"] = asset_bank_fingerprint(asset)
        _validate_asset_manifest(asset, raw, config)

        wrong_raw = copy.deepcopy(asset)
        wrong_raw["raw_dataset_fingerprint"] = "c" * 64
        wrong_raw["asset_bank_fingerprint"] = asset_bank_fingerprint(wrong_raw)
        with self.assertRaises(InputContractError):
            _validate_asset_manifest(wrong_raw, raw, config)

        wrong_encoding = copy.deepcopy(asset)
        wrong_encoding["appearance_encoding"]["epsilon"] = 0.001
        with self.assertRaises(InputContractError):
            _validate_asset_manifest(wrong_encoding, raw, config)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class TorchColorHarmonizationTests(unittest.TestCase):
    def test_torch_matches_numpy_reference(self) -> None:
        config = load_config()
        target = np.asarray(
            [
                [[0.12, 0.28, 0.44], [0.75, 0.45, 0.20]],
                [[0.03, 0.65, 0.18], [0.82, 0.85, 0.90]],
            ],
            dtype=np.float32,
        )
        log_luminance = np.asarray(
            [[-0.8, 0.3], [-1.2, 0.0]], dtype=np.float32
        )
        log_chroma = np.asarray(
            [
                [[0.2, -0.1, -0.1], [-0.2, 0.3, -0.1]],
                [[0.1, 0.1, -0.2], [0.0, 0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        alpha = np.asarray([[1.0, 0.6], [0.25, 0.0]], dtype=np.float32)
        expected = apply_relative_log_appearance(
            target,
            log_luminance,
            log_chroma,
            alpha,
            residual_strength=1.1,
            epsilon=float(config["harmonization"]["epsilon"]),
            luminance_log_ratio_clip=tuple(
                config["harmonization"]["luminance_log_ratio_clip"]
            ),
            chroma_log_ratio_clip=tuple(
                config["harmonization"]["chroma_log_ratio_clip"]
            ),
            chroma_strength=float(config["harmonization"]["chroma_strength"]),
        )
        compositor = BatchCompositor.__new__(BatchCompositor)
        compositor.torch = torch
        compositor.config = config
        actual = compositor._apply_relative_appearance(
            torch.from_numpy(target.transpose(2, 0, 1)),
            torch.from_numpy(log_luminance[None]),
            torch.from_numpy(log_chroma.transpose(2, 0, 1)),
            torch.from_numpy(alpha[None] * 1.1),
        ).permute(1, 2, 0).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    def test_overlap_preserves_existing_raw_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset_path = root / "asset.npz"
            semantic = np.zeros((len(FACTORS), 8, 8), dtype=np.uint8)
            semantic[0] = 1
            np.savez_compressed(
                asset_path,
                relative_log_luminance=np.full((8, 8), -0.5, dtype=np.float16),
                relative_log_chroma=np.zeros((8, 8, 3), dtype=np.float16),
                soft_alpha=np.ones((8, 8), dtype=np.float16),
                semantic_masks=semantic,
            )
            record = AssetRecord(
                asset_id="asset",
                primary_factor=FACTORS[0],
                semantic_factors=(FACTORS[0],),
                asset_kind="factor_patch",
                source_sample_id="donor",
                source_mask_path="mask.png",
                source_level="H",
                source_score=0.8,
                sampling_weight=0.8,
                semantic_factor_scores={FACTORS[0]: 0.8},
                path="asset.npz",
                sha256=hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                source_bbox_xyxy=(0, 0, 8, 8),
                source_pixel_count=64,
                source_width=8,
                source_height=8,
                normalized_size=8,
                source_specimen_area_fraction=1.0,
                semantic_pixel_counts={FACTORS[0]: 64},
                overlap_fractions={FACTORS[0]: 1.0},
            )
            config = load_config()
            config["synthesis"]["device"] = "cpu"
            config["synthesis"]["require_cuda"] = False
            store = AssetTensorStore(root, (record,), cache_items=1)
            compositor = BatchCompositor(
                store, config=config, device=torch.device("cpu")
            )
            raw_factor = np.zeros((1, len(FACTORS), 16, 16), dtype=bool)
            raw_factor[0, 0, 6:10, 6:10] = True
            raw_total = np.zeros((1, 16, 16), dtype=bool)
            raw_total[0, 6:10, 6:10] = True
            backgrounds = {
                "sample_ids": ["background"],
                "rgb": np.full((1, 16, 16, 3), 160, dtype=np.uint8),
                "factor_masks": raw_factor,
                "factor_scores": np.asarray([[0.8, 0.0, 0.0, 0.0]], dtype=np.float64),
                "overall_mask": raw_total,
                "surface_mask": np.ones((1, 16, 16), dtype=bool),
                "verified_clean": np.asarray([False], dtype=bool),
            }
            recipe = SampleRecipe(
                synthetic_id="syn",
                synthetic_index=0,
                background_sample_id="background",
                synthesis_mode="inject",
                recipe_seed=1,
                attempt=0,
                placements=(
                    PlacementRecipe(
                        asset_id="asset",
                        donor_sample_id="donor",
                        semantic_factors=(FACTORS[0],),
                        semantic_factor_scores={FACTORS[0]: 0.8},
                        center_x_fraction=0.5,
                        center_y_fraction=0.5,
                        roi_size=8,
                        rotation_degrees=0.0,
                        residual_strength=1.0,
                        z_order=0,
                    ),
                ),
                observation={
                    "brightness": 1.0,
                    "contrast": 1.0,
                    "gamma": 1.0,
                    "white_balance_r": 1.0,
                    "white_balance_g": 1.0,
                    "white_balance_b": 1.0,
                    "apply_blur": False,
                    "noise_std": 0.0,
                },
            )
            result = compositor.compose(backgrounds, (recipe,))
            self.assertTrue(
                bool(result.raw_factor_visible[0, 0, 6:10, 6:10].all())
            )
            self.assertTrue(
                bool(result.injected_factor_visible[0, 0].any())
            )
            self.assertTrue(bool(result.occlusion_mask[0, 6:10, 6:10].any()))


if __name__ == "__main__":
    unittest.main()
