from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from eafd_raw_synthesis.assets import (
    SURFACE_ATLAS_MANIFEST_POLICY,
    asset_bank_fingerprint,
)
from eafd_raw_synthesis.color import (
    apply_relative_log_appearance,
    extract_relative_log_appearance,
    linear_luminance,
)
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.constants import FACTORS, SPECIMEN_ROI_POLICY
from eafd_raw_synthesis.compositor import (
    AssetTensorStore,
    BatchCompositor,
    CompositeBatch,
    _count_meets_fraction_floor,
    _linear_rgb_to_lab_torch,
    _linear_luminance_to_lstar_torch,
    _lstar_to_linear_luminance_torch,
    _recipient_surface_inner_feather,
)
from eafd_raw_synthesis.errors import ConfigurationError, InputContractError
from eafd_raw_synthesis.pipeline import _validate_asset_manifest
from eafd_raw_synthesis.recipe import PlacementRecipe, SampleRecipe
from eafd_raw_synthesis.records import AssetRecord
from eafd_raw_synthesis.surface_geometry import (
    binary_surface_primitive_metrics,
    binary_surface_shape_metrics,
)
from eafd_raw_synthesis.utils import stable_digest

try:
    import torch
except ImportError:
    torch = None


class RecipientSurfaceBoundaryFeatherTests(unittest.TestCase):
    def test_cosine_feather_changes_only_the_inner_recipient_boundary(self) -> None:
        surface = np.zeros((41, 41), dtype=bool)
        surface[4:37, 5:36] = True

        weight = _recipient_surface_inner_feather(
            surface,
            width_pixels=8.0,
        )

        self.assertEqual(weight.dtype, np.float32)
        self.assertFalse(weight[~surface].any())
        self.assertGreater(weight[20, 5], 0.0)
        self.assertLess(weight[20, 5], 0.1)
        self.assertEqual(weight[20, 20], 1.0)
        self.assertTrue(np.all(np.diff(weight[20, 5:14]) >= 0.0))

    def test_full_frame_surface_has_no_artificial_image_edge_feather(self) -> None:
        weight = _recipient_surface_inner_feather(
            np.ones((8, 11), dtype=bool),
            width_pixels=16.0,
        )
        np.testing.assert_array_equal(weight, np.ones((8, 11), np.float32))


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class RecipientSurfacePostsealVisibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.config = load_config()
        self.config["synthesis"]["device"] = "cpu"
        self.config["synthesis"]["require_cuda"] = False
        self.config["harmonization"]["local_luminance_auxiliary"][
            "enabled"
        ] = False
        self.config["synthesis"]["label_consistency"][
            "recipient_surface_appearance_feather"
        ]["width_fraction_of_min_output_dimension"] = 0.10
        store = AssetTensorStore(self.temporary.name, (), cache_items=1)
        self.compositor = BatchCompositor(
            store,
            config=self.config,
            device=torch.device("cpu"),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _recipe() -> SampleRecipe:
        return SampleRecipe(
            synthetic_id="syn-postseal",
            synthetic_index=0,
            background_sample_id="background",
            synthesis_mode="inject",
            recipe_seed=1,
            attempt=0,
            placements=(),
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

    def _case(
        self,
        factor_mask: np.ndarray,
        *,
        factor: str = "C",
        damaged_value: float = 0.10,
    ) -> tuple[CompositeBatch, dict]:
        shape = factor_mask.shape
        surface = np.zeros(shape, dtype=bool)
        surface[4:-4, 4:-4] = True
        background = torch.full((1, 3, *shape), 0.50, dtype=torch.float32)
        current = background.clone()
        current[0, :, torch.from_numpy(factor_mask)] = damaged_value
        factors = torch.zeros(
            (1, len(FACTORS), *shape), dtype=torch.bool
        )
        factor_index = FACTORS.index(factor)
        factors[0, factor_index] = torch.from_numpy(factor_mask)
        total = torch.zeros((1, *shape), dtype=torch.bool)
        composite = CompositeBatch(
            recipes=(self._recipe(),),
            rgb_linear=current,
            background_linear=background,
            raw_factor_visible=torch.zeros_like(factors),
            injected_factor_visible=factors,
            injected_factor_strength=factors.to(dtype=torch.float32),
            combined_factor_masks=factors,
            raw_total_visible=total,
            candidate_total_mask=factors.any(dim=1),
            surface_mask=torch.from_numpy(surface)[None],
            occlusion_mask=total,
            verified_clean=torch.ones((1,), dtype=torch.bool),
            source_factor_scores=torch.zeros((1, len(FACTORS))),
            visible_source_factor_scores=torch.ones((1, len(FACTORS))),
        )
        retained = np.zeros((len(FACTORS), *shape), dtype=bool)
        retained[factor_index] = factor_mask
        factor_scores = {name: 0.0 for name in FACTORS}
        factor_scores[factor] = 1.0
        scoring = {
            "eafd_level": "H",
            "factor_scores": factor_scores,
            "retained_factor_masks": retained,
            "eafd_mask": factor_mask,
        }
        return composite, scoring

    def test_rim_only_c_that_becomes_invisible_fails_postseal_gate(self) -> None:
        surface = np.zeros((64, 64), dtype=bool)
        surface[4:-4, 4:-4] = True
        eroded = ndimage.binary_erosion(surface)
        rim_c = surface & ~eroded
        composite, scoring = self._case(rim_c)

        output, metadata = self.compositor.finalize(composite, (scoring,))
        feather = metadata[0]["retained_eafd_appearance_clip"][
            "recipient_surface_boundary_feather"
        ]

        self.assertFalse(feather["accepted"])
        self.assertEqual(
            feather["postseal_8bit_delta_e"]["failing_factors"], ["C"]
        )
        c_support = feather["postseal_8bit_delta_e"]["factors"]["C"]
        self.assertEqual(
            c_support["visibility_support_domain"],
            "full_retained_injected_factor",
        )
        self.assertEqual(
            c_support["visibility_evaluated_pixel_count"],
            c_support["retained_injected_pixel_count"],
        )
        outside = torch.from_numpy(~rim_c)
        observed_background = self.compositor._apply_observation(
            composite.background_linear,
            composite.recipes,
        )
        self.assertTrue(
            torch.equal(output[0, :, outside], observed_background[0, :, outside])
        )

    def test_interior_c_is_not_weakened_by_recipient_boundary_feather(self) -> None:
        interior_c = np.zeros((64, 64), dtype=bool)
        interior_c[30:34, 20:44] = True
        composite, scoring = self._case(interior_c)

        output, metadata = self.compositor.finalize(composite, (scoring,))
        feather = metadata[0]["retained_eafd_appearance_clip"][
            "recipient_surface_boundary_feather"
        ]

        self.assertTrue(feather["accepted"])
        self.assertEqual(feather["retained_eafd_feathered_pixel_count"], 0)
        expected = self.compositor._apply_observation(
            composite.rgb_linear,
            composite.recipes,
        )
        support = torch.from_numpy(interior_c)
        self.assertTrue(torch.equal(output[0, :, support], expected[0, :, support]))

    def test_surface_factor_uses_only_unfeathered_postseal_core(self) -> None:
        self.config["synthesis"]["label_consistency"][
            "recipient_surface_appearance_feather"
        ]["width_fraction_of_min_output_dimension"] = 0.015625
        surface_factor = np.zeros((64, 64), dtype=bool)
        surface_factor[4:-4, 4:-4] = True
        composite, scoring = self._case(
            surface_factor,
            factor="F",
            damaged_value=0.50,
        )
        feather = _recipient_surface_inner_feather(
            surface_factor,
            width_pixels=1.0,
        )
        core = surface_factor & (feather == 1.0)
        supported_core = np.zeros_like(core)
        core_indices = np.flatnonzero(core)
        supported_core.flat[
            core_indices[: int(np.ceil(0.85 * len(core_indices)))]
        ] = True
        current = composite.rgb_linear.clone()
        current[0, :, torch.from_numpy(supported_core)] = 0.10
        composite = replace(composite, rgb_linear=current)

        _, metadata = self.compositor.finalize(composite, (scoring,))
        postseal = metadata[0]["retained_eafd_appearance_clip"][
            "recipient_surface_boundary_feather"
        ]["postseal_8bit_delta_e"]
        factor = postseal["factors"]["F"]

        self.assertTrue(postseal["accepted"])
        self.assertLess(factor["full_support_fraction"], 0.80)
        self.assertGreaterEqual(factor["support_fraction"], 0.80)
        self.assertGreaterEqual(factor["visibility_evaluated_fraction"], 0.80)
        self.assertEqual(
            factor["retained_injected_pixel_count"],
            factor["visibility_evaluated_pixel_count"]
            + factor["feathered_pixel_count"],
        )
        self.assertEqual(
            factor["visibility_support_domain"],
            "unfeathered_retained_injected_core",
        )
        self.assertEqual(
            postseal["visibility_support_domain"],
            "full_c_plus_unfeathered_surface_core",
        )

    def test_mostly_rim_surface_factor_has_no_valid_visibility_domain(self) -> None:
        surface = np.zeros((64, 64), dtype=bool)
        surface[4:-4, 4:-4] = True
        rim = surface & ~ndimage.binary_erosion(surface)
        rim[32, 32] = True
        composite, scoring = self._case(rim, factor="F")

        _, metadata = self.compositor.finalize(composite, (scoring,))
        feather = metadata[0]["retained_eafd_appearance_clip"][
            "recipient_surface_boundary_feather"
        ]
        postseal = feather["postseal_8bit_delta_e"]

        self.assertFalse(feather["accepted"])
        self.assertEqual(postseal["visibility_domain_failing_factors"], ["F"])
        self.assertEqual(
            postseal["factors"]["F"]["visibility_evaluated_pixel_count"],
            1,
        )
        self.assertIn(
            "postseal_factor_visibility_domain_below_floor",
            feather["failure_reasons"],
        )

    def test_visible_surface_does_not_hide_invisible_rim_c(self) -> None:
        self.config["synthesis"]["label_consistency"][
            "recipient_surface_appearance_feather"
        ]["width_fraction_of_min_output_dimension"] = 0.025
        surface = np.zeros((256, 256), dtype=bool)
        surface[4:-4, 4:-4] = True
        rim_c = surface & ~ndimage.binary_erosion(surface)
        composite, scoring = self._case(surface, factor="F")
        factors = composite.injected_factor_visible.clone()
        factors[0, FACTORS.index("C")] = torch.from_numpy(rim_c)
        composite = replace(
            composite,
            injected_factor_visible=factors,
            injected_factor_strength=factors.to(dtype=torch.float32),
            combined_factor_masks=factors,
        )
        retained = np.asarray(scoring["retained_factor_masks"]).copy()
        retained[FACTORS.index("C")] = rim_c
        scoring = {
            **scoring,
            "factor_scores": {"C": 1.0, "F": 1.0, "G": 0.0, "D": 0.0},
            "retained_factor_masks": retained,
        }

        _, metadata = self.compositor.finalize(composite, (scoring,))
        feather = metadata[0]["retained_eafd_appearance_clip"][
            "recipient_surface_boundary_feather"
        ]
        postseal = feather["postseal_8bit_delta_e"]

        self.assertFalse(feather["accepted"])
        self.assertTrue(postseal["factors"]["F"]["accepted"])
        self.assertFalse(postseal["factors"]["C"]["accepted"])
        self.assertEqual(postseal["delta_e_failing_factors"], ["C"])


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

    def test_invalid_local_luminance_auxiliary_policy_is_rejected(self) -> None:
        config = load_config()
        invalid_probability = copy.deepcopy(config)
        invalid_probability["harmonization"]["local_luminance_auxiliary"][
            "reinforce_probability_by_level"
        ]["H"] = 1.0
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_probability)

        invalid_delta = copy.deepcopy(config)
        invalid_delta["harmonization"]["local_luminance_auxiliary"][
            "reinforce_delta_lstar_by_level"
        ]["H"] = [1.0, 5.1]
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_delta)

    def test_invalid_local_c_visibility_floor_is_rejected(self) -> None:
        config = load_config()
        invalid_alpha = copy.deepcopy(config)
        invalid_alpha["harmonization"][
            "c_factor_patch_visibility_floor"
        ]["minimum_alpha_on_semantic"] = 0.0
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_alpha)

        invalid_ratio = copy.deepcopy(config)
        invalid_ratio["harmonization"][
            "c_factor_patch_visibility_floor"
        ]["maximum_effective_log_luminance_ratio"] = 0.0
        with self.assertRaises(ConfigurationError):
            validate_config(invalid_ratio)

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
            "schema_version": "eafd.factor_asset_bank.v11",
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
            "surface_transfer_geometry": copy.deepcopy(
                config["assets"]["surface_transfer_geometry"]
            ),
            "surface_atlas_geometry": copy.deepcopy(
                SURFACE_ATLAS_MANIFEST_POLICY
            ),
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
    def test_linear_rgb_to_lab_uses_d65_reference(self) -> None:
        values = torch.tensor(
            [
                [[[0.0]], [[0.0]], [[0.0]]],
                [[[1.0]], [[1.0]], [[1.0]]],
            ],
            dtype=torch.float32,
        )
        lab = _linear_rgb_to_lab_torch(values)
        self.assertTrue(
            torch.allclose(lab[0, :, 0, 0], torch.zeros(3), atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(
                lab[1, :, 0, 0],
                torch.tensor([100.0, 0.0, 0.0]),
                atol=2e-4,
                rtol=0.0,
            )
        )

    def test_fraction_floor_uses_exact_integer_boundary(self) -> None:
        self.assertTrue(_count_meets_fraction_floor(4, 5, 0.80))
        self.assertFalse(_count_meets_fraction_floor(3, 5, 0.80))
        self.assertFalse(_count_meets_fraction_floor(0, 0, 0.0))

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

    def test_local_c_floor_guarantees_bounded_effective_darkening(self) -> None:
        config = load_config()
        compositor = BatchCompositor.__new__(BatchCompositor)
        compositor.torch = torch
        compositor.config = config
        compositor.asset_store = SimpleNamespace(
            assets={
                "c": SimpleNamespace(
                    asset_kind="factor_patch",
                    primary_factor="C",
                )
            }
        )
        semantic = torch.zeros((len(FACTORS), 3, 4), dtype=torch.bool)
        semantic[FACTORS.index("C"), 1, 1:3] = True
        luminance = torch.zeros((1, 3, 4), dtype=torch.float32)
        alpha = torch.full((1, 3, 4), 0.01, dtype=torch.float32)
        residual_strength = 0.75
        adjusted_luminance, adjusted_alpha = (
            compositor._apply_c_factor_patch_visibility_floor(
                "c",
                luminance,
                alpha,
                semantic,
                residual_strength=residual_strength,
            )
        )
        c_mask = semantic[FACTORS.index("C")]
        minimum_alpha = config["harmonization"][
            "c_factor_patch_visibility_floor"
        ]["minimum_alpha_on_semantic"]
        maximum_effective = config["harmonization"][
            "c_factor_patch_visibility_floor"
        ]["maximum_effective_log_luminance_ratio"]
        self.assertTrue(
            bool((adjusted_alpha[0][c_mask] >= minimum_alpha).all())
        )
        effective = (
            adjusted_luminance
            * adjusted_alpha
            * residual_strength
        )
        self.assertTrue(bool((effective[0][c_mask] <= maximum_effective).all()))
        self.assertTrue(bool((adjusted_alpha[0][~c_mask] == 0.01).all()))
        self.assertTrue(bool((adjusted_luminance[0][~c_mask] == 0.0).all()))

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
            geometry_sha256 = stable_digest(
                {
                    "policy_id": "identity_C_unmodified_v1",
                    "crop_xyxy": [0, 0, 8, 8],
                    "zoom_factor": 1.0,
                    "normalized_semantic_geometry_sha256": hashlib.sha256(
                        np.ascontiguousarray(
                            semantic, dtype=np.uint8
                        ).tobytes()
                    ).hexdigest(),
                }
            )
            semantic_union = np.any(semantic > 0, axis=0)
            shape = binary_surface_shape_metrics(semantic_union)
            primitives = binary_surface_primitive_metrics(semantic_union)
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
                normalized_primary_support_fraction=1.0,
                normalized_semantic_pixel_counts={FACTORS[0]: 64},
                normalized_semantic_union_pixel_count=64,
                normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                    1.0
                ),
                normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                    7.0 / 8.0
                ),
                normalized_semantic_union_compactness=shape[
                    "largest_component_compactness"
                ],
                normalized_semantic_union_feret_over_mean_interior_thickness=shape[
                    "largest_component_feret_over_mean_interior_thickness"
                ],
                normalized_semantic_union_robust_straight_boundary_fraction=(
                    primitives["robust_straight_boundary_fraction"]
                ),
                normalized_semantic_union_oriented_aspect_ratio=primitives[
                    "oriented_aspect_ratio"
                ],
                normalized_semantic_union_solidity=primitives["solidity"],
                normalized_semantic_union_convexity=primitives["convexity"],
                normalized_semantic_union_maximum_convexity_defect_depth_over_feret=(
                    primitives[
                        "maximum_convexity_defect_depth_over_feret"
                    ]
                ),
                primary_normalized_frame_maximum_run_fraction=1.0,
                transfer_crop_xyxy=(0, 0, 8, 8),
                transfer_zoom_factor=1.0,
                surface_transfer_applied=False,
                transfer_geometry_policy_id="identity_C_unmodified_v1",
                transfer_geometry_sha256=geometry_sha256,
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

    @unittest.skipUnless(
        torch.backends.mps.is_available(),
        "Apple MPS is not available",
    )
    def test_mps_keeps_float64_factor_scores_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = load_config()
            config["synthesis"]["device"] = "mps"
            config["synthesis"]["require_cuda"] = False
            store = AssetTensorStore(directory, (), cache_items=1)
            compositor = BatchCompositor(
                store, config=config, device=torch.device("mps")
            )
            backgrounds = {
                "sample_ids": ["background"],
                "rgb": np.full((1, 8, 8, 3), 160, dtype=np.uint8),
                "factor_masks": np.zeros(
                    (1, len(FACTORS), 8, 8), dtype=bool
                ),
                "factor_scores": np.asarray(
                    [[0.8, 0.0, 0.0, 0.0]], dtype=np.float64
                ),
                "overall_mask": np.zeros((1, 8, 8), dtype=bool),
                "surface_mask": np.ones((1, 8, 8), dtype=bool),
                "verified_clean": np.asarray([False], dtype=bool),
            }
            recipe = SampleRecipe(
                synthetic_id="syn-mps",
                synthetic_index=0,
                background_sample_id="background",
                synthesis_mode="no_injection",
                recipe_seed=1,
                attempt=0,
                placements=(),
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

            self.assertEqual(result.rgb_linear.device.type, "mps")
            self.assertEqual(result.source_factor_scores.device.type, "cpu")
            self.assertEqual(result.source_factor_scores.dtype, torch.float64)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class PreobservationAppearanceSupportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        compositor = BatchCompositor.__new__(BatchCompositor)
        compositor.torch = torch
        compositor.config = self.config
        compositor.device = torch.device("cpu")
        self.compositor = compositor

    @staticmethod
    def _recipe() -> SampleRecipe:
        return SampleRecipe(
            synthetic_id="syn-appearance-support",
            synthetic_index=0,
            background_sample_id="background",
            synthesis_mode="inject",
            recipe_seed=1,
            attempt=0,
            placements=(),
            observation={},
        )

    def _composite(self, changed: np.ndarray) -> CompositeBatch:
        background = torch.full((1, 3, 2, 2), 0.50, dtype=torch.float32)
        current = background.clone()
        changed_torch = torch.from_numpy(changed.astype(bool))
        current[0, :, changed_torch] = 0.35
        factor = torch.zeros((1, len(FACTORS), 2, 2), dtype=torch.bool)
        factor[:, 1] = True
        total = torch.zeros((1, 2, 2), dtype=torch.bool)
        return CompositeBatch(
            recipes=(self._recipe(),),
            rgb_linear=current,
            background_linear=background,
            raw_factor_visible=torch.zeros_like(factor),
            injected_factor_visible=factor,
            injected_factor_strength=factor.to(dtype=torch.float32),
            combined_factor_masks=factor,
            raw_total_visible=total,
            candidate_total_mask=factor.any(dim=1),
            surface_mask=torch.ones_like(total),
            occlusion_mask=total,
            verified_clean=torch.ones((1,), dtype=torch.bool),
            source_factor_scores=torch.zeros((1, len(FACTORS))),
            visible_source_factor_scores=torch.zeros((1, len(FACTORS))),
        )

    @staticmethod
    def _scoring() -> tuple[dict[str, object], ...]:
        retained = np.zeros((len(FACTORS), 2, 2), dtype=bool)
        retained[1] = True
        return ({"retained_factor_masks": retained},)

    def test_delta_e_floor_rejects_three_of_four_supported_pixels(self) -> None:
        metadata = self.compositor.measure_preobservation_appearance_support(
            self._composite(
                np.asarray([[True, True], [True, False]], dtype=bool)
            ),
            self._scoring(),
        )[0]
        self.assertAlmostEqual(metadata["delta_e"]["support_fraction"], 0.75)
        self.assertFalse(metadata["delta_e"]["accepted"])
        self.assertTrue(metadata["factor_blend_support"]["accepted"])
        self.assertEqual(
            metadata["failure_reasons"],
            [
                "eafd_change_support_below_floor",
                "factor_delta_e_support_below_floor",
            ],
        )
        self.assertFalse(metadata["accepted"])

    def test_full_visible_support_is_accepted(self) -> None:
        metadata = self.compositor.measure_preobservation_appearance_support(
            self._composite(np.ones((2, 2), dtype=bool)),
            self._scoring(),
        )[0]
        self.assertEqual(metadata["delta_e"]["support_fraction"], 1.0)
        self.assertTrue(metadata["accepted"])

    def test_union_delta_e_cannot_hide_an_invisible_retained_factor(self) -> None:
        background = torch.full((1, 3, 1, 5), 0.50, dtype=torch.float32)
        current = background.clone()
        current[0, :, 0, 1:] = 0.35
        factors = torch.zeros(
            (1, len(FACTORS), 1, 5), dtype=torch.bool
        )
        factors[0, 1, 0, 0] = True  # F has no actual RGB change.
        factors[0, 2, 0, 1:] = True  # G supplies 4/5 union Delta-E.
        total = torch.zeros((1, 1, 5), dtype=torch.bool)
        composite = CompositeBatch(
            recipes=(self._recipe(),),
            rgb_linear=current,
            background_linear=background,
            raw_factor_visible=torch.zeros_like(factors),
            injected_factor_visible=factors,
            injected_factor_strength=factors.to(dtype=torch.float32),
            combined_factor_masks=factors,
            raw_total_visible=total,
            candidate_total_mask=factors.any(dim=1),
            surface_mask=torch.ones_like(total),
            occlusion_mask=total,
            verified_clean=torch.ones((1,), dtype=torch.bool),
            source_factor_scores=torch.zeros((1, len(FACTORS))),
            visible_source_factor_scores=torch.zeros((1, len(FACTORS))),
        )
        retained = factors[0].numpy()
        metadata = self.compositor.measure_preobservation_appearance_support(
            composite,
            ({"retained_factor_masks": retained},),
        )[0]

        self.assertEqual(metadata["delta_e"]["support_fraction"], 0.8)
        self.assertTrue(metadata["delta_e"]["accepted"])
        self.assertTrue(metadata["factor_blend_support"]["accepted"])
        self.assertFalse(metadata["factor_delta_e_support"]["accepted"])
        self.assertEqual(
            metadata["factor_delta_e_support"]["failing_factors"],
            ["F"],
        )
        self.assertFalse(metadata["accepted"])


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class LocalLuminanceAuxiliaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        config = load_config()
        config["synthesis"]["device"] = "cpu"
        config["synthesis"]["require_cuda"] = False
        auxiliary = config["harmonization"]["local_luminance_auxiliary"]
        auxiliary["reinforce_delta_lstar_by_level"]["H"] = [4.5, 4.5]
        auxiliary["local_severity_gamma"] = [1.0, 1.0]
        self.config = config
        store = AssetTensorStore(self.temporary.name, (), cache_items=1)
        self.compositor = BatchCompositor(
            store, config=config, device=torch.device("cpu")
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _recipe(selector: float) -> SampleRecipe:
        return SampleRecipe(
            synthetic_id="syn-lstar",
            synthetic_index=0,
            background_sample_id="background",
            synthesis_mode="inject",
            recipe_seed=1,
            attempt=0,
            placements=(),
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
            local_luminance_auxiliary_seed=7,
            local_luminance_selector_unit=selector,
            local_luminance_magnitude_unit=0.5,
            local_luminance_gamma_unit=0.5,
        )

    @staticmethod
    def _scoring(retained: np.ndarray | None = None) -> dict[str, object]:
        masks = np.zeros((len(FACTORS), 2, 2), dtype=bool)
        masks[1] = True if retained is None else retained
        return {
            "eafd_level": "H",
            "factor_scores": {"C": 0.0, "F": 1.0, "G": 0.0, "D": 0.0},
            "retained_factor_masks": masks,
            "eafd_mask": masks.any(axis=0),
        }

    def _composite(
        self,
        *,
        background_lstar: float,
        current_lstar: float,
        selector: float,
    ) -> CompositeBatch:
        background_y = float(
            _lstar_to_linear_luminance_torch(
                torch.tensor(background_lstar)
            ).item()
        )
        current_y = float(
            _lstar_to_linear_luminance_torch(torch.tensor(current_lstar)).item()
        )
        background = torch.full((1, 3, 2, 2), background_y)
        current = torch.full((1, 3, 2, 2), current_y)
        factor_bool = torch.zeros((1, len(FACTORS), 2, 2), dtype=torch.bool)
        factor_bool[:, 1] = True
        factor_strength = factor_bool.to(dtype=torch.float32)
        total_bool = torch.zeros((1, 2, 2), dtype=torch.bool)
        return CompositeBatch(
            recipes=(self._recipe(selector),),
            rgb_linear=current,
            background_linear=background,
            raw_factor_visible=torch.zeros_like(factor_bool),
            injected_factor_visible=factor_bool,
            injected_factor_strength=factor_strength,
            combined_factor_masks=factor_bool,
            raw_total_visible=total_bool,
            candidate_total_mask=factor_bool.any(dim=1),
            surface_mask=torch.ones_like(total_bool),
            occlusion_mask=total_bool,
            verified_clean=torch.ones((1,), dtype=torch.bool),
            source_factor_scores=torch.zeros((1, len(FACTORS))),
            visible_source_factor_scores=torch.zeros((1, len(FACTORS))),
        )

    def test_cie_lstar_conversion_boundaries_and_round_trip(self) -> None:
        values = torch.tensor([0.0, 216.0 / 24389.0, 0.18, 1.0])
        lstar = _linear_luminance_to_lstar_torch(values)
        self.assertTrue(
            torch.allclose(
                lstar[[0, 1, 3]], torch.tensor([0.0, 8.0, 100.0])
            )
        )
        reconstructed = _lstar_to_linear_luminance_torch(lstar)
        self.assertTrue(
            torch.allclose(reconstructed, values, atol=1e-6, rtol=0.0)
        )
        self.assertTrue(bool(torch.all(lstar[1:] >= lstar[:-1])))

    def test_reinforcement_uses_remaining_total_darkening_headroom(self) -> None:
        composite = self._composite(
            background_lstar=60.0,
            current_lstar=58.0,
            selector=0.0,
        )
        output, metadata = self.compositor._apply_local_luminance_auxiliary(
            composite, (self._scoring(),)
        )
        output_y = (
            output[0]
            * output.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        ).sum(dim=0)
        output_lstar = _linear_luminance_to_lstar_torch(output_y)
        self.assertTrue(
            torch.allclose(
                output_lstar, torch.full((2, 2), 55.5), atol=2e-4
            )
        )
        self.assertAlmostEqual(
            metadata[0]["realized_added_delta_lstar_max"], 2.5, places=4
        )
        self.assertEqual(metadata[0]["headroom_limited_pixel_count"], 4)

    def test_preserve_and_exhausted_headroom_are_bit_exact_noops(self) -> None:
        preserve = self._composite(
            background_lstar=60.0,
            current_lstar=58.0,
            selector=0.75,
        )
        preserved, preserve_metadata = (
            self.compositor._apply_local_luminance_auxiliary(
                preserve, (self._scoring(),)
            )
        )
        self.assertTrue(torch.equal(preserved, preserve.rgb_linear))
        self.assertEqual(
            preserve_metadata[0]["resolution_reason"], "stochastic_preserve"
        )

        exhausted = self._composite(
            background_lstar=60.0,
            current_lstar=54.0,
            selector=0.0,
        )
        unchanged, metadata = self.compositor._apply_local_luminance_auxiliary(
            exhausted, (self._scoring(),)
        )
        self.assertTrue(torch.equal(unchanged, exhausted.rgb_linear))
        self.assertTrue(metadata[0]["selected_for_reinforcement"])
        self.assertFalse(metadata[0]["effect_applied"])
        self.assertEqual(metadata[0]["resolved_mode"], "preserve")
        self.assertEqual(
            metadata[0]["resolution_reason"],
            "reinforce_headroom_exhausted",
        )
        self.assertEqual(metadata[0]["realized_added_delta_lstar_max"], 0.0)

    def test_only_final_retained_injected_support_is_modified(self) -> None:
        composite = self._composite(
            background_lstar=60.0,
            current_lstar=58.0,
            selector=0.0,
        )
        retained = np.zeros((2, 2), dtype=bool)
        retained[0, 0] = True
        scoring = self._scoring(retained)
        scoring_masks_before = np.asarray(
            scoring["retained_factor_masks"]
        ).copy()
        composite_masks_before = composite.combined_factor_masks.clone()
        output, metadata = self.compositor._apply_local_luminance_auxiliary(
            composite, (scoring,)
        )
        changed = torch.any(output != composite.rgb_linear, dim=1)[0]
        self.assertTrue(bool(changed[0, 0]))
        self.assertEqual(int(changed.count_nonzero()), 1)
        self.assertEqual(metadata[0]["support_pixel_count"], 1)
        self.assertTrue(
            np.array_equal(
                scoring["retained_factor_masks"], scoring_masks_before
            )
        )
        self.assertTrue(
            torch.equal(composite.combined_factor_masks, composite_masks_before)
        )

    def test_d_subset_f_is_not_double_counted_but_independent_overlap_is(self) -> None:
        f_d = self._composite(
            background_lstar=60.0,
            current_lstar=60.0,
            selector=0.0,
        )
        f_d.injected_factor_visible[:, 3] = True
        f_d.injected_factor_strength[:, 3] = 1.0
        f_d.combined_factor_masks[:, 3] = True
        f_d_scoring = self._scoring()
        f_d_scoring["retained_factor_masks"][3] = True
        f_d_scoring["factor_scores"]["F"] = 0.25
        f_d_scoring["factor_scores"]["D"] = 0.25
        f_d_output, f_d_metadata = (
            self.compositor._apply_local_luminance_auxiliary(
                f_d, (f_d_scoring,)
            )
        )
        f_d_y = (
            f_d_output[0]
            * f_d_output.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        ).sum(dim=0)
        f_d_lstar = _linear_luminance_to_lstar_torch(f_d_y)
        self.assertTrue(
            torch.allclose(
                f_d_lstar,
                torch.full((2, 2), 60.0 - 4.5 * 0.25),
                atol=2e-4,
            )
        )

        c_f = self._composite(
            background_lstar=60.0,
            current_lstar=60.0,
            selector=0.0,
        )
        c_f.injected_factor_visible[:, 0] = True
        c_f.injected_factor_strength[:, 0] = 1.0
        c_f.combined_factor_masks[:, 0] = True
        c_f_scoring = self._scoring()
        c_f_scoring["retained_factor_masks"][0] = True
        c_f_scoring["factor_scores"]["C"] = 0.25
        c_f_scoring["factor_scores"]["F"] = 0.25
        _, c_f_metadata = self.compositor._apply_local_luminance_auxiliary(
            c_f, (c_f_scoring,)
        )
        self.assertGreater(
            c_f_metadata[0]["realized_added_delta_lstar_max"],
            f_d_metadata[0]["realized_added_delta_lstar_max"],
        )

    def test_reinforcement_preserves_linear_chromaticity(self) -> None:
        composite = self._composite(
            background_lstar=60.0,
            current_lstar=60.0,
            selector=0.0,
        )
        color = torch.tensor([0.12, 0.30, 0.55])[:, None, None]
        composite.rgb_linear[:] = color
        composite.background_linear[:] = color
        output, metadata = self.compositor._apply_local_luminance_auxiliary(
            composite, (self._scoring(),)
        )
        ratios = output[0] / composite.rgb_linear[0]
        self.assertTrue(
            torch.allclose(ratios[0], ratios[1], atol=1e-6, rtol=0.0)
        )
        self.assertTrue(
            torch.allclose(ratios[1], ratios[2], atol=1e-6, rtol=0.0)
        )
        self.assertTrue(bool(torch.all(output <= composite.rgb_linear)))
        self.assertTrue(metadata[0]["effect_applied"])

    def test_level_specific_probability_and_magnitude_are_resolved(self) -> None:
        requested: list[float] = []
        for level in ("L", "M", "H"):
            composite = self._composite(
                background_lstar=60.0,
                current_lstar=60.0,
                selector=0.0,
            )
            scoring = self._scoring()
            scoring["eafd_level"] = level
            _, metadata = self.compositor._apply_local_luminance_auxiliary(
                composite, (scoring,)
            )
            self.assertEqual(
                metadata[0]["application_probability"],
                self.config["harmonization"]["local_luminance_auxiliary"][
                    "reinforce_probability_by_level"
                ][level],
            )
            requested.append(metadata[0]["requested_delta_lstar_cap"])
        self.assertEqual(requested, sorted(requested))

    def test_disabled_policy_is_bit_exact_to_observation_only_path(self) -> None:
        composite = self._composite(
            background_lstar=60.0,
            current_lstar=58.0,
            selector=0.0,
        )
        expected = self.compositor._apply_observation(
            composite.rgb_linear.clone(), composite.recipes
        )
        self.config["harmonization"]["local_luminance_auxiliary"][
            "enabled"
        ] = False
        actual, metadata = self.compositor.finalize(
            composite, (self._scoring(),)
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(metadata[0]["effect_applied"])
        self.assertEqual(metadata[0]["resolution_reason"], "policy_disabled")

    def test_finalize_clips_unretained_injected_appearance_before_augmentation(
        self,
    ) -> None:
        composite = self._composite(
            background_lstar=60.0,
            current_lstar=58.0,
            selector=0.0,
        )
        observation = dict(composite.recipes[0].observation)
        observation["contrast"] = 1.2
        observation["apply_blur"] = True
        composite = replace(
            composite,
            recipes=(
                replace(composite.recipes[0], observation=observation),
            ),
        )
        retained = np.zeros((2, 2), dtype=bool)
        retained[0, 0] = True
        scoring = self._scoring(retained)

        sanitized = composite.background_linear.clone()
        sanitized[:, :, 0, 0] = composite.rgb_linear[:, :, 0, 0]
        expected_composite = replace(composite, rgb_linear=sanitized)
        expected_augmented, _ = self.compositor._apply_local_luminance_auxiliary(
            expected_composite,
            (scoring,),
        )
        observed_candidate = self.compositor._apply_observation(
            expected_augmented,
            expected_composite.recipes,
        )
        observed_background = self.compositor._apply_observation(
            composite.background_linear,
            expected_composite.recipes,
        )
        retained_tensor = torch.from_numpy(retained)[None, None]
        expected = torch.where(
            retained_tensor,
            observed_candidate,
            observed_background,
        )

        actual, metadata = self.compositor.finalize(composite, (scoring,))

        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(
            metadata[0]["unretained_injected_pixel_count_clipped"],
            3,
        )
        clip = metadata[0]["retained_eafd_appearance_clip"]
        self.assertEqual(
            clip["policy_id"],
            "clip_injected_appearance_outside_retained_eafd_v1",
        )
        self.assertEqual(clip["preclip_injected_appearance_pixel_count"], 4)
        self.assertEqual(clip["clipped_pixel_count"], 3)
        self.assertEqual(
            clip["postclip_outside_retained_eafd_pixel_count"],
            0,
        )
        self.assertGreater(
            clip[
                "post_observation_preseal_outside_retained_eafd_pixel_count"
            ],
            0,
        )
        self.assertEqual(
            clip[
                "post_observation_postseal_outside_retained_eafd_pixel_count"
            ],
            0,
        )
        outside = torch.from_numpy(~retained)
        self.assertTrue(
            torch.equal(
                actual[0, :, outside],
                observed_background[0, :, outside],
            )
        )

    def test_observation_noise_is_stable_across_output_namespaces(self) -> None:
        observation = dict(self._recipe(0.0).observation)
        observation["noise_std"] = 0.05
        first_recipe = replace(
            self._recipe(0.0),
            synthetic_id="syn-policy-enabled",
            observation=observation,
            observation_noise_seed=123456789,
        )
        second_recipe = replace(
            first_recipe,
            synthetic_id="syn-policy-disabled",
        )
        source = torch.full((1, 3, 8, 8), 0.3, dtype=torch.float32)

        first = self.compositor._apply_observation(
            source.clone(), (first_recipe,)
        )
        second = self.compositor._apply_observation(
            source.clone(), (second_recipe,)
        )

        self.assertTrue(torch.equal(first, second))

        first_fallback = replace(first_recipe, observation_noise_seed=0)
        second_fallback = replace(
            first_fallback,
            synthetic_id="syn-policy-disabled-fallback",
        )
        fallback_enabled = self.compositor._apply_observation(
            source.clone(), (first_fallback,)
        )
        fallback_disabled = self.compositor._apply_observation(
            source.clone(), (second_fallback,)
        )
        self.assertTrue(torch.equal(fallback_enabled, fallback_disabled))


if __name__ == "__main__":
    unittest.main()
