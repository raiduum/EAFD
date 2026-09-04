from __future__ import annotations

import copy
from dataclasses import asdict, replace
import unittest

import numpy as np

from eafd_raw_synthesis.config import DEFAULT_CONFIG, validate_config
from eafd_raw_synthesis.constants import (
    DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
)
from eafd_raw_synthesis.evidence import aggregate_score, score_level
from eafd_raw_synthesis.errors import ConfigurationError, InputContractError
from eafd_raw_synthesis.pipeline import _expected_surface_atlas_roi_bucket
from eafd_raw_synthesis.recipe import (
    RecipeSampler,
    resolve_surface_atlas_roi_size,
    surface_atlas_roi_buckets,
)
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord
from eafd_raw_synthesis.utils import stable_digest


def _sample() -> RawSampleRecord:
    return RawSampleRecord(
        sample_id="normal_001",
        temperature_c=20,
        condition_token=0,
        specimen_token=1,
        image_path="normal_001.png",
        image_sha256="background-sha",
        image_width=1024,
        image_height=1024,
        image_mode="RGB",
        specimen_roi_policy_id="test_roi_v1",
        specimen_roi_path="normal_001_roi.png",
        specimen_roi_file_sha256="roi-file-sha",
        specimen_roi_sha256="roi-sha",
        specimen_pixel_count=800 * 700,
        source_copy_index=None,
        masks={},
        source_role="clean",
        annotation_complete=False,
    )


def _asset(
    asset_id: str,
    *,
    primary_factor: str,
    semantic_factors: tuple[str, ...],
    asset_kind: str,
) -> AssetRecord:
    semantic_counts = {factor: 10_000 for factor in semantic_factors}
    semantic_scores = {factor: 0.8 for factor in semantic_factors}
    return AssetRecord(
        asset_id=asset_id,
        primary_factor=primary_factor,
        semantic_factors=semantic_factors,
        asset_kind=asset_kind,
        source_sample_id=f"donor_{asset_id}",
        source_mask_path=f"{asset_id}.png",
        source_level="H",
        source_score=0.8,
        sampling_weight=1.0,
        semantic_factor_scores=semantic_scores,
        path=f"{asset_id}.npz",
        sha256=f"sha-{asset_id}",
        source_bbox_xyxy=(0, 0, 1024, 1024),
        source_pixel_count=10_000,
        source_width=1024,
        source_height=1024,
        normalized_size=512,
        # Deliberately violate the legacy local-patch geometry gates.  Whole
        # atlases must remain eligible because those gates are inapplicable.
        source_specimen_area_fraction=1.0,
        semantic_pixel_counts=semantic_counts,
        overlap_fractions={factor: 1.0 for factor in semantic_factors},
        normalized_primary_support_fraction=0.01,
        normalized_semantic_pixel_counts=semantic_counts,
        normalized_semantic_union_pixel_count=10_000,
        normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=1.0,
        normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
            1.0
        ),
        primary_normalized_frame_maximum_run_fraction=1.0,
        transfer_crop_xyxy=(0, 0, 512, 512),
        transfer_zoom_factor=1.0,
        surface_transfer_applied=False,
        transfer_geometry_policy_id="whole_specimen_surface_atlas_v1",
        transfer_geometry_sha256=f"geometry-{asset_id}",
        normalized_semantic_union_compactness=100.0,
        normalized_semantic_union_feret_over_mean_interior_thickness=100.0,
        normalized_semantic_union_robust_straight_boundary_fraction=1.0,
        normalized_semantic_union_oriented_aspect_ratio=100.0,
        normalized_semantic_union_solidity=1.0,
        normalized_semantic_union_convexity=1.0,
        normalized_semantic_union_maximum_convexity_defect_depth_over_feret=1.0,
        source_dataset_fingerprint="donor-dataset",
        source_bank_id="bank-v10",
        source_asset_id=asset_id,
        source_image_sha256=f"source-image-{asset_id}",
    )


def _config(profile: str, factor: str = "F") -> dict:
    config = copy.deepcopy(DEFAULT_CONFIG)
    profiles = config["synthesis"]["retention_targets"][
        "profile_probabilities"
    ]
    for key in profiles:
        profiles[key] = float(key == profile)
    factors = config["synthesis"]["retention_targets"][
        "surface_factor_probabilities"
    ]
    for key in factors:
        factors[key] = float(key == factor)
    validate_config(config)
    return config


def _roi() -> np.ndarray:
    roi = np.zeros((1024, 1024), dtype=bool)
    roi[150:850, 100:900] = True
    return roi


class SurfaceAtlasConfigTests(unittest.TestCase):
    def test_default_configuration_attests_whole_atlas_contract(self) -> None:
        synthesis = DEFAULT_CONFIG["synthesis"]
        retention = synthesis["retention_targets"]
        self.assertEqual(DEFAULT_CONFIG["assets"]["normalized_size"], 512)
        self.assertEqual(synthesis["max_injected_assets"], 2)
        self.assertTrue({768, 896, 1024}.issubset(synthesis["roi_buckets"]))
        self.assertEqual(
            retention["surface_asset_locality_policy_id"],
            "whole_specimen_surface_atlas_v1",
        )
        self.assertEqual(
            retention["semantic_pattern_probabilities"],
            {
                "C_WITH_SURFACE": {
                    "CF": 0.20,
                    "CFG": 0.35,
                    "CFGD": 0.45,
                },
                "SURFACE_ONLY": {
                    "F": 0.02,
                    "FG": 0.08,
                    "FGD": 0.90,
                },
            },
        )
        self.assertEqual(retention["semantic_density_weight_power"], 0.0)
        self.assertEqual(retention["asset_count_by_profile"]["C_ONLY"], [1, 2])
        self.assertEqual(
            retention["asset_count_by_profile"]["C_WITH_SURFACE"], [1, 2]
        )
        self.assertEqual(
            retention["asset_count_by_profile"]["SURFACE_ONLY"], [1, 1]
        )
        validate_config(copy.deepcopy(DEFAULT_CONFIG))

    def test_validation_rejects_incompatible_whole_atlas_settings(self) -> None:
        mutations = (
            lambda value: value["synthesis"]["retention_targets"].__setitem__(
                "semantic_density_weight_power", 1.0
            ),
            lambda value: value["synthesis"].__setitem__(
                "max_injected_assets", 4
            ),
            lambda value: value["synthesis"]["retention_targets"][
                "asset_count_by_profile"
            ].__setitem__("SURFACE_ONLY", [1, 2]),
            lambda value: value["assets"].__setitem__("normalized_size", 256),
            lambda value: value["synthesis"].__setitem__(
                "roi_buckets", [128, 192, 256, 384, 512]
            ),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                config = copy.deepcopy(DEFAULT_CONFIG)
                mutate(config)
                with self.assertRaises(ConfigurationError):
                    validate_config(config)


class SurfaceAtlasRecipeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = (
            _asset(
                "c-local-1",
                primary_factor="C",
                semantic_factors=("C",),
                asset_kind="factor_patch",
            ),
            _asset(
                "c-local-2",
                primary_factor="C",
                semantic_factors=("C",),
                asset_kind="factor_patch",
            ),
            _asset(
                "atlas-with-c",
                primary_factor="F",
                semantic_factors=("C", "F", "G", "D"),
                asset_kind="surface_atlas",
            ),
            _asset(
                "atlas-without-c",
                primary_factor="G",
                semantic_factors=("F", "G", "D"),
                asset_kind="surface_atlas",
            ),
            _asset(
                "atlas-f-only",
                primary_factor="F",
                semantic_factors=("F",),
                asset_kind="surface_atlas",
            ),
            _asset(
                "atlas-fg",
                primary_factor="F",
                semantic_factors=("F", "G"),
                asset_kind="surface_atlas",
            ),
        )

    def _sampler(self, profile: str, factor: str = "F") -> RecipeSampler:
        return RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="synthetic-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=_config(profile, factor),
            specimen_roi_provider=lambda _sample_id: _roi(),
        )

    def test_c_with_surface_uses_one_coherent_c_atlas(self) -> None:
        config = _config("C_WITH_SURFACE")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 0.0, "CFG": 0.0, "CFGD": 1.0}
        validate_config(config)
        recipe = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="synthetic-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: _roi(),
        ).sample(
            0, synthesis_mode_override="inject"
        )
        self.assertEqual(recipe.retention_target.profile, "C_WITH_SURFACE")
        self.assertEqual(len(recipe.placements), 1)
        placement = recipe.placements[0]
        self.assertEqual(placement.asset_id, "atlas-with-c")
        self.assertEqual(placement.asset_kind, "surface_atlas")
        self.assertEqual(placement.semantic_factors, ("C", "F", "G", "D"))
        self.assertEqual(placement.target_factor, "F")
        self.assertEqual(placement.roi_size, 1024)
        expected_center = 499.5 / 1023.0
        self.assertAlmostEqual(placement.center_x_fraction, expected_center)
        self.assertAlmostEqual(placement.center_y_fraction, expected_center)
        self.assertEqual(recipe.surface_periphery_slot_count, 0)
        self.assertFalse(recipe.c_surface_spatial_coupling_applied)

    def test_cf_uses_surface_atlas_then_source_balanced_local_c(self) -> None:
        config = _config("C_WITH_SURFACE")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 1.0, "CFG": 0.0, "CFGD": 0.0}
        validate_config(config)
        recipe = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="hybrid-cf-dataset",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: _roi(),
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.required_factors, ("C", "F"))
        self.assertEqual(recipe.retention_target.placement_count, 2)
        self.assertEqual(len(recipe.placements), 2)
        surface, crack = recipe.placements
        self.assertEqual(surface.asset_id, "atlas-f-only")
        self.assertEqual(surface.semantic_factors, ("F",))
        self.assertEqual(surface.asset_kind, "surface_atlas")
        self.assertEqual(surface.z_order, 0)
        self.assertEqual(crack.semantic_factors, ("C",))
        self.assertEqual(crack.asset_kind, "factor_patch")
        self.assertEqual(crack.target_factor, "C")
        self.assertEqual(crack.z_order, 1)
        self.assertGreaterEqual(crack.roi_size, 256)
        self.assertNotEqual(surface.donor_sample_id, crack.donor_sample_id)

    def test_cfg_uses_exact_fg_atlas_and_local_c(self) -> None:
        config = _config("C_WITH_SURFACE")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 0.0, "CFG": 1.0, "CFGD": 0.0}
        validate_config(config)
        recipe = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="hybrid-cfg-dataset",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: _roi(),
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.required_factors, ("C", "F", "G"))
        self.assertEqual(
            tuple(placement.semantic_factors for placement in recipe.placements),
            (("F", "G"), ("C",)),
        )

    def test_decomposed_relation_mode_is_fixed_across_composition_retries(
        self,
    ) -> None:
        attempts = (0, 1, 15, 16, 63, 127)
        patterns = {
            "CF": ("C", "F"),
            "CFG": ("C", "F", "G"),
        }
        for pattern_label, required_factors in patterns.items():
            for expected_mode in ("overlap", "adjacent", "independent"):
                config = _config("C_WITH_SURFACE", "F")
                config["synthesis"]["retention_targets"][
                    "semantic_pattern_probabilities"
                ]["C_WITH_SURFACE"] = {
                    "CF": float(pattern_label == "CF"),
                    "CFG": float(pattern_label == "CFG"),
                    "CFGD": 0.0,
                }
                relation = config["synthesis"]["label_consistency"][
                    "decomposed_c_surface_relation"
                ]
                relation["mode_probabilities"] = {
                    mode: float(mode == expected_mode)
                    for mode in ("overlap", "adjacent", "independent")
                }
                validate_config(config)
                sampler = RecipeSampler(
                    (_sample(),),
                    self.assets,
                    dataset_fingerprint=(
                        f"relation-{pattern_label.lower()}-{expected_mode}"
                    ),
                    background_dataset_fingerprint="background-dataset",
                    config=config,
                    specimen_roi_provider=lambda _sample_id: _roi(),
                )

                recipes = tuple(
                    sampler.sample(
                        0,
                        attempt=attempt,
                        synthesis_mode_override="inject",
                    )
                    for attempt in attempts
                )
                with self.subTest(
                    pattern=pattern_label,
                    mode=expected_mode,
                ):
                    self.assertEqual(
                        {
                            recipe.retention_target.required_factors
                            for recipe in recipes
                        },
                        {required_factors},
                    )
                    self.assertEqual(
                        {
                            recipe.c_surface_spatial_relation_mode
                            for recipe in recipes
                        },
                        {expected_mode},
                    )
                    self.assertEqual(
                        {
                            recipe.c_surface_spatial_relation_policy_id
                            for recipe in recipes
                        },
                        {DECOMPOSED_C_SURFACE_RELATION_POLICY_ID},
                    )
                    relation_seeds = {
                        recipe.c_surface_spatial_relation_seed
                        for recipe in recipes
                    }
                    self.assertEqual(len(relation_seeds), 1)
                    self.assertNotEqual(next(iter(relation_seeds)), 0)
                    self.assertEqual(
                        {
                            recipe.c_surface_spatial_coupling_applied
                            for recipe in recipes
                        },
                        {expected_mode != "independent"},
                    )
                    self.assertEqual(
                        len({recipe.recipe_seed for recipe in recipes}),
                        len(attempts),
                    )

    def test_adjacent_relation_proposes_local_c_from_specimen_periphery(
        self,
    ) -> None:
        config = _config("C_WITH_SURFACE", "F")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 1.0, "CFG": 0.0, "CFGD": 0.0}
        relation = config["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]
        relation["mode_probabilities"] = {
            "overlap": 0.0,
            "adjacent": 1.0,
            "independent": 0.0,
        }
        validate_config(config)
        sampler = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="adjacent-periphery-proposal",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: _roi(),
        )
        provided = sampler._specimen_geometry("normal_001")
        self.assertIsNotNone(provided)
        _mask, geometry = provided

        early_radii: list[float] = []
        late_radii: list[float] = []
        for attempt in range(48):
            recipe = sampler.sample(
                0,
                attempt=attempt,
                synthesis_mode_override="inject",
            )
            local_c = next(
                placement
                for placement in recipe.placements
                if placement.target_factor == "C"
            )
            x = local_c.center_x_fraction * 1023
            y = local_c.center_y_fraction * 1023
            radius = float(
                np.hypot(
                    (x - geometry.center_x) / geometry.radius_x,
                    (y - geometry.center_y) / geometry.radius_y,
                )
            )
            if attempt < 16:
                early_radii.append(radius)
            else:
                late_radii.append(radius)

        self.assertTrue(
            any(
                radius < geometry.periphery_radius_threshold
                for radius in early_radii
            )
        )
        self.assertTrue(
            all(
                radius >= geometry.periphery_radius_threshold
                for radius in late_radii
            )
        )

    def test_relation_is_not_applicable_outside_decomposed_cf_cfg(self) -> None:
        cases: list[tuple[str, dict, str]] = []

        c_only = _config("C_ONLY", "F")
        cases.append(("C_ONLY", c_only, "inject"))

        surface_only = _config("SURFACE_ONLY", "F")
        cases.append(("SURFACE_ONLY", surface_only, "inject"))

        coherent = _config("C_WITH_SURFACE", "F")
        coherent["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 0.0, "CFG": 0.0, "CFGD": 1.0}
        validate_config(coherent)
        cases.append(("CFGD", coherent, "inject"))

        no_injection = _config("C_WITH_SURFACE", "F")
        cases.append(("NO_INJECTION", no_injection, "no_injection"))

        for label, config, mode in cases:
            recipe = RecipeSampler(
                (_sample(),),
                self.assets,
                dataset_fingerprint=f"relation-not-applicable-{label.lower()}",
                background_dataset_fingerprint="background-dataset",
                config=config,
                specimen_roi_provider=lambda _sample_id: _roi(),
            ).sample(0, attempt=23, synthesis_mode_override=mode)
            with self.subTest(profile=label):
                self.assertEqual(
                    recipe.c_surface_spatial_relation_policy_id,
                    "not_applicable",
                )
                self.assertEqual(
                    recipe.c_surface_spatial_relation_mode,
                    "not_applicable",
                )
                self.assertEqual(recipe.c_surface_spatial_relation_seed, 0)
                self.assertFalse(recipe.c_surface_spatial_coupling_applied)

    def test_surface_only_uses_one_atlas_without_c(self) -> None:
        recipe = self._sampler("SURFACE_ONLY", "G").sample(
            0, synthesis_mode_override="inject"
        )
        self.assertEqual(recipe.retention_target.profile, "SURFACE_ONLY")
        self.assertEqual(len(recipe.placements), 1)
        placement = recipe.placements[0]
        self.assertEqual(placement.asset_id, "atlas-without-c")
        self.assertEqual(placement.asset_kind, "surface_atlas")
        self.assertNotIn("C", placement.semantic_factors)
        self.assertEqual(placement.target_factor, "G")
        self.assertEqual(placement.roi_size, 1024)

    def test_larger_output_is_an_implicit_atlas_bucket_for_recipe_and_gate(
        self,
    ) -> None:
        config = _config("SURFACE_ONLY", "G")
        config["synthesis"]["output_height"] = 2048
        config["synthesis"]["output_width"] = 2048
        validate_config(config)

        explicit_buckets = tuple(config["synthesis"]["roi_buckets"])
        self.assertEqual(explicit_buckets[-1], 1024)
        self.assertEqual(
            surface_atlas_roi_buckets(config["synthesis"])[-1], 2496
        )
        self.assertEqual(
            resolve_surface_atlas_roi_size(config["synthesis"], 1900.0),
            2304,
        )
        self.assertEqual(
            _expected_surface_atlas_roi_bucket(config, 1900.0),
            2304,
        )

        roi = np.zeros((2048, 2048), dtype=bool)
        roi[74:1974, 74:1974] = True
        sampler = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="large-output-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: roi,
        )
        recipe = sampler.sample(0, synthesis_mode_override="inject")
        placement = recipe.placements[0]
        self.assertEqual(placement.asset_kind, "surface_atlas")
        self.assertEqual(placement.roi_size, 2304)
        self.assertEqual(
            placement.roi_size,
            _expected_surface_atlas_roi_bucket(config, 1900.0),
        )

    def test_default_output_adds_bounded_above_output_overscan_buckets(
        self,
    ) -> None:
        config = _config("SURFACE_ONLY", "G")
        self.assertEqual(
            surface_atlas_roi_buckets(config["synthesis"]),
            (
                *tuple(config["synthesis"]["roi_buckets"]),
                1088,
                1152,
                1216,
                1280,
            ),
        )
        self.assertEqual(
            resolve_surface_atlas_roi_size(config["synthesis"], 800.0),
            1024,
        )

    def test_rectangular_output_overscan_uses_the_longer_output_side(self) -> None:
        config = _config("SURFACE_ONLY", "G")
        synthesis = config["synthesis"]
        synthesis["output_height"] = 512
        synthesis["output_width"] = 1024
        validate_config(config)

        self.assertEqual(surface_atlas_roi_buckets(synthesis)[-1], 1280)
        self.assertEqual(resolve_surface_atlas_roi_size(synthesis, 900.0), 1088)

        roi = np.zeros((512, 1024), dtype=bool)
        roi[50:462, 62:962] = True
        sampler = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="rectangular-output-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: roi,
        )
        recipe = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(recipe.placements[0].roi_size, 1088)

        # A caller without a geometry provider must still size against the
        # rectangular canvas' longer side rather than the shorter side.
        fallback_sampler = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="rectangular-output-fallback-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
        )
        fallback_recipe = fallback_sampler.sample(
            0,
            synthesis_mode_override="inject",
        )
        self.assertEqual(fallback_recipe.placements[0].roi_size, 1280)

    def test_impossible_atlas_ratio_fails_before_composition_retries(self) -> None:
        config = _config("SURFACE_ONLY", "G")
        tiny_roi = np.zeros((1024, 1024), dtype=bool)
        tiny_roi[500:520, 500:520] = True
        sampler = RecipeSampler(
            (_sample(),),
            self.assets,
            dataset_fingerprint="tiny-specimen-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: tiny_roi,
        )

        with self.assertRaisesRegex(
            InputContractError,
            "SURFACE_ATLAS_ROI_RATIO_UNREACHABLE",
        ):
            sampler.sample(0, synthesis_mode_override="inject")

    def test_atlas_bucket_rounds_up_instead_of_selecting_nearest(self) -> None:
        config = _config("SURFACE_ONLY", "G")
        synthesis = config["synthesis"]

        # The required size includes the configured 1.20 domain overscan.
        self.assertEqual(resolve_surface_atlas_roi_size(synthesis, 513.0), 768)
        self.assertEqual(
            _expected_surface_atlas_roi_bucket(config, 513.0), 768
        )
        self.assertEqual(resolve_surface_atlas_roi_size(synthesis, 768.0), 1024)

    def test_atlas_bucket_can_exceed_output_and_has_a_bounded_fallback(
        self,
    ) -> None:
        config = _config("SURFACE_ONLY", "G")
        synthesis = config["synthesis"]
        output_limit = min(
            synthesis["output_height"], synthesis["output_width"]
        )

        self.assertEqual(
            resolve_surface_atlas_roi_size(
                synthesis, float(output_limit + 1)
            ),
            1280,
        )
        self.assertEqual(
            resolve_surface_atlas_roi_size(synthesis, 5000.0),
            1280,
        )

    def test_c_only_keeps_local_factor_patch_sampling(self) -> None:
        sampler = self._sampler("C_ONLY")
        for index in range(sampler.total_samples):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            self.assertIn(len(recipe.placements), (1, 2))
            self.assertTrue(
                all(item.asset_kind == "factor_patch" for item in recipe.placements)
            )
            self.assertTrue(
                all(item.target_factor == "C" for item in recipe.placements)
            )

    def test_atlas_summary_reports_semantic_availability(self) -> None:
        summary = self._sampler("C_WITH_SURFACE").surface_asset_geometry_summary
        self.assertEqual(summary["policy_id"], "whole_specimen_surface_atlas_v1")
        self.assertFalse(summary["local_surface_geometry_gates_applied"])
        self.assertEqual(summary["by_factor"]["F"]["semantic_atlas_count"], 3)
        self.assertEqual(summary["by_factor"]["F"]["with_c_semantic_count"], 1)
        self.assertEqual(
            summary["physical_atlas_count_by_semantic_pattern"],
            {"CFGD": 1, "F": 1, "FG": 1, "FGD": 1},
        )
        self.assertEqual(
            summary["by_factor"]["F"]["without_c_semantic_count"], 2
        )

    def test_surface_target_primary_ratio_remains_configured(self) -> None:
        config = _config("SURFACE_ONLY")
        config["synthesis"]["samples_per_background"] = 2000
        config["synthesis"]["retention_targets"][
            "surface_factor_probabilities"
        ] = {"F": 0.25, "G": 0.40, "D": 0.35}
        validate_config(config)
        atlases = tuple(
            _asset(
                f"atlas-{factor.lower()}",
                primary_factor=factor,
                semantic_factors=("F", "G", "D"),
                asset_kind="surface_atlas",
            )
            for factor in ("F", "G", "D")
        )
        sampler = RecipeSampler(
            (_sample(),),
            atlases,
            dataset_fingerprint="ratio-dataset-fingerprint",
            background_dataset_fingerprint="background-dataset",
            config=config,
        )
        counts = {"F": 0, "G": 0, "D": 0}
        for index in range(sampler.total_samples):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            counts[str(recipe.placements[0].target_factor)] += 1
        observed = {
            factor: count / float(sampler.total_samples)
            for factor, count in counts.items()
        }
        for factor, expected in {"F": 0.25, "G": 0.40, "D": 0.35}.items():
            self.assertAlmostEqual(observed[factor], expected, delta=0.04)

    def test_exact_semantic_pattern_probabilities_are_sampled(self) -> None:
        cases = (
            (
                "C_WITH_SURFACE",
                {
                    ("C", "F"): 0.20,
                    ("C", "F", "G"): 0.35,
                    ("C", "F", "G", "D"): 0.45,
                },
            ),
            (
                "SURFACE_ONLY",
                {
                    ("F",): 0.02,
                    ("F", "G"): 0.08,
                    ("F", "G", "D"): 0.90,
                },
            ),
        )
        for profile, expected in cases:
            config = _config(profile, "F")
            config["synthesis"]["samples_per_background"] = 4000
            validate_config(config)
            atlases = tuple(
                _asset(
                    f"atlas-{profile.lower()}-{''.join(pattern).lower()}",
                    primary_factor="F",
                    semantic_factors=(
                        tuple(factor for factor in pattern if factor != "C")
                        if profile == "C_WITH_SURFACE"
                        and pattern != ("C", "F", "G", "D")
                        else pattern
                    ),
                    asset_kind="surface_atlas",
                )
                for pattern in expected
            )
            assets = (
                (
                    _asset(
                        "pattern-local-c",
                        primary_factor="C",
                        semantic_factors=("C",),
                        asset_kind="factor_patch",
                    ),
                    *atlases,
                )
                if profile == "C_WITH_SURFACE"
                else atlases
            )
            sampler = RecipeSampler(
                (_sample(),),
                assets,
                dataset_fingerprint=f"pattern-{profile}-dataset",
                background_dataset_fingerprint="background-dataset",
                config=config,
            )
            counts = {pattern: 0 for pattern in expected}
            for index in range(sampler.total_samples):
                recipe = sampler.sample(
                    index, synthesis_mode_override="inject"
                )
                pattern = recipe.retention_target.required_factors
                counts[pattern] += 1
                self.assertEqual(
                    recipe.retention_target.required_factors,
                    pattern,
                )
                self.assertEqual(
                    recipe.retention_target.forbidden_factors,
                    tuple(
                        factor
                        for factor in ("C", "F", "G", "D")
                        if factor not in pattern
                    ),
                )
            observed = {
                pattern: count / float(sampler.total_samples)
                for pattern, count in counts.items()
            }
            for pattern, probability in expected.items():
                with self.subTest(profile=profile, pattern=pattern):
                    self.assertAlmostEqual(
                        observed[pattern], probability, delta=0.025
                    )

    def test_semantic_pattern_sampling_is_mapping_order_invariant(self) -> None:
        first = _config("C_WITH_SURFACE", "F")
        first["synthesis"]["samples_per_background"] = 100
        second = copy.deepcopy(first)
        first_patterns = first["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"]
        second["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = dict(reversed(tuple(first_patterns.items())))
        self.assertEqual(stable_digest(first), stable_digest(second))
        validate_config(first)
        validate_config(second)
        atlases = tuple(
            _asset(
                f"ordered-{''.join(pattern).lower()}",
                primary_factor="F",
                semantic_factors=(
                    tuple(factor for factor in pattern if factor != "C")
                    if pattern != ("C", "F", "G", "D")
                    else pattern
                ),
                asset_kind="surface_atlas",
            )
            for pattern in (
                ("C", "F"),
                ("C", "F", "G"),
                ("C", "F", "G", "D"),
            )
        )

        def recipes(config: dict) -> tuple[tuple[tuple[str, ...], str], ...]:
            sampler = RecipeSampler(
                (_sample(),),
                (
                    _asset(
                        "ordered-local-c",
                        primary_factor="C",
                        semantic_factors=("C",),
                        asset_kind="factor_patch",
                    ),
                    *atlases,
                ),
                dataset_fingerprint="mapping-order-dataset",
                background_dataset_fingerprint="background-dataset",
                config=config,
            )
            return tuple(
                (
                    recipe.retention_target.required_factors,
                    ",".join(
                        placement.asset_id for placement in recipe.placements
                    ),
                )
                for recipe in (
                    sampler.sample(
                        index,
                        synthesis_mode_override="inject",
                    )
                    for index in range(100)
                )
            )

        self.assertEqual(recipes(first), recipes(second))

    def test_default_profile_mix_remains_intentionally_h_heavy(self) -> None:
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["synthesis"]["samples_per_background"] = 8000
        config["synthesis"]["retention_targets"][
            "surface_factor_probabilities"
        ] = {"F": 1.0, "G": 0.0, "D": 0.0}
        validate_config(config)
        atlases = tuple(
            _asset(
                f"level-atlas-{''.join(pattern).lower()}",
                primary_factor="F",
                semantic_factors=pattern,
                asset_kind="surface_atlas",
            )
            for pattern in (
                ("C", "F", "G", "D"),
                ("F",),
                ("F", "G"),
                ("F", "G", "D"),
            )
        )
        sampler = RecipeSampler(
            (_sample(),),
            (self.assets[0], self.assets[1], *atlases),
            dataset_fingerprint="intentional-h-heavy-dataset",
            background_dataset_fingerprint="background-dataset",
            config=config,
            specimen_roi_provider=lambda _sample_id: _roi(),
        )
        profile_counts = {
            profile: 0
            for profile in ("C_ONLY", "C_WITH_SURFACE", "SURFACE_ONLY")
        }
        level_counts = {"L": 0, "M": 0, "H": 0}
        for index in range(sampler.total_samples):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            profile_counts[recipe.retention_target.profile] += 1
            factor_scores = {factor: 0.0 for factor in ("C", "F", "G", "D")}
            for placement in recipe.placements:
                for factor, value in placement.semantic_factor_scores.items():
                    factor_scores[factor] = max(
                        factor_scores[factor], float(value)
                    )
            level = score_level(aggregate_score(factor_scores))
            self.assertIsNotNone(level)
            level_counts[str(level)] += 1

        observed_profiles = {
            profile: count / sampler.total_samples
            for profile, count in profile_counts.items()
        }
        for profile, expected in {
            "C_ONLY": 0.05,
            "C_WITH_SURFACE": 0.35,
            "SURFACE_ONLY": 0.60,
        }.items():
            self.assertAlmostEqual(
                observed_profiles[profile], expected, delta=0.025
            )
        observed_h = level_counts["H"] / sampler.total_samples
        self.assertAlmostEqual(observed_h, 0.89, delta=0.025)
        self.assertEqual(level_counts["L"], 0)
        self.assertGreater(level_counts["H"], 7 * level_counts["M"])

    def test_unavailable_semantic_patterns_renormalize_to_available(self) -> None:
        atlas = _asset(
            "only-fg-atlas",
            primary_factor="F",
            semantic_factors=("F", "G"),
            asset_kind="surface_atlas",
        )
        sampler = RecipeSampler(
            (_sample(),),
            (atlas,),
            dataset_fingerprint="only-fg-pattern-dataset",
            background_dataset_fingerprint="background-dataset",
            config=_config("SURFACE_ONLY", "F"),
        )
        for attempt in range(8):
            recipe = sampler.sample(
                0,
                attempt=attempt,
                synthesis_mode_override="inject",
            )
            self.assertEqual(
                recipe.retention_target.required_factors, ("F", "G")
            )
            self.assertEqual(
                recipe.retention_target.forbidden_factors, ("C", "D")
            )
            self.assertEqual(
                recipe.placements[0].semantic_factors, ("F", "G")
            )

    def test_semantic_pattern_is_fixed_across_composition_retries(self) -> None:
        atlases = tuple(
            _asset(
                f"retry-{''.join(pattern).lower()}-{copy_index}",
                primary_factor="F",
                semantic_factors=pattern,
                asset_kind="surface_atlas",
            )
            for pattern in (("F",), ("F", "G"), ("F", "G", "D"))
            for copy_index in range(2)
        )
        sampler = RecipeSampler(
            (_sample(),),
            atlases,
            dataset_fingerprint="retry-pattern-dataset",
            background_dataset_fingerprint="background-dataset",
            config=_config("SURFACE_ONLY", "F"),
        )
        recipes = tuple(
            sampler.sample(0, attempt=attempt, synthesis_mode_override="inject")
            for attempt in range(12)
        )
        expected_pattern = recipes[0].retention_target.required_factors
        self.assertTrue(
            all(
                recipe.retention_target.required_factors == expected_pattern
                for recipe in recipes
            )
        )
        self.assertTrue(
            all(
                recipe.placements[0].semantic_factors == expected_pattern
                for recipe in recipes
            )
        )

    def test_retry_recovery_preserves_pre_start_recipe_stream(self) -> None:
        config = _config("SURFACE_ONLY", "F")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["SURFACE_ONLY"] = {"F": 1.0, "FG": 0.0, "FGD": 0.0}
        validate_config(config)
        later_recovery = copy.deepcopy(config)
        later_recovery["synthesis"]["label_consistency"]["retry_recovery"][
            "start_attempt"
        ] = 32
        validate_config(later_recovery)
        atlases = tuple(
            _asset(
                f"recovery-f-{index}",
                primary_factor="F",
                semantic_factors=("F",),
                asset_kind="surface_atlas",
            )
            for index in range(4)
        )

        def sampler(candidate_config: dict) -> RecipeSampler:
            return RecipeSampler(
                (_sample(),),
                atlases,
                dataset_fingerprint="retry-recovery-dataset",
                background_dataset_fingerprint="background-dataset",
                config=candidate_config,
            )

        default_sampler = sampler(config)
        later_sampler = sampler(later_recovery)
        default_recipes = tuple(
            default_sampler.sample(
                0,
                attempt=attempt,
                synthesis_mode_override="inject",
            )
            for attempt in range(16)
        )
        later_recipes = tuple(
            later_sampler.sample(
                0,
                attempt=attempt,
                synthesis_mode_override="inject",
            )
            for attempt in range(16)
        )

        self.assertEqual(default_recipes, later_recipes)
        self.assertEqual(
            stable_digest([asdict(recipe) for recipe in default_recipes]),
            "5d19e9983f815c88988b67787d2651c3c213beb5429722bab20c079e94eb809f",
        )

    def test_retry_recovery_sweeps_exact_pattern_pool_at_max_strength(
        self,
    ) -> None:
        config = _config("SURFACE_ONLY", "F")
        config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["SURFACE_ONLY"] = {"F": 1.0, "FG": 0.0, "FGD": 0.0}
        validate_config(config)
        exact_atlases = tuple(
            _asset(
                f"sweep-f-{index}",
                primary_factor="F",
                semantic_factors=("F",),
                asset_kind="surface_atlas",
            )
            for index in range(5)
        )
        distractors = (
            _asset(
                "sweep-fg-primary-f",
                primary_factor="F",
                semantic_factors=("F", "G"),
                asset_kind="surface_atlas",
            ),
            _asset(
                "sweep-fg-primary-g",
                primary_factor="G",
                semantic_factors=("F", "G"),
                asset_kind="surface_atlas",
            ),
        )
        assets = (*exact_atlases, *distractors)

        def selected_ids(candidate_assets: tuple[AssetRecord, ...]) -> tuple[str, ...]:
            sampler = RecipeSampler(
                (_sample(),),
                candidate_assets,
                dataset_fingerprint="retry-sweep-dataset",
                background_dataset_fingerprint="background-dataset",
                config=config,
            )
            start = int(
                config["synthesis"]["label_consistency"]["retry_recovery"][
                    "start_attempt"
                ]
            )
            recipes = tuple(
                sampler.sample(
                    0,
                    attempt=start + rank,
                    synthesis_mode_override="inject",
                )
                for rank in range(len(exact_atlases))
            )
            maximum_strength = float(
                config["synthesis"]["residual_strength"][1]
            )
            for recipe in recipes:
                self.assertEqual(len(recipe.placements), 1)
                placement = recipe.placements[0]
                self.assertEqual(placement.asset_kind, "surface_atlas")
                self.assertEqual(placement.semantic_factors, ("F",))
                self.assertEqual(placement.target_factor, "F")
                self.assertEqual(placement.residual_strength, maximum_strength)
            return tuple(recipe.placements[0].asset_id for recipe in recipes)

        forward_ids = selected_ids(tuple(assets))
        reverse_ids = selected_ids(tuple(reversed(assets)))
        self.assertEqual(forward_ids, reverse_ids)
        self.assertEqual(len(set(forward_ids)), len(exact_atlases))
        self.assertEqual(set(forward_ids), {asset.asset_id for asset in exact_atlases})

    def test_retry_recovery_does_not_leak_to_local_c_or_c_only(self) -> None:
        recovery_config = _config("C_WITH_SURFACE", "F")
        recovery_config["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ]["C_WITH_SURFACE"] = {"CF": 1.0, "CFG": 0.0, "CFGD": 0.0}
        validate_config(recovery_config)
        later_recovery = copy.deepcopy(recovery_config)
        later_recovery["synthesis"]["label_consistency"]["retry_recovery"][
            "start_attempt"
        ] = 32
        validate_config(later_recovery)
        assets = (
            _asset(
                "recovery-c",
                primary_factor="C",
                semantic_factors=("C",),
                asset_kind="factor_patch",
            ),
            _asset(
                "recovery-f",
                primary_factor="F",
                semantic_factors=("F",),
                asset_kind="surface_atlas",
            ),
        )

        def sample(candidate_config: dict):
            return RecipeSampler(
                (_sample(),),
                assets,
                dataset_fingerprint="retry-non-leak-dataset",
                background_dataset_fingerprint="background-dataset",
                config=candidate_config,
            ).sample(0, attempt=16, synthesis_mode_override="inject")

        recovered = sample(recovery_config)
        ordinary = sample(later_recovery)
        recovered_surface, recovered_c = recovered.placements
        ordinary_surface, ordinary_c = ordinary.placements
        self.assertEqual(
            replace(
                recovered_surface,
                residual_strength=ordinary_surface.residual_strength,
            ),
            ordinary_surface,
        )
        self.assertEqual(
            recovered_surface.residual_strength,
            float(recovery_config["synthesis"]["residual_strength"][1]),
        )
        self.assertEqual(recovered_c, ordinary_c)

        c_only_recovery = _config("C_ONLY", "F")
        c_only_later = copy.deepcopy(c_only_recovery)
        c_only_later["synthesis"]["label_consistency"]["retry_recovery"][
            "start_attempt"
        ] = 32
        validate_config(c_only_later)
        c_assets = tuple(
            _asset(
                f"recovery-c-only-{index}",
                primary_factor="C",
                semantic_factors=("C",),
                asset_kind="factor_patch",
            )
            for index in range(2)
        )

        def sample_c_only(candidate_config: dict):
            return RecipeSampler(
                (_sample(),),
                c_assets,
                dataset_fingerprint="retry-c-only-dataset",
                background_dataset_fingerprint="background-dataset",
                config=candidate_config,
            ).sample(0, attempt=16, synthesis_mode_override="inject")

        self.assertEqual(
            sample_c_only(c_only_recovery),
            sample_c_only(c_only_later),
        )

    def test_surface_atlas_weight_is_bounded_and_primary_alias_invariant(
        self,
    ) -> None:
        atlas = _asset(
            "weighted-atlas",
            primary_factor="F",
            semantic_factors=("F", "G", "D"),
            asset_kind="surface_atlas",
        )
        aliases = tuple(
            replace(
                atlas,
                asset_id=f"weighted-atlas-{factor.lower()}",
                primary_factor=factor,
                sampling_weight=weight,
            )
            for factor, weight in (("F", 0.01), ("G", 1.0), ("D", 100.0))
        )
        weights = tuple(
            RecipeSampler._surface_atlas_sampling_weight(alias)
            for alias in aliases
        )
        self.assertEqual(weights, (0.9, 0.9, 0.9))
        self.assertTrue(all(0.5 <= weight <= 1.0 for weight in weights))

    def test_target_uses_only_matching_primary_alias_of_shared_atlas(self) -> None:
        aliases = tuple(
            replace(
                _asset(
                    f"shared-atlas-{factor.lower()}",
                    primary_factor=factor,
                    semantic_factors=("F", "G", "D"),
                    asset_kind="surface_atlas",
                ),
                path="shared-atlas.npz",
                sha256="shared-atlas-sha",
                source_sample_id="shared-donor",
                source_image_sha256="shared-source-image-sha",
            )
            for factor in ("F", "G", "D")
        )
        sampler = RecipeSampler(
            (_sample(),),
            aliases,
            dataset_fingerprint="primary-alias-dataset",
            background_dataset_fingerprint="background-dataset",
            config=_config("SURFACE_ONLY", "F"),
        )
        for index in range(sampler.total_samples):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            self.assertEqual(len(recipe.placements), 1)
            self.assertEqual(recipe.placements[0].asset_id, "shared-atlas-f")
            self.assertEqual(recipe.placements[0].target_factor, "F")


if __name__ == "__main__":
    unittest.main()
