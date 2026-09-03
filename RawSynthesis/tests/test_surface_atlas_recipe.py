from __future__ import annotations

import copy
from dataclasses import replace
import unittest

import numpy as np

from eafd_raw_synthesis.config import DEFAULT_CONFIG, validate_config
from eafd_raw_synthesis.errors import ConfigurationError, InputContractError
from eafd_raw_synthesis.pipeline import _expected_surface_atlas_roi_bucket
from eafd_raw_synthesis.recipe import (
    RecipeSampler,
    resolve_surface_atlas_roi_size,
    surface_atlas_roi_buckets,
)
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord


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
        self.assertEqual(retention["semantic_density_weight_power"], 0.0)
        self.assertEqual(retention["asset_count_by_profile"]["C_ONLY"], [1, 2])
        self.assertEqual(
            retention["asset_count_by_profile"]["C_WITH_SURFACE"], [1, 1]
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
        recipe = self._sampler("C_WITH_SURFACE").sample(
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
        self.assertEqual(summary["by_factor"]["F"]["semantic_atlas_count"], 1)
        self.assertEqual(summary["by_factor"]["F"]["with_c_semantic_count"], 1)
        self.assertEqual(
            summary["by_factor"]["F"]["without_c_semantic_count"], 0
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
