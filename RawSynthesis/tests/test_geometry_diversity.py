from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.recipe import RecipeSampler
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord


PROFILES = ("C_ONLY", "C_WITH_SURFACE", "SURFACE_ONLY")
SURFACE_FACTORS = ("F", "G", "D")


def _sample(sample_id: str = "background") -> RawSampleRecord:
    return RawSampleRecord.from_dict(
        {
            "sample_id": sample_id,
            "temperature_c": 20,
            "condition_token": 1,
            "specimen_token": 1,
            "image_path": f"{sample_id}.png",
            "image_sha256": "b" * 64,
            "image_width": 1024,
            "image_height": 1024,
            "image_mode": "RGB",
            "specimen_roi_policy_id": "production_nominal_radial_ellipse_v1",
            "specimen_roi_path": (
                ".eafd_batch/production_nominal_roi_v1/background.png"
            ),
            "specimen_roi_file_sha256": "c" * 64,
            "specimen_roi_sha256": "d" * 64,
            "specimen_pixel_count": 600_000,
            "source_copy_index": None,
            "masks": {},
            "source_role": "clean",
            "annotation_complete": True,
            "warnings": [],
        }
    )


def _asset(
    asset_id: str,
    factor: str,
    donor: str,
    *,
    include_c: bool = False,
) -> AssetRecord:
    is_atlas = factor in SURFACE_FACTORS
    semantic_factors = (
        (("C", "F", "G", "D") if include_c else ("F", "G", "D"))
        if is_atlas
        else ("C",)
    )
    return AssetRecord(
        asset_id=asset_id,
        primary_factor=factor,
        semantic_factors=semantic_factors,
        asset_kind="surface_atlas" if is_atlas else "factor_patch",
        source_sample_id=donor,
        source_mask_path=f"{donor}_{factor}_M.png",
        source_level="M",
        source_score=0.60,
        sampling_weight=1.0,
        semantic_factor_scores={value: 0.60 for value in semantic_factors},
        path=f"assets/{asset_id}.npz",
        sha256="a" * 64,
        source_bbox_xyxy=(0, 0, 64, 64) if is_atlas else (8, 8, 40, 40),
        source_pixel_count=128,
        source_width=64,
        source_height=64,
        normalized_size=64,
        source_specimen_area_fraction=1.0 if is_atlas else 0.01,
        semantic_pixel_counts={value: 128 for value in semantic_factors},
        overlap_fractions={value: 1.0 for value in semantic_factors},
        normalized_primary_support_fraction=0.25,
        normalized_semantic_pixel_counts={
            value: 1024 for value in semantic_factors
        },
        normalized_semantic_union_pixel_count=1024,
        normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=0.0,
        normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=0.0,
        primary_normalized_frame_maximum_run_fraction=0.0,
        transfer_crop_xyxy=(0, 0, 64, 64),
        transfer_zoom_factor=1.0,
        surface_transfer_applied=False,
        transfer_geometry_policy_id=(
            "whole_specimen_surface_atlas_v1"
            if is_atlas
            else "identity_C_unmodified_v1"
        ),
        transfer_geometry_sha256="f" * 64,
        source_dataset_fingerprint="e" * 64,
    )


def _assets(*factors: str, count_per_factor: int = 12) -> tuple[AssetRecord, ...]:
    return tuple(
        _asset(
            f"{factor.lower()}-{index:02d}",
            factor,
            f"{factor.lower()}-donor-{index:02d}",
            include_c=(factor in SURFACE_FACTORS and index % 2 == 0),
        )
        for factor in factors
        for index in range(count_per_factor)
    )


def _elliptical_specimen_roi() -> np.ndarray:
    yy, xx = np.ogrid[:1024, :1024]
    return (
        ((xx - 511.5) / 445.0) ** 2
        + ((yy - 511.5) / 425.0) ** 2
        <= 1.0
    )


def _force_profile(config: dict, profile: str, surface_factor: str = "G") -> None:
    retention = config["synthesis"]["retention_targets"]
    retention["profile_probabilities"] = {
        value: float(value == profile) for value in PROFILES
    }
    retention["surface_factor_probabilities"] = {
        value: float(value == surface_factor) for value in SURFACE_FACTORS
    }


def _sampler(
    config: dict,
    assets: tuple[AssetRecord, ...],
    roi: np.ndarray,
) -> RecipeSampler:
    return RecipeSampler(
        (_sample(),),
        assets,
        dataset_fingerprint="abcdef1234567890",
        config=config,
        specimen_roi_provider=lambda _sample_id: roi,
    )


class GeometryDiversityTests(unittest.TestCase):
    def test_surface_atlas_bypasses_legacy_multislot_scale_plan(
        self,
    ) -> None:
        config = load_config()
        targets = config["synthesis"]["retention_targets"]
        _force_profile(config, "SURFACE_ONLY")
        targets["surface_target_scale_fractions"] = [0.25, 0.50]
        targets["surface_target_scale_probabilities"] = [1.0, 0.0]
        targets[
            "surface_target_minimum_total_roi_area_fraction_by_factor"
        ]["G"] = 0.75
        validate_config(config)
        sampler = _sampler(config, _assets("G"), _elliptical_specimen_roi())

        recipe = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(len(recipe.placements), 1)
        self.assertEqual(recipe.placements[0].asset_kind, "surface_atlas")
        self.assertEqual(recipe.placements[0].roi_size, 1088)

    def test_surface_recipes_keep_atlas_geometry_and_vary_appearance(self) -> None:
        config = load_config()
        sample_count = 600
        config["synthesis"]["samples_per_background"] = sample_count
        _force_profile(config, "SURFACE_ONLY")
        validate_config(config)
        roi = _elliptical_specimen_roi()
        sampler = _sampler(config, _assets("G"), roi)

        recipes = [
            sampler.sample(index, synthesis_mode_override="inject")
            for index in range(sample_count)
        ]
        placements = [
            placement for recipe in recipes for placement in recipe.placements
        ]
        counts = Counter(len(recipe.placements) for recipe in recipes)
        roi_sizes = Counter(placement.roi_size for placement in placements)

        self.assertEqual(counts, {1: sample_count})
        self.assertEqual(roi_sizes, {1088: sample_count})
        self.assertGreater(
            len({round(value.rotation_degrees, 3) for value in placements}),
            100,
        )
        self.assertGreater(
            len({round(value.residual_strength, 3) for value in placements}),
            100,
        )

        for placement in placements:
            x = int(round(placement.center_x_fraction * (roi.shape[1] - 1)))
            y = int(round(placement.center_y_fraction * (roi.shape[0] - 1)))
            self.assertTrue(roi[y, x])
            self.assertEqual((x, y), (512, 512))

    def test_surface_geometry_plan_is_stable_across_label_retries(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        _force_profile(config, "SURFACE_ONLY")
        validate_config(config)
        roi = _elliptical_specimen_roi()
        sampler = _sampler(config, _assets("G"), roi)

        first = sampler.sample(
            0,
            attempt=0,
            synthesis_mode_override="inject",
        )
        retry = sampler.sample(
            0,
            attempt=7,
            synthesis_mode_override="inject",
        )

        self.assertEqual(first.retention_target, retry.retention_target)
        target = first.retention_target
        self.assertEqual(target.placement_count, 1)
        self.assertEqual(len(first.placements), 1)
        self.assertEqual(len(retry.placements), 1)
        self.assertEqual(first.placements[0].roi_size, 1088)
        self.assertEqual(retry.placements[0].roi_size, 1088)
        self.assertEqual(
            (
                first.placements[0].center_x_fraction,
                first.placements[0].center_y_fraction,
            ),
            (
                retry.placements[0].center_x_fraction,
                retry.placements[0].center_y_fraction,
            ),
        )
        self.assertNotEqual(first.recipe_seed, retry.recipe_seed)

    def test_c_with_surface_uses_same_coherent_atlas_without_relocation(self) -> None:
        config = load_config()
        sample_count = 800
        config["synthesis"]["samples_per_background"] = sample_count
        _force_profile(config, "C_WITH_SURFACE")
        validate_config(config)
        roi = _elliptical_specimen_roi()
        sampler = _sampler(config, _assets("C", "G"), roi)

        for index in range(sample_count):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            self.assertEqual(len(recipe.placements), 1)
            placement = recipe.placements[0]
            self.assertEqual(placement.target_factor, "G")
            self.assertEqual(placement.asset_kind, "surface_atlas")
            self.assertIn("C", placement.semantic_factors)
            self.assertEqual(placement.roi_size, 1088)
            self.assertAlmostEqual(placement.center_x_fraction, 0.5)
            self.assertAlmostEqual(placement.center_y_fraction, 0.5)
            self.assertFalse(recipe.c_surface_spatial_coupling_applied)

    def test_default_negative_ratio_and_retention_invariants_are_preserved(self) -> None:
        config = load_config()
        sample_count = 2000
        config["synthesis"]["samples_per_background"] = sample_count
        self.assertEqual(
            config["synthesis"]["recipe_probabilities"],
            {"inject": 0.95, "no_injection": 0.05},
        )
        validate_config(config)
        roi = _elliptical_specimen_roi()
        sampler = _sampler(config, _assets("C", "F", "G", "D"), roi)

        recipes = [sampler.sample(index) for index in range(sample_count)]
        mode_counts = Counter(recipe.synthesis_mode for recipe in recipes)
        self.assertGreater(mode_counts["no_injection"], sample_count * 0.03)
        self.assertLess(mode_counts["no_injection"], sample_count * 0.07)

        for recipe in recipes:
            target = recipe.retention_target
            if recipe.synthesis_mode == "no_injection":
                self.assertEqual(recipe.placements, ())
                self.assertEqual(target.profile, "NO_INJECTION")
                self.assertEqual(target.required_factors, ())
                self.assertEqual(target.forbidden_factors, ())
                continue

            targeted = Counter(
                placement.target_factor for placement in recipe.placements
            )
            retained_semantics = {
                factor
                for placement in recipe.placements
                for factor in placement.semantic_factors
            }
            for factor in target.required_factors:
                self.assertIn(factor, retained_semantics)
            if target.surface_factor is not None:
                self.assertEqual(targeted[target.surface_factor], 1)
            for factor in target.forbidden_factors:
                self.assertEqual(targeted[factor], 0)
                self.assertNotIn(factor, retained_semantics)
            if target.profile == "C_ONLY":
                self.assertIn(len(recipe.placements), (1, 2))
                self.assertTrue(
                    all(
                        placement.asset_kind == "factor_patch"
                        for placement in recipe.placements
                    )
                )
            else:
                self.assertEqual(len(recipe.placements), 1)
                self.assertEqual(
                    recipe.placements[0].asset_kind, "surface_atlas"
                )


if __name__ == "__main__":
    unittest.main()
