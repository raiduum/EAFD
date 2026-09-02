from __future__ import annotations

import math
import unittest
from collections import Counter

import numpy as np

from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.errors import InputContractError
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


def _asset(asset_id: str, factor: str, donor: str) -> AssetRecord:
    semantic_factors = ("F", "D") if factor == "D" else (factor,)
    return AssetRecord(
        asset_id=asset_id,
        primary_factor=factor,
        semantic_factors=semantic_factors,
        asset_kind="factor_patch",
        source_sample_id=donor,
        source_mask_path=f"{donor}_{factor}_M.png",
        source_level="M",
        source_score=0.60,
        sampling_weight=1.0,
        semantic_factor_scores={value: 0.60 for value in semantic_factors},
        path=f"assets/{asset_id}.npz",
        sha256="a" * 64,
        source_bbox_xyxy=(8, 8, 40, 40),
        source_pixel_count=128,
        source_width=64,
        source_height=64,
        normalized_size=64,
        source_specimen_area_fraction=0.01,
        semantic_pixel_counts={value: 128 for value in semantic_factors},
        overlap_fractions={value: 1.0 for value in semantic_factors},
        normalized_primary_support_fraction=0.25,
        normalized_semantic_pixel_counts={
            value: 1024 for value in semantic_factors
        },
        normalized_semantic_union_pixel_count=1024,
        primary_normalized_frame_maximum_run_fraction=0.0,
        transfer_crop_xyxy=(0, 0, 64, 64),
        transfer_zoom_factor=1.0,
        surface_transfer_applied=factor != "C",
        transfer_geometry_policy_id=(
            "semantic_union_tight_crop_max2x_v1"
            if factor != "C"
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
    def test_surface_plan_fails_when_positive_probability_buckets_are_infeasible(
        self,
    ) -> None:
        config = load_config()
        targets = config["synthesis"]["retention_targets"]
        targets["surface_target_scale_fractions"] = [0.25, 0.50]
        targets["surface_target_scale_probabilities"] = [1.0, 0.0]
        targets[
            "surface_target_minimum_total_roi_area_fraction_by_factor"
        ]["G"] = 0.20
        sampler = _sampler(config, _assets("G"), _elliptical_specimen_roi())

        with self.assertRaisesRegex(
            InputContractError,
            "SURFACE_ROI_PLAN_UNREACHABLE",
        ):
            sampler._surface_roi_plan(np.random.default_rng(0), 2, "G")

    def test_surface_recipes_vary_count_scale_and_specimen_safe_position(self) -> None:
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

        # The old policy generated exactly four 512 px surface patches every time.
        self.assertGreaterEqual(len(counts), 2)
        self.assertTrue(set(counts).issubset({3, 4}))
        self.assertLess(counts.get(4, 0), sample_count)
        self.assertGreaterEqual(len(roi_sizes), 2)
        self.assertTrue(any(size < 512 for size in roi_sizes))

        center_pixels: list[tuple[int, int]] = []
        for placement in placements:
            x = int(round(placement.center_x_fraction * (roi.shape[1] - 1)))
            y = int(round(placement.center_y_fraction * (roi.shape[0] - 1)))
            self.assertTrue(roi[y, x])
            center_pixels.append((x, y))

        xs = [x / (roi.shape[1] - 1) for x, _ in center_pixels]
        ys = [y / (roi.shape[0] - 1) for _, y in center_pixels]
        # Both the specimen core and its safe periphery must be represented.
        self.assertLess(min(xs), 0.20)
        self.assertGreater(max(xs), 0.80)
        self.assertLess(min(ys), 0.20)
        self.assertGreater(max(ys), 0.80)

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
        self.assertEqual(len(first.placements), target.placement_count)
        self.assertEqual(len(retry.placements), target.placement_count)
        self.assertEqual(
            tuple(value.roi_size for value in first.placements),
            target.surface_roi_sizes,
        )
        self.assertEqual(
            tuple(value.roi_size for value in retry.placements),
            target.surface_roi_sizes,
        )

    def test_c_surface_coupling_is_probabilistic_not_mandatory(self) -> None:
        config = load_config()
        sample_count = 800
        config["synthesis"]["samples_per_background"] = sample_count
        _force_profile(config, "C_WITH_SURFACE")
        validate_config(config)
        roi = _elliptical_specimen_roi()
        sampler = _sampler(config, _assets("C", "G"), roi)

        distances: list[float] = []
        for index in range(sample_count):
            recipe = sampler.sample(index, synthesis_mode_override="inject")
            c_placements = [
                value for value in recipe.placements if value.target_factor == "C"
            ]
            surface_placements = [
                value for value in recipe.placements if value.target_factor == "G"
            ]
            self.assertEqual(len(c_placements), 1)
            self.assertEqual(len(surface_placements), 3)
            c_placement = c_placements[0]
            distances.append(
                min(
                    math.hypot(
                        c_placement.center_x_fraction
                        - surface.center_x_fraction,
                        c_placement.center_y_fraction
                        - surface.center_y_fraction,
                    )
                    for surface in surface_placements
                )
            )

        near_count = sum(distance <= 0.17 for distance in distances)
        far_count = sum(distance >= 0.25 for distance in distances)
        # Coupling probability is 0.60; independent placements can also land nearby,
        # so use broad statistical bounds instead of pinning exact seeded counts.
        self.assertGreater(near_count, sample_count * 0.45)
        self.assertLess(near_count, sample_count * 0.85)
        self.assertGreater(far_count, sample_count * 0.05)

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
            for factor in target.required_factors:
                self.assertGreater(targeted[factor], 0)
            for factor in target.forbidden_factors:
                self.assertEqual(targeted[factor], 0)
                self.assertTrue(
                    all(
                        factor not in placement.semantic_factors
                        for placement in recipe.placements
                    )
                )


if __name__ == "__main__":
    unittest.main()
