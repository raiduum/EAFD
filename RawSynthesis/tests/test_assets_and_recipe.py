from __future__ import annotations

import copy
import tempfile
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.assets import (
    _primary_only_semantic_planes,
    _semantic_planes_for_region,
    build_asset_bank,
)
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.compositor import AssetTensorStore
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.recipe import (
    RecipeSampler,
    RetentionTarget,
    derive_seed,
)
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord
from eafd_raw_synthesis.regions import grouped_regions

from helpers import write_complete_sample


class AssetExtractionTests(unittest.TestCase):
    def test_grouped_region_carries_exact_read_only_component_support(self) -> None:
        mask = np.zeros((20, 20), dtype=bool)
        mask[4, 4:16] = True
        mask[15, 4:16] = True
        mask[4:16, 4] = True
        mask[4:16, 15] = True
        mask[8:10, 8:10] = True  # Separate island inside the outer bbox.

        regions = grouped_regions(
            mask,
            grouping_gap_pixels=0,
            minimum_pixels=1,
        )

        outer = regions[0]
        self.assertEqual(outer.bbox_xyxy, (4, 4, 16, 16))
        self.assertEqual(outer.pixel_count, int(outer.support_mask.sum()))
        self.assertEqual(outer.support_mask.shape, (12, 12))
        self.assertFalse(outer.support_mask[4:6, 4:6].any())
        self.assertFalse(outer.support_mask.flags.writeable)

    def test_omitted_mask_never_creates_asset_and_four_planes_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            factor_mask = np.zeros((64, 64), dtype=bool)
            factor_mask[12:52, 12:52] = True
            write_complete_sample(
                root,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"F": factor_mask},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            config["assets"]["maximum_assets_per_factor_per_source"] = 4
            manifest = index_raw_folder(root, config=config)
            bank = build_asset_bank(manifest, output_root=root / "bank", config=config)

            self.assertEqual(bank["schema_version"], "eafd.factor_asset_bank.v5")
            self.assertGreater(bank["summary"]["asset_count"], 0)
            self.assertEqual(
                {asset["primary_factor"] for asset in bank["assets"]}, {"F"}
            )
            record = bank["assets"][0]
            self.assertIn("F", record["semantic_factor_scores"])
            with np.load(root / "bank" / record["path"]) as arrays:
                semantic = arrays["semantic_masks"]
                self.assertEqual(semantic.shape, (4, 64, 64))
                self.assertEqual(int(semantic[0].sum()), 0)
                self.assertGreater(int(semantic[1].sum()), 0)
                self.assertEqual(int(semantic[2:].sum()), 0)

    def test_primary_only_and_composite_variants_are_both_emitted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            shared = np.zeros((64, 64), dtype=bool)
            shared[12:52, 12:52] = True
            write_complete_sample(
                root,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"F": shared, "G": shared},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            manifest = index_raw_folder(root, config=config)

            bank = build_asset_bank(
                manifest,
                output_root=root / "bank",
                config=config,
            )

            factor_order = ("C", "F", "G", "D")
            for primary_factor, companion in (("F", "G"), ("G", "F")):
                records = [
                    record
                    for record in bank["assets"]
                    if record["primary_factor"] == primary_factor
                ]
                self.assertEqual(len(records), 2)
                base = next(
                    record
                    for record in records
                    if record["semantic_factors"] == [primary_factor]
                )
                composite = next(
                    record
                    for record in records
                    if set(record["semantic_factors"])
                    == {primary_factor, companion}
                )
                self.assertEqual(base["asset_kind"], "factor_patch")
                self.assertEqual(composite["asset_kind"], "composite_patch")
                with np.load(root / "bank" / base["path"]) as arrays:
                    semantic = arrays["semantic_masks"]
                    self.assertGreater(
                        int(semantic[factor_order.index(primary_factor)].sum()),
                        0,
                    )
                    self.assertEqual(
                        int(semantic[factor_order.index(companion)].sum()),
                        0,
                    )

    def test_per_source_factor_asset_cap_applies_after_variant_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = np.zeros((64, 64), dtype=bool)
            shared[12:52, 12:52] = True
            write_complete_sample(
                root,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"F": shared, "G": shared},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            config["assets"]["maximum_assets_per_factor_per_source"] = 1
            manifest = index_raw_folder(root, config=config)

            bank = build_asset_bank(
                manifest,
                output_root=root / "bank",
                config=config,
            )

            counts = Counter(
                (record["source_sample_id"], record["primary_factor"])
                for record in bank["assets"]
            )
            self.assertTrue(counts)
            self.assertLessEqual(max(counts.values()), 1)
            self.assertTrue(
                all(
                    record["asset_kind"] == "factor_patch"
                    for record in bank["assets"]
                )
            )

    def test_composite_uses_only_qualifying_intersecting_8_components(self) -> None:
        shape = (20, 20)
        masks = {
            factor: np.zeros(shape, dtype=bool)
            for factor in ("C", "F", "G", "D")
        }
        masks["F"][4:10, 4:10] = True
        masks["G"][4:10, 4:10] = True
        masks["G"][10, 10] = True  # Diagonal continuation of the component.
        masks["G"][15:18, 15:18] = True  # Unrelated crop-local component.

        semantic, factors, overlap = _semantic_planes_for_region(
            "F",
            masks,
            (0, 0, 20, 20),
            (4, 4, 10, 10),
            overlap_threshold=0.35,
        )

        self.assertEqual(factors, ("F", "G"))
        self.assertTrue(semantic[2, 10, 10])
        self.assertFalse(semantic[2, 15:18, 15:18].any())
        self.assertAlmostEqual(overlap["G"], 36.0 / 37.0)

    def test_large_low_iou_companion_is_rejected(self) -> None:
        shape = (20, 20)
        masks = {
            factor: np.zeros(shape, dtype=bool)
            for factor in ("C", "F", "G", "D")
        }
        masks["F"][4:8, 4:8] = True
        masks["G"][2:10, 2:10] = True

        semantic, factors, overlap = _semantic_planes_for_region(
            "F",
            masks,
            (0, 0, 20, 20),
            (4, 4, 8, 8),
            overlap_threshold=0.35,
        )

        self.assertEqual(factors, ("F",))
        self.assertFalse(semantic[2].any())
        self.assertAlmostEqual(overlap["G"], 0.25)

    def test_primary_d_variant_carries_only_structural_f_copy(self) -> None:
        shape = (20, 20)
        masks = {
            factor: np.zeros(shape, dtype=bool)
            for factor in ("C", "F", "G", "D")
        }
        masks["D"][6:10, 6:10] = True
        masks["F"][2:14, 2:14] = True

        semantic, factors, overlap = _primary_only_semantic_planes(
            "D",
            masks,
            (0, 0, 20, 20),
            (6, 6, 10, 10),
        )

        self.assertEqual(factors, ("F", "D"))
        np.testing.assert_array_equal(semantic[1], semantic[3])
        self.assertEqual(int(semantic[1].sum()), 16)
        self.assertEqual(overlap, {"F": 1.0, "D": 1.0})

    def test_primary_d_bank_separates_structural_base_from_expanded_f_companion(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            d_mask = np.zeros((64, 64), dtype=bool)
            d_mask[20:44, 20:44] = True
            f_mask = np.zeros((64, 64), dtype=bool)
            f_mask[16:48, 16:48] = True
            write_complete_sample(
                root,
                "-20_1_2",
                width=64,
                height=64,
                factor_masks={"F": f_mask, "D": d_mask},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            manifest = index_raw_folder(root, config=config)
            bank = build_asset_bank(
                manifest,
                output_root=root / "bank",
                config=config,
            )

            d_records = [
                record
                for record in bank["assets"]
                if record["primary_factor"] == "D"
            ]
            self.assertEqual(
                {record["asset_kind"] for record in d_records},
                {"factor_patch", "composite_patch"},
            )
            base = next(
                record
                for record in d_records
                if record["asset_kind"] == "factor_patch"
            )
            composite = next(
                record
                for record in d_records
                if record["asset_kind"] == "composite_patch"
            )
            self.assertEqual(base["semantic_factors"], ["F", "D"])
            self.assertEqual(composite["semantic_factors"], ["F", "D"])
            with np.load(root / "bank" / base["path"]) as arrays:
                np.testing.assert_array_equal(
                    arrays["semantic_masks"][1],
                    arrays["semantic_masks"][3],
                )
            with np.load(root / "bank" / composite["path"]) as arrays:
                self.assertGreater(
                    int(arrays["semantic_masks"][1].sum()),
                    int(arrays["semantic_masks"][3].sum()),
                )

    def test_region_support_excludes_same_factor_island_inside_bbox(self) -> None:
        shape = (20, 20)
        masks = {
            factor: np.zeros(shape, dtype=bool)
            for factor in ("C", "F", "G", "D")
        }
        support = np.zeros((12, 12), dtype=bool)
        support[0, :] = True
        support[-1, :] = True
        support[:, 0] = True
        support[:, -1] = True
        masks["F"][4:16, 4:16] = support
        masks["F"][8:10, 8:10] = True  # Disconnected island in the bbox.

        semantic, _, _ = _primary_only_semantic_planes(
            "F",
            masks,
            (0, 0, 20, 20),
            (4, 4, 16, 16),
            support,
        )

        self.assertEqual(int(semantic[1].sum()), int(support.sum()))
        self.assertFalse(semantic[1, 8:10, 8:10].any())

    def test_raw_scoring_policy_cannot_change_between_index_and_assets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            config = load_config()
            manifest = index_raw_folder(root, config=config)
            changed = copy.deepcopy(config)
            changed["scoring"]["c_geometry"]["min_components"] = 2
            with self.assertRaisesRegex(
                InputContractError, "RAW_SCORING_POLICY_MISMATCH"
            ):
                build_asset_bank(
                    manifest,
                    output_root=root / "bank",
                    config=changed,
                )


class RecipeTests(unittest.TestCase):
    def test_retention_target_is_frozen_and_serializes_canonical_lists(self) -> None:
        target = RetentionTarget(
            policy_id="policy",
            profile="C_WITH_SURFACE",
            surface_factor="G",
            required_factors=("C", "G"),
            forbidden_factors=(),
            target_seed=17,
        )

        self.assertEqual(
            target.to_dict(),
            {
                "policy_id": "policy",
                "profile": "C_WITH_SURFACE",
                "surface_factor": "G",
                "required_factors": ["C", "G"],
                "forbidden_factors": [],
                "target_seed": 17,
            },
        )
        with self.assertRaises(FrozenInstanceError):
            target.profile = "C_ONLY"  # type: ignore[misc]

    @staticmethod
    def _sample(sample_id: str) -> RawSampleRecord:
        data = {
            "sample_id": sample_id,
            "temperature_c": 20,
            "condition_token": 1,
            "specimen_token": 1,
            "image_path": f"{sample_id}.png",
            "image_sha256": "x",
            "image_width": 64,
            "image_height": 64,
            "image_mode": "RGB",
            "specimen_roi_policy_id": "production_nominal_radial_ellipse_v1",
            "specimen_roi_path": ".eafd_batch/production_nominal_roi_v1/test.png",
            "specimen_roi_file_sha256": "file-roi",
            "specimen_roi_sha256": "roi",
            "specimen_pixel_count": 4096,
            "source_copy_index": None,
            "masks": {},
            "source_role": "clean",
            "annotation_complete": True,
            "warnings": [],
        }
        return RawSampleRecord.from_dict(data)

    @staticmethod
    def _asset(
        asset_id: str,
        factor: str,
        donor: str,
        *,
        asset_kind: str = "factor_patch",
        semantic_factors: tuple[str, ...] | None = None,
        semantic_pixel_count: int = 50,
        source_bbox_xyxy: tuple[int, int, int, int] = (0, 0, 10, 10),
        sampling_weight: float = 0.8,
        source_dataset_fingerprint: str | None = None,
    ) -> AssetRecord:
        semantics = semantic_factors or (
            ("F", "D") if factor == "D" else (factor,)
        )
        return AssetRecord(
            asset_id=asset_id,
            primary_factor=factor,
            semantic_factors=semantics,
            asset_kind=asset_kind,
            source_sample_id=donor,
            source_mask_path="mask.png",
            source_level="H",
            source_score=0.8,
            sampling_weight=sampling_weight,
            semantic_factor_scores={semantic: 0.8 for semantic in semantics},
            path=f"assets/{asset_id}.npz",
            sha256="a" * 64,
            source_bbox_xyxy=source_bbox_xyxy,
            source_pixel_count=semantic_pixel_count,
            source_width=64,
            source_height=64,
            normalized_size=64,
            source_specimen_area_fraction=0.01,
            semantic_pixel_counts={
                semantic: semantic_pixel_count for semantic in semantics
            },
            overlap_fractions={semantic: 1.0 for semantic in semantics},
            source_dataset_fingerprint=source_dataset_fingerprint,
        )

    def test_backgrounds_use_sorted_round_robin_with_stable_provenance(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 10
        sample_ids = [f"background_{index:03d}" for index in range(115)]
        sampler = RecipeSampler(
            tuple(self._sample(sample_id) for sample_id in reversed(sample_ids)),
            (),
            dataset_fingerprint="abcdef123456",
            config=config,
        )

        recipes = [
            sampler.sample(index, synthesis_mode_override="no_injection")
            for index in range(1000)
        ]
        usage = Counter(recipe.background_sample_id for recipe in recipes)
        full_capacity_usage = Counter(
            sampler.sample(
                index, synthesis_mode_override="no_injection"
            ).background_sample_id
            for index in range(sampler.total_samples)
        )

        self.assertEqual(sampler.total_samples, 1150)
        self.assertEqual(set(full_capacity_usage.values()), {10})
        self.assertEqual(set(usage), set(sample_ids))
        self.assertEqual(set(usage.values()), {8, 9})
        self.assertEqual(sum(value == 9 for value in usage.values()), 80)
        self.assertEqual(sum(value == 8 for value in usage.values()), 35)
        self.assertEqual(
            [recipe.background_sample_id for recipe in recipes[:115]],
            sample_ids,
        )
        self.assertEqual(
            [recipe.background_sample_id for recipe in recipes[115:230]],
            sample_ids,
        )
        last = recipes[-1]
        self.assertEqual(last.background_sample_id, sample_ids[79])
        self.assertEqual(last.background_schedule, "round_robin_v1")
        self.assertEqual(last.background_schedule_round, 8)
        self.assertEqual(last.background_schedule_position, 79)
        self.assertEqual(
            {
                "background_schedule": "round_robin_v1",
                "background_schedule_round": 8,
                "background_schedule_position": 79,
            },
            {
                key: last.to_dict()[key]
                for key in (
                    "background_schedule",
                    "background_schedule_round",
                    "background_schedule_position",
                )
            },
        )

    def test_default_retention_targets_make_c_only_a_small_minority(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1000
        assets = tuple(
            self._asset(
                f"{factor.lower()}-{index}",
                factor,
                f"{factor.lower()}-donor-{index}",
            )
            for factor in ("C", "F", "G", "D")
            for index in range(4)
        )
        sampler = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint="abcdef123456",
            config=config,
        )

        recipes = [
            sampler.sample(index, synthesis_mode_override="inject")
            for index in range(1000)
        ]
        profile_counts = Counter(
            recipe.retention_target.profile for recipe in recipes
        )
        c_targeted = (
            profile_counts["C_ONLY"] + profile_counts["C_WITH_SURFACE"]
        )

        self.assertLess(profile_counts["C_ONLY"], 100)
        self.assertGreater(profile_counts["C_WITH_SURFACE"], 250)
        self.assertGreater(profile_counts["SURFACE_ONLY"], 500)
        self.assertLess(profile_counts["C_ONLY"] / c_targeted, 0.20)
        self.assertTrue(
            all(
                recipe.retention_target.required_factors
                == ("C", recipe.retention_target.surface_factor)
                for recipe in recipes
                if recipe.retention_target.profile == "C_WITH_SURFACE"
            )
        )

    def test_retry_only_resamples_composition(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 2
        config["synthesis"]["injected_asset_count"] = [1, 1]
        config["synthesis"]["composite_asset_probability"] = 0.0
        sampler = RecipeSampler(
            (self._sample("background"),),
            (self._asset("factor", "F", "donor"),),
            dataset_fingerprint="abcdef123456",
            sampling_fingerprint="fedcba654321",
            config=config,
        )

        first = sampler.sample(0, attempt=0, synthesis_mode_override="inject")
        retry = sampler.sample(0, attempt=1, synthesis_mode_override="inject")
        unforced_first = sampler.sample(0, attempt=0)
        unforced_retry = sampler.sample(0, attempt=1)

        self.assertEqual(first.synthetic_id, retry.synthetic_id)
        self.assertEqual(first.background_sample_id, retry.background_sample_id)
        self.assertEqual(first.synthesis_mode, retry.synthesis_mode)
        self.assertEqual(first.mode_seed, retry.mode_seed)
        self.assertEqual(unforced_first.mode_seed, unforced_retry.mode_seed)
        self.assertEqual(
            unforced_first.synthesis_mode, unforced_retry.synthesis_mode
        )
        sampling_id = "syn_fedcba654321_000000000"
        self.assertEqual(
            first.mode_seed,
            derive_seed(config["seed"], sampling_id, "synthesis_mode"),
        )
        self.assertNotEqual(first.recipe_seed, retry.recipe_seed)
        self.assertEqual(
            first.recipe_seed,
            derive_seed(config["seed"], sampling_id, "composition", 0),
        )
        self.assertEqual(
            retry.recipe_seed,
            derive_seed(config["seed"], sampling_id, "composition", 1),
        )
        self.assertNotEqual(first.placements, retry.placements)
        self.assertEqual(first.observation_seed, retry.observation_seed)
        self.assertEqual(
            first.observation_seed,
            derive_seed(config["seed"], sampling_id, "observation"),
        )
        self.assertEqual(first.observation, retry.observation)
        self.assertEqual(
            first.observation_noise_seed, retry.observation_noise_seed
        )
        self.assertEqual(
            first.local_luminance_auxiliary_seed,
            retry.local_luminance_auxiliary_seed,
        )
        self.assertEqual(
            first.local_luminance_selector_unit,
            retry.local_luminance_selector_unit,
        )
        self.assertEqual(
            first.local_luminance_magnitude_unit,
            retry.local_luminance_magnitude_unit,
        )
        self.assertEqual(
            first.local_luminance_gamma_unit,
            retry.local_luminance_gamma_unit,
        )
        self.assertEqual(first.background_schedule, retry.background_schedule)
        self.assertEqual(
            first.background_schedule_round, retry.background_schedule_round
        )
        self.assertEqual(
            first.background_schedule_position,
            retry.background_schedule_position,
        )
        self.assertEqual(first.retention_target, retry.retention_target)
        self.assertEqual(
            first.retention_target.target_seed,
            derive_seed(config["seed"], sampling_id, "retention_target"),
        )
        self.assertEqual(
            first.to_dict()["retention_target"],
            first.retention_target.to_dict(),
        )

    def test_c_only_uses_low_count_and_factor_patches_only(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 4]
        config["synthesis"]["retention_targets"][
            "profile_probabilities"
        ] = {"C_ONLY": 1.0, "C_WITH_SURFACE": 0.0, "SURFACE_ONLY": 0.0}
        assets = (
            self._asset("c-factor", "C", "c-base"),
            self._asset(
                "c-composite",
                "C",
                "c-composite",
                asset_kind="composite_patch",
                semantic_factors=("C", "F"),
            ),
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_ONLY")
        self.assertEqual(recipe.retention_target.required_factors, ("C",))
        self.assertEqual(
            recipe.retention_target.forbidden_factors, ("F", "G", "D")
        )
        self.assertEqual(len(recipe.placements), 1)
        self.assertEqual(recipe.placements[0].asset_id, "c-factor")
        self.assertEqual(recipe.placements[0].asset_kind, "factor_patch")
        self.assertEqual(recipe.placements[0].target_factor, "C")

    def test_c_only_does_not_require_a_surface_center_intersection(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["center_fraction"] = [0.80, 0.90]
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 1.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 0.0,
        }
        retention["surface_target_center_fraction"] = [0.10, 0.20]
        validate_config(config)

        recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("c-factor", "C", "c-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_ONLY")
        self.assertGreaterEqual(recipe.placements[0].center_x_fraction, 0.80)
        self.assertLessEqual(recipe.placements[0].center_x_fraction, 0.90)

    def test_surface_target_bucket_rounds_up_to_the_minimum_scale(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 1]
        config["synthesis"]["roi_buckets"] = [128, 256]
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        retention["surface_factor_probabilities"] = {
            "F": 0.0,
            "G": 1.0,
            "D": 0.0,
        }
        retention["surface_target_min_scale_fraction"] = 0.46
        validate_config(config)

        recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("g-factor", "G", "g-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.placements[0].roi_size, 1024)
        self.assertGreaterEqual(recipe.placements[0].roi_size, 0.46 * 1024)

    def test_c_with_surface_prefers_matching_composite_and_same_source(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 4]
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 1.0,
            "SURFACE_ONLY": 0.0,
        }
        retention["surface_factor_probabilities"] = {
            "F": 0.0,
            "G": 1.0,
            "D": 0.0,
        }
        dataset = "d" * 64
        assets = (
            self._asset(
                "c-factor",
                "C",
                "anchor-source",
                source_dataset_fingerprint=dataset,
            ),
            self._asset(
                "c-matching-composite",
                "C",
                "anchor-source",
                asset_kind="composite_patch",
                semantic_factors=("C", "G"),
                source_dataset_fingerprint=dataset,
            ),
            self._asset(
                "g-same-source",
                "G",
                "anchor-source",
                source_dataset_fingerprint=dataset,
            ),
            self._asset("g-other-1", "G", "other-1"),
            self._asset("g-other-2", "G", "other-2"),
            self._asset("g-other-3", "G", "other-3"),
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint="abcdef123456",
            background_dataset_fingerprint="b" * 64,
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_WITH_SURFACE")
        self.assertEqual(recipe.retention_target.surface_factor, "G")
        self.assertEqual(recipe.retention_target.required_factors, ("C", "G"))
        self.assertEqual(recipe.retention_target.forbidden_factors, ())
        self.assertEqual(len(recipe.placements), 4)
        self.assertEqual(recipe.placements[0].asset_id, "c-matching-composite")
        self.assertEqual(recipe.placements[0].target_factor, "C")
        self.assertEqual(recipe.placements[1].asset_id, "g-same-source")
        self.assertEqual(
            recipe.placements[1].donor_sample_id,
            recipe.placements[0].donor_sample_id,
        )
        for placement in recipe.placements[1:]:
            self.assertEqual(placement.target_factor, "G")
            self.assertEqual(placement.roi_size, 512)
            self.assertGreaterEqual(placement.center_x_fraction, 0.28)
            self.assertLessEqual(placement.center_x_fraction, 0.72)
            self.assertGreaterEqual(placement.center_y_fraction, 0.28)
            self.assertLessEqual(placement.center_y_fraction, 0.72)

    def test_surface_only_uses_high_count_and_forbids_c_semantic_assets(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 4]
        config["synthesis"]["composite_asset_probability"] = 1.0
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        retention["surface_factor_probabilities"] = {
            "F": 0.0,
            "G": 1.0,
            "D": 0.0,
        }
        assets = (
            self._asset(
                "forbidden-c-composite",
                "G",
                "c-donor",
                asset_kind="composite_patch",
                semantic_factors=("C", "G"),
            ),
            *(
                self._asset(f"g-{index}", "G", f"g-donor-{index}")
                for index in range(4)
            ),
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "SURFACE_ONLY")
        self.assertEqual(recipe.retention_target.required_factors, ("G",))
        self.assertEqual(recipe.retention_target.forbidden_factors, ("C",))
        self.assertEqual(len(recipe.placements), 4)
        self.assertTrue(
            all("C" not in placement.semantic_factors for placement in recipe.placements)
        )
        self.assertTrue(
            all(placement.target_factor == "G" for placement in recipe.placements)
        )

    def test_unavailable_profiles_and_surface_factors_are_renormalized(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 1]
        c_recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("c", "C", "c-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")
        self.assertEqual(c_recipe.retention_target.profile, "C_ONLY")

        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        d_recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("d", "D", "d-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")
        self.assertEqual(d_recipe.retention_target.surface_factor, "D")
        self.assertEqual(d_recipe.retention_target.required_factors, ("D",))
        self.assertEqual(d_recipe.placements[0].semantic_factors, ("F", "D"))

    def test_surface_weight_uses_native_crop_semantic_density(self) -> None:
        config = load_config()
        config["synthesis"]["retention_targets"][
            "semantic_density_weight_power"
        ] = 4.0
        sparse = self._asset(
            "sparse",
            "G",
            "sparse-donor",
            semantic_pixel_count=1,
            source_bbox_xyxy=(0, 0, 10, 10),
        )
        dense = self._asset(
            "dense",
            "G",
            "dense-donor",
            semantic_pixel_count=100,
            source_bbox_xyxy=(0, 0, 10, 10),
        )
        sampler = RecipeSampler(
            (self._sample("background"),),
            (sparse, dense),
            dataset_fingerprint="abcdef123456",
            config=config,
        )

        self.assertEqual(
            sampler._source_identity(dense),
            ("abcdef123456", "dense-donor"),
        )
        self.assertEqual(sampler._semantic_density(sparse, "G"), 0.01)
        self.assertEqual(sampler._semantic_density(dense, "G"), 1.0)
        selected = sampler._choose_weighted(
            np.random.default_rng(0),
            (sparse, dense),
            background_sample_id="background",
            background_image_sha256="b" * 64,
            used_asset_ids=set(),
            used_donor_ids=set(),
            target_factor="G",
        )
        self.assertEqual(selected.asset_id, "dense")

    def test_asset_kind_is_chosen_before_factor_with_fallback(self) -> None:
        background = self._sample("background")
        factor = self._asset("factor", "G", "factor-donor")
        composite = self._asset(
            "composite",
            "G",
            "composite-donor",
            asset_kind="composite_patch",
            semantic_factors=("F", "G"),
        )

        def selected(
            probability: float, assets: tuple[AssetRecord, ...]
        ) -> tuple[str, str | None]:
            config = load_config()
            config["synthesis"]["samples_per_background"] = 1
            config["synthesis"]["injected_asset_count"] = [1, 1]
            config["synthesis"]["composite_asset_probability"] = probability
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {"C_ONLY": 0.0, "C_WITH_SURFACE": 0.0, "SURFACE_ONLY": 1.0}
            config["synthesis"]["retention_targets"][
                "surface_factor_probabilities"
            ] = {"F": 0.0, "G": 1.0, "D": 0.0}
            recipe = RecipeSampler(
                (background,),
                assets,
                dataset_fingerprint="abcdef123456",
                config=config,
            ).sample(0, synthesis_mode_override="inject")
            placement = recipe.placements[0]
            return placement.asset_id, placement.asset_kind

        indexed = RecipeSampler(
            (background,),
            (factor, composite),
            dataset_fingerprint="abcdef123456",
            config=load_config(),
        )
        self.assertEqual(
            [asset.asset_id for asset in indexed.assets_by_factor["G"]],
            ["composite", "factor"],
        )
        self.assertNotIn(
            "composite",
            [asset.asset_id for asset in indexed.assets_by_factor["D"]],
        )
        self.assertEqual(
            selected(1.0, (factor, composite)),
            ("composite", "composite_patch"),
        )
        self.assertEqual(
            selected(0.0, (factor, composite)),
            ("factor", "factor_patch"),
        )
        self.assertEqual(
            selected(1.0, (factor,)),
            ("factor", "factor_patch"),
        )
        self.assertEqual(
            selected(0.0, (composite,)),
            ("composite", "composite_patch"),
        )

    def test_primary_d_factor_patch_is_available_without_composite_sampling(
        self,
    ) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 1]
        config["synthesis"]["composite_asset_probability"] = 0.0
        d_base = self._asset(
            "d-base",
            "D",
            "d-donor",
            semantic_factors=("F", "D"),
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            (d_base,),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.placements[0].asset_id, "d-base")
        self.assertEqual(recipe.placements[0].asset_kind, "factor_patch")

    def test_asset_kind_fallback_ignores_an_ineligible_self_donor(self) -> None:
        background = replace(self._sample("background"), image_sha256="same")
        self_composite = replace(
            self._asset(
                "self-composite",
                "F",
                "other-id",
                asset_kind="composite_patch",
            ),
            source_image_sha256="same",
        )
        eligible_factor = replace(
            self._asset("eligible-factor", "F", "donor"),
            source_image_sha256="different",
        )
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["injected_asset_count"] = [1, 1]
        config["synthesis"]["composite_asset_probability"] = 1.0

        recipe = RecipeSampler(
            (background,),
            (self_composite, eligible_factor),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.placements[0].asset_id, "eligible-factor")
        self.assertEqual(recipe.placements[0].asset_kind, "factor_patch")

    def test_inject_mode_is_factor_agnostic_and_deterministic(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 2
        config["synthesis"]["injected_asset_count"] = [2, 2]
        samples = (self._sample("20_1_1"), self._sample("0_1_2"))
        assets = (
            self._asset("crack", "C", "-5_1_3"),
            self._asset("paste", "F", "0_1_9"),
            self._asset("powder", "G", "-10_1_4"),
        )
        sampler = RecipeSampler(
            samples, assets, dataset_fingerprint="abcdef123456", config=config
        )
        first = sampler.sample(0, synthesis_mode_override="inject")
        second = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(first, second)
        self.assertEqual(len(first.placements), 2)
        self.assertEqual(first.background_sample_id, "0_1_2")
        self.assertTrue(
            all(placement.semantic_factor_scores for placement in first.placements)
        )
        self.assertGreater(first.local_luminance_auxiliary_seed, 0)
        self.assertGreater(first.observation_noise_seed, 0)
        for value in (
            first.local_luminance_selector_unit,
            first.local_luminance_magnitude_unit,
            first.local_luminance_gamma_unit,
        ):
            self.assertGreaterEqual(value, 0.0)
            self.assertLess(value, 1.0)

    def test_fixed_sampling_namespace_is_invariant_to_luminance_policy(self) -> None:
        enabled = load_config()
        enabled["synthesis"]["samples_per_background"] = 1
        enabled["synthesis"]["injected_asset_count"] = [1, 1]
        disabled = copy.deepcopy(enabled)
        disabled["harmonization"]["local_luminance_auxiliary"][
            "enabled"
        ] = False
        samples = (self._sample("20_1_1"),)
        assets = (self._asset("paste", "F", "0_1_9"),)
        sampling_fingerprint = "c" * 64
        enabled_recipe = RecipeSampler(
            samples,
            assets,
            dataset_fingerprint="a" * 64,
            sampling_fingerprint=sampling_fingerprint,
            config=enabled,
        ).sample(0, synthesis_mode_override="inject")
        disabled_recipe = RecipeSampler(
            samples,
            assets,
            dataset_fingerprint="b" * 64,
            sampling_fingerprint=sampling_fingerprint,
            config=disabled,
        ).sample(0, synthesis_mode_override="inject")
        self.assertNotEqual(
            enabled_recipe.synthetic_id, disabled_recipe.synthetic_id
        )
        self.assertEqual(enabled_recipe.recipe_seed, disabled_recipe.recipe_seed)
        self.assertEqual(enabled_recipe.placements, disabled_recipe.placements)
        self.assertEqual(enabled_recipe.observation, disabled_recipe.observation)
        self.assertEqual(
            enabled_recipe.observation_noise_seed,
            disabled_recipe.observation_noise_seed,
        )
        self.assertEqual(
            enabled_recipe.local_luminance_auxiliary_seed,
            disabled_recipe.local_luminance_auxiliary_seed,
        )
        self.assertEqual(
            enabled_recipe.local_luminance_selector_unit,
            disabled_recipe.local_luminance_selector_unit,
        )

    def test_no_injection_mode_has_no_placements(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        sampler = RecipeSampler(
            (self._sample("20_1_1"),),
            (self._asset("crack", "C", "-5_1_3"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        )
        recipe = sampler.sample(0, synthesis_mode_override="no_injection")
        self.assertEqual(recipe.synthesis_mode, "no_injection")
        self.assertEqual(recipe.placements, ())

    def test_same_local_id_in_a_different_dataset_is_not_self(self) -> None:
        config = load_config()
        config["synthesis"]["injected_asset_count"] = [1, 1]
        background = replace(
            self._sample("shared"), image_sha256="a" * 64
        )
        donor = replace(
            self._asset("foreign", "F", "shared"),
            source_dataset_fingerprint="d" * 64,
            source_image_sha256="b" * 64,
        )
        sampler = RecipeSampler(
            (background,),
            (donor,),
            dataset_fingerprint="e" * 64,
            background_dataset_fingerprint="c" * 64,
            config=config,
        )

        recipe = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(recipe.placements[0].donor_sample_id, "shared")

    def test_duplicate_rgb_is_hard_filtered_even_across_datasets(self) -> None:
        config = load_config()
        config["synthesis"]["injected_asset_count"] = [1, 1]
        source_hash = "a" * 64
        background = replace(
            self._sample("background"), image_sha256=source_hash
        )
        copied_donor = replace(
            self._asset("copy", "F", "different-local-id"),
            source_dataset_fingerprint="d" * 64,
            source_image_sha256=source_hash,
        )
        sampler = RecipeSampler(
            (background,),
            (copied_donor,),
            dataset_fingerprint="e" * 64,
            background_dataset_fingerprint="c" * 64,
            config=config,
        )

        with self.assertRaisesRegex(InputContractError, "non-self"):
            sampler.sample(0, synthesis_mode_override="inject")

    def test_self_only_factor_does_not_hide_an_eligible_factor(self) -> None:
        config = load_config()
        config["synthesis"]["injected_asset_count"] = [1, 1]
        source_hash = "a" * 64
        background = replace(
            self._sample("background"), image_sha256=source_hash
        )
        self_copy = replace(
            self._asset("self-copy", "C", "copied-id"),
            source_dataset_fingerprint="d" * 64,
            source_image_sha256=source_hash,
        )
        eligible = replace(
            self._asset("eligible", "F", "foreign"),
            source_dataset_fingerprint="d" * 64,
            source_image_sha256="b" * 64,
        )
        sampler = RecipeSampler(
            (background,),
            (self_copy, eligible),
            dataset_fingerprint="e" * 64,
            background_dataset_fingerprint="c" * 64,
            config=config,
        )

        recipe = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(recipe.placements[0].source_asset_id, None)
        self.assertEqual(recipe.placements[0].donor_sample_id, "foreign")


class AssetTensorStoreContractTests(unittest.TestCase):
    def test_duplicate_asset_ids_are_rejected(self) -> None:
        asset = RecipeTests._asset("duplicate", "F", "-5_1_3")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(InputContractError, "DUPLICATE_ASSET_ID"):
                AssetTensorStore(directory, (asset, asset), cache_items=1)

    def test_asset_path_must_stay_inside_bank_root(self) -> None:
        asset = replace(
            RecipeTests._asset("escape", "G", "-10_1_4"),
            path="../escape.npz",
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(InputContractError, "UNSAFE_ASSET_PATH"):
                AssetTensorStore(directory, (asset,), cache_items=1)

    def test_asset_sha256_must_be_lowercase_hex(self) -> None:
        asset = replace(
            RecipeTests._asset("bad-sha", "D", "-20_1_5"),
            sha256="not-a-sha256",
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(InputContractError, "INVALID_ASSET_SHA256"):
                AssetTensorStore(directory, (asset,), cache_items=1)


if __name__ == "__main__":
    unittest.main()
