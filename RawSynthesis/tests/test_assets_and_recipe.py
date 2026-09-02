from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.assets import (
    _compact_surface_transfer,
    _primary_only_semantic_planes,
    _resize_binary_conservative,
    _resize_float,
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
from eafd_raw_synthesis.utils import stable_digest

from helpers import write_complete_sample


class AssetExtractionTests(unittest.TestCase):
    @staticmethod
    def _surface_transfer_fixture() -> dict[str, np.ndarray]:
        size = 64
        yy, xx = np.indices((size, size))
        donor = np.stack(
            (xx * 3, yy * 3, (xx + yy) * 2), axis=-1
        ).astype(np.uint8)
        healthy = np.stack(
            ((63 - xx) * 3, (63 - yy) * 3, (xx + 2 * yy) % 256),
            axis=-1,
        ).astype(np.uint8)
        luminance = ((xx + 2 * yy) / 256.0).astype(np.float16)
        chroma = np.stack(
            (
                xx / 128.0,
                yy / 128.0,
                (xx + yy) / 256.0,
            ),
            axis=-1,
        ).astype(np.float16)
        semantic = np.zeros((4, size, size), dtype=np.uint8)
        semantic[1, 20:28, 20:29] = 1  # F
        semantic[2, 30:36, 32:38] = 1  # G
        semantic[3, 22:25, 22:26] = 1  # D, structurally contained by F
        return {
            "donor_rgb": donor,
            "healthy_rgb": healthy,
            "relative_log_luminance": luminance,
            "relative_log_chroma": chroma,
            # Deliberately nonzero outside semantics. Compaction must trim it.
            "soft_alpha": np.ones((size, size), dtype=np.float16),
            "semantic_masks": semantic,
            "content_box_xyxy": np.asarray([4, 4, 60, 60], dtype=np.int32),
        }

    def test_surface_compaction_uses_one_bounded_transform_for_f_g_and_d(
        self,
    ) -> None:
        source = self._surface_transfer_fixture()
        policy = {
            "policy_id": "semantic_union_tight_crop_max2x_v1",
            "safety_border_pixels": 4,
            "maximum_zoom": 2.0,
        }

        results = {
            factor: _compact_surface_transfer(
                source,
                primary_factor=factor,
                policy=policy,
            )
            for factor in ("F", "G", "D")
        }
        reference, crop, zoom, applied = results["F"]

        self.assertEqual(crop, (13, 12, 45, 44))
        self.assertLessEqual(zoom, 2.0)
        self.assertEqual(zoom, 2.0)
        self.assertTrue(applied)
        for factor, (arrays, factor_crop, factor_zoom, factor_applied) in (
            results.items()
        ):
            with self.subTest(primary_factor=factor):
                self.assertEqual(factor_crop, crop)
                self.assertEqual(factor_zoom, zoom)
                self.assertTrue(factor_applied)
                for key in arrays:
                    np.testing.assert_array_equal(arrays[key], reference[key])

        x0, y0, x1, y1 = crop
        size = source["semantic_masks"].shape[-1]
        for key in ("donor_rgb", "healthy_rgb"):
            expected = np.asarray(
                Image.fromarray(source[key][y0:y1, x0:x1], mode="RGB").resize(
                    (size, size), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            np.testing.assert_array_equal(reference[key], expected)
        for key in ("relative_log_luminance", "soft_alpha"):
            expected = _resize_float(
                source[key][y0:y1, x0:x1], (size, size)
            ).astype(source[key].dtype)
            if key == "soft_alpha":
                expected *= np.any(reference["semantic_masks"] > 0, axis=0)
            np.testing.assert_array_equal(reference[key], expected)
        expected_chroma = _resize_float(
            source["relative_log_chroma"][y0:y1, x0:x1],
            (size, size),
        ).astype(source["relative_log_chroma"].dtype)
        np.testing.assert_array_equal(
            reference["relative_log_chroma"], expected_chroma
        )
        expected_semantic = np.zeros_like(source["semantic_masks"])
        for index in range(expected_semantic.shape[0]):
            expected_semantic[index] = _resize_binary_conservative(
                source["semantic_masks"][index, y0:y1, x0:x1],
                (size, size),
            ).astype(np.uint8)
        np.testing.assert_array_equal(
            reference["semantic_masks"], expected_semantic
        )

        semantic = reference["semantic_masks"] > 0
        union = np.any(semantic, axis=0)
        self.assertFalse(semantic[0].any())
        for index in (1, 2, 3):
            self.assertTrue(semantic[index].any())
        self.assertTrue(np.all(semantic[3] <= semantic[1]))
        self.assertGreater(int(np.count_nonzero(union)), 0)
        self.assertFalse(np.any(reference["soft_alpha"][~union]))
        np.testing.assert_array_equal(
            reference["content_box_xyxy"],
            np.asarray([0, 0, size, size], dtype=np.int32),
        )

    def test_c_transfer_is_byte_identical_identity(self) -> None:
        source = self._surface_transfer_fixture()
        before = {key: value.copy() for key, value in source.items()}

        arrays, crop, zoom, applied = _compact_surface_transfer(
            source,
            primary_factor="C",
            policy={
                "policy_id": "semantic_union_tight_crop_max2x_v1",
                "safety_border_pixels": 4,
                "maximum_zoom": 2.0,
            },
        )

        self.assertIs(arrays, source)
        self.assertEqual(crop, (0, 0, 64, 64))
        self.assertEqual(zoom, 1.0)
        self.assertFalse(applied)
        self.assertEqual(set(arrays), set(before))
        for key in arrays:
            with self.subTest(key=key):
                self.assertEqual(arrays[key].dtype, before[key].dtype)
                self.assertEqual(arrays[key].shape, before[key].shape)
                self.assertEqual(arrays[key].tobytes(), before[key].tobytes())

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

            self.assertEqual(bank["schema_version"], "eafd.factor_asset_bank.v6")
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

    def test_asset_bank_build_rejects_nonempty_output_without_modifying_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            config = load_config()
            config["assets"]["normalized_size"] = 64
            manifest = index_raw_folder(root, config=config)
            destination = root / "bank"
            destination.mkdir()
            sentinel = destination / "existing.txt"
            sentinel.write_bytes(b"preserve me")

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_BANK_OUTPUT_NOT_EMPTY",
            ):
                build_asset_bank(
                    manifest,
                    output_root=destination,
                    config=config,
                )

            self.assertEqual(sentinel.read_bytes(), b"preserve me")
            self.assertEqual(
                sorted(path.name for path in destination.iterdir()),
                ["existing.txt"],
            )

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
            placement_count=3,
            surface_roi_sizes=(384, 512),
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
                "placement_count": 3,
                "surface_roi_sizes": [384, 512],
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
        source_bbox_xyxy: tuple[int, int, int, int] = (0, 0, 20, 20),
        source_specimen_area_fraction: float = 0.01,
        normalized_primary_fraction: float = 0.25,
        normalized_frame_run_fraction: float = 0.0,
        sampling_weight: float = 0.8,
        source_dataset_fingerprint: str | None = None,
    ) -> AssetRecord:
        semantics = semantic_factors or (
            ("F", "D") if factor == "D" else (factor,)
        )
        normalized_count = max(
            1,
            int(round(normalized_primary_fraction * 64 * 64)),
        )
        transfer_applied = factor != "C"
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
            source_specimen_area_fraction=source_specimen_area_fraction,
            semantic_pixel_counts={
                semantic: semantic_pixel_count for semantic in semantics
            },
            overlap_fractions={semantic: 1.0 for semantic in semantics},
            normalized_primary_support_fraction=(
                normalized_count / float(64 * 64)
            ),
            normalized_semantic_pixel_counts={
                semantic: normalized_count for semantic in semantics
            },
            normalized_semantic_union_pixel_count=normalized_count,
            primary_normalized_frame_maximum_run_fraction=(
                normalized_frame_run_fraction
            ),
            transfer_crop_xyxy=(0, 0, 64, 64),
            transfer_zoom_factor=1.0,
            surface_transfer_applied=transfer_applied,
            transfer_geometry_policy_id=(
                "semantic_union_tight_crop_max2x_v1"
                if transfer_applied
                else "identity_C_unmodified_v1"
            ),
            transfer_geometry_sha256="f" * 64,
            source_dataset_fingerprint=source_dataset_fingerprint,
        )

    @staticmethod
    def _force_surface_profile(
        config: dict,
        factor: str,
        *,
        count: int = 1,
        minimum_total_roi_area_fraction: float = 0.20,
    ) -> None:
        """Make a small surface-only fixture explicit under the v6 contract."""

        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        retention["surface_factor_probabilities"] = {
            candidate: float(candidate == factor)
            for candidate in ("F", "G", "D")
        }
        retention["asset_count_by_profile"]["SURFACE_ONLY"] = [count, count]
        retention[
            "surface_target_minimum_total_roi_area_fraction_by_factor"
        ][factor] = minimum_total_roi_area_fraction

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
        config["synthesis"]["composite_asset_probability"] = 0.0
        self._force_surface_profile(config, "F")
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
        config["synthesis"]["retention_targets"]["asset_count_by_profile"][
            "C_ONLY"
        ] = [1, 1]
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

    def test_c_only_uses_base_center_range_without_specimen_provider(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["center_fraction"] = [0.80, 0.90]
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 1.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 0.0,
        }
        retention["asset_count_by_profile"]["C_ONLY"] = [1, 1]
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

    def test_surface_selection_excludes_specimen_scale_donor_components(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 64
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        retention["surface_factor_probabilities"] = {
            "F": 1.0,
            "G": 0.0,
            "D": 0.0,
        }
        retention["asset_count_by_profile"]["SURFACE_ONLY"] = [1, 1]
        retention[
            "surface_target_minimum_total_roi_area_fraction_by_factor"
        ]["F"] = 0.20
        validate_config(config)
        local = self._asset(
            "local-f",
            "F",
            "local-donor",
            source_bbox_xyxy=(8, 8, 40, 40),
            source_specimen_area_fraction=0.10,
            sampling_weight=0.01,
        )
        global_by_area = self._asset(
            "global-area-f",
            "F",
            "global-area-donor",
            source_bbox_xyxy=(8, 8, 40, 40),
            source_specimen_area_fraction=0.90,
            sampling_weight=1000.0,
        )
        global_by_span = self._asset(
            "global-span-f",
            "F",
            "global-span-donor",
            source_bbox_xyxy=(0, 8, 56, 40),
            source_specimen_area_fraction=0.10,
            sampling_weight=1000.0,
        )
        dense_closed_patch = self._asset(
            "dense-closed-f",
            "F",
            "dense-closed-donor",
            semantic_pixel_count=80,
            source_bbox_xyxy=(8, 8, 24, 24),
            source_specimen_area_fraction=0.01,
            sampling_weight=1000.0,
        )
        sampler = RecipeSampler(
            (self._sample("background"),),
            (local, global_by_area, global_by_span, dense_closed_patch),
            dataset_fingerprint="abcdef123456",
            config=config,
        )

        recipes = [
            sampler.sample(index, synthesis_mode_override="inject")
            for index in range(64)
        ]

        self.assertEqual(
            {
                placement.asset_id
                for recipe in recipes
                for placement in recipe.placements
            },
            {"local-f"},
        )
        summary = sampler.surface_asset_geometry_summary
        self.assertEqual(
            summary["policy_id"],
            "source_local_surface_component_after_tight_crop_v2",
        )
        self.assertEqual(
            summary["by_factor"]["F"]["eligible_primary_asset_count"], 1
        )
        self.assertEqual(
            summary["by_factor"]["F"]["rejected_primary_asset_count"], 3
        )
        self.assertEqual(
            summary["by_factor"]["F"]["rejection_count_by_reason"],
            {
                "normalized_primary_support": 0,
                "source_specimen_area": 1,
                "source_dimension_span": 1,
                "semantic_bbox_density": 1,
                "content_edge_run": 0,
            },
        )

    def test_surface_locality_filter_does_not_apply_to_c(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        retention = config["synthesis"]["retention_targets"]
        retention["profile_probabilities"] = {
            "C_ONLY": 1.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 0.0,
        }
        retention["asset_count_by_profile"]["C_ONLY"] = [1, 1]
        global_c = self._asset(
            "global-c",
            "C",
            "c-donor",
            source_bbox_xyxy=(0, 0, 64, 64),
            source_specimen_area_fraction=0.90,
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            (global_c,),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.placements[0].asset_id, "global-c")

    def test_surface_target_scale_plan_uses_configured_bucket(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["roi_buckets"] = [128, 256, 512]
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
        retention["asset_count_by_profile"]["SURFACE_ONLY"] = [1, 1]
        retention["surface_target_scale_fractions"] = [0.125, 0.25, 0.50]
        retention["surface_target_scale_probabilities"] = [0.0, 0.0, 1.0]
        retention[
            "surface_target_minimum_total_roi_area_fraction_by_factor"
        ]["G"] = 0.25
        validate_config(config)

        recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("g-factor", "G", "g-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.surface_roi_sizes, (512,))
        self.assertEqual(recipe.placements[0].roi_size, 512)

    def test_c_with_surface_uses_factor_only_c_and_same_source_surface(self) -> None:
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
        retention["asset_count_by_profile"]["C_WITH_SURFACE"] = [4, 4]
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
        self.assertEqual(recipe.placements[0].asset_id, "c-factor")
        self.assertEqual(recipe.placements[0].target_factor, "C")
        self.assertEqual(recipe.placements[0].semantic_factors, ("C",))
        self.assertEqual(recipe.placements[1].asset_id, "g-same-source")
        self.assertEqual(
            recipe.placements[1].donor_sample_id,
            recipe.placements[0].donor_sample_id,
        )
        self.assertEqual(
            tuple(value.roi_size for value in recipe.placements[1:]),
            recipe.retention_target.surface_roi_sizes,
        )
        for placement in recipe.placements[1:]:
            self.assertEqual(placement.target_factor, "G")
            self.assertGreaterEqual(placement.center_x_fraction, 0.18)
            self.assertLessEqual(placement.center_x_fraction, 0.82)
            self.assertGreaterEqual(placement.center_y_fraction, 0.18)
            self.assertLessEqual(placement.center_y_fraction, 0.82)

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
        retention["asset_count_by_profile"]["SURFACE_ONLY"] = [4, 4]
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
        config["synthesis"]["retention_targets"]["asset_count_by_profile"][
            "C_ONLY"
        ] = [1, 1]
        # A factor with fewer distinct eligible assets than the configured
        # placement count is unavailable and must not be selected only to fail
        # later during composition.
        cardinality_recipe = RecipeSampler(
            (self._sample("background"),),
            (
                self._asset("cardinality-c", "C", "c-donor"),
                self._asset("cardinality-d", "D", "d-donor"),
            ),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")
        self.assertEqual(cardinality_recipe.retention_target.profile, "C_ONLY")

        c_recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("c", "C", "c-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")
        self.assertEqual(c_recipe.retention_target.profile, "C_ONLY")

        self._force_surface_profile(config, "D")
        d_recipe = RecipeSampler(
            (self._sample("background"),),
            (self._asset("d", "D", "d-donor"),),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")
        self.assertEqual(d_recipe.retention_target.surface_factor, "D")
        self.assertEqual(d_recipe.retention_target.required_factors, ("D",))
        self.assertEqual(d_recipe.placements[0].semantic_factors, ("F", "D"))

    def test_surface_weight_uses_postcompact_normalized_semantic_density(
        self,
    ) -> None:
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
            normalized_primary_fraction=0.01,
        )
        dense = self._asset(
            "dense",
            "G",
            "dense-donor",
            semantic_pixel_count=100,
            source_bbox_xyxy=(0, 0, 10, 10),
            normalized_primary_fraction=1.0,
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
        self.assertAlmostEqual(
            sampler._semantic_density(sparse, "G"),
            sparse.normalized_primary_support_fraction,
        )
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
            config["synthesis"]["composite_asset_probability"] = probability
            self._force_surface_profile(config, "G")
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
        config["synthesis"]["composite_asset_probability"] = 0.0
        self._force_surface_profile(config, "D")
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
        config["synthesis"]["composite_asset_probability"] = 1.0
        self._force_surface_profile(config, "F")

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
        self._force_surface_profile(config, "G", count=2)
        samples = (self._sample("20_1_1"), self._sample("0_1_2"))
        assets = (
            self._asset("crack", "C", "-5_1_3"),
            self._asset("paste", "F", "0_1_9"),
            self._asset("powder", "G", "-10_1_4"),
            self._asset("powder-2", "G", "-10_1_5"),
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
        self._force_surface_profile(enabled, "F")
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
        self._force_surface_profile(config, "F")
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
        self._force_surface_profile(config, "F")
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
        self._force_surface_profile(config, "F")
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
    @staticmethod
    def _write_valid_surface_asset(root: Path) -> AssetRecord:
        asset_path = root / "surface.npz"
        semantic = np.zeros((4, 8, 8), dtype=np.uint8)
        semantic[1, 2:6, 2:6] = 1
        union = np.any(semantic > 0, axis=0)
        np.savez_compressed(
            asset_path,
            relative_log_luminance=np.zeros((8, 8), dtype=np.float16),
            relative_log_chroma=np.zeros((8, 8, 3), dtype=np.float16),
            soft_alpha=union.astype(np.float16),
            semantic_masks=semantic,
        )
        crop = (0, 0, 8, 8)
        zoom = 1.0
        policy_id = "semantic_union_tight_crop_max2x_v1"
        geometry_sha256 = stable_digest(
            {
                "policy_id": policy_id,
                "crop_xyxy": list(crop),
                "zoom_factor": zoom,
                "normalized_semantic_geometry_sha256": hashlib.sha256(
                    np.ascontiguousarray(semantic, dtype=np.uint8).tobytes()
                ).hexdigest(),
            }
        )
        return replace(
            RecipeTests._asset("surface", "F", "donor"),
            path=asset_path.name,
            sha256=hashlib.sha256(asset_path.read_bytes()).hexdigest(),
            normalized_size=8,
            normalized_primary_support_fraction=16 / 64,
            normalized_semantic_pixel_counts={"F": 16},
            normalized_semantic_union_pixel_count=16,
            primary_normalized_frame_maximum_run_fraction=0.0,
            transfer_crop_xyxy=crop,
            transfer_zoom_factor=zoom,
            surface_transfer_applied=True,
            transfer_geometry_policy_id=policy_id,
            transfer_geometry_sha256=geometry_sha256,
        )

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

    def test_loader_rejects_tampered_normalized_semantic_count_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            # Sanity-check that the fixture itself reaches and passes every
            # persisted v6 tensor/metadata cross-check.
            AssetTensorStore(root, (valid,), cache_items=1).get(valid.asset_id)
            tampered = replace(
                valid,
                normalized_semantic_pixel_counts={"F": 15},
            )

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_NORMALIZED_SEMANTIC_COUNT_MISMATCH",
            ):
                AssetTensorStore(root, (tampered,), cache_items=1).get(
                    tampered.asset_id
                )

    def test_loader_rejects_tampered_transfer_geometry_hash_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            tampered = replace(valid, transfer_geometry_sha256="0" * 64)

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_TRANSFER_GEOMETRY_HASH_MISMATCH",
            ):
                AssetTensorStore(root, (tampered,), cache_items=1).get(
                    tampered.asset_id
                )


if __name__ == "__main__":
    unittest.main()
