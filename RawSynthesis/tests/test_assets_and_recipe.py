from __future__ import annotations

import copy
import cv2
import hashlib
import tempfile
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from eafd_raw_synthesis.assets import (
    _compact_surface_transfer,
    _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction,
    _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction,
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
from eafd_raw_synthesis.surface_geometry import (
    binary_surface_primitive_metrics,
    binary_surface_shape_metrics,
)
from eafd_raw_synthesis.utils import sha256_file, stable_digest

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
        semantic_union = np.any(reference["semantic_masks"] > 0, axis=0)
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
            expected *= semantic_union
            np.testing.assert_array_equal(reference[key], expected)
        expected_chroma = _resize_float(
            source["relative_log_chroma"][y0:y1, x0:x1],
            (size, size),
        ).astype(source["relative_log_chroma"].dtype)
        expected_chroma *= semantic_union[:, :, None]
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

    def test_semantic_union_boundary_run_detects_internal_block_edges(self) -> None:
        block = np.zeros((64, 64), dtype=bool)
        block[16:48, 16:48] = True
        irregular = np.zeros((64, 64), dtype=bool)
        for index in range(12, 52):
            irregular[index, index] = True
            irregular[index, index + 1] = True

        self.assertEqual(
            _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                block
            ),
            0.5,
        )
        self.assertEqual(
            _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                irregular
            ),
            2.0 / 64.0,
        )

    def test_rotation_invariant_boundary_metric_detects_diagonal_ribbon(self) -> None:
        diagonal = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(diagonal, (8, 56), (56, 8), color=1, thickness=5)
        axis_aligned = (
            _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                diagonal
            )
        )
        straight = (
            _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                diagonal
            )
        )

        self.assertLess(axis_aligned, 0.11)
        self.assertGreater(straight, 0.70)
        self.assertEqual(
            straight,
            _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                np.rot90(diagonal)
            ),
        )

    def test_surface_shape_metrics_are_empty_safe_and_rotation_invariant(
        self,
    ) -> None:
        blank = np.zeros((64, 64), dtype=bool)
        self.assertEqual(
            binary_surface_shape_metrics(blank)["component_count"],
            0,
        )

        one_pixel = np.zeros((3, 3), dtype=bool)
        one_pixel[1, 1] = True
        self.assertEqual(
            binary_surface_shape_metrics(one_pixel)[
                "largest_component_mean_interior_thickness_pixels"
            ],
            2.0,
        )

        ribbon = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(ribbon, (8, 48), (52, 18), color=1, thickness=3)
        original = binary_surface_shape_metrics(ribbon)
        rotated = binary_surface_shape_metrics(np.rot90(ribbon))
        self.assertGreater(original["largest_component_compactness"], 0.0)
        self.assertGreater(
            original[
                "largest_component_feret_over_mean_interior_thickness"
            ],
            0.0,
        )
        self.assertAlmostEqual(
            original["largest_component_feret_diameter_pixels"],
            rotated["largest_component_feret_diameter_pixels"],
            places=12,
        )
        self.assertAlmostEqual(
            original[
                "largest_component_feret_over_mean_interior_thickness"
            ],
            rotated[
                "largest_component_feret_over_mean_interior_thickness"
            ],
            places=12,
        )

    def test_surface_primitive_metrics_are_rotation_invariant(self) -> None:
        capsule = np.zeros((64, 64), dtype=np.uint8)
        cv2.ellipse(
            capsule,
            center=(32, 32),
            axes=(22, 7),
            angle=25.0,
            startAngle=0.0,
            endAngle=360.0,
            color=1,
            thickness=-1,
        )

        original = binary_surface_primitive_metrics(capsule)
        rotated = binary_surface_primitive_metrics(np.rot90(capsule))

        self.assertGreater(original["oriented_aspect_ratio"], 2.0)
        self.assertGreater(original["solidity"], 0.90)
        self.assertGreater(original["convexity"], 0.90)
        for key in original:
            self.assertAlmostEqual(original[key], rotated[key], delta=1e-6)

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

            self.assertEqual(bank["schema_version"], "eafd.factor_asset_bank.v12")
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

    def test_surface_aliases_share_one_coherent_atlas(self) -> None:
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

            records = bank["assets"]
            self.assertEqual(len(records), 2)
            self.assertEqual(
                {record["primary_factor"] for record in records}, {"F", "G"}
            )
            self.assertEqual(
                {record["asset_kind"] for record in records}, {"surface_atlas"}
            )
            self.assertEqual(
                {tuple(record["semantic_factors"]) for record in records},
                {("F", "G")},
            )
            self.assertEqual({record["path"] for record in records}, {
                records[0]["path"]
            })
            self.assertEqual({record["sha256"] for record in records}, {
                records[0]["sha256"]
            })
            with np.load(root / "bank" / records[0]["path"]) as arrays:
                semantic = arrays["semantic_masks"]
                self.assertEqual(semantic.shape, (4, 64, 64))
                self.assertGreater(int(semantic[1].sum()), 0)
                self.assertGreater(int(semantic[2].sum()), 0)
                self.assertEqual(int(semantic[[0, 3]].sum()), 0)
                self.assertIn("specimen_roi", arrays)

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
                    record["asset_kind"] == "surface_atlas"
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

    def test_primary_d_atlas_preserves_structural_f_companion(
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
            self.assertEqual(len(d_records), 1)
            atlas = d_records[0]
            self.assertEqual(atlas["asset_kind"], "surface_atlas")
            self.assertEqual(atlas["semantic_factors"], ["F", "D"])
            with np.load(root / "bank" / atlas["path"]) as arrays:
                f_plane = arrays["semantic_masks"][1] > 0
                d_plane = arrays["semantic_masks"][3] > 0
                self.assertTrue(np.all(d_plane <= f_plane))
                self.assertGreater(int(f_plane.sum()), int(d_plane.sum()))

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
        normalized_boundary_run_fraction: float = 0.0,
        normalized_straight_boundary_fraction: float = 0.0,
        normalized_robust_straight_boundary_fraction: float = 0.0,
        normalized_oriented_aspect_ratio: float = 1.0,
        normalized_solidity: float = 0.0,
        normalized_convexity: float = 0.0,
        normalized_maximum_defect_depth_over_feret: float = 0.0,
        normalized_union_compactness: float = 0.0,
        normalized_union_feret_over_thickness: float = 0.0,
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
            normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                normalized_boundary_run_fraction
            ),
            normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                normalized_straight_boundary_fraction
            ),
            normalized_semantic_union_robust_straight_boundary_fraction=(
                normalized_robust_straight_boundary_fraction
            ),
            normalized_semantic_union_oriented_aspect_ratio=(
                normalized_oriented_aspect_ratio
            ),
            normalized_semantic_union_solidity=normalized_solidity,
            normalized_semantic_union_convexity=normalized_convexity,
            normalized_semantic_union_maximum_convexity_defect_depth_over_feret=(
                normalized_maximum_defect_depth_over_feret
            ),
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
            normalized_semantic_union_compactness=(
                normalized_union_compactness
            ),
            normalized_semantic_union_feret_over_mean_interior_thickness=(
                normalized_union_feret_over_thickness
            ),
            source_dataset_fingerprint=source_dataset_fingerprint,
        )

    @classmethod
    def _atlas(
        cls,
        asset_id: str,
        primary_factor: str,
        donor: str,
        *,
        include_c: bool = False,
        semantic_factors: tuple[str, ...] | None = None,
        sampling_weight: float = 0.8,
        source_dataset_fingerprint: str | None = None,
    ) -> AssetRecord:
        semantics = semantic_factors or (
            (("C", "F", "G", "D") if include_c else ("F", "G", "D"))
        )
        return replace(
            cls._asset(
                asset_id,
                primary_factor,
                donor,
                asset_kind="surface_atlas",
                semantic_factors=semantics,
                sampling_weight=sampling_weight,
                source_bbox_xyxy=(0, 0, 64, 64),
                source_specimen_area_fraction=1.0,
                source_dataset_fingerprint=source_dataset_fingerprint,
            ),
            surface_transfer_applied=False,
            transfer_geometry_policy_id="whole_specimen_surface_atlas_v1",
        )

    @staticmethod
    def _force_surface_profile(
        config: dict,
        factor: str,
        *,
        count: int = 1,
        minimum_total_roi_area_fraction: float = 0.20,
    ) -> None:
        """Make a small surface-only fixture explicit under the v9 contract."""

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
        if count != 1:
            raise AssertionError("surface_atlas profiles require exactly one asset")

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
        c_assets = tuple(
            self._asset(f"c-{index}", "C", f"c-donor-{index}")
            for index in range(4)
        )
        surface_assets = tuple(
            self._atlas(
                f"{factor.lower()}-{kind}-{index}",
                factor,
                f"{kind}-donor-{index}",
                include_c=(kind == "with-c"),
            )
            for factor in ("F", "G", "D")
            for kind in ("with-c", "without-c")
            for index in range(2)
        )
        assets = c_assets + surface_assets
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
                == recipe.placements[0].semantic_factors
                for recipe in recipes
                if recipe.retention_target.profile == "C_WITH_SURFACE"
            )
        )
        self.assertTrue(
            all(
                len(recipe.placements) == 1
                and recipe.placements[0].asset_kind == "surface_atlas"
                for recipe in recipes
                if recipe.retention_target.profile != "C_ONLY"
            )
        )

    def test_retry_only_resamples_composition(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 2
        config["synthesis"]["composite_asset_probability"] = 0.0
        self._force_surface_profile(config, "F")
        sampler = RecipeSampler(
            (self._sample("background"),),
            (self._atlas("atlas", "F", "donor"),),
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
        self.assertTrue(
            all(
                0.75 <= placement.residual_strength <= 1.25
                for placement in first.placements
            )
        )
        self.assertTrue(
            any(
                placement.residual_strength < 1.15
                for placement in first.placements
            )
        )
        self.assertTrue(
            all(
                1.15 <= placement.residual_strength <= 1.25
                for placement in retry.placements
            )
        )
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
        config["synthesis"]["retention_targets"][
            "profile_probabilities"
        ] = {"C_ONLY": 1.0, "C_WITH_SURFACE": 0.0, "SURFACE_ONLY": 0.0}
        assets = (
            self._asset("c-factor-1", "C", "c-base-1"),
            self._asset("c-factor-2", "C", "c-base-2"),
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
        self.assertIn(len(recipe.placements), (1, 2))
        self.assertTrue(
            all(placement.asset_kind == "factor_patch" for placement in recipe.placements)
        )
        self.assertTrue(
            all(placement.target_factor == "C" for placement in recipe.placements)
        )

    def test_c_only_uses_one_feasible_asset_after_self_exclusion(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["retention_targets"][
            "profile_probabilities"
        ] = {"C_ONLY": 1.0, "C_WITH_SURFACE": 0.0, "SURFACE_ONLY": 0.0}
        dataset_fingerprint = "abcdef123456"
        assets = (
            self._asset(
                "c-self",
                "C",
                "background",
                source_dataset_fingerprint=dataset_fingerprint,
            ),
            self._asset(
                "c-eligible",
                "C",
                "other-donor",
                source_dataset_fingerprint=dataset_fingerprint,
            ),
        )

        recipe = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint=dataset_fingerprint,
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_ONLY")
        self.assertEqual(recipe.retention_target.placement_count, 1)
        self.assertEqual(len(recipe.placements), 1)
        self.assertEqual(recipe.placements[0].asset_id, "c-eligible")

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
        validate_config(config)

        recipe = RecipeSampler(
            (self._sample("background"),),
            (
                self._asset("c-factor-1", "C", "c-donor-1"),
                self._asset("c-factor-2", "C", "c-donor-2"),
            ),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_ONLY")
        for placement in recipe.placements:
            self.assertGreaterEqual(placement.center_x_fraction, 0.80)
            self.assertLessEqual(placement.center_x_fraction, 0.90)

    def test_surface_atlas_uses_recipient_center_and_covering_diameter_bucket(
        self,
    ) -> None:
        config = load_config()
        self._force_surface_profile(config, "F")
        roi = np.zeros((1024, 1024), dtype=bool)
        roi[200:850, 100:900] = True
        atlas = self._atlas("atlas-f", "F", "atlas-donor")
        ignored_local_patch = self._asset(
            "local-f", "F", "local-donor", sampling_weight=1000.0
        )
        recipe = RecipeSampler(
            (self._sample("background"),),
            (atlas, ignored_local_patch),
            dataset_fingerprint="abcdef123456",
            config=config,
            specimen_roi_provider=lambda _sample_id: roi,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(len(recipe.placements), 1)
        placement = recipe.placements[0]
        self.assertEqual(placement.asset_id, "atlas-f")
        self.assertEqual(placement.asset_kind, "surface_atlas")
        self.assertEqual(placement.roi_size, 1024)
        self.assertAlmostEqual(placement.center_x_fraction, 499.5 / 1023.0)
        self.assertAlmostEqual(placement.center_y_fraction, 524.5 / 1023.0)
        self.assertEqual(recipe.surface_periphery_slot_count, 0)
        self.assertFalse(recipe.c_surface_spatial_coupling_applied)

    def test_c_with_surface_uses_one_c_bearing_coherent_atlas(self) -> None:
        config = load_config()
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
        assets = (
            self._asset("local-c-1", "C", "c-donor-1"),
            self._asset("local-c-2", "C", "c-donor-2"),
            self._atlas("atlas-with-c", "G", "coherent", include_c=True),
            self._atlas("atlas-without-c", "G", "surface-only"),
        )
        recipe = RecipeSampler(
            (self._sample("background"),),
            assets,
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "C_WITH_SURFACE")
        self.assertEqual(
            recipe.retention_target.required_factors,
            ("C", "F", "G", "D"),
        )
        self.assertEqual(recipe.retention_target.forbidden_factors, ())
        self.assertEqual(len(recipe.placements), 1)
        placement = recipe.placements[0]
        self.assertEqual(placement.asset_id, "atlas-with-c")
        self.assertEqual(placement.target_factor, "G")
        self.assertEqual(placement.semantic_factors, ("C", "F", "G", "D"))

    def test_surface_only_excludes_c_bearing_atlas(self) -> None:
        config = load_config()
        self._force_surface_profile(config, "G")
        recipe = RecipeSampler(
            (self._sample("background"),),
            (
                self._atlas("atlas-with-c", "G", "with-c", include_c=True),
                self._atlas("atlas-without-c", "G", "without-c"),
            ),
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.profile, "SURFACE_ONLY")
        self.assertEqual(recipe.retention_target.forbidden_factors, ("C",))
        self.assertEqual(len(recipe.placements), 1)
        self.assertEqual(recipe.placements[0].asset_id, "atlas-without-c")
        self.assertNotIn("C", recipe.placements[0].semantic_factors)

    def test_surface_target_selects_only_matching_primary_alias(self) -> None:
        config = load_config()
        self._force_surface_profile(config, "D")
        aliases = tuple(
            replace(
                self._atlas(
                    f"atlas-{factor.lower()}",
                    factor,
                    "same-donor",
                ),
                path="assets/shared-atlas.npz",
                sha256="b" * 64,
            )
            for factor in ("F", "G", "D")
        )
        recipe = RecipeSampler(
            (self._sample("background"),),
            aliases,
            dataset_fingerprint="abcdef123456",
            config=config,
        ).sample(0, synthesis_mode_override="inject")

        self.assertEqual(recipe.retention_target.surface_factor, "D")
        self.assertEqual(len(recipe.placements), 1)
        self.assertEqual(recipe.placements[0].asset_id, "atlas-d")
        self.assertEqual(recipe.placements[0].target_factor, "D")
        self.assertEqual(recipe.placements[0].semantic_factors, ("F", "G", "D"))

    def test_inject_mode_is_factor_agnostic_and_deterministic(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 2
        self._force_surface_profile(config, "G")
        samples = (self._sample("20_1_1"), self._sample("0_1_2"))
        assets = (
            self._asset("crack", "C", "-5_1_3"),
            self._atlas("powder", "G", "-10_1_4"),
            self._atlas("powder-2", "G", "-10_1_5"),
        )
        sampler = RecipeSampler(
            samples, assets, dataset_fingerprint="abcdef123456", config=config
        )
        first = sampler.sample(0, synthesis_mode_override="inject")
        second = sampler.sample(0, synthesis_mode_override="inject")
        self.assertEqual(first, second)
        self.assertEqual(len(first.placements), 1)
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
        assets = (self._atlas("paste", "F", "0_1_9"),)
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
            self._atlas("foreign", "F", "shared"),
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
            self._atlas("copy", "F", "different-local-id"),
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
            self._atlas("eligible", "F", "foreign"),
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
        shape = binary_surface_shape_metrics(union)
        primitive = binary_surface_primitive_metrics(union)
        return replace(
            RecipeTests._asset("surface", "F", "donor"),
            path=asset_path.name,
            sha256=hashlib.sha256(asset_path.read_bytes()).hexdigest(),
            normalized_size=8,
            normalized_primary_support_fraction=16 / 64,
            normalized_semantic_pixel_counts={"F": 16},
            normalized_semantic_union_pixel_count=16,
            normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                0.5
            ),
            normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                    union
                )
            ),
            normalized_semantic_union_compactness=shape[
                "largest_component_compactness"
            ],
            normalized_semantic_union_feret_over_mean_interior_thickness=shape[
                "largest_component_feret_over_mean_interior_thickness"
            ],
            normalized_semantic_union_robust_straight_boundary_fraction=primitive[
                "robust_straight_boundary_fraction"
            ],
            normalized_semantic_union_oriented_aspect_ratio=primitive[
                "oriented_aspect_ratio"
            ],
            normalized_semantic_union_solidity=primitive["solidity"],
            normalized_semantic_union_convexity=primitive["convexity"],
            normalized_semantic_union_maximum_convexity_defect_depth_over_feret=primitive[
                "maximum_convexity_defect_depth_over_feret"
            ],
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

    def test_aliases_share_one_physical_cache_entry_and_hash_check(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            alias = replace(valid, asset_id="surface-alias")
            store = AssetTensorStore(root, (valid, alias), cache_items=1)

            with mock.patch(
                "eafd_raw_synthesis.compositor.sha256_file",
                wraps=sha256_file,
            ) as digest:
                first = store.get(valid.asset_id)
                second = store.get(alias.asset_id)

            self.assertEqual(digest.call_count, 1)
            self.assertEqual(len(store.cache), 1)
            self.assertEqual(
                store.physical_keys[valid.asset_id],
                store.physical_keys[alias.asset_id],
            )
            self.assertTrue(
                all(left is right for left, right in zip(first, second))
            )

    def test_cached_physical_asset_still_validates_each_alias_record(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            tampered_alias = replace(
                valid,
                asset_id="surface-tampered-alias",
                normalized_semantic_pixel_counts={"F": 15},
            )
            store = AssetTensorStore(
                root,
                (valid, tampered_alias),
                cache_items=1,
            )

            with mock.patch(
                "eafd_raw_synthesis.compositor.sha256_file",
                wraps=sha256_file,
            ) as digest:
                store.get(valid.asset_id)
                with self.assertRaisesRegex(
                    InputContractError,
                    "ASSET_NORMALIZED_SEMANTIC_COUNT_MISMATCH",
                ):
                    store.get(tampered_alias.asset_id)

            self.assertEqual(digest.call_count, 1)
            self.assertEqual(len(store.cache), 1)
            self.assertNotIn(
                tampered_alias.asset_id,
                store.validated_asset_ids,
            )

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
            # persisted v9 tensor/metadata cross-check.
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

    def test_loader_rejects_malformed_union_boundary_run_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            malformed = replace(
                valid,
                normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                    float("nan")
                ),
            )

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_NORMALIZED_UNION_BOUNDARY_RUN_INVALID",
            ):
                AssetTensorStore(root, (malformed,), cache_items=1).get(
                    malformed.asset_id
                )

    def test_loader_rejects_tampered_union_boundary_run_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            tampered = replace(
                valid,
                normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                    0.25
                ),
            )

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_NORMALIZED_UNION_BOUNDARY_RUN_MISMATCH",
            ):
                AssetTensorStore(root, (tampered,), cache_items=1).get(
                    tampered.asset_id
                )

    def test_loader_rejects_tampered_rotation_invariant_boundary_metadata(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            tampered = replace(
                valid,
                normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                    0.01
                ),
            )

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_NORMALIZED_UNION_STRAIGHT_BOUNDARY_MISMATCH",
            ):
                AssetTensorStore(root, (tampered,), cache_items=1).get(
                    tampered.asset_id
                )

    def test_loader_rejects_tampered_compact_thin_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            for field, message in (
                (
                    "normalized_semantic_union_compactness",
                    "ASSET_NORMALIZED_UNION_COMPACTNESS_MISMATCH",
                ),
                (
                    "normalized_semantic_union_feret_over_mean_interior_thickness",
                    "ASSET_NORMALIZED_UNION_FERET_OVER_MEAN_INTERIOR_THICKNESS_MISMATCH",
                ),
            ):
                tampered = replace(valid, **{field: 999.0})
                with self.subTest(field=field), self.assertRaisesRegex(
                    InputContractError,
                    message,
                ):
                    AssetTensorStore(root, (tampered,), cache_items=1).get(
                        tampered.asset_id
                    )

    def test_loader_rejects_tampered_primitive_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            for field, message in (
                (
                    "normalized_semantic_union_robust_straight_boundary_fraction",
                    "ASSET_NORMALIZED_UNION_ROBUST_STRAIGHT_BOUNDARY_FRACTION_MISMATCH",
                ),
                (
                    "normalized_semantic_union_oriented_aspect_ratio",
                    "ASSET_NORMALIZED_UNION_ORIENTED_ASPECT_RATIO_MISMATCH",
                ),
                (
                    "normalized_semantic_union_solidity",
                    "ASSET_NORMALIZED_UNION_SOLIDITY_MISMATCH",
                ),
                (
                    "normalized_semantic_union_convexity",
                    "ASSET_NORMALIZED_UNION_CONVEXITY_MISMATCH",
                ),
                (
                    "normalized_semantic_union_maximum_convexity_defect_depth_over_feret",
                    "ASSET_NORMALIZED_UNION_MAXIMUM_CONVEXITY_DEFECT_DEPTH_OVER_FERET_MISMATCH",
                ),
            ):
                value = float(getattr(valid, field))
                tampered_value = value - 0.1 if value >= 0.9 else value + 0.1
                tampered = replace(valid, **{field: tampered_value})
                with self.subTest(field=field), self.assertRaisesRegex(
                    InputContractError,
                    message,
                ):
                    AssetTensorStore(root, (tampered,), cache_items=1).get(
                        tampered.asset_id
                    )

    def test_loader_accepts_cross_platform_shape_roundoff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = self._write_valid_surface_asset(root)
            rounded = replace(
                valid,
                normalized_semantic_union_compactness=(
                    valid.normalized_semantic_union_compactness + 5e-7
                ),
                normalized_semantic_union_oriented_aspect_ratio=(
                    valid.normalized_semantic_union_oriented_aspect_ratio
                    + 5e-7
                ),
            )

            AssetTensorStore(root, (rounded,), cache_items=1).get(
                rounded.asset_id
            )


if __name__ == "__main__":
    unittest.main()
