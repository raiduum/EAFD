from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from eafd_raw_synthesis.assets import (
    _specimen_low_frequency_reference,
    _whole_specimen_atlas_arrays,
    asset_bank_fingerprint,
    build_asset_bank,
)
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.compositor import AssetTensorStore
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.pipeline import _validate_donor_asset_manifest
from eafd_raw_synthesis.records import AssetRecord
from eafd_raw_synthesis.utils import sha256_file

from helpers import write_complete_sample


class WholeSpecimenSurfaceAtlasAssetTests(unittest.TestCase):
    @staticmethod
    def _build_bank(root: Path) -> tuple[dict, dict]:
        shape = (96, 96)
        c_mask = np.zeros(shape, dtype=bool)
        # One-pixel C evidence remains visible even though the surface atlas
        # alpha has no fixed positive boundary floor.
        c_mask[10, 35:61] = True
        f_mask = np.zeros(shape, dtype=bool)
        f_mask[12:84, 12:84] = True
        g_mask = np.zeros(shape, dtype=bool)
        g_mask[20:76, 20:76] = True
        d_mask = np.zeros(shape, dtype=bool)
        d_mask[28:68, 28:68] = True
        write_complete_sample(
            root,
            "-20_1_1",
            factor_masks={
                "C": c_mask,
                "F": f_mask,
                "G": g_mask,
                "D": d_mask,
            },
        )
        config = load_config()
        config["assets"]["normalized_size"] = 64
        raw_manifest = index_raw_folder(root, config=config)
        bank = build_asset_bank(
            raw_manifest,
            output_root=root / "bank",
            config=config,
        )
        return bank, config

    def test_low_frequency_reference_never_uses_pixels_outside_specimen(
        self,
    ) -> None:
        specimen = np.zeros((41, 37), dtype=bool)
        specimen[4:37, 3:34] = True
        y, x = np.indices(specimen.shape, dtype=np.float32)
        interior = np.stack(
            (
                0.20 + 0.001 * x,
                0.25 + 0.001 * y,
                0.30 + 0.0005 * (x + y),
            ),
            axis=2,
        ).astype(np.float32)
        dark_exterior = interior.copy()
        bright_exterior = interior.copy()
        dark_exterior[~specimen] = 0.0
        bright_exterior[~specimen] = 1.0

        dark_reference = _specimen_low_frequency_reference(
            dark_exterior,
            specimen,
        )
        bright_reference = _specimen_low_frequency_reference(
            bright_exterior,
            specimen,
        )

        np.testing.assert_allclose(
            dark_reference,
            bright_reference,
            rtol=0.0,
            atol=1e-6,
        )
        self.assertTrue(np.isfinite(dark_reference).all())

    def test_full_specimen_damage_needs_no_unannotated_reference_pixels(
        self,
    ) -> None:
        shape = (65, 65)
        y, x = np.indices(shape)
        specimen = (x - 32) ** 2 + (y - 32) ** 2 <= 29**2
        image = np.full((*shape, 3), 150, dtype=np.uint8)
        image[:, :, 0] += np.asarray((x + y) % 17, dtype=np.uint8)
        central_d = (x - 32) ** 2 + (y - 32) ** 2 <= 12**2
        masks = {
            "C": np.zeros(shape, dtype=bool),
            "F": specimen.copy(),
            "G": specimen.copy(),
            "D": central_d,
        }

        result = _whole_specimen_atlas_arrays(
            image,
            specimen,
            masks,
            normalized_size=48,
            feather_pixels=2.0,
            epsilon=1e-4,
            shadow_chroma_floor=0.02,
        )

        self.assertIsNotNone(result)
        arrays, _ = result
        semantic = np.asarray(arrays["semantic_masks"], dtype=bool)
        normalized_specimen = np.asarray(arrays["specimen_roi"], dtype=bool)
        outside = ~normalized_specimen
        self.assertTrue(outside.any())
        self.assertFalse(semantic[0, outside].any())
        # The atlas can be built even with no unannotated reference pixels.
        # Its source-domain plane stays separate; generation overscans that
        # domain and proves it covers the recipient before publication.
        self.assertTrue(np.array_equal(semantic[1], normalized_specimen))
        self.assertTrue(np.array_equal(semantic[2], normalized_specimen))
        self.assertFalse(semantic[1, outside].any())
        self.assertFalse(semantic[2, outside].any())
        self.assertFalse(semantic[3, outside].any())
        self.assertTrue(np.all(semantic[3] <= semantic[1]))
        self.assertTrue(
            np.isfinite(
                np.asarray(arrays["relative_log_luminance"], dtype=np.float32)
            ).all()
        )
        semantic_union = np.any(semantic, axis=0)
        self.assertFalse(
            np.asarray(arrays["relative_log_luminance"])[~semantic_union].any()
        )
        self.assertFalse(
            np.asarray(arrays["relative_log_chroma"])[~semantic_union].any()
        )

    def test_one_surface_atlas_file_has_per_primary_aliases_and_full_semantics(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, config = self._build_bank(root)
            _validate_donor_asset_manifest(bank, config)

            self.assertEqual(
                bank["schema_version"],
                "eafd.factor_asset_bank.v11",
            )
            atlas_records = [
                record
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            ]
            self.assertEqual(
                {record["primary_factor"] for record in atlas_records},
                {"F", "G", "D"},
            )
            self.assertEqual(len({record["path"] for record in atlas_records}), 1)
            self.assertEqual(
                len({record["sha256"] for record in atlas_records}),
                1,
            )
            self.assertTrue(
                all(
                    record["semantic_factors"] == ["C", "F", "G", "D"]
                    for record in atlas_records
                )
            )
            self.assertTrue(
                all(
                    record["transfer_geometry_policy_id"]
                    == "whole_specimen_surface_atlas_v1"
                    and record["surface_transfer_applied"]
                    and record["transfer_zoom_factor"] == 1.0
                    and record["transfer_crop_xyxy"] == [0, 0, 64, 64]
                    for record in atlas_records
                )
            )

            local_records = [
                record
                for record in bank["assets"]
                if record["asset_kind"] != "surface_atlas"
            ]
            self.assertTrue(local_records)
            self.assertEqual(
                {record["primary_factor"] for record in local_records},
                {"C"},
            )
            self.assertTrue(
                all(record["asset_kind"] == "factor_patch" for record in local_records)
            )

            atlas_path = root / "bank" / atlas_records[0]["path"]
            with np.load(atlas_path) as arrays:
                semantic = np.asarray(arrays["semantic_masks"], dtype=bool)
                specimen = np.asarray(arrays["specimen_roi"], dtype=bool)
                native_c = np.asarray(
                    arrays["native_c_geometry_mask"], dtype=np.uint8
                )
                alpha = np.asarray(arrays["soft_alpha"], dtype=np.float32)
                self.assertEqual(semantic.shape, (4, 64, 64))
                self.assertEqual(specimen.shape, (64, 64))
                self.assertTrue(np.all(semantic[:, ~specimen] == 0))
                self.assertTrue(np.all(semantic[3] <= semantic[1]))
                self.assertTrue(semantic.reshape(4, -1).any(axis=1).all())
                union = np.any(semantic, axis=0)
                boundary = union & ~ndimage.binary_erosion(
                    union,
                    structure=np.ones((3, 3), dtype=np.uint8),
                    border_value=0,
                )
                self.assertTrue(boundary.any())
                self.assertTrue(np.all(alpha[~union] == 0.0))
                self.assertTrue(np.all(alpha[boundary] > 0.0))
                self.assertGreater(float(alpha.max(initial=0.0)), 0.0)
                surface_union = np.any(semantic[1:], axis=0)
                c_only = semantic[0] & ~surface_union
                self.assertTrue(c_only.any())
                self.assertTrue(np.all(alpha[c_only] > 0.0))
                record = atlas_records[0]
                self.assertEqual(
                    record["native_c_geometry_policy_id"],
                    "source_specimen_bbox_native_c_direct_raster_v1",
                )
                self.assertEqual(
                    list(native_c.shape),
                    record["native_c_geometry_shape_hw"],
                )
                self.assertEqual(
                    int(np.count_nonzero(native_c)),
                    record["native_c_geometry_pixel_count"],
                )
                self.assertEqual(
                    hashlib.sha256(native_c.tobytes()).hexdigest(),
                    record["native_c_geometry_sha256"],
                )
                self.assertTrue(np.all((native_c == 0) | (native_c == 1)))
                source_c = np.asarray(
                    Image.open(root / "-20_1_1_C_M.png").convert("L")
                ) < 128
                x0, y0, x1, y1 = record["source_bbox_xyxy"]
                np.testing.assert_array_equal(
                    native_c.astype(bool),
                    source_c[y0:y1, x0:x1],
                )

            tensor_records = [
                AssetRecord.from_dict(record) for record in atlas_records
            ]
            store = AssetTensorStore(
                root / "bank",
                tensor_records,
                cache_items=2,
            )
            for record in tensor_records:
                _, _, loaded_alpha, loaded_semantic, loaded_domain = store.get(
                    record.asset_id
                )
                self.assertEqual(loaded_alpha.shape, (1, 64, 64))
                self.assertEqual(loaded_semantic.shape, (4, 64, 64))
                self.assertEqual(loaded_domain.shape, (1, 64, 64))
                self.assertTrue(loaded_domain.any())
            # F/G/D are semantic aliases of one immutable physical atlas; the
            # tensor cache budget therefore counts one NPZ, not three records.
            self.assertEqual(len(store.cache), 1)
            self.assertEqual(
                len(
                    {
                        store.physical_keys[record.asset_id]
                        for record in tensor_records
                    }
                ),
                1,
            )

            summary = bank["summary"]
            self.assertEqual(summary["surface_atlas_alias_count"], 3)
            self.assertEqual(summary["surface_atlas_file_count"], 1)
            self.assertEqual(summary["surface_atlas_source_count"], 1)
            self.assertEqual(summary["physical_asset_file_count"], 2)

    def test_surface_atlas_policy_is_part_of_donor_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, config = self._build_bank(root)
            changed = copy.deepcopy(bank)
            atlas = next(
                record
                for record in changed["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            atlas["transfer_geometry_policy_id"] = "legacy_local_patch_v1"
            changed["asset_bank_fingerprint"] = asset_bank_fingerprint(changed)

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_SURFACE_ATLAS_POLICY_INVALID",
            ):
                _validate_donor_asset_manifest(changed, config)

    def test_loader_rejects_semantics_outside_surface_source_domain(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = self._build_bank(root)
            atlas_record = next(
                record
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            atlas_path = root / "bank" / atlas_record["path"]
            with np.load(atlas_path, allow_pickle=False) as payload:
                arrays = {
                    name: np.asarray(payload[name]).copy()
                    for name in payload.files
                }
            semantic_union = np.any(
                np.asarray(arrays["semantic_masks"], dtype=bool), axis=0
            )
            specimen_domain = np.asarray(
                arrays["specimen_roi"], dtype=np.uint8
            )
            y, x = np.argwhere(semantic_union & (specimen_domain > 0))[0]
            specimen_domain[y, x] = 0
            arrays["specimen_roi"] = specimen_domain
            np.savez_compressed(atlas_path, **arrays)

            tampered_record = dict(atlas_record)
            tampered_record["sha256"] = sha256_file(atlas_path)
            store = AssetTensorStore(
                root / "bank",
                (AssetRecord.from_dict(tampered_record),),
                cache_items=1,
            )
            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_SURFACE_ATLAS_SEMANTIC_OUTSIDE_SPECIMEN_DOMAIN",
            ):
                store.get(tampered_record["asset_id"])

    def test_loader_rejects_appearance_outside_semantic_union(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = self._build_bank(root)
            atlas_record = next(
                record
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            atlas_path = root / "bank" / atlas_record["path"]
            with np.load(atlas_path, allow_pickle=False) as payload:
                arrays = {
                    name: np.asarray(payload[name]).copy()
                    for name in payload.files
                }
            semantic_union = np.any(
                np.asarray(arrays["semantic_masks"], dtype=bool), axis=0
            )
            y, x = np.argwhere(~semantic_union)[0]
            luminance = np.asarray(
                arrays["relative_log_luminance"], dtype=np.float16
            )
            luminance[y, x] = np.float16(0.125)
            arrays["relative_log_luminance"] = luminance
            np.savez_compressed(atlas_path, **arrays)

            tampered_record = dict(atlas_record)
            tampered_record["sha256"] = sha256_file(atlas_path)
            store = AssetTensorStore(
                root / "bank",
                (AssetRecord.from_dict(tampered_record),),
                cache_items=1,
            )
            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_APPEARANCE_OUTSIDE_SEMANTIC_UNION",
            ):
                store.get(tampered_record["asset_id"])

    def test_loader_rejects_tampered_native_c_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = self._build_bank(root)
            atlas_record = next(
                record
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            atlas_path = root / "bank" / atlas_record["path"]
            with np.load(atlas_path, allow_pickle=False) as payload:
                arrays = {
                    name: np.asarray(payload[name]).copy()
                    for name in payload.files
                }
            native_c = np.asarray(
                arrays["native_c_geometry_mask"], dtype=np.uint8
            )
            y, x = np.argwhere(native_c > 0)[0]
            native_c[y, x] = 0
            arrays["native_c_geometry_mask"] = native_c
            np.savez_compressed(atlas_path, **arrays)

            tampered_record = dict(atlas_record)
            tampered_record["sha256"] = sha256_file(atlas_path)
            store = AssetTensorStore(
                root / "bank",
                (AssetRecord.from_dict(tampered_record),),
                cache_items=1,
            )
            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_SURFACE_ATLAS_NATIVE_C_COUNT_MISMATCH",
            ):
                store.get(tampered_record["asset_id"])

    def test_loader_rejects_missing_native_c_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = self._build_bank(root)
            atlas_record = next(
                record
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            atlas_path = root / "bank" / atlas_record["path"]
            with np.load(atlas_path, allow_pickle=False) as payload:
                arrays = {
                    name: np.asarray(payload[name]).copy()
                    for name in payload.files
                    if name != "native_c_geometry_mask"
                }
            np.savez_compressed(atlas_path, **arrays)

            tampered_record = dict(atlas_record)
            tampered_record["sha256"] = sha256_file(atlas_path)
            store = AssetTensorStore(
                root / "bank",
                (AssetRecord.from_dict(tampered_record),),
                cache_items=1,
            )
            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_SURFACE_ATLAS_V11_PAYLOAD_MISSING",
            ):
                store.get(tampered_record["asset_id"])

    def test_c_empty_atlas_uses_zero_allocation_native_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            f_mask = np.zeros((96, 96), dtype=bool)
            f_mask[12:84, 12:84] = True
            write_complete_sample(
                root,
                "-20_1_2",
                factor_masks={"F": f_mask},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            raw_manifest = index_raw_folder(root, config=config)
            bank = build_asset_bank(
                raw_manifest,
                output_root=root / "bank",
                config=config,
            )
            records = tuple(
                AssetRecord.from_dict(record)
                for record in bank["assets"]
                if record["asset_kind"] == "surface_atlas"
            )
            self.assertTrue(records)
            self.assertTrue(
                all("C" not in record.semantic_factors for record in records)
            )
            store = AssetTensorStore(root / "bank", records, cache_items=2)

            for record in records:
                store.get(record.asset_id)
                self.assertEqual(
                    store.native_c_geometry_batch([record.asset_id]),
                    [None],
                )
            physical_key = store.physical_keys[records[0].asset_id]
            cached_geometry, _ = store.native_c_geometry_cache[physical_key]
            self.assertEqual(cached_geometry.shape, (0, 0))
            self.assertEqual(cached_geometry.nbytes, 0)


if __name__ == "__main__":
    unittest.main()
