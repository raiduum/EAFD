from __future__ import annotations

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from eafd_raw_synthesis.assets import (
    _specimen_low_frequency_reference,
    _whole_specimen_atlas_arrays,
)
from eafd_raw_synthesis.color import extract_relative_log_appearance, srgb_to_linear
from eafd_raw_synthesis.compositor import AssetTensorStore, BatchCompositor
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import FACTORS
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.recipe import PlacementRecipe, SampleRecipe
from eafd_raw_synthesis.records import AssetRecord
from eafd_raw_synthesis.utils import sha256_file

import test_surface_atlas_assets as atlas_fixtures

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None


class _AppearanceStore:
    """Array adapter with the same per-row native/legacy contract as the bank."""

    def __init__(self, normalized, native, *, native_c=None):
        self.normalized = normalized
        self.native = native
        self.native_c = native_c or {}
        self.assets = {
            asset_id: SimpleNamespace(
                asset_kind="surface_atlas" if item is not None else "factor_patch",
                primary_factor="F",
            )
            for asset_id, item in native.items()
        }

    def batch(self, asset_ids, device):
        return tuple(
            torch.from_numpy(
                np.stack([self.normalized[asset_id][index] for asset_id in asset_ids])
            ).to(device=device)
            for index in range(5)
        )

    def native_appearance_batch(self, asset_ids):
        return [self.native[asset_id] for asset_id in asset_ids]

    def native_c_geometry_batch(self, asset_ids):
        return [self.native_c.get(asset_id) for asset_id in asset_ids]


def _normalized(size, *, luminance=0.0, chroma=0.0):
    semantic = np.zeros((len(FACTORS), size, size), dtype=np.uint8)
    semantic[1] = 1
    return (
        np.full((1, size, size), luminance, dtype=np.float32),
        np.full((3, size, size), chroma, dtype=np.float32),
        np.ones((1, size, size), dtype=np.float32),
        semantic,
        np.ones((1, size, size), dtype=np.uint8),
    )


def _compositor(store):
    config = load_config()
    config["synthesis"].update(device="cpu", require_cuda=False)
    config["synthesis"]["placement_transform"][
        "surface_atlas_source_domain_erosion_pixels"
    ] = 0
    return BatchCompositor(store, config=config, device=torch.device("cpu"))


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class NativeAtlasAppearanceTransformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_native_thin_line_contrast_bypasses_512_intermediate(self):
        # A one-pixel line at native/output resolution is irreversibly blurred
        # by 1024 -> 512 -> 1024. This compares appearance, not mask thickness.
        size = 1024
        luminance = np.zeros((size, size), dtype=np.float16)
        luminance[:, 128:896:4] = -0.5
        chroma = np.zeros((size, size, 3), dtype=np.float16)
        support = np.ones((size, size), dtype=np.uint8)
        normalized = list(_normalized(512))
        normalized[0] = F.interpolate(
            torch.from_numpy(luminance.astype(np.float32))[None, None],
            size=(512, 512), mode="bilinear", align_corners=False, antialias=True,
        )[0].numpy()
        store = _AppearanceStore(
            {"atlas": tuple(normalized)},
            {"atlas": (luminance, chroma, support, (0, 0, 512, 512))},
        )
        actual, _, authoritative = _compositor(store)._native_appearance_nominal_batch(
            ["atlas"], roi_size=size, normalized_source_size=512,
        )
        legacy = F.interpolate(
            torch.from_numpy(normalized[0])[None], size=(size, size),
            mode="bilinear", align_corners=False,
        )
        self.assertEqual(authoritative, (True,))
        np.testing.assert_array_equal(actual[0, 0].numpy(), luminance.astype(np.float32))
        native_contrast = float(actual[0, 0, 512, 128:896].std())
        legacy_contrast = float(legacy[0, 0, 512, 128:896].std())
        self.assertGreater(native_contrast, legacy_contrast * 2.0)
        self.assertGreater(float((actual - legacy).abs().max()), 0.20)

    def test_non_square_native_frame_has_same_letterbox_as_c(self):
        source_size, target_size = 64, 161
        height, width = 96, 192
        y, x = np.indices((height, width))
        luminance = np.asarray((x + 2 * y) / 512.0 - 0.4, dtype=np.float16)
        chroma = np.stack((luminance, -luminance, luminance * 0.25), axis=2)
        support = np.ones((height, width), dtype=np.uint8)
        box = (4, 18, 60, 46)
        store = _AppearanceStore(
            {"atlas": _normalized(source_size)},
            {"atlas": (luminance, chroma, support, box)},
            native_c={"atlas": (support, box)},
        )
        compositor = _compositor(store)
        actual_luma, actual_chroma, authoritative = compositor._native_appearance_nominal_batch(
            ["atlas"], roi_size=target_size, normalized_source_size=source_size,
        )
        native_c, _, _ = compositor._native_c_nominal_batch(
            ["atlas"], roi_size=target_size, normalized_source_size=source_size,
        )
        # Independently map nearest-neighbor source indices, rather than
        # reusing the implementation's interval helper in the expected value.
        indices = np.floor(np.arange(target_size) * source_size / target_size).astype(int)
        xs = np.flatnonzero((indices >= box[0]) & (indices < box[2]))
        ys = np.flatnonzero((indices >= box[1]) & (indices < box[3]))
        expected_luma = torch.zeros_like(actual_luma)
        expected_chroma = torch.zeros_like(actual_chroma)
        expected_luma[0, :, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = F.interpolate(
            torch.from_numpy(luminance.astype(np.float32))[None, None],
            size=(len(ys), len(xs)), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        expected_chroma[0, :, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = F.interpolate(
            torch.from_numpy(chroma.astype(np.float32).transpose(2, 0, 1))[None],
            size=(len(ys), len(xs)), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        torch.testing.assert_close(actual_luma, expected_luma, rtol=0, atol=0)
        torch.testing.assert_close(actual_chroma, expected_chroma, rtol=0, atol=0)
        self.assertEqual(authoritative, (True,))
        self.assertEqual(int(native_c.sum()), len(ys) * len(xs))
        self.assertTrue(bool((actual_luma[~native_c.bool()] == 0).all()))

    def test_rotation_uses_native_appearance_but_preserves_all_labels_and_alpha(self):
        size = 64
        normalized = list(_normalized(size, luminance=0.125, chroma=0.0625))
        normalized[3][0, 29:32, 12:52] = 1
        normalized[3][2, 20:44, 16:48] = 1
        normalized[3][3, 30:39, 32:42] = 1
        native_c = normalized[3][0].copy()
        y, x = np.indices((size, size))
        luminance = ((x - y) / 256.0).astype(np.float16)
        chroma = np.stack((luminance * 0.5, -luminance * 0.25, luminance * 0.125), axis=2)
        support = np.ones((size, size), dtype=np.uint8)
        native_store = _AppearanceStore(
            {"atlas": tuple(normalized)},
            {"atlas": (luminance, chroma, support, (0, 0, size, size))},
            native_c={"atlas": (native_c, (0, 0, size, size))},
        )
        legacy_store = copy.copy(native_store)
        # This explicit old-API adapter models the pre-v12 renderer without
        # weakening production's requirement that every atlas have a payload.
        legacy_store.native_appearance_batch = None
        unrotated = None
        for angle in (0.0, 23.0, 90.0):
            with self.subTest(angle=angle):
                actual = _compositor(native_store)._rotate_bucket(["atlas"], [angle], 96)
                legacy = _compositor(legacy_store)._rotate_bucket(["atlas"], [angle], 96)
                if angle == 0.0:
                    unrotated = actual
                elif angle == 90.0:
                    for index in (0, 1):
                        torch.testing.assert_close(
                            actual[index], torch.rot90(unrotated[index], 1, (-2, -1)),
                            rtol=0, atol=2e-6,
                        )
                for index in (2, 3, 4):
                    torch.testing.assert_close(actual[index], legacy[index], rtol=0, atol=0)
                self.assertEqual(actual[5:], legacy[5:])
                self.assertGreater(float((actual[0] - legacy[0]).abs().max()), 0.05)
                union = actual[3].any(dim=1, keepdim=True)
                for appearance in actual[:2]:
                    self.assertTrue(bool((appearance * ~union == 0).all()))

    def test_mixed_batch_matches_each_row_alone_and_patch_legacy(self):
        size = 32
        luma = np.full((48, 48), -0.3, dtype=np.float16)
        chroma = np.zeros((48, 48, 3), dtype=np.float16)
        store = _AppearanceStore(
            {"atlas": _normalized(size, luminance=0.8),
             "patch": _normalized(size, luminance=0.2, chroma=-0.03125)},
            {"atlas": (luma, chroma, np.ones((48, 48), dtype=np.uint8), (0, 0, size, size)),
             "patch": None},
        )
        compositor = _compositor(store)
        batch = compositor._rotate_bucket(["patch", "atlas", "patch"], [19.0, -31.0, 0.0], 48)
        for row, (asset_id, angle) in enumerate(zip(["patch", "atlas", "patch"], [19.0, -31.0, 0.0])):
            single = compositor._rotate_bucket([asset_id], [angle], 48)
            for index in range(5):
                torch.testing.assert_close(batch[index][row], single[index][0], rtol=0, atol=0)
        luma_batch, _, authority = compositor._native_appearance_nominal_batch(
            ["patch", "atlas", "patch"], roi_size=48, normalized_source_size=size,
        )
        self.assertEqual(authority, (False, True, False))
        self.assertEqual(float(luma_batch[[0, 2]].abs().max()), 0.0)
        old = copy.copy(store)
        old.native = {"atlas": None, "patch": None}
        old_patch = _compositor(old)._rotate_bucket(["patch"], [19.0], 48)
        for index in range(5):
            torch.testing.assert_close(batch[index][0], old_patch[index][0], rtol=0, atol=0)

    def test_empty_native_support_is_zero_and_does_not_fall_back(self):
        size = 32
        store = _AppearanceStore(
            {"atlas": _normalized(size, luminance=0.75, chroma=0.125)},
            {"atlas": (np.zeros((48, 48), dtype=np.float16),
                       np.zeros((48, 48, 3), dtype=np.float16),
                       np.zeros((48, 48), dtype=np.uint8), (0, 0, size, size))},
        )
        actual = _compositor(store)._rotate_bucket(["atlas"], [27.0], 48)
        self.assertTrue(bool(actual[3].any()))
        self.assertEqual(float(actual[0].abs().max()), 0.0)
        self.assertEqual(float(actual[1].abs().max()), 0.0)

    def test_composition_cannot_modify_recipient_exterior(self):
        size = 32
        store = _AppearanceStore(
            {"atlas": _normalized(size, luminance=0.0)},
            {"atlas": (np.full((48, 48), -0.35, dtype=np.float16),
                       np.zeros((48, 48, 3), dtype=np.float16),
                       np.ones((48, 48), dtype=np.uint8), (0, 0, size, size))},
        )
        side = 64
        yy, xx = np.indices((side, side))
        surface = (yy - 31.5) ** 2 + (xx - 31.5) ** 2 < 20 ** 2
        backgrounds = {
            "sample_ids": ["normal"],
            "rgb": np.full((1, side, side, 3), 150, dtype=np.uint8),
            "factor_masks": np.zeros((1, 4, side, side), dtype=bool),
            "overall_mask": np.zeros((1, side, side), dtype=bool),
            "surface_mask": surface[None],
            "verified_clean": np.ones(1, dtype=bool),
            "factor_scores": np.zeros((1, 4), dtype=np.float64),
        }
        recipe = SampleRecipe(
            synthetic_id="native-roi", synthetic_index=0, background_sample_id="normal",
            synthesis_mode="inject", recipe_seed=12, attempt=0,
            placements=(PlacementRecipe(
                asset_id="atlas", donor_sample_id="donor", semantic_factors=("F",),
                semantic_factor_scores={"F": 0.8}, center_x_fraction=0.5,
                center_y_fraction=0.5, roi_size=80, rotation_degrees=23.0,
                residual_strength=1.0, z_order=0, asset_kind="surface_atlas", target_factor="F",
            ),), observation={},
        )
        result = _compositor(store).compose(backgrounds, (recipe,))
        delta = (result.rgb_linear - result.background_linear)[0]
        self.assertTrue(bool((delta[:, ~surface] == 0).all()))
        self.assertGreater(float(delta[:, surface].abs().max()), 0.02)
        self.assertFalse(bool(result.injected_factor_visible[0, :, ~surface].any()))


class NativeAtlasAppearancePayloadTests(unittest.TestCase):
    def test_persisted_native_fields_are_exact_relative_appearance_not_rgb(self):
        height, width = 79, 137
        yy, xx = np.indices((height, width))
        specimen = ((xx - 68) / 60.0) ** 2 + ((yy - 39) / 32.0) ** 2 < 1.0
        image = np.stack((120 + xx % 61, 100 + yy % 57, 135 + (xx + yy) % 31), axis=2).astype(np.uint8)
        masks = {factor: np.zeros((height, width), dtype=bool) for factor in FACTORS}
        masks["C"][35:37, 20:118] = True
        masks["F"][20:59, 30:106] = True
        arrays, bbox = _whole_specimen_atlas_arrays(
            image, specimen, masks, normalized_size=64, feather_pixels=2,
            epsilon=1e-4, shadow_chroma_floor=0.02,
        )
        x0, y0, x1, y1 = bbox
        native_specimen = specimen[y0:y1, x0:x1]
        support = np.any(np.stack(list(masks.values())), axis=0)[y0:y1, x0:x1] & native_specimen
        donor_linear = srgb_to_linear(image[y0:y1, x0:x1])
        reference = _specimen_low_frequency_reference(donor_linear, native_specimen)
        expected_luma, expected_chroma = extract_relative_log_appearance(
            donor_linear, reference, support, epsilon=1e-4, shadow_chroma_floor=0.02,
        )
        self.assertEqual(arrays["native_relative_log_luminance"].dtype, np.float16)
        self.assertEqual(arrays["native_relative_log_chroma"].dtype, np.float16)
        self.assertEqual(arrays["native_appearance_support"].dtype, np.uint8)
        self.assertNotEqual(support.shape, (64, 64))
        np.testing.assert_array_equal(arrays["native_appearance_support"], support)
        np.testing.assert_array_equal(arrays["native_relative_log_luminance"], np.where(support, expected_luma, 0).astype(np.float16))
        np.testing.assert_array_equal(arrays["native_relative_log_chroma"], np.where(support[:, :, None], expected_chroma, 0).astype(np.float16))
        self.assertTrue((arrays["native_relative_log_luminance"] < 0).any())
        self.assertTrue((arrays["native_relative_log_luminance"] > 0).any())

    def test_native_payload_aliases_share_readonly_cache_and_patch_is_none(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = atlas_fixtures.WholeSpecimenSurfaceAtlasAssetTests._build_bank(root)
            records = [AssetRecord.from_dict(record) for record in bank["assets"]]
            atlas = [record for record in records if record.asset_kind == "surface_atlas"]
            patch = next(record for record in records if record.asset_kind == "factor_patch")
            store = AssetTensorStore(root / "bank", records, cache_items=1)
            rows = store.native_appearance_batch([atlas[0].asset_id, atlas[1].asset_id, patch.asset_id])
            self.assertIsNone(rows[2])
            for index in range(3):
                self.assertIs(rows[0][index], rows[1][index])
                self.assertFalse(rows[0][index].flags.writeable)
            expected = tuple(array.copy() for array in rows[0][:3])
            # Loading the patch evicted the native atlas; returned rows stay
            # valid, and a reload must reproduce the immutable payload exactly.
            self.assertNotIn(store.physical_keys[atlas[0].asset_id], store.cache)
            self.assertNotIn(store.physical_keys[atlas[0].asset_id], store.native_appearance_cache)
            reloaded = store.native_appearance_batch([atlas[0].asset_id])[0]
            for index, original in enumerate(expected):
                np.testing.assert_array_equal(reloaded[index], original)
            self.assertEqual(reloaded[3], rows[0][3])
            self.assertEqual(reloaded[0].dtype, np.float16)
            self.assertEqual(reloaded[1].shape, (*reloaded[0].shape, 3))
            self.assertEqual(reloaded[2].dtype, np.uint8)

    def test_loader_rejects_each_missing_native_appearance_plane(self):
        for missing in ("native_relative_log_luminance", "native_relative_log_chroma", "native_appearance_support"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                bank, _ = atlas_fixtures.WholeSpecimenSurfaceAtlasAssetTests._build_bank(root)
                atlas = next(record for record in bank["assets"] if record["asset_kind"] == "surface_atlas")
                path = root / "bank" / atlas["path"]
                with np.load(path, allow_pickle=False) as payload:
                    arrays = {name: payload[name].copy() for name in payload.files if name != missing}
                np.savez_compressed(path, **arrays)
                tampered = dict(atlas, sha256=sha256_file(path))
                store = AssetTensorStore(root / "bank", [AssetRecord.from_dict(tampered)], cache_items=1)
                with self.assertRaises(InputContractError):
                    store.native_appearance_batch([tampered["asset_id"]])

    def test_native_byte_budget_evicts_physical_entries_but_allows_one_large_atlas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = atlas_fixtures.WholeSpecimenSurfaceAtlasAssetTests._build_bank(root)
            record = AssetRecord.from_dict(next(
                item for item in bank["assets"] if item["asset_kind"] == "surface_atlas"
            ))
            second = replace(record, asset_id="second-physical-atlas", path="second-atlas.npz")
            copyfile(root / "bank" / record.path, root / "bank" / second.path)
            store = AssetTensorStore(
                root / "bank", (record, second), cache_items=8,
                native_appearance_cache_bytes=1,
            )
            first_row, second_row = store.native_appearance_batch([record.asset_id, second.asset_id])
            self.assertEqual(len(store.cache), 1)
            self.assertEqual(len(store.native_appearance_cache), 1)
            self.assertEqual(len(store.native_c_geometry_cache), 1)
            self.assertIn(store.physical_keys[second.asset_id], store.cache)
            self.assertGreater(sum(array.nbytes for array in second_row[:3]), 1)
            for index in range(3):
                np.testing.assert_array_equal(first_row[index], second_row[index])
            # A retained batch row remains valid even when the backing entry
            # is evicted. Reloading replaces the resident entry coherently.
            reloaded = store.native_appearance_batch([record.asset_id])[0]
            self.assertIn(store.physical_keys[record.asset_id], store.cache)
            self.assertNotIn(store.physical_keys[second.asset_id], store.cache)
            for index in range(3):
                np.testing.assert_array_equal(reloaded[index], first_row[index])

    def test_cached_alias_still_checks_native_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank, _ = atlas_fixtures.WholeSpecimenSurfaceAtlasAssetTests._build_bank(root)
            records = [AssetRecord.from_dict(record) for record in bank["assets"] if record["asset_kind"] == "surface_atlas"]
            tampered = replace(records[1], native_relative_log_luminance_sha256="0" * 64)
            store = AssetTensorStore(root / "bank", (records[0], tampered), cache_items=1)
            store.native_appearance_batch([records[0].asset_id])
            with self.assertRaises(InputContractError):
                store.native_appearance_batch([tampered.asset_id])

    def test_loader_checks_native_values_despite_updated_npz_file_digest(self):
        for change in ("value", "outside_support", "nonfinite"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                bank, _ = atlas_fixtures.WholeSpecimenSurfaceAtlasAssetTests._build_bank(root)
                atlas = next(record for record in bank["assets"] if record["asset_kind"] == "surface_atlas")
                path = root / "bank" / atlas["path"]
                with np.load(path, allow_pickle=False) as payload:
                    arrays = {name: payload[name].copy() for name in payload.files}
                support = arrays["native_appearance_support"] > 0
                y, x = np.argwhere(~support if change == "outside_support" else support)[0]
                arrays["native_relative_log_luminance"][y, x] = np.float16(
                    np.nan if change == "nonfinite" else 0.875
                )
                np.savez_compressed(path, **arrays)
                tampered = dict(atlas, sha256=sha256_file(path))
                store = AssetTensorStore(root / "bank", (AssetRecord.from_dict(tampered),), cache_items=1)
                with self.assertRaises(InputContractError):
                    store.native_appearance_batch([tampered["asset_id"]])


if __name__ == "__main__":
    unittest.main()
