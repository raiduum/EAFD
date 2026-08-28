from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.assets import build_asset_bank
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.recipe import RecipeSampler
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord

from helpers import write_rgb, write_mask, write_complete_sample


class AssetExtractionTests(unittest.TestCase):
    def test_empty_mask_never_creates_asset_and_black_region_keeps_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_complete_sample(root, "20_1_1", width=64, height=64)
            factor_mask = np.pad(
                np.ones((20, 24), dtype=bool), ((20, 24), (18, 22))
            )
            write_complete_sample(
                root,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"paste_film_continuity_loss": factor_mask},
            )
            image = np.full((64, 64, 3), 170, dtype=np.uint8)
            image[20:40, 18:42] = (110, 105, 100)
            Image.fromarray(image, mode="RGB").save(root / "-5_1_2.png")
            config = load_config()
            config["assets"]["normalized_size"] = 64
            config["assets"]["maximum_assets_per_factor_per_source"] = 4
            manifest = index_raw_folder(root, config=config)
            bank = build_asset_bank(manifest, output_root=root / "bank", config=config)

            self.assertEqual(bank["schema_version"], "eafd.factor_asset_bank.v2")
            self.assertGreater(bank["summary"]["asset_count"], 0)
            self.assertEqual(
                {asset["primary_factor"] for asset in bank["assets"]},
                {"paste_film_continuity_loss"},
            )
            record = bank["assets"][0]
            with np.load(root / "bank" / record["path"]) as arrays:
                semantic = arrays["semantic_masks"]
                self.assertIn("relative_log_luminance", arrays.files)
                self.assertIn("relative_log_chroma", arrays.files)
                self.assertEqual(
                    arrays["relative_log_luminance"].shape, (64, 64)
                )
                self.assertEqual(arrays["relative_log_chroma"].shape, (64, 64, 3))
                self.assertTrue(np.isfinite(arrays["relative_log_luminance"]).all())
                self.assertTrue(np.isfinite(arrays["relative_log_chroma"]).all())
                self.assertGreater(int(semantic[0].sum()), 0)
                self.assertEqual(int(semantic[1:].sum()), 0)
                self.assertEqual(semantic.shape, (5, 64, 64))


class RecipeTests(unittest.TestCase):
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
            "source_copy_index": None,
            "masks": {},
            "source_role": "clean_background",
            "annotation_complete": True,
            "warnings": [],
        }
        return RawSampleRecord.from_dict(data)

    @staticmethod
    def _asset(asset_id: str, factor: str, donor: str) -> AssetRecord:
        return AssetRecord(
            asset_id=asset_id,
            primary_factor=factor,
            semantic_factors=(factor,),
            asset_kind="factor_patch",
            source_sample_id=donor,
            source_mask_path="mask.png",
            confidence="High",
            confidence_weight=1.0,
            path=f"assets/{asset_id}.npz",
            source_bbox_xyxy=(0, 0, 10, 10),
            source_pixel_count=50,
            source_width=64,
            source_height=64,
            normalized_size=64,
            source_area_fraction=0.01,
            semantic_pixel_counts={factor: 50},
            overlap_fractions={factor: 1.0},
        )

    def test_definite_has_crack_and_noncrack_and_is_deterministic(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 2
        config["synthesis"]["definite_crack_count"] = [1, 1]
        config["synthesis"]["definite_companion_count"] = [1, 1]
        samples = (self._sample("20_1_1"), self._sample("0_1_2"))
        assets = (
            self._asset("crack", "connected_microcracks", "-5_1_3"),
            self._asset("paste", "paste_film_continuity_loss", "0_1_2"),
        )
        sampler = RecipeSampler(
            samples, assets, dataset_fingerprint="abcdef123456", config=config
        )
        first = sampler.sample(0, requested_level_override="definite")
        second = sampler.sample(0, requested_level_override="definite")
        factors = {factor for item in first.placements for factor in item.semantic_factors}
        self.assertEqual(first, second)
        self.assertIn("connected_microcracks", factors)
        self.assertIn("paste_film_continuity_loss", factors)
        self.assertEqual(first.background_sample_id, "0_1_2")

    def test_possible_never_injects_crack(self) -> None:
        config = load_config()
        config["synthesis"]["samples_per_background"] = 1
        config["synthesis"]["possible_factor_count"] = [1, 1]
        sampler = RecipeSampler(
            (self._sample("20_1_1"),),
            (
                self._asset("crack", "connected_microcracks", "-5_1_3"),
                self._asset("paste", "paste_film_continuity_loss", "0_1_2"),
            ),
            dataset_fingerprint="abcdef123456",
            config=config,
        )
        recipe = sampler.sample(0, requested_level_override="possible")
        factors = {factor for item in recipe.placements for factor in item.semantic_factors}
        self.assertNotIn("connected_microcracks", factors)
