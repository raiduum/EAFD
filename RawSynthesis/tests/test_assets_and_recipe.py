from __future__ import annotations

import tempfile
import unittest
import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.assets import build_asset_bank
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.compositor import AssetTensorStore
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.recipe import RecipeSampler
from eafd_raw_synthesis.records import AssetRecord, RawSampleRecord

from helpers import write_complete_sample


class AssetExtractionTests(unittest.TestCase):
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

            self.assertEqual(bank["schema_version"], "eafd.factor_asset_bank.v4")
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
    def _asset(asset_id: str, factor: str, donor: str) -> AssetRecord:
        return AssetRecord(
            asset_id=asset_id,
            primary_factor=factor,
            semantic_factors=(factor,),
            asset_kind="factor_patch",
            source_sample_id=donor,
            source_mask_path="mask.png",
            source_level="H",
            source_score=0.8,
            sampling_weight=0.8,
            semantic_factor_scores={factor: 0.8},
            path=f"assets/{asset_id}.npz",
            sha256="a" * 64,
            source_bbox_xyxy=(0, 0, 10, 10),
            source_pixel_count=50,
            source_width=64,
            source_height=64,
            normalized_size=64,
            source_specimen_area_fraction=0.01,
            semantic_pixel_counts={factor: 50},
            overlap_fractions={factor: 1.0},
        )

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
