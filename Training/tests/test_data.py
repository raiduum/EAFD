"""Tiny offline fixtures for the standalone data contract (no synthesis/training)."""
import argparse
import copy
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "train_eafd.py"
sys.path.insert(0, str(SCRIPT.parent))
import train_eafd as eafd  # Importable canonical module name also works in spawned workers.


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Fixture:
    def __init__(self, root, count=12):
        self.root = Path(root).resolve()
        self.data = self.root / "data"
        self.rois = self.root / "source_rois"
        self.index = self.root / "index"
        for path in (self.data / "images", self.data / "masks", self.rois):
            path.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.roi = np.zeros((16, 20), dtype=bool)
        self.roi[1:15, 1:19] = True
        for index in range(count):
            sample = f"syn_fixture_{index:06d}"
            rgb = np.full((16, 20, 3), 100 + index, np.uint8)
            image_path = "images/" + sample + ".png"
            Image.fromarray(rgb).save(self.data / image_path)
            Image.fromarray(self.roi.astype(np.uint8) * 255).save(self.rois / (sample + "_ROI.png"))
            masks = np.zeros((4, 16, 20), dtype=bool)
            if index % 3 == 1:
                masks[0, 4:12, 4] = True
            elif index % 3 == 2:
                masks[0, 4:12, 4] = True
                masks[1, 5:10, 3:10] = True
                masks[2, 7:12, 4:8] = True
                masks[3, 8:10, 4:6] = True
            factor_scores = {factor: (.6 if factor == "C" else .8) if masks[k].any() else 0.
                             for k, factor in enumerate(eafd.FACTORS)}
            union = masks.any(axis=0)
            eafd_score = .8 if union.any() else .217
            scores = dict(factor_scores, EAFD=eafd_score)
            paths, hashes, status = {}, {}, {}
            for channel, factor in enumerate((*eafd.FACTORS, "EAFD")):
                binary = union if factor == "EAFD" else masks[channel]
                status[factor] = "emitted" if binary.any() else "omitted_below_0.25"
                if binary.any():
                    paths[factor] = f"masks/{sample}_{factor}_{eafd._score_level(scores[factor])}.png"
                    Image.fromarray(np.where(binary, 0, 255).astype(np.uint8)).save(self.data / paths[factor])
                    hashes[factor] = digest(self.data / paths[factor])
            self.rows.append({
                "schema_version": "eafd.synthetic_record.v11", "synthetic_id": sample,
                "synthetic_index": index, "image_path": image_path,
                "image_sha256": digest(self.data / image_path), "mask_paths": paths,
                "mask_sha256": hashes, "mask_status": status,
                "factor_scores": factor_scores,
                "factor_levels": {key: eafd._score_level(value) for key, value in factor_scores.items()},
                "factor_pixel_counts": {factor: int(masks[k].sum()) for k, factor in enumerate(eafd.FACTORS)},
                "specimen_pixel_count": int(self.roi.sum()), "final_total_pixel_count": int(union.sum()),
                "retained_factors": [factor for k, factor in enumerate(eafd.FACTORS) if masks[k].any()],
                "eafd_score": eafd_score, "eafd_level": eafd._score_level(eafd_score),
                "synthesis_mode": "inject" if union.any() else "no_injection",
                "scoring_policy_id": "eafd_four_factor_score_v1",
                "c_score_policy_id": "C_source_max_after_geometry_gate_v1",
                "placement_transform": {"policy": {"d_subset_f_postcondition": True}},
                "background_sample_id": "bg", "background_dataset_fingerprint": "bg-fixture",
                "recipe": {"placements": [{"donor_dataset_fingerprint": "frozen-fixture",
                                            "donor_sample_id": "-20_0_1", "asset_id": "asset-1"}]
                           if union.any() else []}})
        self.write()

    def write(self, path=None, rows=None):
        path = path or self.data / "synthetic_manifest.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in (self.rows if rows is None else rows):
                handle.write(json.dumps(record) + "\n")

    def args(self, **kwargs):
        values = dict(data_dir=self.data, index_dir=self.index, roi_dir=self.rois,
                      background_manifest=None, background_artifact_root=None, manifests=None,
                      train_count=9, val_count=3, seed=42, prepare_workers=2, limit=0,
                      verify_hashes=True, cache_mode="none", cache_dir=None,
                      ram_cache_mb=1, build_cache=False)
        values.update(kwargs)
        return argparse.Namespace(**values)

    def prepare(self, **kwargs):
        eafd.prepare_dataset(self.args(**kwargs))
        return eafd.load_index(self.index, "all")


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.fixture = Fixture(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_prepare_counts_disjoint_exact_strata_and_provenance(self):
        records, metadata = self.fixture.prepare()
        train, _ = eafd.load_index(self.fixture.index, "train")
        val, _ = eafd.load_index(self.fixture.index, "validation")
        self.assertEqual((len(records), len(train), len(val)), (12, 9, 3))
        self.assertFalse({r["id"] for r in train} & {r["id"] for r in val})
        self.assertEqual({r["combo"] for r in val}, {"negative", "C", "CFGD"})
        self.assertEqual(metadata["source_overlap"]["backgrounds"]["shared_unique"], 1)
        self.assertEqual(metadata["source_overlap"]["donors"]["shared_unique"], 1)
        positive = next(r for r in records if r["combo"] == "C")
        self.assertEqual(positive["factor_scores"]["C"], .6)
        self.assertEqual(positive["c_score_policy_id"], "C_source_max_after_geometry_gate_v1")
        self.assertTrue(Path(positive["roi"]["path"]).is_relative_to(self.fixture.index))
        with self.assertRaises(eafd.DataContractError):
            self.fixture.prepare()

    def test_manifest_discovery_rejects_ambiguous_or_duplicate_sources(self):
        numbered = self.fixture.data / "synthetic_manifest_1.jsonl"
        self.fixture.write(numbered, self.fixture.rows[:6])
        with self.assertRaisesRegex(eafd.DataContractError, "Both canonical"):
            eafd._discover_manifests(self.fixture.data, None)
        canonical = self.fixture.data / "synthetic_manifest.jsonl"
        self.assertEqual(eafd._discover_manifests(self.fixture.data, [canonical]), [canonical])
        self.assertEqual(eafd._discover_manifests(self.fixture.data, ["synthetic_manifest.jsonl"]), [canonical])
        with self.assertRaises(eafd.DataContractError):
            eafd._discover_manifests(self.fixture.data, [canonical, numbered])
        self.fixture.rows.append(copy.deepcopy(self.fixture.rows[0]))
        self.fixture.write()
        with self.assertRaisesRegex(eafd.DataContractError, "Duplicate"):
            eafd.prepare_dataset(self.fixture.args(manifests=[canonical], train_count=10))

    def test_numbered_manifests_are_streamed_in_numeric_order(self):
        self.fixture.write(self.fixture.data / "synthetic_manifest_2.jsonl", self.fixture.rows[6:])
        self.fixture.write(self.fixture.data / "synthetic_manifest_1.jsonl", self.fixture.rows[:6])
        paths = [self.fixture.data / f"synthetic_manifest_{i}.jsonl" for i in (1, 2)]
        records, meta = self.fixture.prepare(manifests=paths)
        self.assertEqual(len(records), 12)
        self.assertEqual([m["selected_records"] for m in meta["manifests"]], [6, 6])

    def test_missing_omission_status_is_not_an_implicit_negative(self):
        del self.fixture.rows[0]["mask_status"]["C"]
        self.fixture.write()
        with self.assertRaisesRegex(eafd.DataContractError, "explicit emitted"):
            self.fixture.prepare()

    def test_duplicate_rgb_hash_under_another_id_cannot_cross_splits(self):
        self.fixture.rows[1]["image_sha256"] = self.fixture.rows[0]["image_sha256"]
        self.fixture.write()
        with self.assertRaisesRegex(eafd.DataContractError, "Duplicate image SHA256"):
            self.fixture.prepare(verify_hashes=False)

    def test_score_threshold_boundaries(self):
        for score, level in ((.249999, None), (.25, "L"), (.499999, "L"), (.5, "M"), (.75, "H")):
            self.assertEqual(eafd._score_level(score), level)
        self.fixture.rows[1]["factor_levels"]["C"] = "H"
        self.fixture.write()
        with self.assertRaisesRegex(eafd.DataContractError, "threshold"):
            self.fixture.prepare()

    def test_bad_binary_union_count_missing_and_roi_are_rejected(self):
        records, _ = self.fixture.prepare()
        positive = next(r for r in records if r["combo"] == "C")
        store = eafd.SampleStore(self.fixture.data, cache_mode="none")
        path = self.fixture.data / positive["mask_paths"]["C"]
        original = np.array(Image.open(path))
        altered = original.copy()
        altered[5, 4] = 127
        Image.fromarray(altered).save(path)
        with self.assertRaisesRegex(eafd.DataContractError, "values other"):
            store.load(positive)
        Image.fromarray(original).save(path)
        wrong_count = copy.deepcopy(positive)
        wrong_count["factor_pixel_counts"]["C"] += 1
        with self.assertRaisesRegex(eafd.DataContractError, "pixel count"):
            store.load(wrong_count)
        wrong_roi = copy.deepcopy(positive)
        wrong_roi["specimen_pixel_count"] -= 1
        with self.assertRaisesRegex(eafd.DataContractError, "denominator"):
            store.load(wrong_roi)
        altered = original.copy()
        altered[4, 4], altered[0, 0] = 255, 0
        Image.fromarray(altered).save(path)
        with self.assertRaisesRegex(eafd.DataContractError, "outside"):
            store.load(positive)
        altered = original.copy()
        altered[4, 4], altered[3, 4] = 255, 0
        Image.fromarray(altered).save(path)
        with self.assertRaisesRegex(eafd.DataContractError, "must equal"):
            store.load(positive)
        missing = copy.deepcopy(positive)
        missing["mask_paths"]["C"] = "masks/absent.png"
        with self.assertRaises(FileNotFoundError):
            store.load(missing)

    def test_cache_lossless_bounded_pickle_safe_and_invalidation(self):
        records, _ = self.fixture.prepare()
        record = next(r for r in records if r["combo"] == "CFGD")
        source = eafd.SampleStore(self.fixture.data, "none").load(record)
        ram = eafd.SampleStore(self.fixture.data, "ram", ram_cache_mb=.003)
        for item in records:
            ram.load(item)
        self.assertLessEqual(ram._ram_bytes, ram.ram_limit)
        restored = pickle.loads(pickle.dumps(ram))
        self.assertEqual(len(restored._lru), 0)
        disk = eafd.SampleStore(self.fixture.data, "disk", self.fixture.root / "cache")
        first = disk.load(record)
        second = disk.load(record)
        for expected, actual in zip(source, second):
            np.testing.assert_array_equal(expected, actual)
        self.assertIsInstance(first[0], np.memmap)
        old_keys = list((self.fixture.root / "cache").glob("*/*.npy"))
        packed = np.load(old_keys[0], mmap_mode="r", allow_pickle=False)
        self.assertEqual(packed.shape, (16, 20, 4))
        self.assertEqual(packed.dtype, np.uint8)
        Image.fromarray(np.full((16, 20, 3), 7, np.uint8)).save(self.fixture.data / record["image_path"])
        changed = disk.load(record)
        self.assertTrue(np.all(changed[0] == 7))
        self.assertEqual(len(list((self.fixture.root / "cache").glob("*/*.npy"))), 2)
        strict = eafd.SampleStore(self.fixture.data, "disk", self.fixture.root / "cache", verify_hashes=True)
        with self.assertRaisesRegex(eafd.DataContractError, "SHA256"):
            strict.load(record)

    def test_tiles_epoch_seed_worker_independent_geometry_padding_and_c_crop(self):
        records, _ = self.fixture.prepare()
        record = next(r for r in records if r["combo"] == "CFGD")
        store = eafd.SampleStore(self.fixture.data, "ram")
        dataset = eafd.TileDataset([record], store, tile_size=8, tiles_per_image=4,
                                   seed=23, crop_c_probability=1, brightness=0, contrast=0, saturation=0)
        first, again = dataset[(0, 4)], dataset[(0, 4)]
        for field in ("image", "target", "valid"):
            torch.testing.assert_close(first[field], again[field], rtol=0, atol=0)
        self.assertGreater(first["target"][0].sum().item(), 0)
        self.assertEqual(first["image"].shape, (3, 8, 8))
        self.assertEqual(first["target"].dtype, torch.float32)
        self.assertTrue(torch.all(first["target"] <= first["valid"]))
        torch.testing.assert_close(dataset[0]["target"], dataset[(0, 0)]["target"], rtol=0, atol=0)
        from torch.utils.data import DataLoader
        schedule = [(index, 3) for index in range(len(dataset))]
        expected = list(DataLoader(dataset, batch_size=1, sampler=schedule, num_workers=0))
        actual = list(DataLoader(dataset, batch_size=1, sampler=schedule, num_workers=2))
        for one, two in zip(expected, actual):
            for field in ("image", "target", "valid"):
                torch.testing.assert_close(one[field], two[field], rtol=0, atol=0)
        padded = eafd.TileDataset([record], store, tile_size=32, augment=False)[0]
        self.assertEqual(padded["valid"].sum().item(), self.fixture.roi.sum())
        self.assertEqual(padded["valid"][:, 16:].sum().item(), 0)
        self.assertEqual(padded["target"][:, :, 20:].sum().item(), 0)

    def test_source_subset_promise_is_validated_not_imposed_without_policy(self):
        records, _ = self.fixture.prepare()
        record = next(r for r in records if r["combo"] == "CFGD")
        path = self.fixture.data / record["mask_paths"]["D"]
        altered = np.array(Image.open(path))
        altered[8, 4], altered[11, 4] = 255, 0  # Move D to a C/G pixel outside F, keeping union/counts.
        Image.fromarray(altered).save(path)
        store = eafd.SampleStore(self.fixture.data, "none")
        with self.assertRaisesRegex(eafd.DataContractError, "postcondition"):
            store.load(record)
        no_promise = dict(record, d_subset_f_required=False)
        store.load(no_promise)

    def test_corrupt_valid_cache_bit_is_rebuilt_from_valid_sources(self):
        records, _ = self.fixture.prepare()
        record = next(r for r in records if r["combo"] == "CFGD")
        cache = self.fixture.root / "cache"
        store = eafd.SampleStore(self.fixture.data, "disk", cache)
        expected = store.load(record)
        path = next(cache.glob("*/*.npy"))
        packed = np.load(path, mmap_mode="r+")
        packed[0, 0, 3] = 1  # Valid defined C bit, but outside ROI and counts differ.
        packed.flush()
        del packed
        with self.assertWarnsRegex(UserWarning, "Rebuilding corrupt"):
            restored = store.load(record)
        clean = eafd.SampleStore(self.fixture.data, "none").load(record)
        for one, two in zip(clean, restored):
            np.testing.assert_array_equal(one, two)

    def test_limit_requires_exact_smoke_split_and_metadata_tamper_is_detected(self):
        with self.assertRaisesRegex(eafd.DataContractError, "exact counts"):
            self.fixture.prepare(limit=4)
        self.fixture.prepare(limit=4, train_count=3, val_count=1)
        path = self.fixture.index / "splits.json"
        values = json.loads(path.read_text())
        values["val"][0] = values["train"][0]
        path.write_text(json.dumps(values))
        with self.assertRaisesRegex(eafd.DataContractError, "hash mismatch"):
            eafd.load_index(self.fixture.index, "train")

    def test_authoritative_background_roi_relocation_cover_and_export(self):
        artifacts = self.fixture.root / "relocated_backgrounds"
        artifacts.mkdir()
        original = np.zeros((9, 13), np.uint8)
        original[1:8, 1:12] = 255
        source = artifacts / "prepared_roi.png"
        Image.fromarray(original).save(source)
        scale = max(20 / 13, 16 / 9)
        width, height = max(20, round(13 * scale)), max(16, round(9 * scale))
        left, top = (width - 20) // 2, (height - 16) // 2
        expected = np.asarray(Image.fromarray(original).resize((width, height), Image.Resampling.NEAREST)
                              .crop((left, top, left + 20, top + 16))) == 255
        policy = "production_nominal_radial_ellipse_v1"
        semantic = hashlib.sha256(policy.encode())
        semantic.update((9).to_bytes(4, "big") + (13).to_bytes(4, "big"))
        semantic.update(np.packbits(original == 255, bitorder="big").tobytes())
        document = {"artifact_root": "/old/nonexistent/server/path", "dataset_fingerprint": "bg-fixture",
                    "samples": [{"sample_id": "bg", "specimen_roi_path": "prepared_roi.png",
                                 "specimen_pixel_count": int((original == 255).sum()),
                                 "specimen_roi_policy_id": policy,
                                 "specimen_roi_sha256": semantic.hexdigest(),
                                 "specimen_roi_file_sha256": digest(source)}]}
        manifest = self.fixture.root / "background_manifest.json"
        manifest.write_text(json.dumps(document, indent=2))
        canonical_digest = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                                    ensure_ascii=False).encode()).hexdigest()
        self.assertNotEqual(digest(manifest), canonical_digest)
        for row in self.fixture.rows:
            row["background_manifest_sha256"] = canonical_digest
            row["specimen_pixel_count"] = int(expected.sum())
        self.fixture.write()
        records, meta = self.fixture.prepare(roi_dir=None, background_manifest=manifest,
                                              background_artifact_root=artifacts)
        self.assertEqual(meta["roi_count"], 1)
        _, _, actual = eafd.SampleStore(self.fixture.data, "none").load(records[0])
        np.testing.assert_array_equal(actual, expected)
        source.rename(artifacts / "moved_after_preparation.png")
        # Exported authoritative ROI makes subsequent training independent of the old artifact directory.
        _, _, still = eafd.SampleStore(self.fixture.data, "none", verify_hashes=True).load(records[0])
        np.testing.assert_array_equal(still, expected)

    def test_no_roi_inference_and_cache_warm_is_explicit(self):
        with self.assertRaisesRegex(eafd.DataContractError, "ROI inference"):
            self.fixture.prepare(roi_dir=None)
        with self.assertRaisesRegex(ValueError, "requires --cache-mode disk"):
            self.fixture.prepare(build_cache=True)
        cache = self.fixture.root / "cache"
        records, meta = self.fixture.prepare(build_cache=True, cache_mode="disk", cache_dir=cache)
        self.assertTrue(meta["cache_built"])
        self.assertEqual(len(list(cache.glob("*/*.npy"))), len(records))


if __name__ == "__main__":
    unittest.main()
