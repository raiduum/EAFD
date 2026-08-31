from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from eafd_raw_synthesis.background_index import (
    BACKGROUND_ARTIFACT_DIRECTORY,
    BACKGROUND_MANIFEST_FILENAME,
    discover_background_sources,
    load_background_manifest,
    prepare_background_manifest,
    validate_background_manifest,
    validate_background_manifest_value,
)
from eafd_raw_synthesis.constants import FACTORS, SPECIMEN_ROI_POLICY
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.mask_io import load_specimen_roi
from eafd_raw_synthesis.specimen_roi import specimen_roi_sha256
from eafd_raw_synthesis.utils import (
    sha256_file,
    stable_digest,
    write_json_new_atomic as real_write_json_new_atomic,
)

from helpers import write_rgb


class BackgroundIndexTests(unittest.TestCase):
    def test_prepares_source_only_clean_manifest_and_sealed_rois(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "Normal"
            work = root / "eafd_work" / "Normal"
            (raw / "nested").mkdir(parents=True)
            write_rgb(raw / "normal-b.png", width=112, height=96)
            write_rgb(raw / "nested" / "normal-a.jpg", width=96, height=104)

            # Supported-image derivatives and masks must not become sources.
            write_rgb(raw / "normal-b_F_H.png")
            write_rgb(raw / "normal-b_specimen_roi.png")
            (raw / "masks").mkdir()
            write_rgb(raw / "masks" / "unrelated.png")
            write_rgb(raw / ".hidden.png")

            manifest = prepare_background_manifest(raw, work)

            self.assertEqual(
                manifest["schema_version"], "eafd.background_manifest.v1"
            )
            self.assertEqual(manifest["role"], "clean_backgrounds")
            self.assertEqual(manifest["raw_root"], raw.resolve().as_posix())
            self.assertEqual(
                manifest["root_locator"],
                {
                    "contract": "manifest_relative_v1",
                    "raw_root_relative_to_manifest": "../../Normal",
                    "artifact_root_relative_to_manifest": "background_artifacts",
                },
            )
            artifact_root = Path(manifest["artifact_root"])
            self.assertEqual(
                artifact_root, (work / BACKGROUND_ARTIFACT_DIRECTORY).resolve()
            )
            self.assertEqual(
                [sample["sample_id"] for sample in manifest["samples"]],
                ["normal-a", "normal-b"],
            )
            self.assertEqual(manifest["summary"]["factor_mask_count"], 0)
            self.assertEqual(
                manifest["specimen_roi_policy_fingerprint"],
                stable_digest(SPECIMEN_ROI_POLICY),
            )
            self.assertEqual(
                manifest["runtime_fingerprint"], stable_digest(manifest["runtime"])
            )
            self.assertTrue(manifest["dataset_fingerprint"])

            for sample in manifest["samples"]:
                self.assertEqual(sample["source_role"], "clean")
                self.assertEqual(
                    sample["clean_provenance"],
                    "declared_normal_background_only",
                )
                self.assertEqual(
                    sample["factor_scores"], {factor: 0.0 for factor in FACTORS}
                )
                self.assertEqual(
                    sample["factor_mask_paths"],
                    {factor: None for factor in FACTORS},
                )
                self.assertEqual(sample["overall_score"], 0.0)
                self.assertIsNone(sample["overall_mask_path"])
                self.assertEqual(
                    sample["source_sha256"], sample["image_sha256"]
                )
                self.assertEqual(
                    sample["specimen_roi_source_sha256"],
                    sample["image_sha256"],
                )
                roi_path = artifact_root / sample["specimen_roi_path"]
                self.assertEqual(
                    sha256_file(roi_path), sample["specimen_roi_file_sha256"]
                )
                roi = load_specimen_roi(
                    roi_path,
                    expected_size=(sample["width"], sample["height"]),
                    expected_sha256=sample["specimen_roi_file_sha256"],
                )
                self.assertEqual(int(np.count_nonzero(roi)), sample["specimen_pixel_count"])
                self.assertEqual(
                    specimen_roi_sha256(roi), sample["specimen_roi_sha256"]
                )

            persisted = json.loads(
                (work / BACKGROUND_MANIFEST_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(persisted, manifest)
            self.assertEqual(load_background_manifest(work / BACKGROUND_MANIFEST_FILENAME), manifest)
            self.assertIs(validate_background_manifest_value(manifest), manifest)
            self.assertIs(validate_background_manifest(manifest), manifest)

    def test_manifest_and_sources_relocate_as_one_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            raw = bundle / "Normal"
            work = bundle / "eafd_work" / "Normal"
            raw.mkdir(parents=True)
            write_rgb(raw / "normal.png", width=96, height=96)
            prepared = prepare_background_manifest(raw, work)
            old_raw_root = prepared["raw_root"]

            moved = root / "moved"
            bundle.rename(moved)
            moved_manifest = moved / "eafd_work" / "Normal" / (
                BACKGROUND_MANIFEST_FILENAME
            )
            loaded = load_background_manifest(moved_manifest)

            self.assertFalse(Path(old_raw_root).exists())
            self.assertEqual(
                loaded["raw_root"], (moved / "Normal").resolve().as_posix()
            )
            self.assertEqual(
                loaded["artifact_root"],
                (
                    moved
                    / "eafd_work"
                    / "Normal"
                    / BACKGROUND_ARTIFACT_DIRECTORY
                ).resolve().as_posix(),
            )
            self.assertEqual(loaded["dataset_fingerprint"], prepared["dataset_fingerprint"])

    def test_discovery_is_deterministic_and_duplicate_stems_are_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "Normal"
            (raw / "z").mkdir(parents=True)
            (raw / "a").mkdir()
            write_rgb(raw / "z" / "Sample.png")
            write_rgb(raw / "a" / "sample.jpg")

            with self.assertRaisesRegex(
                InputContractError, "DUPLICATE_BACKGROUND_SAMPLE_ID"
            ):
                discover_background_sources(raw)

    def test_decode_failure_does_not_publish_manifest_or_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "Normal"
            work = root / "work"
            raw.mkdir()
            (raw / "broken.png").write_bytes(b"not an image")

            with self.assertRaisesRegex(
                InputContractError, "BACKGROUND_SOURCE_DECODE_FAILED"
            ):
                prepare_background_manifest(raw, work)

            self.assertFalse((work / BACKGROUND_MANIFEST_FILENAME).exists())
            self.assertFalse((work / BACKGROUND_ARTIFACT_DIRECTORY).exists())

    def test_existing_outputs_are_fail_closed_and_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "Normal"
            work = root / "work"
            raw.mkdir()
            write_rgb(raw / "normal.png", width=96, height=96)
            prepare_background_manifest(raw, work)
            manifest_path = work / BACKGROUND_MANIFEST_FILENAME
            manifest_bytes = manifest_path.read_bytes()
            roi_path = next((work / BACKGROUND_ARTIFACT_DIRECTORY).rglob("*.png"))
            roi_bytes = roi_path.read_bytes()

            with self.assertRaisesRegex(
                InputContractError, "BACKGROUND_MANIFEST_ALREADY_EXISTS"
            ):
                prepare_background_manifest(raw, work)

            self.assertEqual(manifest_path.read_bytes(), manifest_bytes)
            self.assertEqual(roi_path.read_bytes(), roi_bytes)

    def test_manifest_publication_failure_rolls_back_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "Normal"
            work = root / "work"
            raw.mkdir()
            write_rgb(raw / "normal.png", width=96, height=96)

            def publish_then_fail(path: Path, value: object) -> None:
                real_write_json_new_atomic(path, value)
                raise OSError("injected post-link failure")

            with patch(
                "eafd_raw_synthesis.background_index.write_json_new_atomic",
                side_effect=publish_then_fail,
            ):
                with self.assertRaisesRegex(OSError, "injected post-link failure"):
                    prepare_background_manifest(raw, work)

            self.assertFalse((work / BACKGROUND_MANIFEST_FILENAME).exists())
            self.assertFalse((work / BACKGROUND_ARTIFACT_DIRECTORY).exists())

    def test_loader_rejects_tampered_roi_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "Normal"
            work = root / "work"
            raw.mkdir()
            write_rgb(raw / "normal.png", width=96, height=96)
            manifest = prepare_background_manifest(raw, work)
            sample = manifest["samples"][0]
            roi_path = Path(manifest["artifact_root"]) / sample["specimen_roi_path"]
            with Image.open(roi_path) as opened:
                values = np.asarray(opened.convert("L"), dtype=np.uint8).copy()
            values[0, 0] = 255 - values[0, 0]
            Image.fromarray(values).save(roi_path, format="PNG")

            with self.assertRaisesRegex(
                InputContractError, "SPECIMEN_ROI_HASH_MISMATCH_AFTER_INDEX"
            ):
                load_background_manifest(work / BACKGROUND_MANIFEST_FILENAME)


if __name__ == "__main__":
    unittest.main()
