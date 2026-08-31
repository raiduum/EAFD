from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.roi_seal import seal_production_rois
from eafd_raw_synthesis.specimen_roi import (
    load_production_specimen_roi,
    load_production_specimen_roi_bytes,
)

from helpers import write_complete_sample


class ProductionRoiSealTests(unittest.TestCase):
    @staticmethod
    def _remove_existing_seals(manifest: Path) -> list[dict[str, object]]:
        rows = json.loads(manifest.read_text())
        for row in rows:
            dependency = json.loads(row["dependency_attestation_json"])
            dependency.pop("production_roi")
            row["dependency_attestation_json"] = json.dumps(
                dependency, sort_keys=True
            )
        manifest.write_text(json.dumps(rows))
        return rows

    def test_seal_adds_portable_authoritative_roi_and_indexes_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)

            portable_manifest = root / "EAFD_portable_mask_manifest.json"
            artifact_directory = ".eafd_batch/portable_test_v1"
            summary = seal_production_rois(
                root,
                source_manifest,
                portable_manifest,
                artifact_directory=artifact_directory,
            )
            self.assertEqual(summary["artifact_count"], 1)
            self.assertGreater(summary["artifact_bytes"], 0)

            sealed_rows = json.loads(portable_manifest.read_text())
            attestations = {
                row["dependency_attestation_json"] for row in sealed_rows
            }
            self.assertEqual(len(attestations), 1)
            production = json.loads(attestations.pop())["production_roi"]
            self.assertFalse(Path(production["path"]).is_absolute())
            self.assertTrue((root / production["path"]).is_file())
            self.assertTrue(production["generator_policy_fingerprint"])
            self.assertTrue(production["producer_runtime_fingerprint"])
            self.assertTrue(production["producer_runtime"])

            manifest = index_raw_folder(
                root,
                config=load_config(),
                annotation_manifest_path=portable_manifest,
            )
            sample = manifest["samples"][0]
            self.assertEqual(
                sample["specimen_roi_path"],
                production["path"],
            )
            self.assertEqual(
                sample["specimen_roi_file_sha256"],
                production["file_sha256"],
            )

    def test_dedicated_artifact_directory_prevents_raw_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            raw_path = root / "-20_11_16.png"
            original = raw_path.read_bytes()

            with self.assertRaisesRegex(
                InputContractError,
                "PRODUCTION_ROI_ARTIFACT_DIR_MUST_BE_DEDICATED_BATCH_SUBDIR",
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    root / "portable.json",
                    artifact_directory=".",
                )
            self.assertEqual(raw_path.read_bytes(), original)

    def test_output_manifest_cannot_replace_raw_or_label_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(
                root,
                "-20_11_16",
                width=96,
                height=96,
                factor_masks={"F": factor},
            )
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            targets = [root / "-20_11_16.png", next(root.glob("*_F_*.png"))]
            for index, target in enumerate(targets):
                original = target.read_bytes()
                with self.assertRaises(InputContractError):
                    seal_production_rois(
                        root,
                        source_manifest,
                        target,
                        artifact_directory=f".eafd_batch/collision_{index}",
                    )
                self.assertEqual(target.read_bytes(), original)

    def test_output_manifest_cannot_use_internal_lock_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            artifact_root = root / ".eafd_batch" / "locked_v1"
            lock_path = artifact_root.with_name(f".{artifact_root.name}.seal.lock")

            with self.assertRaisesRegex(
                InputContractError,
                "ROI_SEAL_OUTPUT_MANIFEST_MUST_BE_JSON|"
                "ROI_SEAL_OUTPUT_MANIFEST_MUST_NOT_USE_BATCH_INTERNAL_PATH",
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    lock_path,
                    artifact_directory=artifact_root,
                )
            self.assertFalse(artifact_root.exists())
            self.assertFalse(lock_path.exists())

    def test_existing_output_manifest_is_not_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            output = root / "portable.json"
            output.write_text("preserve me")

            with self.assertRaisesRegex(
                InputContractError, "ROI_SEAL_OUTPUT_MANIFEST_ALREADY_EXISTS"
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    output,
                    artifact_directory=".eafd_batch/existing_output_v1",
                )
            self.assertEqual(output.read_text(), "preserve me")

    def test_existing_seal_is_never_resealed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            artifact_root = root / ".eafd_batch" / "refuse_reseal_v1"

            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_ALREADY_SEALED"
            ):
                seal_production_rois(
                    root,
                    root / "EAFD_all_mask_manifest.json",
                    root / "portable.json",
                    artifact_directory=artifact_root,
                )
            self.assertFalse(artifact_root.exists())

    def test_runtime_mismatch_rejects_same_area_first_time_seal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            rows = self._remove_existing_seals(source_manifest)
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency["pipeline"]["runtime"]["machine"] = "other-architecture"
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            source_manifest.write_text(json.dumps(rows))
            artifact_root = root / ".eafd_batch" / "wrong_runtime_v1"

            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_PRODUCER_RUNTIME_MISMATCH"
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    root / "portable.json",
                    artifact_directory=artifact_root,
                )
            self.assertFalse(artifact_root.exists())

    def test_same_area_different_geometry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            production = load_production_specimen_roi(root / "-20_11_16.png")
            shifted = np.roll(production, shift=1, axis=1)
            self.assertEqual(int(shifted.sum()), int(production.sum()))
            self.assertFalse(np.array_equal(shifted, production))
            artifact_root = root / ".eafd_batch" / "wrong_geometry_v1"

            with patch(
                "eafd_raw_synthesis.roi_seal.load_production_specimen_roi_bytes",
                return_value=shifted,
            ):
                with self.assertRaisesRegex(
                    InputContractError,
                    "PRODUCTION_ROI_GEOMETRY_NOT_INDEPENDENTLY_ATTESTED",
                ):
                    seal_production_rois(
                        root,
                        source_manifest,
                        root / "portable.json",
                        artifact_directory=artifact_root,
                    )
            self.assertFalse(artifact_root.exists())

    def test_hash_and_roi_decode_use_the_same_captured_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            raw_path = root / "-20_11_16.png"
            original_bytes = raw_path.read_bytes()

            def swap_path_while_decoding(
                payload: bytes,
                *,
                expected_size: tuple[int, int] | None = None,
                source_label: str = "",
            ) -> np.ndarray:
                self.assertEqual(payload, original_bytes)
                raw_path.write_bytes(b"temporary path replacement")
                try:
                    return load_production_specimen_roi_bytes(
                        payload,
                        expected_size=expected_size,
                        source_label=source_label,
                    )
                finally:
                    raw_path.write_bytes(original_bytes)

            with patch(
                "eafd_raw_synthesis.roi_seal.load_production_specimen_roi_bytes",
                side_effect=swap_path_while_decoding,
            ):
                summary = seal_production_rois(
                    root,
                    source_manifest,
                    root / "portable.json",
                    artifact_directory=".eafd_batch/captured_bytes_v1",
                )
            self.assertEqual(summary["artifact_count"], 1)
            self.assertEqual(raw_path.read_bytes(), original_bytes)

    def test_batch_parent_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            self._remove_existing_seals(source_manifest)
            shutil.rmtree(root / ".eafd_batch")
            (root / ".eafd_batch").symlink_to(root, target_is_directory=True)

            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_BATCH_DIR_MUST_NOT_BE_SYMLINK"
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    root / "portable.json",
                    artifact_directory=".eafd_batch/escaped_v1",
                )
            self.assertFalse((root / "escaped_v1").exists())

    def test_failed_batch_publishes_no_partial_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            write_complete_sample(root, "-20_11_17", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            rows = self._remove_existing_seals(source_manifest)
            for row in rows:
                if row["raw_filename"] == "-20_11_17.png":
                    row["raw_source_sha256"] = "0" * 64
            source_manifest.write_text(json.dumps(rows))
            artifact_root = root / ".eafd_batch" / "partial_batch_v1"

            with self.assertRaisesRegex(
                InputContractError, "RAW_HASH_MISMATCH_FOR_ROI_SEAL"
            ):
                seal_production_rois(
                    root,
                    source_manifest,
                    root / "portable.json",
                    artifact_directory=artifact_root,
                )
            self.assertFalse(artifact_root.exists())
            self.assertFalse((root / "portable.json").exists())
            self.assertEqual(
                list(artifact_root.parent.glob(".partial_batch_v1.staging-*")),
                [],
            )


if __name__ == "__main__":
    unittest.main()
