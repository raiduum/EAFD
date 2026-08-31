from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.roi_seal import seal_production_rois

from helpers import write_complete_sample


class ProductionRoiSealTests(unittest.TestCase):
    def test_seal_adds_portable_authoritative_roi_and_indexes_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            write_complete_sample(root, "-20_11_16", width=128, height=96)
            source_manifest = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(source_manifest.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency.pop("production_roi")
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            source_manifest.write_text(json.dumps(rows))

            portable_manifest = root / "EAFD_portable_mask_manifest.json"
            summary = seal_production_rois(
                root,
                source_manifest,
                portable_manifest,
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


if __name__ == "__main__":
    unittest.main()
