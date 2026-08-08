from __future__ import annotations

import csv
import copy
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from eafd_dataset.config import load_config, refresh_config_hashes
from eafd_dataset.execution import ordered_bounded_process_map
from eafd_dataset.exceptions import OutputExistsError
from eafd_dataset.pipeline import generate_dataset, index_dataset, validate_run
from eafd_dataset.utils import iter_jsonl, write_jsonl


def _identity(value: int) -> int:
    return value


class ExecutionTests(unittest.TestCase):
    def _fixture(self, directory: Path):
        root = directory / "raw"
        root.mkdir()
        rows = []
        for folder_name, value in (("A-20-0", 92), ("A-(-5)-0", 128)):
            folder = root / folder_name
            folder.mkdir()
            image = Image.new("RGB", (160, 160), (value, value + 7, value + 13))
            image.save(folder / "1X.jpg")
            rows.append(
                {
                    "folder_name": folder_name,
                    "specimen_no": 1,
                    "x_brightness": 45,
                    "y1": 40,
                    "y2": 41,
                    "y3": 42,
                    "y4": 43,
                    "y5": 44,
                    "y6": 45,
                }
            )
        metadata = root / "brightness.csv"
        with metadata.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        config["synthesis"]["min_long_side"] = 160
        config["synthesis"]["max_long_side"] = 160
        config["synthesis"]["variants_per_source"] = 3
        refresh_config_hashes(config)
        return root, metadata, config

    def test_worker_count_does_not_change_images_masks_or_canonical_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, metadata, config = self._fixture(base)
            serial = base / "serial"
            parallel = base / "parallel"
            index_dataset(root, metadata, serial, config)
            index_dataset(root, metadata, parallel, config)
            generate_dataset(
                serial / "manifests" / "source.jsonl",
                root,
                serial,
                config,
                variants=3,
                workers=1,
            )
            parallel_config = copy.deepcopy(config)
            parallel_config["execution"]["workers"] = 2
            parallel_config["execution"]["max_in_flight"] = 4
            refresh_config_hashes(parallel_config)
            generate_dataset(
                parallel / "manifests" / "source.jsonl",
                root,
                parallel,
                parallel_config,
                variants=3,
            )
            self.assertEqual(
                (serial / "manifests" / "synthetic.jsonl").read_bytes(),
                (parallel / "manifests" / "synthetic.jsonl").read_bytes(),
            )
            serial_records = list(iter_jsonl(serial / "manifests" / "synthetic.jsonl"))
            parallel_records = list(iter_jsonl(parallel / "manifests" / "synthetic.jsonl"))
            self.assertEqual(len(serial_records), 6)
            for first, second in zip(serial_records, parallel_records):
                self.assertEqual(first["output_sha256"], second["output_sha256"])
                self.assertEqual(first["mask_outputs"], second["mask_outputs"])
                self.assertEqual(
                    (serial / first["output_path"]).read_bytes(),
                    (parallel / second["output_path"]).read_bytes(),
                )
                for mask_name in first["mask_outputs"]:
                    self.assertEqual(
                        (serial / first["mask_outputs"][mask_name]["path"]).read_bytes(),
                        (parallel / second["mask_outputs"][mask_name]["path"]).read_bytes(),
                    )
            self.assertTrue(validate_run(serial)["valid"])
            self.assertTrue(validate_run(parallel)["valid"])
            write_jsonl(
                parallel / "manifests" / "synthetic.jsonl",
                parallel_records[:-1],
                overwrite=True,
            )
            incomplete = validate_run(parallel)
            self.assertFalse(incomplete["valid"])
            self.assertIn(
                "synthetic_source_variant_missing", incomplete["issue_counts"]
            )
            self.assertIn(
                "synthetic_record_count_mismatch", incomplete["issue_counts"]
            )

    def test_fast_ordered_map_submits_and_yields_every_item_repeatedly(self):
        expected = list(range(100))
        for iteration in range(5):
            with self.subTest(iteration=iteration):
                actual = list(
                    ordered_bounded_process_map(
                        _identity,
                        expected,
                        workers=4,
                        max_in_flight=4,
                        start_method="spawn",
                    )
                )
                self.assertEqual(actual, expected)

    def test_resume_reuses_complete_source_checkpoints_and_rejects_mask_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, metadata, config = self._fixture(base)
            run = base / "run"
            index_dataset(root, metadata, run, config)
            generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                config,
                variants=3,
                workers=2,
            )
            resumed = generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                config,
                variants=3,
                workers=1,
                resume=True,
            )
            self.assertEqual(resumed["checkpoint_sources_reused"], 2)
            first = next(iter_jsonl(run / "manifests" / "synthetic.jsonl"))
            mask_path = run / first["mask_outputs"]["valid_surface"]["path"]
            mask_path.write_bytes(b"tampered")
            with self.assertRaises(OutputExistsError):
                generate_dataset(
                    run / "manifests" / "source.jsonl",
                    root,
                    run,
                    config,
                    variants=3,
                    workers=2,
                    resume=True,
                )

    def test_resume_rejects_checkpoint_record_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, metadata, config = self._fixture(base)
            run = base / "run"
            index_dataset(root, metadata, run, config)
            generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                config,
                variants=3,
                workers=2,
            )
            shard = next((run / ".generation" / "shards").glob("*.jsonl"))
            records = list(iter_jsonl(shard))
            records[0]["source_damage_annotation_status"] = "verified_absent"
            write_jsonl(shard, records, overwrite=True)
            with self.assertRaises(OutputExistsError):
                generate_dataset(
                    run / "manifests" / "source.jsonl",
                    root,
                    run,
                    config,
                    variants=3,
                    workers=2,
                    resume=True,
                )

    def test_resume_fingerprint_rejection_preserves_run_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, metadata, config = self._fixture(base)
            run = base / "run"
            index_dataset(root, metadata, run, config)
            source_snapshot = run / "manifests" / "source.jsonl"
            generate_dataset(source_snapshot, root, run, config, variants=3, workers=1)
            before = source_snapshot.read_bytes()

            changed_manifest = base / "changed-source.jsonl"
            changed_sources = list(iter_jsonl(source_snapshot))
            changed_sources[0]["source_damage_annotation_status"] = "verified_absent"
            write_jsonl(changed_manifest, changed_sources)
            with self.assertRaises(OutputExistsError):
                generate_dataset(
                    changed_manifest,
                    root,
                    run,
                    config,
                    variants=3,
                    workers=1,
                    resume=True,
                )
            self.assertEqual(source_snapshot.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
