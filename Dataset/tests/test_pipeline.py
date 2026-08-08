from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from eafd_dataset.config import load_config
from eafd_dataset.exceptions import OutputExistsError
from eafd_dataset.pipeline import create_preview, generate_dataset, index_dataset, validate_run
from eafd_dataset.utils import iter_jsonl, write_jsonl


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        self.config["synthesis"]["min_long_side"] = 128
        self.config["synthesis"]["max_long_side"] = 128
        self.config["synthesis"]["variants_per_source"] = 1

    def test_end_to_end_balanced_scenario_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            run = Path(directory) / "run"
            root.mkdir()
            rows = []
            for folder_name, value in (("A-20-0", 95), ("A-(-5)-0", 135)):
                folder = root / folder_name
                folder.mkdir()
                Image.new("RGB", (128, 128), (value, value + 5, value + 10)).save(folder / "1X.jpg")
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

            index_dataset(root, metadata, run, self.config)
            generation = generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                self.config,
                variants=1,
            )
            self.assertEqual(generation["record_count"], 2)
            self.assertTrue(generation["scenario_frequency_balance_across_classes"])
            validation = validate_run(run)
            self.assertTrue(validation["valid"])
            run_metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_metadata["status"], "validated")
            preview = create_preview(run, run / "qc" / "preview.png", limit=2, tile_size=96)
            self.assertTrue(preview.is_file())
            images = list((run / "images").rglob("*.jpg"))
            self.assertEqual(len(images), 2)
            self.assertTrue(all("control" not in image.name for image in images))
            self.assertTrue(all("-5" not in image.name for image in images))

    def test_crossfit_output_is_self_describing_and_validatable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            indexed_run = Path(directory) / "indexed"
            fold_run = Path(directory) / "fold"
            root.mkdir()
            rows = []
            for folder_name, value in (("A-20-0", 95), ("A-(-5)-0", 135)):
                folder = root / folder_name
                folder.mkdir()
                Image.new("RGB", (128, 128), (value, value + 5, value + 10)).save(
                    folder / "1X.jpg"
                )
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

            index_dataset(root, metadata, indexed_run, self.config)
            sources = list(iter_jsonl(indexed_run / "manifests" / "source.jsonl"))
            exclude_fold = next(
                item["fold_id"]
                for item in sources
                if any(other["fold_id"] != item["fold_id"] for other in sources)
            )
            generate_dataset(
                indexed_run / "manifests" / "source.jsonl",
                root,
                fold_run,
                self.config,
                variants=1,
                exclude_fold=exclude_fold,
            )

            self.assertTrue((fold_run / "run.json").is_file())
            self.assertTrue((fold_run / "manifests" / "source.jsonl").is_file())
            selected = list(
                iter_jsonl(fold_run / "manifests" / "generation_sources.jsonl")
            )
            self.assertTrue(selected)
            self.assertTrue(all(item["fold_id"] != exclude_fold for item in selected))
            self.assertTrue(validate_run(fold_run)["valid"])

            synthetic_path = fold_run / "manifests" / "synthetic.jsonl"
            synthetic = list(iter_jsonl(synthetic_path))
            held_out = next(item for item in sources if item["fold_id"] == exclude_fold)
            synthetic[0]["source_uid"] = held_out["source_uid"]
            synthetic_path.write_text(
                "".join(json.dumps(item) + "\n" for item in synthetic),
                encoding="utf-8",
            )
            invalid = validate_run(fold_run)
            self.assertFalse(invalid["valid"])
            self.assertIn("source_not_selected_for_generation", invalid["issue_counts"])

    def test_resume_rejects_non_deterministic_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            run = Path(directory) / "run"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (95, 100, 105)).save(folder / "1X.jpg")
            metadata = root / "brightness.csv"
            with metadata.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["folder_name", "specimen_no", "x_brightness"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "folder_name": "A-20-0",
                        "specimen_no": 1,
                        "x_brightness": 45,
                    }
                )

            index_dataset(root, metadata, run, self.config)
            generate_dataset(
                run / "manifests" / "source.jsonl", root, run, self.config, variants=1
            )
            resumed = generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                self.config,
                variants=1,
                resume=True,
            )
            self.assertEqual(resumed["record_count"], 1)
            output = next((run / "images").rglob("*.jpg"))
            output.write_bytes(b"not the deterministic image")
            with self.assertRaises(OutputExistsError):
                generate_dataset(
                    run / "manifests" / "source.jsonl",
                    root,
                    run,
                    self.config,
                    variants=1,
                    resume=True,
                )

    def test_variants_must_be_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            run = Path(directory) / "run"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (95, 100, 105)).save(folder / "1X.jpg")
            metadata = root / "brightness.csv"
            with metadata.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=["folder_name", "specimen_no", "x_brightness"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "folder_name": "A-20-0",
                        "specimen_no": 1,
                        "x_brightness": 45,
                    }
                )

            index_dataset(root, metadata, run, self.config)
            with self.assertRaises(ValueError):
                generate_dataset(
                    run / "manifests" / "source.jsonl",
                    root,
                    run,
                    self.config,
                    variants=0,
                )

    def test_validation_caps_issue_examples_but_preserves_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            manifests = run / "manifests"
            manifests.mkdir(parents=True)
            source = {
                "schema_version": "1.0",
                "source_uid": "source_abc",
                "source_asset_sha256": "1" * 64,
                "source_path": "A-20-0/1X.jpg",
                "specimen_no": 1,
                "view_type": "X",
                "view_role": "source",
                "specimen_group_id": "specimen_abc",
                "split_group_id": "specimen_abc",
                "fold_id": 0,
                "metadata_match_status": "exact",
                "eligible_for_synthesis": True,
            }
            write_jsonl(manifests / "source.jsonl", [source])
            write_jsonl(manifests / "generation_sources.jsonl", [source])
            synthetic = (
                {
                    "schema_version": "1.0",
                    "synthetic_uid": f"synthetic_{index:08x}",
                    "source_uid": "source_abc",
                    "scenario_id": "scenario_1",
                    "scenario_profile": "field",
                    "scenario_severity": 0.5,
                    "output_path": f"images/missing_{index}.jpg",
                    "output_sha256": "0" * 64,
                    "surface_signal_policy": "source_morphology_not_synthesized",
                    "transform_trace": [],
                    "exposure_class": "control",
                    "generic_observability": "gradable",
                    "observability_basis": "generic_surface_visibility_without_damage_mask",
                    "damage_evidence_status": "unknown_without_damage_mask",
                    "qc_status": "pass",
                }
                for index in range(1001)
            )
            write_jsonl(manifests / "synthetic.jsonl", synthetic)

            result = validate_run(run)

            self.assertFalse(result["valid"])
            self.assertEqual(result["issue_counts"]["missing_output"], 1001)
            self.assertEqual(result["issue_total_count"], 1001)
            self.assertEqual(result["issues_truncated_count"], 1)
            self.assertEqual(len(result["issues"]), 1000)


if __name__ == "__main__":
    unittest.main()
