from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_dataset.config import load_config
from eafd_dataset.exceptions import MappingError, OutputExistsError
from eafd_dataset.pipeline import (
    _damage_classification,
    create_preview,
    generate_dataset,
    index_dataset,
    validate_run,
)
from eafd_dataset.utils import iter_jsonl, sha256_file, write_json, write_jsonl


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        self.config["synthesis"]["min_long_side"] = 128
        self.config["synthesis"]["max_long_side"] = 128
        self.config["synthesis"]["variants_per_source"] = 1

    def test_early_freeze_classification_contract_has_four_evidence_levels(self):
        policy = self.config["damage"]["evidence_policy"]
        empty = np.zeros((128, 128), dtype=np.uint8)
        crack = empty.copy()
        crack[np.arange(30, 70), np.arange(30, 70)] = 1
        noncrack = empty.copy()
        noncrack[40:80, 40:80] = 1
        masks = {
            "paste_discontinuity": empty,
            "delamination": empty,
            "granulation": empty,
            "crack": crack,
            "surface_loss": empty,
        }
        definite = _damage_classification(
            {"source_damage_target": None},
            requested_early_freeze_evidence_level="definite",
            visible_damage_masks=masks,
            evidence_policy=policy,
        )
        self.assertEqual(definite[:5], (1, "damage", "valid_connected_microcrack_component", "definite", "valid_connected_microcrack_component"))

        masks["crack"] = empty
        masks["granulation"] = noncrack
        possible = _damage_classification(
            {"source_damage_target": None},
            requested_early_freeze_evidence_level="possible",
            visible_damage_masks=masks,
            evidence_policy=policy,
        )
        self.assertEqual(possible[0], None)
        self.assertEqual(possible[3:5], ("possible", "noncrack_factor_evidence_only"))

        masks["granulation"] = empty
        none = _damage_classification(
            {"source_damage_target": None, "source_damage_annotation_status": "verified_absent"},
            requested_early_freeze_evidence_level="none",
            visible_damage_masks=masks,
            evidence_policy=policy,
        )
        self.assertEqual(none[0], 0)
        self.assertEqual(none[3:5], ("none", "known_negative_source_without_visible_damage"))

        unknown = _damage_classification(
            {"source_damage_target": None},
            requested_early_freeze_evidence_level="none",
            visible_damage_masks=masks,
            evidence_policy=policy,
        )
        self.assertEqual(unknown[0], None)
        self.assertEqual(unknown[3:5], ("unknown", "unverified_source_without_visible_damage"))

        failed_definite = _damage_classification(
            {"source_damage_target": 0},
            requested_early_freeze_evidence_level="definite",
            visible_damage_masks=masks,
            evidence_policy=policy,
        )
        self.assertEqual(failed_definite[0], None)
        self.assertEqual(
            failed_definite[3:5],
            ("unknown", "requested_definite_microcrack_missing_or_invalid"),
        )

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
                variants=4,
            )
            self.assertEqual(generation["record_count"], 8)
            self.assertTrue(generation["scenario_frequency_balance_across_classes"])
            validation = validate_run(run)
            self.assertTrue(validation["valid"])
            run_metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_metadata["status"], "validated")
            preview = create_preview(run, run / "qc" / "preview.png", limit=2, tile_size=96)
            self.assertTrue(preview.is_file())
            images = list((run / "images").rglob("*.jpg"))
            self.assertEqual(len(images), 8)
            self.assertTrue(all("control" not in image.name for image in images))
            self.assertTrue(all("-5" not in image.name for image in images))
            synthetic_path = run / "manifests" / "synthetic.jsonl"
            synthetic = list(iter_jsonl(synthetic_path))
            source_snapshot_path = run / "manifests" / "source.jsonl"
            generation_sources_path = (
                run / "manifests" / "generation_sources.jsonl"
            )
            source_snapshot = list(iter_jsonl(source_snapshot_path))
            generation_sources = list(iter_jsonl(generation_sources_path))
            tampered_sources = json.loads(json.dumps(source_snapshot))
            tampered_generation_sources = json.loads(
                json.dumps(generation_sources)
            )
            for records in (tampered_sources, tampered_generation_sources):
                control_source = next(
                    record
                    for record in records
                    if record["exposure_class"] == "control"
                )
                control_source["source_damage_target"] = None
                control_source["source_damage_target_basis"] = None
            write_jsonl(source_snapshot_path, tampered_sources, overwrite=True)
            write_jsonl(
                generation_sources_path,
                tampered_generation_sources,
                overwrite=True,
            )
            invalid_source_provenance = validate_run(run)
            self.assertIn(
                "source_label_contract_invalid",
                invalid_source_provenance["issue_counts"],
            )
            write_jsonl(source_snapshot_path, source_snapshot, overwrite=True)
            write_jsonl(
                generation_sources_path, generation_sources, overwrite=True
            )
            control_record = next(
                record for record in synthetic if record["source_damage_target"] == 0
            )
            unknown_record = next(
                record
                for record in synthetic
                if record["source_damage_target"] is None
            )
            self.assertEqual(
                control_record["supervision_scope"],
                "complete_surface_reference",
            )
            self.assertEqual(
                unknown_record["supervision_scope"],
                "injected_pixels_only_outside_unknown",
            )
            definite_records = []
            possible_records = []
            for record in synthetic:
                if record["early_freeze_evidence_level"] == "definite":
                    self.assertEqual(record["damage_classification_target"], 1)
                    self.assertEqual(record["damage_classification_label"], "damage")
                    self.assertGreater(
                        record["mask_outputs"]["damage_microcrack"][
                            "positive_pixel_count"
                        ],
                        0,
                    )
                    self.assertTrue(
                        record["connected_microcrack_evidence"]["passed"]
                    )
                    definite_records.append(record)
                elif record["early_freeze_evidence_level"] == "possible":
                    self.assertIsNone(record["damage_classification_target"])
                    self.assertEqual(record["damage_classification_label"], "unknown")
                    self.assertFalse(record["usable_for_classification"])
                    self.assertFalse(
                        record["connected_microcrack_evidence"]["passed"]
                    )
                    self.assertGreater(
                        sum(
                            record["mask_outputs"][key]["positive_pixel_count"]
                            for key in (
                                "damage_paste_film_break",
                                "damage_layer_spalling",
                                "damage_granulation",
                                "damage_irregular_surface_loss",
                            )
                        ),
                        0,
                    )
                    possible_records.append(record)
            self.assertTrue(possible_records)
            control_hard_negative = next(
                record
                for record in synthetic
                if record["source_damage_target"] == 0
                and record["sample_kind"] == "hard_negative_only"
            )
            unknown_hard_negative = next(
                record
                for record in synthetic
                if record["source_damage_target"] is None
                and record["sample_kind"] == "hard_negative_only"
            )
            self.assertEqual(control_hard_negative["damage_classification_target"], 0)
            self.assertEqual(control_hard_negative["damage_classification_label"], "no_damage")
            self.assertEqual(control_hard_negative["early_freeze_evidence_level"], "none")
            self.assertIsNone(unknown_hard_negative["damage_classification_target"])
            self.assertEqual(unknown_hard_negative["damage_classification_label"], "unknown")
            self.assertEqual(unknown_hard_negative["early_freeze_evidence_level"], "unknown")
            factor_keys = (
                "damage_paste_film_break",
                "damage_layer_spalling",
                "damage_granulation",
                "damage_microcrack",
                "damage_irregular_surface_loss",
            )
            for record in synthetic:
                masks = record["mask_outputs"]
                total = np.asarray(
                    Image.open(run / masks["damage_total"]["path"]), dtype=np.uint8
                ) > 0
                factors = [
                    np.asarray(Image.open(run / masks[key]["path"]), dtype=np.uint8)
                    > 0
                    for key in factor_keys
                ]
                self.assertTrue(np.array_equal(total, np.logical_or.reduce(factors)))

            clean_records = json.loads(json.dumps(synthetic))
            tampered_index = synthetic.index(possible_records[0])
            synthetic[tampered_index]["damage_classification_target"] = 1
            synthetic[tampered_index]["damage_classification_label"] = "damage"
            synthetic[tampered_index]["damage_classification_basis"] = (
                "valid_connected_microcrack_component"
            )
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_target = validate_run(run)
            self.assertIn(
                "damage_classification_mask_disagreement",
                invalid_target["issue_counts"],
            )
            synthetic = json.loads(json.dumps(clean_records))
            write_jsonl(synthetic_path, synthetic, overwrite=True)

            synthetic[0]["exposure_class"] = "tampered"
            synthetic[0]["exposure_target"] = 99
            synthetic[0]["label_basis"] = "tampered"
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_exposure_provenance = validate_run(run)
            self.assertIn(
                "synthetic_source_provenance_disagreement",
                invalid_exposure_provenance["issue_counts"],
            )
            synthetic = json.loads(json.dumps(clean_records))
            write_jsonl(synthetic_path, synthetic, overwrite=True)

            total_artifact = synthetic[0]["mask_outputs"]["damage_total"]
            total_path = run / total_artifact["path"]
            original_total_payload = total_path.read_bytes()
            altered_total = np.asarray(Image.open(total_path), dtype=np.uint8).copy()
            altered_total[0, 0] = 0 if altered_total[0, 0] else 255
            Image.fromarray(altered_total, mode="L").save(total_path, format="PNG")
            total_artifact["sha256"] = sha256_file(total_path)
            total_artifact["positive_pixel_count"] = int(
                np.count_nonzero(altered_total)
            )
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_total = validate_run(run)
            self.assertIn("damage_total_union_mismatch", invalid_total["issue_counts"])
            total_path.write_bytes(original_total_payload)
            synthetic = json.loads(json.dumps(clean_records))
            write_jsonl(synthetic_path, synthetic, overwrite=True)

            clean_first_record = json.loads(json.dumps(synthetic[0]))
            synthetic[0]["constraint_status"] = "review"
            synthetic[0]["qc_metrics"]["constraint_status"] = "review"
            synthetic[0]["qc_metrics"][
                "damage_changed_pixel_recall_inside_mask"
            ] = 0.0
            synthetic[0]["qc_status"] = "pass"
            synthetic[0]["qc_reasons"] = []
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_qc = validate_run(run)
            self.assertFalse(invalid_qc["valid"])
            self.assertIn(
                "constraint_status_trace_disagreement",
                invalid_qc["issue_counts"],
            )
            self.assertIn(
                "qc_metric_artifact_disagreement", invalid_qc["issue_counts"]
            )
            synthetic[0] = clean_first_record

            original_width = synthetic[0]["output_width"]
            original_mapping = dict(
                synthetic[0]["mask_outputs"][
                    "injected_damage_semantic_bits"
                ]["bit_mapping"]
            )
            synthetic[0]["output_width"] = original_width + 1
            synthetic[0]["mask_outputs"]["injected_damage_semantic_bits"][
                "bit_mapping"
            ] = {"crack": 0}
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_artifact_contract = validate_run(run)
            self.assertIn(
                "output_dimension_mismatch",
                invalid_artifact_contract["issue_counts"],
            )
            self.assertIn(
                "semantic_mask_bit_mapping_invalid",
                invalid_artifact_contract["issue_counts"],
            )
            synthetic[0]["output_width"] = original_width
            synthetic[0]["mask_outputs"]["injected_damage_semantic_bits"][
                "bit_mapping"
            ] = original_mapping

            synthetic[0]["supervision_scope"] = "complete_surface_annotation"
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_scope = validate_run(run)
            self.assertFalse(invalid_scope["valid"])
            self.assertIn(
                "supervision_scope_annotation_disagreement",
                invalid_scope["issue_counts"],
            )

            synthetic[0].update(
                {
                    "source_damage_annotation_status": "verified_absent",
                    "supervision_scope": "complete_surface_annotation",
                    "usable_for_full_surface_segmentation": True,
                }
            )
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            laundered = validate_run(run)
            self.assertFalse(laundered["valid"])
            self.assertIn(
                "source_annotation_synthetic_disagreement",
                laundered["issue_counts"],
            )

            synthetic[0]["source_asset_sha256"] = "f" * 64
            synthetic[0]["damage_vector"] = {
                name: 0.999999 for name in synthetic[0]["damage_vector"]
            }
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_lineage = validate_run(run)
            self.assertIn(
                "synthetic_source_provenance_disagreement",
                invalid_lineage["issue_counts"],
            )
            self.assertIn(
                "synthetic_deterministic_lineage_invalid",
                invalid_lineage["issue_counts"],
            )

            synthetic[0].update(
                {
                    "seed_chain": "not-an-object",
                    "surface_signal_policy": "wrong",
                    "scenario_id": "wrong",
                }
            )
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            invalid_contract = validate_run(run)
            self.assertFalse(invalid_contract["valid"])
            self.assertIn(
                "synthetic_schema_violation",
                invalid_contract["issue_counts"],
            )

            (run / ".generation" / "plan.json").unlink()
            synthetic[0]["schema_version"] = "1.0"
            write_jsonl(synthetic_path, synthetic, overwrite=True)
            downgraded = validate_run(run)
            self.assertFalse(downgraded["valid"])
            self.assertIn("generation_plan_missing", downgraded["issue_counts"])
            self.assertIn(
                "synthetic_schema_violation", downgraded["issue_counts"]
            )

            synthetic_path.write_text('{"truncated":', encoding="utf-8")
            malformed = validate_run(run)
            self.assertFalse(malformed["valid"])
            self.assertIn(
                "synthetic_manifest_json_invalid", malformed["issue_counts"]
            )

    def test_definite_recipe_requires_final_maskable_microcrack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            run = Path(directory) / "run"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (110, 115, 120)).save(
                folder / "1X.jpg"
            )
            metadata = root / "brightness.csv"
            with metadata.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "folder_name",
                        "specimen_no",
                        "x_brightness",
                        "y1",
                        "y2",
                        "y3",
                        "y4",
                        "y5",
                        "y6",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "folder_name": "A-20-0",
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
            definite_config = json.loads(json.dumps(self.config))
            definite_config["damage"]["observations_per_asset"] = 1
            definite_config["damage"]["role_weights"] = {
                "injected_damage": 1.0,
                "injected_hard_negative": 0.0,
                "injected_damage_with_hard_negative": 0.0,
                "observation_only": 0.0,
            }
            for recipe in definite_config["damage"]["recipes"]:
                recipe["enabled"] = recipe["id"] == "crack_only"
            from eafd_dataset.config import refresh_config_hashes

            refresh_config_hashes(definite_config)
            index_dataset(root, metadata, run, definite_config)
            generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                definite_config,
                variants=1,
            )
            record = next(iter(iter_jsonl(run / "manifests" / "synthetic.jsonl")))
            self.assertEqual(record["requested_early_freeze_evidence_level"], "definite")
            self.assertEqual(record["early_freeze_evidence_level"], "definite")
            self.assertEqual(record["damage_classification_target"], 1)
            self.assertTrue(record["connected_microcrack_evidence"]["passed"])
            self.assertGreater(
                record["mask_outputs"]["damage_microcrack"]["positive_pixel_count"],
                0,
            )
            self.assertTrue(validate_run(run)["valid"])

            synthetic_path = run / "manifests" / "synthetic.jsonl"
            record["connected_microcrack_evidence"]["passed"] = False
            record["early_freeze_evidence_level"] = "possible"
            record["early_freeze_evidence_basis"] = (
                "noncrack_factor_evidence_only"
            )
            write_jsonl(synthetic_path, [record], overwrite=True)
            tampered = validate_run(run)
            self.assertFalse(tampered["valid"])
            self.assertIn(
                "connected_microcrack_evidence_mask_disagreement",
                tampered["issue_counts"],
            )
            self.assertIn(
                "early_freeze_evidence_mask_disagreement",
                tampered["issue_counts"],
            )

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

    def test_generation_rejects_invalid_or_tampered_source_label_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            indexed = Path(directory) / "indexed"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (100, 105, 110)).save(
                folder / "1X.jpg"
            )
            metadata = root / "brightness.csv"
            metadata.write_text(
                "folder_name,specimen_no,x_brightness,y1,y2,y3,y4,y5,y6\n"
                "A-20-0,1,45,40,41,42,43,44,45\n",
                encoding="utf-8",
            )
            index_dataset(root, metadata, indexed, self.config)
            source_path = indexed / "manifests" / "source.jsonl"
            original = list(iter_jsonl(source_path))

            def missing_fields(record):
                record.pop("source_damage_target")
                record.pop("source_damage_target_basis")

            def null_basis_for_target(record):
                record["source_damage_target_basis"] = None

            def provenance_tamper(record):
                record["source_damage_target"] = None
                record["source_damage_target_basis"] = None

            def boolean_target(record):
                record["source_damage_target"] = True

            def legacy_source_version(record):
                record["schema_version"] = "1.0"

            for index, mutate in enumerate(
                (
                    missing_fields,
                    null_basis_for_target,
                    provenance_tamper,
                    boolean_target,
                    legacy_source_version,
                )
            ):
                candidate = json.loads(json.dumps(original))
                mutate(candidate[0])
                write_jsonl(source_path, candidate, overwrite=True)
                with self.subTest(mutation=mutate.__name__), self.assertRaises(
                    MappingError
                ):
                    generate_dataset(
                        source_path,
                        root,
                        Path(directory) / f"generated-{index}",
                        self.config,
                        variants=1,
                    )

    def test_visible_factor_masks_exclude_foreground_occlusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            run = Path(directory) / "run"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (100, 105, 110)).save(
                folder / "1X.jpg"
            )
            metadata = root / "brightness.csv"
            metadata.write_text(
                "folder_name,specimen_no,x_brightness,y1,y2,y3,y4,y5,y6\n"
                "A-20-0,1,45,40,41,42,43,44,45\n",
                encoding="utf-8",
            )
            self.config["synthesis"]["probabilities"]["occlusion"] = 1.0
            self.config["damage"]["role_weights"] = {
                "injected_damage": 1.0,
                "injected_hard_negative": 0.0,
                "injected_damage_with_hard_negative": 0.0,
                "observation_only": 0.0,
            }
            index_dataset(root, metadata, run, self.config)
            generate_dataset(
                run / "manifests" / "source.jsonl",
                root,
                run,
                self.config,
                variants=1,
            )
            record = next(iter_jsonl(run / "manifests" / "synthetic.jsonl"))
            masks = record["mask_outputs"]

            def read_mask(name):
                return np.asarray(
                    Image.open(run / masks[name]["path"]), dtype=np.uint8
                )

            occlusion = read_mask("occlusion") > 0
            valid = read_mask("valid_surface") > 0
            packed = read_mask("injected_damage_semantic_bits")
            self.assertTrue(occlusion.any())
            output_keys = (
                "damage_paste_film_break",
                "damage_layer_spalling",
                "damage_granulation",
                "damage_microcrack",
                "damage_irregular_surface_loss",
            )
            for bit, output_key in enumerate(output_keys):
                visible_factor = read_mask(output_key) > 0
                expected = ((packed >> bit) & 1).astype(bool) & valid & ~occlusion
                self.assertTrue(np.array_equal(visible_factor, expected))
                self.assertFalse(np.logical_and(visible_factor, occlusion).any())

    def test_generation_rejects_source_uid_path_traversal_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "raw"
            indexed = base / "indexed"
            folder = root / "A-20-0"
            folder.mkdir(parents=True)
            Image.new("RGB", (128, 128), (95, 100, 105)).save(
                folder / "1X.jpg"
            )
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
            index_dataset(root, metadata, indexed, self.config)
            unsafe = list(iter_jsonl(indexed / "manifests" / "source.jsonl"))
            unsafe[0]["source_uid"] = "../../escaped"
            unsafe_manifest = base / "unsafe.jsonl"
            write_jsonl(unsafe_manifest, unsafe)
            generated = base / "generated"

            with self.assertRaises(MappingError):
                generate_dataset(
                    unsafe_manifest,
                    root,
                    generated,
                    self.config,
                    variants=1,
                )

            self.assertFalse(generated.exists())
            self.assertFalse((base / "escaped").exists())

            poisoned = base / "poisoned"
            outside = base / "outside-shards"
            (poisoned / ".generation").mkdir(parents=True)
            outside.mkdir()
            (poisoned / ".generation" / "shards").symlink_to(
                outside, target_is_directory=True
            )
            with self.assertRaises(ValueError):
                generate_dataset(
                    indexed / "manifests" / "source.jsonl",
                    root,
                    poisoned,
                    self.config,
                    variants=1,
                )
            self.assertEqual(list(outside.iterdir()), [])
            poisoned_validation = validate_run(poisoned)
            self.assertFalse(poisoned_validation["valid"])
            self.assertIn(
                "run_owned_path_escapes_output",
                poisoned_validation["issue_counts"],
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
                "capture_id": "capture_abc",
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
            write_json(
                run / "run.json",
                {"schema_version": "1.0", "status": "legacy_manifest_v1"},
            )

            result = validate_run(run)

            self.assertFalse(result["valid"])
            self.assertEqual(result["issue_counts"]["missing_output"], 1001)
            self.assertEqual(result["issue_total_count"], 1001)
            self.assertEqual(result["issues_truncated_count"], 1)
            self.assertEqual(len(result["issues"]), 1000)


if __name__ == "__main__":
    unittest.main()
