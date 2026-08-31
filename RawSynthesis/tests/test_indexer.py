from __future__ import annotations

import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import SPECIMEN_ROI_POLICY
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder, parse_flat_filename
from eafd_raw_synthesis.specimen_roi import load_production_specimen_roi
from eafd_raw_synthesis.utils import stable_digest

from helpers import write_complete_sample, write_mask, write_rgb


class FilenameTests(unittest.TestCase):
    def test_original_copy_suffix_and_negative_temperature(self) -> None:
        parsed = parse_flat_filename("-5_9_20(2).jpg")
        self.assertEqual(parsed.role, "original")
        self.assertEqual(parsed.sample_id, "-5_9_20")
        self.assertEqual(parsed.temperature_c, -5)
        self.assertEqual(parsed.copy_index, 2)

    def test_four_factor_mask_name(self) -> None:
        parsed = parse_flat_filename("0_6_27_EAFD_H.png")
        self.assertEqual(parsed.role, "mask")
        self.assertEqual(parsed.factor, "EAFD")
        self.assertEqual(parsed.level, "H")

    def test_legacy_factor_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(InputContractError, "UNRECOGNIZED_FILENAME"):
            parse_flat_filename("0_6_27_connected_microcracks_High.png")


class IndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_manifest_proven_empty_sample_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21", copy_index=1)
            manifest = index_raw_folder(root, config=self.config)
            self.assertEqual(manifest["schema_version"], "eafd.raw_manifest.v3")
            self.assertEqual(manifest["scoring_policy"], self.config["scoring"])
            self.assertEqual(
                manifest["scoring_policy_fingerprint"],
                stable_digest(self.config["scoring"]),
            )
            self.assertEqual(manifest["summary"]["clean_background_count"], 1)
            sample = manifest["samples"][0]
            self.assertEqual(sample["source_role"], "clean")
            self.assertTrue(
                all(
                    record["state"] == "omitted_below_0.25"
                    for record in sample["masks"].values()
                )
            )

    def test_production_roi_is_authoritative_and_dino_roi_is_qa_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[4:92, 4:92] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            production_roi = load_production_specimen_roi(
                root / "20_4_21.png", expected_size=(96, 96)
            )
            roi_path = root / "20_4_21_specimen_roi.png"
            roi = np.zeros((96, 96), dtype=np.uint8)
            roi[8:88, 8:88] = 255
            Image.fromarray(roi, mode="L").save(roi_path)
            roi_sha256 = hashlib.sha256(roi_path.read_bytes()).hexdigest()
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency["dino"]["specimen_roi_sha256"] = roi_sha256
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            manifest_path.write_text(json.dumps(rows))
            manifest = index_raw_folder(root, config=self.config)
            sample = manifest["samples"][0]
            self.assertEqual(
                sample["specimen_roi_policy_id"],
                SPECIMEN_ROI_POLICY["policy_id"],
            )
            self.assertEqual(
                sample["specimen_pixel_count"], int(production_roi.sum())
            )
            self.assertNotEqual(sample["specimen_pixel_count"], 80 * 80)
            self.assertEqual(
                sample["masks"]["F"]["black_pixel_count_within_specimen"],
                int(np.count_nonzero(factor & production_roi)),
            )
            self.assertEqual(sample["masks"]["F"]["outside_specimen_pixel_count"], 0)
            self.assertEqual(sample["warnings"], [])

    def test_windows_dependency_path_relocates_on_posix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            original_roi = root / "20_4_21_specimen_roi.png"
            relocated_roi = (
                root
                / ".eafd_batch"
                / "dino_qa"
                / "20_4_21_specimen_roi.png"
            )
            relocated_roi.parent.mkdir(parents=True, exist_ok=True)
            original_roi.replace(relocated_roi)
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency["dino"]["specimen_roi_path"] = (
                    r"C:\old\raw\.eafd_batch\dino_qa\20_4_21_specimen_roi.png"
                )
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            manifest_path.write_text(json.dumps(rows))

            manifest = index_raw_folder(root, config=self.config)
            self.assertEqual(manifest["summary"]["sample_count"], 1)

    def test_nonempty_factor_is_damaged_and_donor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "0_6_27", factor_masks={"F": factor})
            production_roi = load_production_specimen_roi(
                root / "0_6_27.png", expected_size=(96, 96)
            )
            manifest = index_raw_folder(root, config=self.config)
            sample = manifest["samples"][0]
            self.assertEqual(sample["source_role"], "damaged")
            self.assertEqual(
                sample["masks"]["F"]["black_pixel_count"],
                int(np.count_nonzero(factor & production_roi)),
            )
            self.assertGreater(sample["masks"]["F"]["valid_component_count"], 0)

    def test_c_score_must_match_detector_attestation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            c_mask = np.zeros((96, 96), dtype=bool)
            c_mask[47:49, 20:76] = True
            write_complete_sample(
                root, "20_4_21", factor_masks={"C": c_mask}, c_score=0.50
            )
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            next(row for row in rows if row["factor"] == "C")["score"] = 0.5001
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "C_SCORE_ATTESTATION_MISMATCH"
            ):
                index_raw_folder(root, config=self.config)

    def test_dependency_attestation_must_be_uniform_within_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            dependency = json.loads(rows[0]["dependency_attestation_json"])
            dependency["deepcrack"]["score"] = 0.5
            rows[0]["dependency_attestation_json"] = json.dumps(
                dependency, sort_keys=True
            )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "NON_UNIFORM_DEPENDENCY_ATTESTATION"
            ):
                index_raw_folder(root, config=self.config)

    def test_production_roi_generator_provenance_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency["production_roi"].pop(
                    "producer_runtime_fingerprint"
                )
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_ATTESTATION_MISSING"
            ):
                index_raw_folder(root, config=self.config)

    def test_production_roi_policy_fingerprint_is_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                dependency["production_roi"]["generator_policy_fingerprint"] = (
                    "0" * 64
                )
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_ATTESTATION_MISMATCH"
            ):
                index_raw_folder(root, config=self.config)

    def test_production_roi_runtime_must_match_annotation_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row in rows:
                dependency = json.loads(row["dependency_attestation_json"])
                runtime = dependency["production_roi"]["producer_runtime"]
                runtime["machine"] = "forged-architecture"
                dependency["production_roi"]["producer_runtime_fingerprint"] = (
                    stable_digest(runtime)
                )
                row["dependency_attestation_json"] = json.dumps(
                    dependency, sort_keys=True
                )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "PRODUCTION_ROI_ATTESTATION_MISMATCH"
            ):
                index_raw_folder(root, config=self.config)

    def test_omitted_mask_requires_no_physical_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest = index_raw_folder(root, config=self.config)
            self.assertFalse(manifest["samples"][0]["masks"]["C"]["is_emitted"])

    def test_retained_mask_missing_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            next(root.glob("*_F_*.png")).unlink()
            with self.assertRaisesRegex(InputContractError, "MISSING_RETAINED_MASK"):
                index_raw_folder(root, config=self.config)

    def test_unmanifested_original_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            write_rgb(root / "0_0_2.png")
            with self.assertRaisesRegex(InputContractError, "UNMANIFESTED_SOURCE"):
                index_raw_folder(root, config=self.config)

    def test_stale_wrong_level_mask_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            current = next(root.glob("*_F_*.png"))
            stale_level = "M" if current.stem.endswith("_H") else "H"
            shutil.copyfile(current, root / f"20_4_21_F_{stale_level}.png")
            with self.assertRaisesRegex(InputContractError, "UNINDEXED_MASK_FILE"):
                index_raw_folder(root, config=self.config)

    def test_omitted_row_cannot_claim_emitted_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            specimen_pixels = int(
                load_production_specimen_roi(root / "20_4_21.png").sum()
            )
            c_row = next(row for row in rows if row["factor"] == "C")
            c_row["emitted_black_pixel_count"] = 1
            c_row["emitted_black_pixel_ratio_specimen"] = 1.0 / specimen_pixels
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "OMITTED_MASK_HAS_EMITTED_PIXELS"
            ):
                index_raw_folder(root, config=self.config)

    def test_omitted_area_score_is_recalculated_from_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            specimen_pixels = int(
                load_production_specimen_roi(root / "20_4_21.png").sum()
            )
            g_row = next(row for row in rows if row["factor"] == "G")
            g_row["candidate_black_pixel_count"] = 100
            g_row["candidate_black_pixel_ratio_specimen"] = 100.0 / specimen_pixels
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(InputContractError, "FACTOR_AREA_SCORE_MISMATCH"):
                index_raw_folder(root, config=self.config)

    def test_area_score_tolerance_cannot_cross_a_level_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_rgb(root / "20_4_21.png")
            production_roi = load_production_specimen_roi(root / "20_4_21.png")
            factor = np.zeros((96, 96), dtype=bool)
            selected = np.flatnonzero(production_roi)[: int(np.ceil(0.18 * production_roi.sum()))]
            factor.reshape(-1)[selected] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            f_row = next(row for row in rows if row["factor"] == "F")
            f_row.update(
                {
                    "score": float(f_row["score"]) - 0.0003,
                    "level": "",
                    "status": "omitted_below_0.25",
                    "mask_filename": "",
                    "mask_sha256": "",
                    "emitted_black_pixel_count": 0,
                    "emitted_black_pixel_ratio_specimen": 0.0,
                    "emitted_connected_component_count": 0,
                }
            )
            next(root.glob("*_F_L.png")).unlink()
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "FACTOR_AREA_LEVEL_MISMATCH"
            ):
                index_raw_folder(root, config=self.config)

    def test_retained_status_must_be_staged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            next(row for row in rows if row["factor"] == "F")["status"] = (
                "manual_override"
            )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(InputContractError, "INVALID_RETAINED_STATUS"):
                index_raw_folder(root, config=self.config)

    def test_retained_candidate_and_emitted_area_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            specimen_pixels = int(
                load_production_specimen_roi(root / "20_4_21.png").sum()
            )
            f_row = next(row for row in rows if row["factor"] == "F")
            f_row["candidate_black_pixel_count"] -= 1
            f_row["candidate_black_pixel_ratio_specimen"] = (
                f_row["candidate_black_pixel_count"] / float(specimen_pixels)
            )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(
                InputContractError, "CANDIDATE_EMITTED_COUNT_MISMATCH"
            ):
                index_raw_folder(root, config=self.config)

    def test_retained_c_requires_connected_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            c_mask = np.zeros((96, 96), dtype=bool)
            c_mask[48, 48] = True
            write_complete_sample(
                root, "20_4_21", factor_masks={"C": c_mask}, c_score=0.8
            )
            with self.assertRaisesRegex(InputContractError, "C_GEOMETRY_INVALID"):
                index_raw_folder(root, config=self.config)

    def test_input_d_must_be_subset_of_f(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            d_mask = np.zeros((96, 96), dtype=bool)
            d_mask[30:58, 30:58] = True
            write_complete_sample(root, "20_4_21", factor_masks={"D": d_mask})
            production_roi = load_production_specimen_roi(root / "20_4_21.png")
            specimen_pixels = int(production_roi.sum())
            effective_d = d_mask & production_roi
            f_path = next(root.glob("*_F_*.png"))
            eafd_path = next(root.glob("*_EAFD_*.png"))
            f_mask = effective_d.copy()
            removed = tuple(np.argwhere(effective_d)[0])
            replacement = tuple(np.argwhere(production_roi & ~effective_d)[0])
            f_mask[removed] = False
            f_mask[replacement] = True
            eafd_mask = f_mask | effective_d
            write_mask(f_path, f_mask)
            write_mask(eafd_path, eafd_mask)
            manifest_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(manifest_path.read_text())
            for row, path, mask in (
                (next(row for row in rows if row["factor"] == "F"), f_path, f_mask),
                (
                    next(row for row in rows if row["factor"] == "EAFD"),
                    eafd_path,
                    eafd_mask,
                ),
            ):
                row["mask_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                row["emitted_black_pixel_count"] = int(mask.sum())
                row["emitted_black_pixel_ratio_specimen"] = (
                    float(mask.sum()) / specimen_pixels
                )
                row["candidate_black_pixel_count"] = int(mask.sum())
                row["candidate_black_pixel_ratio_specimen"] = (
                    float(mask.sum()) / specimen_pixels
                )
                from scipy import ndimage

                row["emitted_connected_component_count"] = int(
                    ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))[1]
                )
            manifest_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(InputContractError, "D_NOT_SUBSET_OF_F"):
                index_raw_folder(root, config=self.config)

    def test_unique_ambiguous_manifest_is_auto_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            default_path = root / "EAFD_all_mask_manifest.json"
            rows = json.loads(default_path.read_text())
            for row in rows:
                row.pop("label_provenance_policy", None)
                row.pop("pipeline_contract_sha256", None)
            default_path.unlink()
            (root / "EAFD_ambiguous_mask_manifest.json").write_text(json.dumps(rows))
            manifest = index_raw_folder(root, config=self.config)
            self.assertEqual(manifest["summary"]["sample_count"], 1)

    def test_gray_mask_is_rejected_in_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            target = next(root.glob("*_F_*.png"))
            gray = np.full((96, 96, 3), 127, dtype=np.uint8)
            Image.fromarray(gray, mode="RGB").save(target)
            rows = json.loads((root / "EAFD_all_mask_manifest.json").read_text())
            # Keep the hash check from hiding the binary-mask contract failure.
            import hashlib

            for row in rows:
                if row["factor"] == "F":
                    row["mask_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            (root / "EAFD_all_mask_manifest.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(InputContractError, "NON_BINARY_MASK"):
                index_raw_folder(root, config=self.config)

    def test_exact_union_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            factor = np.zeros((96, 96), dtype=bool)
            factor[12:84, 14:82] = True
            write_complete_sample(root, "20_4_21", factor_masks={"F": factor})
            target = next(root.glob("*_EAFD_*.png"))
            values = np.full((96, 96, 3), 255, dtype=np.uint8)
            production_roi = load_production_specimen_roi(root / "20_4_21.png")
            specimen_pixels = int(production_roi.sum())
            point = tuple(np.argwhere(production_roi)[len(np.argwhere(production_roi)) // 2])
            values[point] = 0
            Image.fromarray(values, mode="RGB").save(target)
            import hashlib

            rows = json.loads((root / "EAFD_all_mask_manifest.json").read_text())
            for row in rows:
                if row["factor"] == "EAFD":
                    row["mask_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                    row["emitted_black_pixel_count"] = 1
                    row["emitted_black_pixel_ratio_specimen"] = 1.0 / specimen_pixels
                    row["candidate_black_pixel_count"] = 1
                    row["candidate_black_pixel_ratio_specimen"] = 1.0 / specimen_pixels
            (root / "EAFD_all_mask_manifest.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(InputContractError, "EAFD_NOT_EXACT_FACTOR_UNION"):
                index_raw_folder(root, config=self.config)

    def test_duplicate_canonical_source_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21", copy_index=1)
            write_complete_sample(root, "20_4_21", copy_index=2)
            with self.assertRaisesRegex(InputContractError, "DUPLICATE_SOURCE"):
                index_raw_folder(root, config=self.config)


if __name__ == "__main__":
    unittest.main()
