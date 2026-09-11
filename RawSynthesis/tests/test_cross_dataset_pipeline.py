from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.assets import asset_bank_fingerprint
from eafd_raw_synthesis.background_index import prepare_background_manifest
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.pipeline import generate_dataset, prepare_raw_data
from eafd_raw_synthesis.utils import write_json_atomic

from helpers import write_complete_sample, write_rgb

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


def _config() -> dict:
    config = load_config()
    # v12 surface donors retain native appearance alongside their shared
    # 512 px semantic/support frame, even when these fixtures output 64 px.
    config["assets"]["normalized_size"] = 512
    config["assets"]["maximum_assets_per_factor_per_source"] = 4
    config["synthesis"].update(
        {
            "device": "cpu",
            "require_cuda": False,
            "batch_size": 1,
            "output_height": 64,
            "output_width": 64,
            "samples_per_background": 1,
            "writer_workers": 1,
            "roi_buckets": [64],
            "recipe_probabilities": {"inject": 1.0, "no_injection": 0.0},
            "injected_asset_count": [1, 1],
            "placement_scale_fraction": [1.0, 1.0],
            "center_fraction": [0.5, 0.5],
            "rotation_degrees": [0.0, 0.0],
            "residual_strength": [1.0, 1.0],
        }
    )
    config["synthesis"]["label_consistency"][
        "retry_min_residual_strength"
    ] = 1.0
    config["synthesis"]["retention_targets"]["profile_probabilities"] = {
        "C_ONLY": 0.0,
        "C_WITH_SURFACE": 0.0,
        "SURFACE_ONLY": 1.0,
    }
    # These tests exercise cross-dataset path/provenance contracts with tiny,
    # flat-color fixtures.  Production appearance-support floors are covered
    # independently and would make this synthetic fixture the subject under
    # test instead of the manifest behavior.
    appearance = config["synthesis"]["label_consistency"][
        "preobservation_appearance_support"
    ]
    appearance["minimum_eafd_delta_e_support_fraction"] = 0.0
    appearance["minimum_factor_delta_e_support_fraction"] = 0.0
    appearance["minimum_factor_strength_support_fraction"] = 0.0
    postseal = config["synthesis"]["label_consistency"][
        "recipient_surface_appearance_feather"
    ]
    postseal["minimum_eafd_delta_e_support_fraction"] = 0.0
    postseal["minimum_factor_delta_e_support_fraction"] = 0.0
    # These compact fixtures use the same one-atlas placement contract as
    # production; v0.11 has no tunable legacy local-surface geometry gates.
    config["observation"].update(
        {
            "brightness": [1.0, 1.0],
            "contrast": [1.0, 1.0],
            "gamma": [1.0, 1.0],
            "white_balance": [1.0, 1.0],
            "gaussian_noise_std": [0.0, 0.0],
            "blur_probability": 0.0,
        }
    )
    validate_config(config)
    return config


def _donor(
    root: Path,
    *,
    sample_id: str,
    factor: str,
    width: int,
    config: dict,
) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True)
    mask = np.zeros((64, width), dtype=bool)
    mask[10:54, 10 : width - 10] = True
    write_complete_sample(
        raw,
        sample_id,
        width=width,
        height=64,
        factor_masks={factor: mask},
    )
    prepare_raw_data(raw, root / "work", config=config)
    return root / "work" / "asset_bank"


def _c_with_f_donor(root: Path, *, config: dict) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True)
    c_mask = np.zeros((64, 64), dtype=bool)
    c_mask[31:33, 12:53] = True
    c_mask[20:33, 31:33] = True
    f_mask = np.zeros((64, 64), dtype=bool)
    f_mask[9:55, 9:55] = True
    g_mask = np.zeros((64, 64), dtype=bool)
    g_mask[14:50, 14:50] = True
    d_mask = np.zeros((64, 64), dtype=bool)
    d_mask[24:40, 24:40] = True
    write_complete_sample(
        raw,
        "-5_0_1",
        width=64,
        height=64,
        factor_masks={"C": c_mask, "F": f_mask, "G": g_mask, "D": d_mask},
        c_score=0.8,
    )
    prepare_raw_data(raw, root / "work", config=config)
    return root / "work" / "asset_bank"


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class CrossDatasetPipelineTests(unittest.TestCase):
    def test_native_c_support_is_attested_in_record_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {
                "C_ONLY": 0.0,
                "C_WITH_SURFACE": 1.0,
                "SURFACE_ONLY": 0.0,
            }
            validate_config(config)
            donor_bank = _c_with_f_donor(root / "Frozen", config=config)
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)

            summary = generate_dataset(
                background_work / "background_manifest.json",
                donor_bank,
                root / "out",
                config=config,
                count=1,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )

            support = record["label_consistency"][
                "native_c_geometry_support"
            ]
            self.assertEqual(len(support), 1)
            self.assertTrue(support[0]["applicable"])
            self.assertTrue(support[0]["accepted"])
            self.assertFalse(support[0]["cleared_for_retry"])
            support_summary = summary["label_consistency"][
                "native_c_geometry_support"
            ]
            self.assertEqual(support_summary["candidate_count"], 1)
            self.assertEqual(support_summary["cleared_for_retry_count"], 0)
            self.assertEqual(
                support_summary["outside_support_fraction"]["count"], 1
            )

    def test_relocated_background_bundle_generates_without_reprepare(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            config = _config()
            donor_bank = _donor(
                bundle / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            normal = bundle / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = bundle / "background_work"
            prepare_background_manifest(normal, background_work)

            moved = root / "moved"
            bundle.rename(moved)
            summary = generate_dataset(
                moved / "background_work" / "background_manifest.json",
                moved / donor_bank.relative_to(bundle),
                root / "out_relocated",
                config=config,
                count=1,
            )

            self.assertEqual(summary["requested_sample_count"], 1)
            record = json.loads(
                (root / "out_relocated" / "synthetic_manifest.jsonl").read_text()
            )
            self.assertEqual(record["background_sample_id"], "20_0_1")

    def test_normal_background_accepts_frozen_donor_without_fake_masks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            donor_bank = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)

            summary = generate_dataset(
                background_work / "background_manifest.json",
                donor_bank,
                root / "out",
                config=config,
                count=1,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )

            self.assertEqual(summary["schema_version"], "eafd.synthesis_run_summary.v11")
            self.assertEqual(
                summary["background_manifest_schema_version"],
                "eafd.background_manifest.v1",
            )
            self.assertEqual(len(summary["donor_banks"]), 1)
            self.assertEqual(
                summary["donor_banks"][0]["bank_schema_version"],
                "eafd.factor_asset_bank.v12",
            )
            self.assertEqual(
                summary["donor_banks"][0]["surface_atlas_geometry"]["native_appearance"]["policy_id"],
                "source_specimen_bbox_native_relative_log_appearance_v1",
            )
            self.assertEqual(record["schema_version"], "eafd.synthetic_record.v11")
            self.assertEqual(record["background_sample_id"], "20_0_1")
            self.assertTrue(record["source_declared_clean"])
            self.assertEqual(
                record["source_clean_provenance"],
                "declared_normal_background_only",
            )
            self.assertTrue(all(value == 0 for value in record["raw_factor_pixel_counts"].values()))
            self.assertGreater(record["injected_factor_pixel_counts"]["F"], 0)
            self.assertEqual(len(record["recipe"]["placements"]), 1)
            placement = record["recipe"]["placements"][0]
            self.assertEqual(placement["asset_kind"], "surface_atlas")
            self.assertEqual(placement["semantic_factors"], ["F"])
            self.assertEqual(
                placement["donor_bank_id"],
                summary["donor_banks"][0]["bank_fingerprint"],
            )
            self.assertEqual(len(placement["donor_image_sha256"]), 64)

    def test_luminance_toggle_preserves_sampled_masks_and_scores(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            enabled = _config()
            auxiliary = enabled["harmonization"][
                "local_luminance_auxiliary"
            ]
            auxiliary["reinforce_probability_by_level"] = {
                "L": 0.999,
                "M": 0.999,
                "H": 0.999,
            }
            auxiliary["reinforce_delta_lstar_by_level"] = {
                "L": [1.0, 1.0],
                "M": [1.0, 1.0],
                "H": [1.0, 1.0],
            }
            auxiliary["local_severity_gamma"] = [1.0, 1.0]
            disabled = copy.deepcopy(enabled)
            disabled["harmonization"]["local_luminance_auxiliary"][
                "enabled"
            ] = False
            validate_config(enabled)
            validate_config(disabled)

            donor_bank = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=enabled,
            )
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)
            manifest_path = background_work / "background_manifest.json"

            enabled_summary = generate_dataset(
                manifest_path,
                donor_bank,
                root / "out_enabled",
                config=enabled,
                count=1,
            )
            disabled_summary = generate_dataset(
                manifest_path,
                donor_bank,
                root / "out_disabled",
                config=disabled,
                count=1,
            )
            enabled_record = json.loads(
                (root / "out_enabled" / "synthetic_manifest.jsonl").read_text()
            )
            disabled_record = json.loads(
                (root / "out_disabled" / "synthetic_manifest.jsonl").read_text()
            )

            self.assertNotEqual(
                enabled_summary["synthesis_namespace_fingerprint"],
                disabled_summary["synthesis_namespace_fingerprint"],
            )
            self.assertEqual(
                enabled_summary["sampling_namespace_fingerprint"],
                disabled_summary["sampling_namespace_fingerprint"],
            )
            for key in (
                "background_sample_id",
                "factor_scores",
                "factor_levels",
                "factor_pixel_counts",
                "injected_factor_pixel_counts",
                "final_total_pixel_count",
                "eafd_score",
                "eafd_level",
                "mask_status",
            ):
                self.assertEqual(enabled_record[key], disabled_record[key])
            self.assertEqual(
                enabled_record["recipe"]["placements"],
                disabled_record["recipe"]["placements"],
            )
            self.assertEqual(
                enabled_record["recipe"]["observation"],
                disabled_record["recipe"]["observation"],
            )
            self.assertEqual(
                enabled_record["recipe"]["observation_noise_seed"],
                disabled_record["recipe"]["observation_noise_seed"],
            )
            for factor, enabled_path in enabled_record["mask_paths"].items():
                disabled_path = disabled_record["mask_paths"][factor]
                self.assertEqual(
                    (root / "out_enabled" / enabled_path).read_bytes(),
                    (root / "out_disabled" / disabled_path).read_bytes(),
                )
            enabled_luminance = enabled_record["appearance_augmentation"][
                "local_luminance"
            ]
            self.assertIn(
                enabled_luminance["resolution_reason"],
                {
                    "reinforce_applied",
                    "reinforce_headroom_exhausted",
                    "stochastic_preserve",
                },
            )
            self.assertEqual(
                enabled_luminance["selected_for_reinforcement"],
                enabled_luminance["selector_unit"]
                < enabled_luminance["application_probability"],
            )
            self.assertEqual(
                disabled_record["appearance_augmentation"]["local_luminance"][
                    "resolution_reason"
                ],
                "policy_disabled",
            )

    def test_multiple_donor_bank_order_is_semantically_irrelevant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            validate_config(config)
            frozen = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            ambiguous = _donor(
                root / "Ambiguous",
                sample_id="0_0_1",
                factor="G",
                width=66,
                config=config,
            )
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)
            manifest = background_work / "background_manifest.json"

            first = generate_dataset(
                manifest,
                [frozen, ambiguous],
                root / "out_a",
                config=config,
                count=1,
            )
            second = generate_dataset(
                manifest,
                [ambiguous, frozen],
                root / "out_b",
                config=config,
                count=1,
            )

            self.assertEqual(
                first["donor_bank_set_fingerprint"],
                second["donor_bank_set_fingerprint"],
            )
            self.assertEqual(first["donor_banks"], second["donor_banks"])
            self.assertEqual(
                (root / "out_a" / "synthetic_manifest.jsonl").read_bytes(),
                (root / "out_b" / "synthetic_manifest.jsonl").read_bytes(),
            )
            for relative in ("images", "masks"):
                first_files = sorted((root / "out_a" / relative).glob("*"))
                second_files = sorted((root / "out_b" / relative).glob("*"))
                self.assertEqual(
                    [path.name for path in first_files],
                    [path.name for path in second_files],
                )
                self.assertEqual(
                    [path.read_bytes() for path in first_files],
                    [path.read_bytes() for path in second_files],
                )

    def test_manifest_path_and_parsed_value_have_identical_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            donor_bank = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)
            manifest_path = background_work / "background_manifest.json"
            manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))

            path_summary = generate_dataset(
                manifest_path,
                donor_bank,
                root / "out_path",
                config=config,
                count=1,
            )
            value_summary = generate_dataset(
                manifest_value,
                donor_bank,
                root / "out_value",
                config=config,
                count=1,
            )

            self.assertEqual(
                path_summary["background_manifest_sha256"],
                value_summary["background_manifest_sha256"],
            )
            self.assertEqual(
                (root / "out_path" / "synthetic_manifest.jsonl").read_bytes(),
                (root / "out_value" / "synthetic_manifest.jsonl").read_bytes(),
            )

            operational_config = copy.deepcopy(config)
            operational_config["synthesis"]["batch_size"] = 2
            operational_config["synthesis"]["writer_workers"] = 2
            operational_config["synthesis"]["asset_cache_items"] = 16
            validate_config(operational_config)
            operational_summary = generate_dataset(
                manifest_path,
                donor_bank,
                root / "out_operational",
                config=operational_config,
                count=1,
            )
            self.assertEqual(
                path_summary["synthesis_namespace_fingerprint"],
                operational_summary["synthesis_namespace_fingerprint"],
            )
            self.assertEqual(
                (root / "out_path" / "synthetic_manifest.jsonl").read_bytes(),
                (root / "out_operational" / "synthetic_manifest.jsonl").read_bytes(),
            )

    def test_duplicate_bank_and_cross_bank_asset_id_collision_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            frozen = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)
            manifest = background_work / "background_manifest.json"

            with self.assertRaisesRegex(
                InputContractError, "DUPLICATE_DONOR_BANK_FINGERPRINT"
            ):
                generate_dataset(
                    manifest,
                    [frozen, frozen],
                    root / "duplicate",
                    config=config,
                    count=1,
                )

            copied = root / "copied_bank"
            copied.mkdir()
            source_manifest = json.loads(
                (frozen / "asset_manifest.json").read_text()
            )
            collision = copy.deepcopy(source_manifest)
            collision["raw_dataset_fingerprint"] = "c" * 64
            collision["source_annotation_manifest_sha256"] = "d" * 64
            for item in collision["assets"]:
                item["source_dataset_fingerprint"] = "c" * 64
            collision["asset_bank_fingerprint"] = asset_bank_fingerprint(collision)
            write_json_atomic(copied / "asset_manifest.json", collision)

            with self.assertRaisesRegex(
                InputContractError, "CROSS_BANK_ASSET_ID_COLLISION"
            ):
                generate_dataset(
                    manifest,
                    [frozen, copied],
                    root / "collision",
                    config=config,
                    count=1,
                )

    def test_one_empty_bank_in_a_mixed_bank_set_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config()
            frozen = _donor(
                root / "Frozen",
                sample_id="-5_0_1",
                factor="F",
                width=64,
                config=config,
            )
            empty = root / "empty_bank"
            empty.mkdir()
            empty_manifest = json.loads(
                (frozen / "asset_manifest.json").read_text()
            )
            empty_manifest["assets"] = []
            empty_manifest["asset_bank_fingerprint"] = asset_bank_fingerprint(
                empty_manifest
            )
            write_json_atomic(empty / "asset_manifest.json", empty_manifest)
            normal = root / "Normal"
            normal.mkdir()
            write_rgb(normal / "20_0_1.png", width=72, height=64)
            background_work = root / "background_work"
            prepare_background_manifest(normal, background_work)

            with self.assertRaisesRegex(
                InputContractError,
                "DONOR_BANK_ASSETS_EMPTY",
            ):
                generate_dataset(
                    background_work / "background_manifest.json",
                    [frozen, empty],
                    root / "out",
                    config=config,
                    count=1,
                )


if __name__ == "__main__":
    unittest.main()
