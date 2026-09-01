from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.pipeline import generate_dataset, prepare_raw_data

from helpers import write_complete_sample

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class PipelineSmokeTests(unittest.TestCase):
    def test_four_factor_prepare_generate_and_omission_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            write_complete_sample(raw, "20_1_1", width=65, height=64)
            factor = np.zeros((64, 64), dtype=bool)
            factor[12:52, 12:52] = True
            write_complete_sample(
                raw,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"F": factor},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 64
            config["synthesis"].update(
                {
                    "device": "cpu",
                    "require_cuda": False,
                    "batch_size": 1,
                    "output_height": 64,
                    "output_width": 64,
                    "samples_per_background": 1,
                    "writer_workers": 1,
                    "roi_buckets": [32, 64],
                    "recipe_probabilities": {"inject": 1.0, "no_injection": 0.0},
                    "injected_asset_count": [1, 1],
                    "placement_scale_fraction": [1.0, 1.0],
                    "center_fraction": [0.5, 0.5],
                    "rotation_degrees": [0.0, 0.0],
                }
            )
            auxiliary = config["harmonization"]["local_luminance_auxiliary"]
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
            validate_config(config)
            raw_manifest, asset_manifest = prepare_raw_data(
                raw, root / "work", config=config
            )
            self.assertEqual(raw_manifest["schema_version"], "eafd.raw_manifest.v3")
            self.assertEqual(
                asset_manifest["schema_version"], "eafd.factor_asset_bank.v4"
            )
            summary = generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out",
                config=config,
                start_index=1,
                count=1,
            )
            self.assertEqual(len(summary["donor_banks"]), 1)
            donor_provenance = summary["donor_banks"][0]
            self.assertEqual(
                donor_provenance["source_annotation_manifest_sha256"],
                raw_manifest["annotation_manifest_sha256"],
            )
            self.assertEqual(len(donor_provenance["asset_manifest_sha256"]), 64)
            persisted_summary = json.loads(
                (root / "out" / "run_summary.json").read_text()
            )
            self.assertEqual(
                persisted_summary["donor_banks"],
                summary["donor_banks"],
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )
            self.assertEqual(record["schema_version"], "eafd.synthetic_record.v4")
            self.assertEqual(set(record["factor_scores"]), {"C", "F", "G", "D"})
            self.assertEqual(record["mask_status"]["C"], "omitted_below_0.25")
            self.assertIn("EAFD", record["mask_paths"])
            self.assertIn("appearance_augmentation", record)
            self.assertEqual(
                record["appearance_augmentation"]["local_luminance"][
                    "policy_id"
                ],
                "stochastic_severity_conditioned_lstar_v1",
            )
            self.assertTrue(
                record["appearance_augmentation"]["local_luminance"][
                    "selected_for_reinforcement"
                ]
            )
            self.assertGreater(
                record["appearance_augmentation"]["local_luminance"][
                    "support_pixel_count"
                ],
                0,
            )

            generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out_replay",
                config=config,
                start_index=1,
                count=1,
            )
            self.assertEqual(
                (root / "out" / "synthetic_manifest.jsonl").read_bytes(),
                (root / "out_replay" / "synthetic_manifest.jsonl").read_bytes(),
            )
            for relative in sorted(
                path.relative_to(root / "out")
                for path in (root / "out").rglob("*")
                if path.is_file() and path.parent.name in {"images", "masks"}
            ):
                first = hashlib.sha256((root / "out" / relative).read_bytes()).digest()
                replay = hashlib.sha256(
                    (root / "out_replay" / relative).read_bytes()
                ).digest()
                self.assertEqual(first, replay)

            requested_source = raw / raw_manifest["samples"][1]["image_path"]
            original_bytes = requested_source.read_bytes()
            requested_source.write_bytes(b"tampered raw")
            with self.assertRaisesRegex(
                InputContractError, "RAW_HASH_MISMATCH_AFTER_INDEX"
            ):
                generate_dataset(
                    raw_manifest,
                    root / "work" / "asset_bank",
                    root / "out_tampered_raw",
                    config=config,
                    start_index=1,
                    count=1,
                )
            requested_source.write_bytes(original_bytes)

            asset_path = root / "work" / "asset_bank" / asset_manifest["assets"][0]["path"]
            asset_path.write_bytes(asset_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(InputContractError, "ASSET_HASH_MISMATCH"):
                generate_dataset(
                    raw_manifest,
                    root / "work" / "asset_bank",
                    root / "out_tampered_asset",
                    config=config,
                    start_index=1,
                    count=1,
                )

    def test_record_uses_gated_visible_c_contributor_score(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()

            # This H source C is valid inside the production ROI of its native
            # 128x64 image, but the centered 32x64 cover crop removes it from
            # the synthesis frame.
            cropped_high_c = np.zeros((64, 128), dtype=bool)
            cropped_high_c[30:32, 36:48] = True
            write_complete_sample(
                raw,
                "-5_1_1",
                width=128,
                height=64,
                factor_masks={"C": cropped_high_c},
                c_score=0.90,
            )

            retained_low_c = np.zeros((64, 64), dtype=bool)
            retained_low_c[30:32, 20:44] = True
            write_complete_sample(
                raw,
                "0_1_2",
                width=64,
                height=64,
                factor_masks={"C": retained_low_c},
                c_score=0.30,
            )

            config = load_config()
            config["assets"]["normalized_size"] = 64
            config["synthesis"].update(
                {
                    "device": "cpu",
                    "require_cuda": False,
                    "batch_size": 1,
                    "output_height": 64,
                    "output_width": 32,
                    "samples_per_background": 1,
                    "writer_workers": 1,
                    "roi_buckets": [32, 64],
                    "recipe_probabilities": {"inject": 1.0, "no_injection": 0.0},
                    "injected_asset_count": [1, 1],
                    "placement_scale_fraction": [1.0, 1.0],
                    "center_fraction": [0.5, 0.5],
                    "rotation_degrees": [0.0, 0.0],
                }
            )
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
            raw_manifest, _ = prepare_raw_data(raw, root / "work", config=config)
            generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out",
                config=config,
                count=1,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )

            self.assertEqual(record["background_sample_id"], "-5_1_1")
            self.assertAlmostEqual(record["background_factor_scores"]["C"], 0.90)
            self.assertAlmostEqual(
                record["visible_contributor_factor_scores"]["C"], 0.30
            )
            self.assertAlmostEqual(record["factor_scores"]["C"], 0.30)
            self.assertEqual(record["factor_levels"]["C"], "L")


if __name__ == "__main__":
    unittest.main()
