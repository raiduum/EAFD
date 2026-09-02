from __future__ import annotations

import unittest
from pathlib import Path

from eafd_raw_synthesis.cli import _config, _parser


class CliContractTests(unittest.TestCase):
    def test_explicit_mps_device_disables_cuda_requirement(self) -> None:
        arguments = _parser().parse_args(
            [
                "--device",
                "mps",
                "prepare-backgrounds",
                "--raw-dir",
                "/data/Normal",
                "--work-dir",
                "/work/Normal",
            ]
        )

        config = _config(arguments)

        self.assertEqual(config["synthesis"]["device"], "mps")
        self.assertFalse(config["synthesis"]["require_cuda"])

    def test_cross_dataset_generate_accepts_repeatable_donor_banks(self) -> None:
        arguments = _parser().parse_args(
            [
                "generate",
                "--background-manifest",
                "/work/Normal/background_manifest.json",
                "--asset-bank",
                "/work/Frozen/asset_bank",
                "--asset-bank",
                "/work/Ambiguous/asset_bank",
                "--output",
                "/output/run",
            ]
        )

        self.assertEqual(
            arguments.background_manifest,
            Path("/work/Normal/background_manifest.json"),
        )
        self.assertEqual(
            arguments.asset_bank,
            [
                Path("/work/Frozen/asset_bank"),
                Path("/work/Ambiguous/asset_bank"),
            ],
        )

    def test_prepare_roles_are_explicit_and_legacy_prepare_remains(self) -> None:
        backgrounds = _parser().parse_args(
            [
                "prepare-backgrounds",
                "--raw-dir",
                "/data/Normal",
                "--work-dir",
                "/work/Normal",
            ]
        )
        donors = _parser().parse_args(
            [
                "prepare-donors",
                "--raw-dir",
                "/data/Frozen",
                "--work-dir",
                "/work/Frozen",
            ]
        )
        legacy = _parser().parse_args(
            [
                "prepare",
                "--raw-dir",
                "/data/Frozen",
                "--work-dir",
                "/work/Frozen",
            ]
        )

        self.assertEqual(backgrounds.command, "prepare-backgrounds")
        self.assertEqual(donors.command, "prepare-donors")
        self.assertEqual(legacy.command, "prepare")

    def test_generate_requires_exactly_one_background_manifest_option(self) -> None:
        parser = _parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "generate",
                    "--asset-bank",
                    "/work/Frozen/asset_bank",
                    "--output",
                    "/output/run",
                ]
            )
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "generate",
                    "--manifest",
                    "/work/raw_manifest.json",
                    "--background-manifest",
                    "/work/background_manifest.json",
                    "--asset-bank",
                    "/work/Frozen/asset_bank",
                    "--output",
                    "/output/run",
                ]
            )


if __name__ == "__main__":
    unittest.main()
