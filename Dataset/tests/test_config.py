from __future__ import annotations

from importlib.resources import files
import unittest
from pathlib import Path

from eafd_dataset.config import load_config, validate_config
from eafd_dataset.exceptions import ConfigurationError


class ConfigTests(unittest.TestCase):
    def test_packaged_resources_match_checkout_contracts(self):
        project_root = Path(__file__).parents[1]
        package_resources = files("eafd_dataset").joinpath("resources")
        expected = [
            (project_root / "configs" / "default.yaml", package_resources.joinpath("default.yaml")),
            *[
                (project_root / "schemas" / name, package_resources.joinpath("schemas", name))
                for name in (
                    "config.schema.json",
                    "source_manifest.schema.json",
                    "synthetic_manifest.schema.json",
                )
            ],
        ]

        for checkout_path, packaged_resource in expected:
            with self.subTest(resource=checkout_path.name):
                self.assertTrue(packaged_resource.is_file())
                self.assertEqual(
                    checkout_path.read_text(encoding="utf-8"),
                    packaged_resource.read_text(encoding="utf-8"),
                )

    def test_temporal_grouping_cannot_be_disabled(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        config["identity"]["group_across_elapsed"] = False

        with self.assertRaises(ConfigurationError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
