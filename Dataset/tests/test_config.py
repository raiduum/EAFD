from __future__ import annotations

from importlib.resources import files
import copy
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
                    "source_manifest_v1.schema.json",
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

    def test_multi_damage_engineering_prior_is_explicit_and_unreviewed_is_rejected(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        candidate = copy.deepcopy(config)
        candidate["damage"]["recipes"].append(
            {
                "id": "engineering_combo",
                "types": ["crack", "surface_loss"],
                "evidence_level": "definite",
                "review_status": "engineering_prior",
                "enabled": True,
            }
        )
        validate_config(candidate)
        candidate["damage"]["recipes"][-1]["evidence_level"] = "possible"
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)
        candidate["damage"]["recipes"][-1]["evidence_level"] = "definite"
        candidate["damage"]["recipes"][-1]["review_status"] = "unreviewed"
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)

    def test_only_the_primary_exposed_surface_can_be_synthesized(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        candidate = copy.deepcopy(config)
        candidate["synthesis"]["include_views"] = ["X", "Y"]
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)

        candidate = copy.deepcopy(config)
        candidate["input"]["auxiliary_views"].append("X")
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)

        candidate = copy.deepcopy(config)
        candidate["input"]["primary_surface_view"] = "Y"
        candidate["synthesis"]["include_views"] = ["Y"]
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)

        candidate = copy.deepcopy(config)
        candidate["input"]["duplicate_policy"] = "prefer_extension"
        with self.assertRaises(ConfigurationError):
            validate_config(candidate)

    def test_bundled_schema_is_enforced_by_runtime_validation(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        config["schema_version"] = "WRONG"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_generation_and_quality_runtime_types_are_preflighted(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        mutations = (
            lambda value: value["synthesis"].__setitem__("output_format", "tiff"),
            lambda value: value["synthesis"].__setitem__("min_long_side", -5),
            lambda value: value["synthesis"].__setitem__(
                "jpeg_quality_range", [500, 1000]
            ),
            lambda value: value["synthesis"]["profiles"].__setitem__(
                "mild", None
            ),
            lambda value: value["damage"]["severity_profiles"].__setitem__(
                "subtle", None
            ),
            lambda value: value["quality"].__setitem__(
                "minimum_edge_correlation", {}
            ),
        )
        for mutate in mutations:
            candidate = copy.deepcopy(config)
            mutate(candidate)
            with self.subTest(candidate=candidate):
                with self.assertRaises(ConfigurationError):
                    validate_config(candidate)


if __name__ == "__main__":
    unittest.main()
