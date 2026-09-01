from __future__ import annotations

import copy
import unittest

from eafd_raw_synthesis.config import DEFAULT_CONFIG, validate_config
from eafd_raw_synthesis.errors import ConfigurationError


class ConnectedMicrocrackGeometryConfigurationTests(unittest.TestCase):
    def _config_with(self, key: str, value: object) -> dict[str, object]:
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["scoring"]["c_geometry"][key] = value
        return config

    def test_connectivity_must_be_exactly_eight(self) -> None:
        for value in (4, 0, 8.5, True, "invalid"):
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(self._config_with("connectivity", value))

    def test_count_and_pixel_thresholds_must_be_positive_integers(self) -> None:
        keys = (
            "min_component_pixels_at_1024",
            "min_component_pixels_floor",
            "min_components",
        )
        for key in keys:
            for value in (0, -1, 1.5, True, float("inf"), "invalid"):
                with (
                    self.subTest(key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(self._config_with(key, value))

    def test_span_fraction_must_match_the_fixed_production_policy(self) -> None:
        for value in (
            -0.001,
            0.0,
            0.024,
            0.026,
            1.0,
            1.001,
            float("nan"),
            float("inf"),
            "invalid",
        ):
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(
                    self._config_with("min_component_span_fraction_diagonal", value)
                )

    def test_positive_but_different_threshold_is_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            validate_config(self._config_with("min_component_pixels_at_1024", 25))


class SynthesisConsistencyConfigurationTests(unittest.TestCase):
    def test_synthesis_integer_controls_reject_lossy_coercion(self) -> None:
        keys = (
            "batch_size",
            "output_height",
            "output_width",
            "samples_per_background",
            "max_injected_assets",
        )
        for key in keys:
            for value in (0, -1, 1.5, True, float("inf"), "invalid"):
                config = copy.deepcopy(DEFAULT_CONFIG)
                config["synthesis"][key] = value
                with (
                    self.subTest(key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

    def test_fixed_schedule_and_companion_policy_are_enforced(self) -> None:
        for section, key in (
            ("synthesis", "background_schedule"),
            ("assets", "semantic_companion_policy"),
        ):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config[section][key] = "unsupported"
            with self.subTest(section=section, key=key):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)

    def test_probabilities_and_overlap_are_bounded(self) -> None:
        for value in (-0.1, 1.1, True, float("nan"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["synthesis"]["composite_asset_probability"] = value
            with self.subTest(kind="composite", value=value):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)
        for value in (0.0, -0.1, 1.1, True, float("nan"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["assets"]["overlap_semantic_fraction"] = value
            with self.subTest(kind="overlap", value=value):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)

    def test_maximum_assets_per_factor_per_source_is_positive_integer(self) -> None:
        for value in (0, -1, 1.5, True, float("inf"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["assets"][
                "maximum_assets_per_factor_per_source"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_label_consistency_cap_is_positive_and_bounded(self) -> None:
        for value in (0, -1, 1.5, True, 129, float("inf"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["synthesis"]["label_consistency"][
                "max_inject_attempts"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)


if __name__ == "__main__":
    unittest.main()
