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
    @staticmethod
    def _retention_config() -> dict[str, object]:
        return copy.deepcopy(DEFAULT_CONFIG)

    def test_retention_target_defaults_and_label_policy_are_fixed(self) -> None:
        config = self._retention_config()
        targets = config["synthesis"]["retention_targets"]

        self.assertEqual(config["version"], 2)
        self.assertEqual(
            targets,
            {
                "policy_id": "deterministic_retained_factor_target_v1",
                "profile_probabilities": {
                    "C_ONLY": 0.05,
                    "C_WITH_SURFACE": 0.35,
                    "SURFACE_ONLY": 0.60,
                },
                "surface_factor_probabilities": {
                    "F": 0.25,
                    "G": 0.40,
                    "D": 0.35,
                },
                "semantic_density_weight_power": 2.0,
                "surface_target_min_scale_fraction": 0.46,
                "surface_target_center_fraction": [0.28, 0.72],
                "prefer_same_source_companion": True,
            },
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"]["policy_id"],
            "retry_inject_until_retention_target_v2",
        )
        validate_config(config)

    def test_retention_target_requires_exact_keys_and_policy(self) -> None:
        for mutation in ("missing", "extra"):
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            if mutation == "missing":
                targets.pop("semantic_density_weight_power")
            else:
                targets["unexpected"] = 1
            with self.subTest(mutation=mutation), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        config = self._retention_config()
        config["synthesis"]["retention_targets"]["policy_id"] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"]["policy_id"] = (
            "retry_inject_until_retained_eafd_v1"
        )
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_retention_probability_maps_require_exact_keys(self) -> None:
        cases = (
            ("profile_probabilities", "C_ONLY"),
            ("surface_factor_probabilities", "F"),
        )
        for mapping_name, removed_key in cases:
            for mutation in ("missing", "extra", "not_mapping"):
                config = self._retention_config()
                targets = config["synthesis"]["retention_targets"]
                mapping = targets[mapping_name]
                if mutation == "missing":
                    mapping.pop(removed_key)
                elif mutation == "extra":
                    mapping["unexpected"] = 0.0
                else:
                    targets[mapping_name] = [1.0]
                with (
                    self.subTest(mapping=mapping_name, mutation=mutation),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

    def test_retention_probabilities_must_be_finite_nonboolean_and_nonnegative(
        self,
    ) -> None:
        invalid_values = (
            -0.1,
            True,
            False,
            float("nan"),
            float("inf"),
            "0.25",
            None,
        )
        cases = (
            ("profile_probabilities", "C_ONLY"),
            ("surface_factor_probabilities", "F"),
        )
        for mapping_name, key in cases:
            for value in invalid_values:
                config = self._retention_config()
                config["synthesis"]["retention_targets"][mapping_name][key] = value
                with (
                    self.subTest(mapping=mapping_name, key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

    def test_retention_probability_maps_must_sum_to_one(self) -> None:
        cases = (
            (
                "profile_probabilities",
                {"C_ONLY": 0.05, "C_WITH_SURFACE": 0.35, "SURFACE_ONLY": 0.59},
            ),
            (
                "surface_factor_probabilities",
                {"F": 0.25, "G": 0.40, "D": 0.34},
            ),
        )
        for mapping_name, values in cases:
            config = self._retention_config()
            config["synthesis"]["retention_targets"][mapping_name] = values
            with self.subTest(mapping=mapping_name), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

    def test_semantic_density_weight_power_is_finite_and_bounded(self) -> None:
        for value in (0.0, 4.0):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "semantic_density_weight_power"
            ] = value
            validate_config(config)

        for value in (-0.001, 4.001, True, float("nan"), float("inf"), "2.0"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "semantic_density_weight_power"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_surface_target_min_scale_is_finite_and_in_unit_interval(self) -> None:
        for value in (0.001, 1.0):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_target_min_scale_fraction"
            ] = value
            validate_config(config)

        for value in (0.0, -0.001, 1.001, True, float("nan"), float("inf"), "0.5"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_target_min_scale_fraction"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_surface_target_center_requires_ordered_finite_list_in_unit_interval(
        self,
    ) -> None:
        for value in ([0.0, 0.0], [1.0, 1.0], [0.0, 1.0]):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {
                "C_ONLY": 1.0,
                "C_WITH_SURFACE": 0.0,
                "SURFACE_ONLY": 0.0,
            }
            config["synthesis"]["retention_targets"][
                "surface_target_center_fraction"
            ] = value
            validate_config(config)

        invalid_values = (
            (0.2, 0.8),
            [0.2],
            [0.2, 0.8, 0.9],
            [-0.1, 0.8],
            [0.2, 1.1],
            [0.8, 0.2],
            [True, 0.8],
            [0.2, float("nan")],
            [0.2, float("inf")],
            ["0.2", 0.8],
        )
        for value in invalid_values:
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_target_center_fraction"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_surface_target_center_must_intersect_when_surface_is_enabled(
        self,
    ) -> None:
        config = self._retention_config()
        config["synthesis"]["center_fraction"] = [0.80, 0.90]
        config["synthesis"]["retention_targets"][
            "surface_target_center_fraction"
        ] = [0.10, 0.20]
        with self.assertRaisesRegex(ConfigurationError, "must intersect"):
            validate_config(config)

        config["synthesis"]["retention_targets"]["profile_probabilities"] = {
            "C_ONLY": 1.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 0.0,
        }
        validate_config(config)

    def test_prefer_same_source_companion_must_be_boolean(self) -> None:
        for value in (0, 1, 0.0, 1.0, "true", None):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "prefer_same_source_companion"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_c_with_surface_requires_two_available_injection_slots(self) -> None:
        config = self._retention_config()
        config["synthesis"]["injected_asset_count"] = [1, 1]
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        config["synthesis"]["retention_targets"]["profile_probabilities"] = {
            "C_ONLY": 0.40,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 0.60,
        }
        validate_config(config)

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
