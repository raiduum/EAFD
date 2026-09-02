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

        self.assertEqual(config["version"], 3)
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
                "surface_asset_locality_policy_id": (
                    "source_local_surface_component_after_tight_crop_v2"
                ),
                "surface_asset_minimum_normalized_primary_support_fraction": {
                    "F": 0.20,
                    "G": 0.20,
                    "D": 0.10,
                },
                "surface_asset_maximum_source_specimen_area_fraction": 0.10,
                "surface_asset_maximum_source_dimension_fraction": 0.50,
                "surface_asset_maximum_semantic_bbox_fraction": 0.25,
                "surface_asset_maximum_content_edge_run_fraction": 0.20,
                "surface_target_minimum_total_roi_area_fraction_by_factor": {
                    "F": 0.75,
                    "G": 0.75,
                    "D": 0.40,
                },
                "surface_target_minimum_center_distance_fraction": 0.18,
                "asset_count_by_profile": {
                    "C_ONLY": [1, 2],
                    "C_WITH_SURFACE": [4, 4],
                    "SURFACE_ONLY": [3, 4],
                },
                "surface_target_scale_fractions": [0.25, 0.375, 0.50],
                "surface_target_scale_probabilities": [0.10, 0.60, 0.30],
                "surface_target_periphery_probability": 0.35,
                "surface_target_periphery_band_fraction": 0.25,
                "c_surface_spatial_coupling_probability": 0.60,
                "c_surface_spatial_coupling_distance_fraction": [0.02, 0.16],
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

    def test_surface_asset_locality_policy_is_fail_closed(self) -> None:
        targets = self._retention_config()["synthesis"]["retention_targets"]
        invalid_values = (0.0, -0.1, 1.1, True, float("inf"))
        for key in (
            "surface_asset_maximum_source_specimen_area_fraction",
            "surface_asset_maximum_source_dimension_fraction",
            "surface_asset_maximum_semantic_bbox_fraction",
        ):
            for value in invalid_values:
                config = self._retention_config()
                config["synthesis"]["retention_targets"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
                    validate_config(config)

        config = self._retention_config()
        config["synthesis"]["retention_targets"][
            "surface_asset_maximum_content_edge_run_fraction"
        ] = 1.1
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        config = self._retention_config()
        config["synthesis"]["retention_targets"][
            "surface_asset_locality_policy_id"
        ] = "unsupported"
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

    def test_surface_target_scale_plan_is_validated(self) -> None:
        valid_plans = (
            ([0.25, 0.50], [0.25, 0.75]),
            ([0.125, 0.25, 0.50], [0.0, 0.5, 0.5]),
        )
        for scales, probabilities in valid_plans:
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            targets["surface_target_scale_fractions"] = scales
            targets["surface_target_scale_probabilities"] = probabilities
            validate_config(config)

        invalid_plans = (
            ([0.25], [1.0]),
            ([0.25, 0.25], [0.5, 0.5]),
            ([0.50, 0.25], [0.5, 0.5]),
            ([0.0, 0.25], [0.5, 0.5]),
            ([0.25, 1.01], [0.5, 0.5]),
            ([0.25, 0.50], [0.5]),
            ([0.25, 0.50], [-0.1, 1.1]),
            ([0.25, 0.50], [0.4, 0.5]),
        )
        for scales, probabilities in invalid_plans:
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            targets["surface_target_scale_fractions"] = scales
            targets["surface_target_scale_probabilities"] = probabilities
            with self.subTest(scales=scales, probabilities=probabilities):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)

    def test_surface_area_periphery_and_coupling_controls_are_bounded(self) -> None:
        scalar_cases = (
            (
                "surface_target_minimum_center_distance_fraction",
                (-0.1, 0.51, True, float("nan"), "0.18"),
            ),
            (
                "surface_target_periphery_probability",
                (-0.1, 1.1, True, float("nan"), "0.35"),
            ),
            (
                "surface_target_periphery_band_fraction",
                (0.0, -0.1, 0.5, True, float("nan"), "0.25"),
            ),
            (
                "c_surface_spatial_coupling_probability",
                (-0.1, 1.1, True, float("nan"), "0.6"),
            ),
        )
        for key, invalid_values in scalar_cases:
            for value in invalid_values:
                config = self._retention_config()
                config["synthesis"]["retention_targets"][key] = value
                with (
                    self.subTest(key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

        for value in (0.0, -0.1, 1.1, True, float("nan"), "0.75"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_target_minimum_total_roi_area_fraction_by_factor"
            ]["F"] = value
            with self.subTest(roi_floor=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        invalid_ranges = (
            (0.1, 0.2),
            [0.1],
            [0.1, 0.2, 0.3],
            [-0.1, 0.2],
            [0.2, 1.1],
            [0.3, 0.2],
            [True, 0.2],
            [0.1, float("nan")],
            ["0.1", 0.2],
        )
        for value in invalid_ranges:
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "c_surface_spatial_coupling_distance_fraction"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_surface_area_floor_must_be_reachable_for_each_active_profile(
        self,
    ) -> None:
        for profile, minimum_count in (("SURFACE_ONLY", [1, 4]),):
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            targets["profile_probabilities"] = {
                key: float(key == profile)
                for key in ("C_ONLY", "C_WITH_SURFACE", "SURFACE_ONLY")
            }
            targets["asset_count_by_profile"][profile] = minimum_count
            with (
                self.subTest(profile=profile),
                self.assertRaisesRegex(ConfigurationError, "unreachable"),
            ):
                validate_config(config)

    def test_surface_area_reachability_ignores_zero_probability_scales(
        self,
    ) -> None:
        config = self._retention_config()
        targets = config["synthesis"]["retention_targets"]
        targets["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 1.0,
            "SURFACE_ONLY": 0.0,
        }
        targets["surface_target_scale_probabilities"] = [1.0, 0.0, 0.0]
        with self.assertRaisesRegex(ConfigurationError, "unreachable"):
            validate_config(config)

        targets["profile_probabilities"] = {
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

    def test_profile_asset_count_ranges_are_bounded_and_coupled_count_is_four(
        self,
    ) -> None:
        config = self._retention_config()
        config["synthesis"]["retention_targets"]["asset_count_by_profile"][
            "C_WITH_SURFACE"
        ] = [3, 4]
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        invalid_values = ([0, 1], [2, 1], [1.5, 2], [1, 5], [1], (1, 2))
        for value in invalid_values:
            config = self._retention_config()
            config["synthesis"]["retention_targets"]["asset_count_by_profile"][
                "SURFACE_ONLY"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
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
