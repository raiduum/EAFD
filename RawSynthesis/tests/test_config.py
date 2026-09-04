from __future__ import annotations

import copy
import unittest
from pathlib import Path

import yaml

from eafd_raw_synthesis.config import DEFAULT_CONFIG, load_config, validate_config
from eafd_raw_synthesis.constants import (
    DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID,
    DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
    LABEL_CONSISTENCY_POLICY_ID,
    SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
)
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

    def test_output_image_format_is_lossless_png(self) -> None:
        for value in ("jpg", "jpeg", "webp", "PNG"):
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                config = self._retention_config()
                config["synthesis"]["output_image_format"] = value
                validate_config(config)

    def test_public_defaults_hide_locked_legacy_noop_controls(self) -> None:
        root = Path(__file__).resolve().parents[1]
        public_path = root / "configs" / "default.yaml"
        resource_path = (
            root
            / "src"
            / "eafd_raw_synthesis"
            / "resources"
            / "default.yaml"
        )
        self.assertEqual(public_path.read_bytes(), resource_path.read_bytes())
        public = yaml.safe_load(public_path.read_text(encoding="utf-8"))
        targets = public["synthesis"]["retention_targets"]
        self.assertNotIn("semantic_density_weight_power", targets)
        self.assertNotIn("surface_target_scale_fractions", targets)
        self.assertNotIn("prefer_same_source_companion", targets)
        self.assertNotIn("c_surface_spatial_coupling_probability", targets)
        self.assertNotIn(
            "c_surface_spatial_coupling_distance_fraction",
            targets,
        )
        self.assertNotIn(
            "surface_asset_maximum_effective_linear_magnification",
            targets,
        )
        self.assertNotIn(
            "composite_asset_probability",
            public["synthesis"],
        )
        self.assertEqual(
            set(public["assets"]["grouping_gap_pixels"]),
            {"C"},
        )
        self.assertNotIn("surface_transfer_geometry", public["assets"])
        self.assertEqual(load_config(public_path), DEFAULT_CONFIG)

    def test_retention_target_defaults_and_label_policy_are_fixed(self) -> None:
        config = self._retention_config()
        targets = config["synthesis"]["retention_targets"]

        self.assertEqual(config["version"], 4)
        self.assertEqual(config["assets"]["normalized_size"], 512)
        self.assertEqual(config["synthesis"]["max_injected_assets"], 2)
        self.assertEqual(
            config["synthesis"]["placement_transform"],
            {
                "policy_id": (
                    "parity_aware_centered_same_parity_diagonal_pad_v3"
                ),
                "canvas_guard_pixels": 1,
                "continuous_interpolation": "bilinear",
                "semantic_downscale_interpolation": "area",
                "semantic_upscale_interpolation": "nearest",
                "semantic_rotation_interpolation": "bilinear",
                "semantic_coverage_threshold": 0.10,
                "padding_mode": "zeros",
                "align_corners": False,
                "d_subset_f_postcondition": True,
                "surface_atlas_source_domain_erosion_pixels": 2,
                "surface_atlas_source_domain_coverage_threshold": 0.999999,
                "local_c_factor_patch_geometry": {
                    "policy_id": "local_c_factor_patch_geometry_v1",
                    "applicability": "factor_patch_primary_C_v1",
                    "downscale_coverage_threshold": 0.33,
                    "rotation_coverage_threshold": 0.45,
                    "c_with_surface_minimum_roi_size_pixels": 256,
                },
            },
        )
        self.assertEqual(
            targets,
            {
                "policy_id": "deterministic_retained_factor_target_v4",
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
                "semantic_pattern_probabilities": {
                    "C_WITH_SURFACE": {
                        "CF": 0.20,
                        "CFG": 0.35,
                        "CFGD": 0.45,
                    },
                    "SURFACE_ONLY": {
                        "F": 0.02,
                        "FG": 0.08,
                        "FGD": 0.90,
                    },
                },
                "semantic_density_weight_power": 0.0,
                "surface_asset_locality_policy_id": (
                    "whole_specimen_surface_atlas_v1"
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
                "surface_asset_maximum_axis_aligned_boundary_run_fraction": 0.10,
                "surface_asset_maximum_rotation_invariant_straight_boundary_fraction": 0.11,
                "surface_asset_maximum_robust_straight_boundary_fraction": 0.35,
                "surface_asset_compact_thin_guard_minimum_compactness": 15.0,
                "surface_asset_compact_thin_guard_minimum_feret_over_mean_interior_thickness": 23.5,
                "surface_asset_maximum_effective_linear_magnification": 2.5,
                "surface_asset_primitive_guard_minimum_effective_linear_magnification": 2.0,
                "surface_asset_capsule_guard_maximum_compactness": 5.0,
                "surface_asset_capsule_guard_minimum_oriented_aspect_ratio": 2.2,
                "surface_asset_capsule_guard_minimum_solidity": 0.695,
                "surface_asset_capsule_guard_minimum_convexity": 0.65,
                "surface_asset_u_guard_maximum_compactness": 6.0,
                "surface_asset_u_guard_minimum_solidity": 0.60,
                "surface_asset_u_guard_maximum_solidity": 0.75,
                "surface_asset_u_guard_minimum_convexity": 0.55,
                "surface_asset_u_guard_minimum_convexity_defect_depth_over_feret": 0.22,
                "surface_asset_u_guard_minimum_oriented_aspect_ratio": 1.6,
                "surface_asset_ribbon_guard_minimum_oriented_aspect_ratio": 4.0,
                "surface_asset_ribbon_guard_minimum_solidity": 0.60,
                "surface_asset_ribbon_guard_minimum_feret_over_mean_interior_thickness": 15.0,
                "surface_asset_thin_d_guard_minimum_compactness": 11.0,
                "surface_asset_thin_d_guard_minimum_feret_over_mean_interior_thickness": 26.0,
                "surface_target_minimum_total_roi_area_fraction_by_factor": {
                    "F": 0.75,
                    "G": 0.75,
                    "D": 0.40,
                },
                "surface_target_minimum_center_distance_fraction": 0.18,
                "asset_count_by_profile": {
                    "C_ONLY": [1, 2],
                    "C_WITH_SURFACE": [1, 2],
                    "SURFACE_ONLY": [1, 1],
                },
                "surface_target_scale_fractions": [0.25, 0.375, 0.50],
                "surface_target_scale_probabilities": [0.10, 0.60, 0.30],
                "surface_target_periphery_probability": 0.35,
                "surface_target_periphery_band_fraction": 0.25,
                "prefer_same_source_companion": True,
            },
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"]["policy_id"],
            LABEL_CONSISTENCY_POLICY_ID,
        )
        self.assertEqual(config["synthesis"]["asset_cache_items"], 64)
        self.assertEqual(config["synthesis"]["writer_workers"], 2)
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "max_inject_attempts"
            ],
            512,
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "retry_min_residual_strength"
            ],
            1.15,
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"]["retry_recovery"],
            {
                "policy_id": SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
                "start_attempt": 16,
            },
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ],
            {
                "policy_id": DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
                "proposal_policy_id": (
                    DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID
                ),
                "mode_probabilities": {
                    "overlap": 0.55,
                    "adjacent": 0.25,
                    "independent": 0.20,
                },
                "distance_reference": "specimen_equivalent_diameter",
                "near_distance_fraction": 0.02,
                "major_component": {
                    "minimum_fraction_of_c": 0.10,
                    "minimum_pixels_at_1024": 24,
                    "minimum_pixels_floor": 8,
                    "maximum_gap_fraction": 0.035,
                },
                "overlap": {
                    "minimum_c_overlap_fraction": 0.10,
                    "minimum_c_near_surface_fraction": 0.60,
                    "maximum_c_overlap_fraction": 0.85,
                    "maximum_overlap_exemption_surface_fraction": 0.70,
                },
                "adjacent": {
                    "maximum_c_overlap_fraction": 0.35,
                    "maximum_minimum_gap_fraction": 0.01,
                    "minimum_c_near_surface_fraction": 0.30,
                },
            },
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "recipient_surface_appearance_feather"
            ],
            {
                "policy_id": "recipient_surface_inner_cosine_feather_v2",
                "width_fraction_of_min_output_dimension": 0.015625,
                "delta_e_threshold": 2.0,
                "minimum_eafd_delta_e_support_fraction": 0.80,
                "minimum_factor_delta_e_support_fraction": 0.80,
            },
        )
        appearance = config["synthesis"]["label_consistency"][
            "preobservation_appearance_support"
        ]
        self.assertEqual(appearance["delta_e_threshold"], 2.0)
        self.assertEqual(
            appearance["minimum_eafd_delta_e_support_fraction"], 0.80
        )
        self.assertEqual(
            appearance["minimum_factor_delta_e_support_fraction"], 0.80
        )
        self.assertEqual(
            appearance["factor_strength_thresholds"],
            {"C": 0.15, "F": 0.50, "G": 0.50, "D": 0.50},
        )
        self.assertEqual(
            appearance["minimum_factor_strength_support_fraction"], 0.90
        )
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "retained_injected_surface_union_geometry"
            ],
            {
                "policy_id": "retained_injected_surface_atlas_alignment_v4",
                "required_surface_placement_count": 1,
                "maximum_center_error_pixels": 0.75,
                "minimum_roi_to_specimen_diameter_ratio": 1.20,
                "maximum_roi_to_specimen_diameter_ratio": 2.50,
            },
        )
        validate_config(config)

    def test_decomposed_c_surface_relation_contract_is_exact(self) -> None:
        for value in (None, [], "invalid"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

        for mutation in ("missing", "extra"):
            config = self._retention_config()
            relation = config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]
            if mutation == "missing":
                relation.pop("distance_reference")
            else:
                relation["unexpected"] = True
            with self.subTest(mutation=mutation), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for key, value in (
            ("policy_id", "unsupported"),
            ("proposal_policy_id", "unsupported"),
            ("distance_reference", "output_diagonal"),
        ):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ][key] = value
            with self.subTest(key=key), self.assertRaises(ConfigurationError):
                validate_config(config)

        for section in ("major_component", "overlap", "adjacent"):
            for mutation in ("missing", "extra"):
                config = self._retention_config()
                nested = config["synthesis"]["label_consistency"][
                    "decomposed_c_surface_relation"
                ][section]
                if mutation == "missing":
                    nested.pop(next(iter(nested)))
                else:
                    nested["unexpected"] = True
                with (
                    self.subTest(section=section, mutation=mutation),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

    def test_decomposed_c_surface_relation_mode_probabilities_are_validated(
        self,
    ) -> None:
        modes = ("overlap", "adjacent", "independent")
        for selected_mode in modes:
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]["mode_probabilities"] = {
                mode: float(mode == selected_mode) for mode in modes
            }
            with self.subTest(valid_mode=selected_mode):
                validate_config(config)

        for mutation in ("missing", "extra", "not_mapping"):
            config = self._retention_config()
            relation = config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]
            probabilities = relation["mode_probabilities"]
            if mutation == "missing":
                probabilities.pop("independent")
            elif mutation == "extra":
                probabilities["unexpected"] = 0.0
            else:
                relation["mode_probabilities"] = [1.0]
            with self.subTest(mutation=mutation), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for value in (
            -0.1,
            True,
            False,
            float("nan"),
            float("inf"),
            "0.55",
            None,
        ):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]["mode_probabilities"]["overlap"] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]["mode_probabilities"] = {
            "overlap": 0.50,
            "adjacent": 0.25,
            "independent": 0.20,
        }
        with self.assertRaisesRegex(ConfigurationError, "must sum to 1"):
            validate_config(config)

    def test_decomposed_c_surface_relation_geometry_bounds_are_validated(
        self,
    ) -> None:
        for value in (0.01, 0.10):
            config = self._retention_config()
            relation = config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]
            relation["near_distance_fraction"] = value
            relation["adjacent"]["maximum_minimum_gap_fraction"] = value
            with self.subTest(valid_near_distance=value):
                validate_config(config)

        bounded_fraction_cases = (
            ("major_component", "minimum_fraction_of_c", False),
            ("overlap", "minimum_c_overlap_fraction", True),
            ("overlap", "minimum_c_near_surface_fraction", True),
            ("overlap", "maximum_c_overlap_fraction", True),
            (
                "overlap",
                "maximum_overlap_exemption_surface_fraction",
                True,
            ),
            ("adjacent", "maximum_c_overlap_fraction", True),
            ("adjacent", "minimum_c_near_surface_fraction", True),
        )
        for section, key, zero_allowed in bounded_fraction_cases:
            invalid_values = [
                -0.01,
                1.01,
                True,
                float("nan"),
                float("inf"),
                "0.5",
            ]
            if not zero_allowed:
                invalid_values.append(0.0)
            for value in invalid_values:
                config = self._retention_config()
                config["synthesis"]["label_consistency"][
                    "decomposed_c_surface_relation"
                ][section][key] = value
                with (
                    self.subTest(section=section, key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

        for key in ("minimum_pixels_at_1024", "minimum_pixels_floor"):
            for value in (0, -1, 1.5, True, float("inf"), "invalid"):
                config = self._retention_config()
                config["synthesis"]["label_consistency"][
                    "decomposed_c_surface_relation"
                ]["major_component"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
                    validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]["major_component"]["minimum_pixels_floor"] = 25
        with self.assertRaisesRegex(ConfigurationError, "floor cannot exceed"):
            validate_config(config)

        for section, key, maximum in (
            ("root", "near_distance_fraction", 0.10),
            ("major_component", "maximum_gap_fraction", 0.10),
        ):
            for value in (0.0, -0.01, maximum + 0.001, True, float("nan"), "0.02"):
                config = self._retention_config()
                relation = config["synthesis"]["label_consistency"][
                    "decomposed_c_surface_relation"
                ]
                if section == "root":
                    relation[key] = value
                else:
                    relation[section][key] = value
                with (
                    self.subTest(section=section, key=key, value=value),
                    self.assertRaises(ConfigurationError),
                ):
                    validate_config(config)

        config = self._retention_config()
        overlap = config["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]["overlap"]
        overlap["minimum_c_overlap_fraction"] = 0.90
        overlap["maximum_c_overlap_fraction"] = 0.80
        with self.assertRaisesRegex(ConfigurationError, "bounds must be ordered"):
            validate_config(config)

        for value in (0.0, -0.01, 0.021, True, float("nan"), "0.01"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "decomposed_c_surface_relation"
            ]["adjacent"]["maximum_minimum_gap_fraction"] = value
            with self.subTest(adjacent_gap=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

    def test_local_c_factor_patch_geometry_contract_is_exact(self) -> None:
        mutations = {
            "policy_id": "unsupported",
            "applicability": "all_C_v1",
            "downscale_coverage_threshold": 0.32,
            "rotation_coverage_threshold": 0.44,
            "c_with_surface_minimum_roi_size_pixels": 192,
        }
        for key, value in mutations.items():
            config = self._retention_config()
            config["synthesis"]["placement_transform"][
                "local_c_factor_patch_geometry"
            ][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(
                ConfigurationError,
                "synthesis.placement_transform must exactly match",
            ):
                validate_config(config)

        for mutation in ("missing", "extra"):
            config = self._retention_config()
            local_c = config["synthesis"]["placement_transform"][
                "local_c_factor_patch_geometry"
            ]
            if mutation == "missing":
                local_c.pop("applicability")
            else:
                local_c["unexpected"] = True
            with self.subTest(mutation=mutation), self.assertRaisesRegex(
                ConfigurationError,
                "synthesis.placement_transform must exactly match",
            ):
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

        for value in (-0.1, 1.1, True, float("nan"), "invalid"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_asset_maximum_axis_aligned_boundary_run_fraction"
            ] = value
            with self.subTest(
                key="surface_asset_maximum_axis_aligned_boundary_run_fraction",
                value=value,
            ), self.assertRaises(ConfigurationError):
                validate_config(config)

        for value in (-0.1, 1.1, True, float("nan"), "invalid"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_asset_maximum_rotation_invariant_straight_boundary_fraction"
            ] = value
            with self.subTest(
                key=(
                    "surface_asset_maximum_rotation_invariant_"
                    "straight_boundary_fraction"
                ),
                value=value,
            ), self.assertRaises(ConfigurationError):
                validate_config(config)

        for value in (0.0, 0.5, 8.1, True, float("nan"), "invalid"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "surface_asset_maximum_effective_linear_magnification"
            ] = value
            with self.subTest(
                key="surface_asset_maximum_effective_linear_magnification",
                value=value,
            ), self.assertRaises(ConfigurationError):
                validate_config(config)

        for key in (
            "surface_asset_compact_thin_guard_minimum_compactness",
            "surface_asset_compact_thin_guard_minimum_feret_over_mean_interior_thickness",
        ):
            for value in (0.0, 0.5, 1000.1, True, float("nan"), "invalid"):
                config = self._retention_config()
                config["synthesis"]["retention_targets"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
                    validate_config(config)

        config = self._retention_config()
        config["synthesis"]["retention_targets"][
            "surface_asset_locality_policy_id"
        ] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_appearance_and_final_geometry_policies_fail_closed(self) -> None:
        consistency_path = ("synthesis", "label_consistency")

        config = self._retention_config()
        config[consistency_path[0]][consistency_path[1]][
            "preobservation_appearance_support"
        ]["policy_id"] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"][
            "recipient_surface_appearance_feather"
        ]["policy_id"] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        for value in (0.0, 0.101, True, float("nan"), "0.015625"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "recipient_surface_appearance_feather"
            ]["width_fraction_of_min_output_dimension"] = value
            with self.subTest(key="recipient_feather", value=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for key, values in (
            ("delta_e_threshold", (0.0, 100.1, True, float("nan"))),
            (
                "minimum_eafd_delta_e_support_fraction",
                (-0.1, 1.1, True, float("nan")),
            ),
            (
                "minimum_factor_delta_e_support_fraction",
                (-0.1, 1.1, True, float("nan")),
            ),
        ):
            for value in values:
                config = self._retention_config()
                config["synthesis"]["label_consistency"][
                    "recipient_surface_appearance_feather"
                ][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
                    validate_config(config)

        for key, values in (
            ("delta_e_threshold", (0.0, 100.1, True, float("nan"))),
            (
                "minimum_eafd_delta_e_support_fraction",
                (-0.1, 1.1, True, float("nan")),
            ),
            (
                "minimum_factor_delta_e_support_fraction",
                (-0.1, 1.1, True, float("nan")),
            ),
            (
                "minimum_factor_strength_support_fraction",
                (-0.1, 1.1, True, float("nan")),
            ),
        ):
            for value in values:
                config = self._retention_config()
                config["synthesis"]["label_consistency"][
                    "preobservation_appearance_support"
                ][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
                    validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"][
            "retained_injected_surface_union_geometry"
        ]["policy_id"] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        for value in (0, 2, 1.5, True, float("nan"), "invalid"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "retained_injected_surface_union_geometry"
            ]["required_surface_placement_count"] = value
            with self.subTest(key="required_count", value=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for key, values in (
            (
                "maximum_center_error_pixels",
                (-0.1, 2.1, True, float("nan"), "0.75"),
            ),
            (
                "minimum_roi_to_specimen_diameter_ratio",
                (0.0, 1.01, True, float("nan"), "0.75"),
            ),
            (
                "maximum_roi_to_specimen_diameter_ratio",
                (0.99, 3.01, True, float("nan"), "1.25"),
            ),
        ):
            for value in values:
                config = self._retention_config()
                config["synthesis"]["label_consistency"][
                    "retained_injected_surface_union_geometry"
                ][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(
                    ConfigurationError
                ):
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

    def test_semantic_pattern_probabilities_are_strict_and_extensible(
        self,
    ) -> None:
        valid = self._retention_config()
        valid["synthesis"]["retention_targets"][
            "semantic_pattern_probabilities"
        ] = {
            "C_WITH_SURFACE": {"CF": 0.50, "CFD": 0.50},
            "SURFACE_ONLY": {"F": 0.50, "FD": 0.50},
        }
        validate_config(valid)

        invalid_mappings = (
            {"C_WITH_SURFACE": {"CF": 1.0}},
            {
                "C_WITH_SURFACE": {"CF": 1.0},
                "SURFACE_ONLY": {},
            },
            {
                "C_WITH_SURFACE": {"CF": 0.9, "CFG": 0.2},
                "SURFACE_ONLY": {"FGD": 1.0},
            },
            {
                "C_WITH_SURFACE": {"FC": 1.0},
                "SURFACE_ONLY": {"FGD": 1.0},
            },
            {
                "C_WITH_SURFACE": {"CF": 1.0},
                "SURFACE_ONLY": {"D": 1.0},
            },
            {
                "C_WITH_SURFACE": {"FG": 1.0},
                "SURFACE_ONLY": {"FGD": 1.0},
            },
            {
                "C_WITH_SURFACE": {"CF": 1.0},
                "SURFACE_ONLY": {"CFG": 1.0},
            },
        )
        for mapping in invalid_mappings:
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "semantic_pattern_probabilities"
            ] = mapping
            with self.subTest(mapping=mapping), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for value in (-0.1, True, float("nan"), "0.2"):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "semantic_pattern_probabilities"
            ]["C_WITH_SURFACE"]["CF"] = value
            with self.subTest(value=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

    def test_atlas_semantic_density_weight_is_fixed_zero(self) -> None:
        config = self._retention_config()
        config["synthesis"]["retention_targets"][
            "semantic_density_weight_power"
        ] = 0.0
        validate_config(config)

        for value in (
            -0.001,
            0.001,
            4.0,
            4.001,
            True,
            float("nan"),
            float("inf"),
            "0.0",
        ):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "semantic_density_weight_power"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_legacy_local_surface_scale_plan_is_compatibility_locked(self) -> None:
        alternative_plans = (
            ([0.25, 0.50], [0.25, 0.75]),
            ([0.125, 0.25, 0.50], [0.0, 0.5, 0.5]),
            ([0.25], [1.0]),
        )
        for scales, probabilities in alternative_plans:
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            targets["surface_target_scale_fractions"] = scales
            targets["surface_target_scale_probabilities"] = probabilities
            with (
                self.subTest(scales=scales, probabilities=probabilities),
                self.assertRaisesRegex(
                    ConfigurationError,
                    "legacy local-surface retention overrides",
                ),
            ):
                validate_config(config)

    def test_legacy_surface_area_and_periphery_controls_are_locked(self) -> None:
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

    def test_surface_profiles_use_one_atlas_and_at_most_one_local_c(self) -> None:
        expected = {
            "C_WITH_SURFACE": [1, 2],
            "SURFACE_ONLY": [1, 1],
        }
        invalid = {
            "C_WITH_SURFACE": [1, 1],
            "SURFACE_ONLY": [1, 2],
        }
        for profile in ("C_WITH_SURFACE", "SURFACE_ONLY"):
            config = self._retention_config()
            targets = config["synthesis"]["retention_targets"]
            self.assertEqual(
                targets["asset_count_by_profile"][profile], expected[profile]
            )
            targets["asset_count_by_profile"][profile] = invalid[profile]
            with (
                self.subTest(profile=profile),
                self.assertRaisesRegex(
                    ConfigurationError,
                    "whole_specimen_surface_atlas_v1 requires",
                ),
            ):
                validate_config(config)

    def test_whole_specimen_atlas_requires_normalized_size_512(self) -> None:
        config = self._retention_config()
        self.assertEqual(config["assets"]["normalized_size"], 512)
        validate_config(config)

        for value in (32, 64, 256, 1024):
            config = self._retention_config()
            config["assets"]["normalized_size"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    ConfigurationError,
                    "assets.normalized_size=512",
                ),
            ):
                validate_config(config)

    def test_whole_specimen_atlas_fixes_global_asset_cap_at_two(self) -> None:
        for value in (1, 3, 4):
            config = self._retention_config()
            config["synthesis"]["max_injected_assets"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    ConfigurationError,
                    "synthesis.max_injected_assets=2",
                ),
            ):
                validate_config(config)

    def test_retry_min_residual_strength_is_finite_and_within_range(self) -> None:
        config = self._retention_config()
        self.assertEqual(
            config["synthesis"]["label_consistency"][
                "retry_min_residual_strength"
            ],
            1.15,
        )
        validate_config(config)

        for value in (0.74, 1.26, True, float("nan"), float("inf"), "1.15"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "retry_min_residual_strength"
            ] = value
            with (
                self.subTest(value=value),
                self.assertRaises(ConfigurationError),
            ):
                validate_config(config)

        for value in (
            None,
            [0.75],
            [0.75, 1.25, 1.5],
            [True, 1.25],
            [0.75, "1.25"],
            [0.75, float("nan")],
            [0.75, float("inf")],
        ):
            config = self._retention_config()
            config["synthesis"]["residual_strength"] = value
            with (
                self.subTest(residual_strength=value),
                self.assertRaises(ConfigurationError),
            ):
                validate_config(config)

    def test_prefer_same_source_companion_must_be_boolean(self) -> None:
        for value in (0, 1, 0.0, 1.0, "true", None):
            config = self._retention_config()
            config["synthesis"]["retention_targets"][
                "prefer_same_source_companion"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_profile_asset_count_ranges_are_bounded_and_atlas_fixed(
        self,
    ) -> None:
        config = self._retention_config()
        config["synthesis"]["retention_targets"]["asset_count_by_profile"][
            "C_WITH_SURFACE"
        ] = [1, 1]
        with self.assertRaisesRegex(
            ConfigurationError,
            "whole_specimen_surface_atlas_v1 requires",
        ):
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

    def test_legacy_composite_and_overlap_controls_are_locked(self) -> None:
        for value in (0.0, 0.5, 1.0, True, float("nan"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["synthesis"]["composite_asset_probability"] = value
            with self.subTest(kind="composite", value=value):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)
        for value in (0.0, 0.5, 1.0, True, float("nan"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["assets"]["overlap_semantic_fraction"] = value
            with self.subTest(kind="overlap", value=value):
                with self.assertRaises(ConfigurationError):
                    validate_config(config)

        config = copy.deepcopy(DEFAULT_CONFIG)
        config["assets"]["grouping_gap_pixels"]["F"] = 9
        with self.assertRaisesRegex(ConfigurationError, "legacy F/G/D local"):
            validate_config(config)

        config = copy.deepcopy(DEFAULT_CONFIG)
        config["assets"]["surface_transfer_geometry"]["maximum_zoom"] = 1.5
        with self.assertRaisesRegex(ConfigurationError, "legacy local-surface"):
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
        for value in (0, -1, 1.5, True, 1025, float("inf"), "invalid"):
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["synthesis"]["label_consistency"][
                "max_inject_attempts"
            ] = value
            with self.subTest(value=value), self.assertRaises(ConfigurationError):
                validate_config(config)

    def test_retry_recovery_contract_is_exact_and_bounded_by_retry_cap(
        self,
    ) -> None:
        for value in (None, [], "invalid"):
            config = self._retention_config()
            config["synthesis"]["label_consistency"][
                "retry_recovery"
            ] = value
            with self.subTest(value=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        for mutation in ("missing", "extra"):
            config = self._retention_config()
            recovery = config["synthesis"]["label_consistency"][
                "retry_recovery"
            ]
            if mutation == "missing":
                recovery.pop("start_attempt")
            else:
                recovery["unexpected"] = True
            with self.subTest(mutation=mutation), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"]["retry_recovery"][
            "policy_id"
        ] = "unsupported"
        with self.assertRaises(ConfigurationError):
            validate_config(config)

        for value in (
            0,
            -1,
            1.5,
            True,
            float("inf"),
            "invalid",
            None,
            512,
            513,
        ):
            config = self._retention_config()
            config["synthesis"]["label_consistency"]["retry_recovery"][
                "start_attempt"
            ] = value
            with self.subTest(value=value), self.assertRaises(
                ConfigurationError
            ):
                validate_config(config)

        config = self._retention_config()
        config["synthesis"]["label_consistency"]["max_inject_attempts"] = 16
        with self.assertRaises(ConfigurationError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
