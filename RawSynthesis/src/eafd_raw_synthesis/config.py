from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    AGGREGATE_COEFFICIENTS,
    AREA_KNOTS,
    C_GEOMETRY_POLICY,
    DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID,
    DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
    FACTORS,
    LABEL_CONSISTENCY_POLICY_ID,
    SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
)
from .errors import ConfigurationError
from .utils import stable_digest


# These fields were user-tunable local F/G/D patch-selection controls before
# the v0.11 whole-specimen atlas contract.  The still-referenced compatibility
# values remain fixed in the resolved config and are deliberately absent from
# public YAML.  The obsolete center-proxy C/surface coupling controls are not
# retained: v0.11.4 replaces them with a final-mask relation policy and a
# provenance-bound proposal strategy for the expensive adjacent mode.
_LEGACY_LOCAL_SURFACE_COMPATIBILITY: dict[str, Any] = {
    "semantic_density_weight_power": 0.0,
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
    "surface_target_scale_fractions": [0.25, 0.375, 0.50],
    "surface_target_scale_probabilities": [0.10, 0.60, 0.30],
    "surface_target_periphery_probability": 0.35,
    "surface_target_periphery_band_fraction": 0.25,
    "prefer_same_source_companion": True,
}


_LOCAL_C_FACTOR_PATCH_GEOMETRY: dict[str, Any] = {
    "policy_id": "local_c_factor_patch_geometry_v1",
    "applicability": "factor_patch_primary_C_v1",
    "downscale_coverage_threshold": 0.33,
    "rotation_coverage_threshold": 0.45,
    "c_with_surface_minimum_roi_size_pixels": 256,
}


DEFAULT_CONFIG: dict[str, Any] = {
    "version": 4,
    "seed": 20260825,
    "index": {
        "annotation_manifest_filename": "EAFD_all_mask_manifest.json",
        "require_rgb_masks": True,
        "strict_binary": True,
        "black_max": 32,
        "white_min": 223,
        "max_ambiguous_fraction": 0.0,
        "area_score_validation_tolerance": 0.0005,
    },
    "assets": {
        "normalized_size": 512,
        "context_margin_fraction": 0.025,
        "context_margin_min_pixels": 12,
        "feather_pixels": 2.0,
        "grouping_gap_pixels": {
            "C": 1,
            "F": 8,
            "G": 8,
            "D": 6,
        },
        "minimum_pixels": {
            "C": 8,
            "F": 32,
            "G": 32,
            "D": 24,
        },
        "maximum_assets_per_factor_per_source": 32,
        "semantic_companion_policy": "intersecting_component_iou_v1",
        "overlap_semantic_fraction": 0.35,
        "surface_transfer_geometry": {
            "policy_id": "semantic_union_tight_crop_max2x_v1",
            "safety_border_pixels": 4,
            "maximum_zoom": 2.0,
        },
    },
    "harmonization": {
        "mode": "relative_log_luminance_chroma_v1",
        "epsilon": 0.0001,
        "shadow_chroma_floor": 0.03,
        "luminance_log_ratio_clip": [-2.0, 0.7],
        "chroma_log_ratio_clip": [-0.7, 0.7],
        "chroma_strength": 1.0,
        "c_factor_patch_visibility_floor": {
            "policy_id": "local_c_effective_darkening_floor_v1",
            "minimum_alpha_on_semantic": 0.20,
            "maximum_effective_log_luminance_ratio": -0.10,
        },
        "local_luminance_auxiliary": {
            "policy_id": "stochastic_severity_conditioned_lstar_v1",
            "enabled": True,
            "reinforce_probability_by_level": {
                "L": 0.20,
                "M": 0.35,
                "H": 0.50,
            },
            "reinforce_delta_lstar_by_level": {
                "L": [0.25, 1.50],
                "M": [0.50, 3.00],
                "H": [1.00, 4.50],
            },
            "local_severity_gamma": [0.80, 1.20],
            "total_darkening_headroom_delta_lstar": 4.50,
        },
    },
    "synthesis": {
        "device": "cuda",
        "require_cuda": True,
        "batch_size": 8,
        "output_height": 1024,
        "output_width": 1024,
        "background_schedule": "round_robin_v1",
        "samples_per_background": 10,
        "max_injected_assets": 2,
        "avoid_self_donor": True,
        "composite_asset_probability": 0.35,
        "recipe_probabilities": {"inject": 0.95, "no_injection": 0.05},
        "placement_scale_fraction": [0.16, 0.46],
        "rotation_degrees": [-35.0, 35.0],
        "residual_strength": [0.75, 1.25],
        "center_fraction": [0.18, 0.82],
        "asset_cache_items": 64,
        "roi_buckets": [128, 192, 256, 384, 512, 768, 896, 1024],
        "surface_atlas_overscan_fraction": 1.20,
        "surface_atlas_bucket_step": 64,
        "placement_transform": {
            "policy_id": "parity_aware_centered_same_parity_diagonal_pad_v3",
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
            "local_c_factor_patch_geometry": copy.deepcopy(
                _LOCAL_C_FACTOR_PATCH_GEOMETRY
            ),
        },
        "occlusion_alpha_threshold": 0.90,
        "writer_workers": 2,
        "output_image_format": "png",
        "output_mask_polarity": "black_foreground",
        "retention_targets": {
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
            **copy.deepcopy(_LEGACY_LOCAL_SURFACE_COMPATIBILITY),
            "surface_asset_locality_policy_id": "whole_specimen_surface_atlas_v1",
            "asset_count_by_profile": {
                "C_ONLY": [1, 2],
                "C_WITH_SURFACE": [1, 2],
                "SURFACE_ONLY": [1, 1],
            },
        },
        "label_consistency": {
            "policy_id": LABEL_CONSISTENCY_POLICY_ID,
            "max_inject_attempts": 512,
            "retry_min_residual_strength": 1.15,
            "retry_recovery": {
                "policy_id": SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
                "start_attempt": 16,
            },
            "decomposed_c_surface_relation": {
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
            "clip_unretained_injected_appearance": True,
            "recipient_surface_appearance_feather": {
                "policy_id": "recipient_surface_inner_cosine_feather_v2",
                "width_fraction_of_min_output_dimension": 0.015625,
                "delta_e_threshold": 2.0,
                "minimum_eafd_delta_e_support_fraction": 0.80,
                "minimum_factor_delta_e_support_fraction": 0.80,
            },
            "preobservation_appearance_support": {
                "policy_id": "retained_injected_preobservation_support_v1",
                "delta_e_threshold": 2.0,
                "minimum_eafd_delta_e_support_fraction": 0.80,
                "minimum_factor_delta_e_support_fraction": 0.80,
                "factor_strength_thresholds": {
                    "C": 0.15,
                    "F": 0.50,
                    "G": 0.50,
                    "D": 0.50,
                },
                "minimum_factor_strength_support_fraction": 0.90,
            },
            "retained_injected_surface_union_geometry": {
                "policy_id": "retained_injected_surface_atlas_alignment_v4",
                "required_surface_placement_count": 1,
                "maximum_center_error_pixels": 0.75,
                "minimum_roi_to_specimen_diameter_ratio": 1.20,
                "maximum_roi_to_specimen_diameter_ratio": 2.50,
            },
        },
    },
    "observation": {
        "brightness": [0.88, 1.12],
        "contrast": [0.90, 1.10],
        "gamma": [0.90, 1.10],
        "white_balance": [0.96, 1.04],
        "gaussian_noise_std": [0.0, 0.018],
        "blur_probability": 0.20,
    },
    "scoring": {
        "policy_id": "eafd_four_factor_score_v1",
        "area_knots": {key: list(value) for key, value in AREA_KNOTS.items()},
        "aggregate_coefficients": dict(AGGREGATE_COEFFICIENTS),
        "d_subset_f_policy": "promote_F_to_L_when_D_retained",
        "c_geometry": dict(C_GEOMETRY_POLICY),
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with Path(path).open("r", encoding="utf-8") as handle:
            override = yaml.safe_load(handle) or {}
        if not isinstance(override, dict):
            raise ConfigurationError("configuration root must be a mapping")
        config = _deep_merge(config, override)
    validate_config(config)
    return config


def _range(config: dict[str, Any], path: str) -> tuple[float, float]:
    value: Any = config
    for part in path.split("."):
        value = value[part]
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigurationError(f"{path} must contain exactly two values")
    low = _finite_number(value[0], f"{path}[0]")
    high = _finite_number(value[1], f"{path}[1]")
    if low > high:
        raise ConfigurationError(f"{path} lower bound exceeds upper bound")
    return low, high


def _positive_integer(value: Any, path: str) -> int:
    if isinstance(value, bool):
        raise ConfigurationError(f"{path} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{path} must be a positive integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number < 1:
        raise ConfigurationError(f"{path} must be a positive integer")
    return int(number)


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{path} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"{path} must be a finite number")
    return number


def _probability_mapping(
    value: Any,
    expected_keys: tuple[str, ...],
    path: str,
) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set(expected_keys):
        raise ConfigurationError(
            f"{path} must define exactly {','.join(expected_keys)}"
        )
    probabilities = {
        key: _finite_number(value[key], f"{path}.{key}")
        for key in expected_keys
    }
    if any(probability < 0.0 for probability in probabilities.values()):
        raise ConfigurationError(f"{path} probabilities cannot be negative")
    if not math.isclose(
        sum(probabilities.values()),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ConfigurationError(f"{path} probabilities must sum to 1")
    return probabilities


def _semantic_pattern_probability_mapping(
    value: Any,
    path: str,
) -> None:
    profiles = ("C_WITH_SURFACE", "SURFACE_ONLY")
    if not isinstance(value, dict) or set(value) != set(profiles):
        raise ConfigurationError(
            f"{path} must define exactly {','.join(profiles)}"
        )
    for profile in profiles:
        mapping = value[profile]
        profile_path = f"{path}.{profile}"
        if not isinstance(mapping, dict) or not mapping:
            raise ConfigurationError(f"{profile_path} must be a nonempty mapping")
        for pattern in mapping:
            pattern_path = f"{profile_path}.{pattern}"
            if not isinstance(pattern, str) or not pattern:
                raise ConfigurationError(
                    f"{profile_path} pattern labels must be nonempty strings"
                )
            factors = tuple(pattern)
            if (
                len(set(factors)) != len(factors)
                or any(factor not in FACTORS for factor in factors)
                or factors
                != tuple(factor for factor in FACTORS if factor in factors)
            ):
                raise ConfigurationError(
                    f"{pattern_path} must use unique factors in CFGD order"
                )
            if "D" in factors and "F" not in factors:
                raise ConfigurationError(
                    f"{pattern_path} requires F when D is present"
                )
            surface_factors = set(factors) & {"F", "G", "D"}
            if not surface_factors:
                raise ConfigurationError(
                    f"{pattern_path} must contain at least one surface factor"
                )
            if profile == "C_WITH_SURFACE" and "C" not in factors:
                raise ConfigurationError(f"{pattern_path} must contain C")
            if profile == "SURFACE_ONLY" and "C" in factors:
                raise ConfigurationError(f"{pattern_path} cannot contain C")
        _probability_mapping(mapping, tuple(mapping), profile_path)


def validate_config(config: dict[str, Any]) -> None:
    if int(config.get("version", -1)) != 4:
        raise ConfigurationError("only configuration version 4 is supported")

    index = config["index"]
    black_max = int(index["black_max"])
    white_min = int(index["white_min"])
    if not 0 <= black_max < white_min <= 255:
        raise ConfigurationError("index black_max/white_min thresholds are invalid")
    ambiguous = float(index["max_ambiguous_fraction"])
    if not 0.0 <= ambiguous <= 1.0:
        raise ConfigurationError("max_ambiguous_fraction must be in [0, 1]")
    if bool(index["strict_binary"]) and ambiguous != 0.0:
        raise ConfigurationError(
            "strict_binary requires max_ambiguous_fraction=0; use repair mode explicitly"
        )
    area_tolerance = float(index["area_score_validation_tolerance"])
    if not 0.0 <= area_tolerance <= 0.001:
        raise ConfigurationError(
            "area_score_validation_tolerance must be in [0, 0.001]"
        )

    assets = config["assets"]
    if int(assets["normalized_size"]) < 32:
        raise ConfigurationError("assets.normalized_size must be at least 32")
    _positive_integer(
        assets.get("maximum_assets_per_factor_per_source"),
        "assets.maximum_assets_per_factor_per_source",
    )
    for key in ("grouping_gap_pixels", "minimum_pixels"):
        if set(assets[key]) != set(FACTORS):
            raise ConfigurationError(f"assets.{key} must define C/F/G/D")
        if any(int(value) < 0 for value in assets[key].values()):
            raise ConfigurationError(f"assets.{key} values cannot be negative")
    legacy_surface_region_controls = {
        "grouping_gap_pixels": {
            factor: assets["grouping_gap_pixels"][factor]
            for factor in ("F", "G", "D")
        },
        "minimum_pixels": {
            factor: assets["minimum_pixels"][factor]
            for factor in ("F", "G", "D")
        },
    }
    expected_legacy_surface_region_controls = {
        "grouping_gap_pixels": {"F": 8, "G": 8, "D": 6},
        "minimum_pixels": {"F": 32, "G": 32, "D": 24},
    }
    if stable_digest(legacy_surface_region_controls) != stable_digest(
        expected_legacy_surface_region_controls
    ):
        raise ConfigurationError(
            "v0.11 whole-specimen atlases do not support legacy F/G/D local "
            "region overrides; remove those fields from the user config"
        )
    if assets.get("semantic_companion_policy") != (
        "intersecting_component_iou_v1"
    ):
        raise ConfigurationError("unsupported semantic companion policy")
    if stable_digest(assets.get("overlap_semantic_fraction")) != stable_digest(
        0.35
    ):
        raise ConfigurationError(
            "v0.11 whole-specimen atlases require the legacy no-op "
            "assets.overlap_semantic_fraction compatibility value 0.35"
        )
    transfer_geometry = assets.get("surface_transfer_geometry")
    expected_legacy_surface_transfer = {
        "policy_id": "semantic_union_tight_crop_max2x_v1",
        "safety_border_pixels": 4,
        "maximum_zoom": 2.0,
    }
    if stable_digest(transfer_geometry) != stable_digest(
        expected_legacy_surface_transfer
    ):
        raise ConfigurationError(
            "v0.11 whole-specimen atlases do not support legacy local-surface "
            "transfer overrides; remove assets.surface_transfer_geometry "
            "from the user config"
        )

    harmonization = config["harmonization"]
    if harmonization["mode"] != "relative_log_luminance_chroma_v1":
        raise ConfigurationError("unsupported color harmonization mode")
    epsilon = float(harmonization["epsilon"])
    if not 0.0 < epsilon <= 0.01:
        raise ConfigurationError("harmonization.epsilon must be in (0, 0.01]")
    shadow_floor = float(harmonization["shadow_chroma_floor"])
    if not 0.0 < shadow_floor <= 1.0:
        raise ConfigurationError(
            "harmonization.shadow_chroma_floor must be in (0, 1]"
        )
    chroma_strength = float(harmonization["chroma_strength"])
    if not 0.0 <= chroma_strength <= 2.0:
        raise ConfigurationError(
            "harmonization.chroma_strength must be in [0, 2]"
        )
    luminance_clip = _range(config, "harmonization.luminance_log_ratio_clip")
    chroma_clip = _range(config, "harmonization.chroma_log_ratio_clip")
    if not luminance_clip[0] <= 0.0 <= luminance_clip[1]:
        raise ConfigurationError(
            "harmonization luminance clip must contain the identity value 0"
        )
    if not chroma_clip[0] <= 0.0 <= chroma_clip[1]:
        raise ConfigurationError(
            "harmonization chroma clip must contain the identity value 0"
        )

    c_visibility = harmonization["c_factor_patch_visibility_floor"]
    expected_c_visibility_keys = {
        "policy_id",
        "minimum_alpha_on_semantic",
        "maximum_effective_log_luminance_ratio",
    }
    if set(c_visibility) != expected_c_visibility_keys:
        raise ConfigurationError(
            "harmonization.c_factor_patch_visibility_floor keys are invalid"
        )
    if c_visibility["policy_id"] != "local_c_effective_darkening_floor_v1":
        raise ConfigurationError("unsupported local C visibility floor policy")
    c_minimum_alpha = _finite_number(
        c_visibility["minimum_alpha_on_semantic"],
        "harmonization.c_factor_patch_visibility_floor."
        "minimum_alpha_on_semantic",
    )
    if not 0.0 < c_minimum_alpha <= 1.0:
        raise ConfigurationError(
            "local C minimum semantic alpha must be in (0, 1]"
        )
    c_maximum_effective_log_ratio = _finite_number(
        c_visibility["maximum_effective_log_luminance_ratio"],
        "harmonization.c_factor_patch_visibility_floor."
        "maximum_effective_log_luminance_ratio",
    )
    if not luminance_clip[0] <= c_maximum_effective_log_ratio < 0.0:
        raise ConfigurationError(
            "local C effective log-luminance floor must be negative and "
            "inside harmonization.luminance_log_ratio_clip"
        )

    auxiliary = harmonization["local_luminance_auxiliary"]
    expected_auxiliary_keys = {
        "policy_id",
        "enabled",
        "reinforce_probability_by_level",
        "reinforce_delta_lstar_by_level",
        "local_severity_gamma",
        "total_darkening_headroom_delta_lstar",
    }
    if set(auxiliary) != expected_auxiliary_keys:
        raise ConfigurationError(
            "harmonization.local_luminance_auxiliary keys are invalid"
        )
    if auxiliary["policy_id"] != "stochastic_severity_conditioned_lstar_v1":
        raise ConfigurationError("unsupported local luminance auxiliary policy")
    if not isinstance(auxiliary["enabled"], bool):
        raise ConfigurationError(
            "harmonization.local_luminance_auxiliary.enabled must be boolean"
        )
    level_order = ("L", "M", "H")
    probabilities_by_level = auxiliary["reinforce_probability_by_level"]
    delta_by_level = auxiliary["reinforce_delta_lstar_by_level"]
    if set(probabilities_by_level) != set(level_order):
        raise ConfigurationError(
            "local luminance reinforce probabilities must define L/M/H"
        )
    if set(delta_by_level) != set(level_order):
        raise ConfigurationError(
            "local luminance delta ranges must define L/M/H"
        )
    probabilities = [
        float(probabilities_by_level[level]) for level in level_order
    ]
    if any(not 0.0 <= value < 1.0 for value in probabilities):
        raise ConfigurationError(
            "local luminance reinforce probabilities must be in [0, 1)"
        )
    if probabilities != sorted(probabilities):
        raise ConfigurationError(
            "local luminance reinforce probabilities must not decrease from L to H"
        )
    headroom = float(auxiliary["total_darkening_headroom_delta_lstar"])
    if not 0.0 < headroom <= 5.0:
        raise ConfigurationError(
            "local luminance total darkening headroom must be in (0, 5] L*"
        )
    delta_ranges: list[tuple[float, float]] = []
    for level in level_order:
        value = delta_by_level[level]
        if not isinstance(value, list) or len(value) != 2:
            raise ConfigurationError(
                f"local luminance delta range for {level} must contain two values"
            )
        low, high = float(value[0]), float(value[1])
        if not 0.0 <= low <= high <= headroom:
            raise ConfigurationError(
                f"local luminance delta range for {level} must be within headroom"
            )
        delta_ranges.append((low, high))
    if [value[0] for value in delta_ranges] != sorted(
        value[0] for value in delta_ranges
    ) or [value[1] for value in delta_ranges] != sorted(
        value[1] for value in delta_ranges
    ):
        raise ConfigurationError(
            "local luminance delta ranges must not decrease from L to H"
        )
    gamma_low, gamma_high = _range(
        config, "harmonization.local_luminance_auxiliary.local_severity_gamma"
    )
    if not 0.5 <= gamma_low <= gamma_high <= 2.0:
        raise ConfigurationError(
            "local luminance severity gamma must be within [0.5, 2]"
        )

    synthesis = config["synthesis"]
    if synthesis.get("background_schedule") != "round_robin_v1":
        raise ConfigurationError("unsupported synthesis background schedule")
    for key in (
        "batch_size",
        "output_height",
        "output_width",
        "samples_per_background",
        "max_injected_assets",
    ):
        _positive_integer(synthesis.get(key), f"synthesis.{key}")
    buckets = [int(value) for value in synthesis["roi_buckets"]]
    if not buckets or buckets != sorted(set(buckets)) or buckets[0] < 16:
        raise ConfigurationError("synthesis.roi_buckets must be sorted unique sizes")
    atlas_overscan = _finite_number(
        synthesis.get("surface_atlas_overscan_fraction"),
        "synthesis.surface_atlas_overscan_fraction",
    )
    if not 1.15 <= atlas_overscan <= 1.50:
        raise ConfigurationError(
            "synthesis.surface_atlas_overscan_fraction must be in [1.15, 1.50]"
        )
    atlas_bucket_step = _positive_integer(
        synthesis.get("surface_atlas_bucket_step"),
        "synthesis.surface_atlas_bucket_step",
    )
    if not 16 <= atlas_bucket_step <= 256:
        raise ConfigurationError(
            "synthesis.surface_atlas_bucket_step must be in [16, 256]"
        )
    placement_transform = synthesis.get("placement_transform")
    expected_transform = {
        "policy_id": "parity_aware_centered_same_parity_diagonal_pad_v3",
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
        "local_c_factor_patch_geometry": _LOCAL_C_FACTOR_PATCH_GEOMETRY,
    }
    if not isinstance(placement_transform, dict) or placement_transform != (
        expected_transform
    ):
        raise ConfigurationError(
            "synthesis.placement_transform must exactly match the supported "
            "lossless transform contract"
        )
    threshold = float(synthesis["occlusion_alpha_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ConfigurationError("occlusion_alpha_threshold must be in [0, 1]")
    if stable_digest(synthesis.get("composite_asset_probability")) != stable_digest(
        0.35
    ):
        raise ConfigurationError(
            "v0.11 does not sample legacy composite surface patches; remove "
            "synthesis.composite_asset_probability from the user config"
        )
    retention_targets = synthesis.get("retention_targets")
    expected_retention_target_keys = {
        "policy_id",
        "profile_probabilities",
        "surface_factor_probabilities",
        "semantic_pattern_probabilities",
        "surface_asset_locality_policy_id",
        "asset_count_by_profile",
    } | set(_LEGACY_LOCAL_SURFACE_COMPATIBILITY)
    if not isinstance(retention_targets, dict) or set(retention_targets) != (
        expected_retention_target_keys
    ):
        raise ConfigurationError("synthesis.retention_targets keys are invalid")
    if retention_targets["policy_id"] != (
        "deterministic_retained_factor_target_v4"
    ):
        raise ConfigurationError("unsupported retention target policy")
    profile_probabilities = _probability_mapping(
        retention_targets["profile_probabilities"],
        ("C_ONLY", "C_WITH_SURFACE", "SURFACE_ONLY"),
        "synthesis.retention_targets.profile_probabilities",
    )
    _probability_mapping(
        retention_targets["surface_factor_probabilities"],
        ("F", "G", "D"),
        "synthesis.retention_targets.surface_factor_probabilities",
    )
    _semantic_pattern_probability_mapping(
        retention_targets["semantic_pattern_probabilities"],
        "synthesis.retention_targets.semantic_pattern_probabilities",
    )
    if retention_targets["surface_asset_locality_policy_id"] != (
        "whole_specimen_surface_atlas_v1"
    ):
        raise ConfigurationError("unsupported surface asset locality policy")
    legacy_local_surface = {
        key: retention_targets[key]
        for key in _LEGACY_LOCAL_SURFACE_COMPATIBILITY
    }
    if stable_digest(legacy_local_surface) != stable_digest(
        _LEGACY_LOCAL_SURFACE_COMPATIBILITY
    ):
        raise ConfigurationError(
            "v0.11 whole-specimen atlases do not support legacy local-surface "
            "retention overrides; remove those fields from the user config"
        )
    if int(assets["normalized_size"]) != 512:
        raise ConfigurationError(
            "whole_specimen_surface_atlas_v1 requires "
            "assets.normalized_size=512"
        )
    if int(synthesis["max_injected_assets"]) != 2:
        raise ConfigurationError(
            "whole_specimen_surface_atlas_v1 requires "
            "synthesis.max_injected_assets=2"
        )
    if min(int(synthesis["output_height"]), int(synthesis["output_width"])) >= 1024:
        required_atlas_buckets = {768, 896, 1024}
        if not required_atlas_buckets.issubset(buckets):
            raise ConfigurationError(
                "whole_specimen_surface_atlas_v1 requires ROI buckets "
                "768/896/1024 for 1024-pixel outputs"
            )
    count_ranges = retention_targets["asset_count_by_profile"]
    if not isinstance(count_ranges, dict) or set(count_ranges) != {
        "C_ONLY",
        "C_WITH_SURFACE",
        "SURFACE_ONLY",
    }:
        raise ConfigurationError(
            "asset_count_by_profile must define C_ONLY/C_WITH_SURFACE/SURFACE_ONLY"
        )
    maximum_assets = int(synthesis["max_injected_assets"])
    for profile, values in count_ranges.items():
        if not isinstance(values, list) or len(values) != 2:
            raise ConfigurationError(
                f"asset_count_by_profile.{profile} must contain two integers"
            )
        low = _positive_integer(values[0], f"asset_count_by_profile.{profile}[0]")
        high = _positive_integer(values[1], f"asset_count_by_profile.{profile}[1]")
        if low > high or high > maximum_assets:
            raise ConfigurationError(
                f"asset_count_by_profile.{profile} must be ordered within "
                "max_injected_assets"
            )
    if count_ranges != {
        "C_ONLY": [1, 2],
        "C_WITH_SURFACE": [1, 2],
        "SURFACE_ONLY": [1, 1],
    }:
        raise ConfigurationError(
            "whole_specimen_surface_atlas_v1 requires C_ONLY=[1,2], "
            "C_WITH_SURFACE=[1,2], and SURFACE_ONLY=[1,1]"
        )

    consistency = synthesis.get("label_consistency")
    expected_consistency_keys = {
        "policy_id",
        "max_inject_attempts",
        "retry_min_residual_strength",
        "retry_recovery",
        "decomposed_c_surface_relation",
        "clip_unretained_injected_appearance",
        "recipient_surface_appearance_feather",
        "preobservation_appearance_support",
        "retained_injected_surface_union_geometry",
    }
    if not isinstance(consistency, dict) or set(consistency) != (
        expected_consistency_keys
    ):
        raise ConfigurationError("synthesis.label_consistency keys are invalid")
    if consistency["policy_id"] != LABEL_CONSISTENCY_POLICY_ID:
        raise ConfigurationError("unsupported synthesis label consistency policy")
    maximum_attempts = _positive_integer(
        consistency["max_inject_attempts"],
        "synthesis.label_consistency.max_inject_attempts",
    )
    if maximum_attempts > 1024:
        raise ConfigurationError(
            "synthesis.label_consistency.max_inject_attempts must be <= 1024"
        )
    retry_min_strength = _finite_number(
        consistency["retry_min_residual_strength"],
        "synthesis.label_consistency.retry_min_residual_strength",
    )
    min_strength, max_strength = _range(
        config, "synthesis.residual_strength"
    )
    if not min_strength <= retry_min_strength <= max_strength:
        raise ConfigurationError(
            "synthesis.label_consistency.retry_min_residual_strength must be "
            "within synthesis.residual_strength"
        )
    retry_recovery = consistency["retry_recovery"]
    if not isinstance(retry_recovery, dict) or set(retry_recovery) != {
        "policy_id",
        "start_attempt",
    }:
        raise ConfigurationError(
            "synthesis.label_consistency.retry_recovery keys are invalid"
        )
    if retry_recovery["policy_id"] != (
        SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID
    ):
        raise ConfigurationError("unsupported retry recovery policy")
    retry_recovery_start = _positive_integer(
        retry_recovery["start_attempt"],
        "synthesis.label_consistency.retry_recovery.start_attempt",
    )
    if retry_recovery_start >= maximum_attempts:
        raise ConfigurationError(
            "synthesis.label_consistency.retry_recovery.start_attempt must be "
            "less than max_inject_attempts"
        )
    c_surface_relation = consistency["decomposed_c_surface_relation"]
    expected_c_surface_relation_keys = {
        "policy_id",
        "proposal_policy_id",
        "mode_probabilities",
        "distance_reference",
        "near_distance_fraction",
        "major_component",
        "overlap",
        "adjacent",
    }
    if not isinstance(c_surface_relation, dict) or set(
        c_surface_relation
    ) != expected_c_surface_relation_keys:
        raise ConfigurationError(
            "decomposed_c_surface_relation keys are invalid"
        )
    if c_surface_relation["policy_id"] != (
        DECOMPOSED_C_SURFACE_RELATION_POLICY_ID
    ):
        raise ConfigurationError(
            "unsupported decomposed C-surface relation policy"
        )
    if c_surface_relation["proposal_policy_id"] != (
        DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID
    ):
        raise ConfigurationError(
            "unsupported decomposed C-surface proposal policy"
        )
    _probability_mapping(
        c_surface_relation["mode_probabilities"],
        ("overlap", "adjacent", "independent"),
        "synthesis.label_consistency.decomposed_c_surface_relation."
        "mode_probabilities",
    )
    if c_surface_relation["distance_reference"] != (
        "specimen_equivalent_diameter"
    ):
        raise ConfigurationError(
            "unsupported decomposed C-surface distance reference"
        )
    near_distance_fraction = _finite_number(
        c_surface_relation["near_distance_fraction"],
        "decomposed_c_surface_relation.near_distance_fraction",
    )
    if not 0.0 < near_distance_fraction <= 0.10:
        raise ConfigurationError(
            "decomposed C-surface near distance fraction must be in (0, 0.10]"
        )
    major_component = c_surface_relation["major_component"]
    if not isinstance(major_component, dict) or set(major_component) != {
        "minimum_fraction_of_c",
        "minimum_pixels_at_1024",
        "minimum_pixels_floor",
        "maximum_gap_fraction",
    }:
        raise ConfigurationError(
            "decomposed C-surface major_component keys are invalid"
        )
    major_fraction = _finite_number(
        major_component["minimum_fraction_of_c"],
        "decomposed_c_surface_relation.major_component.minimum_fraction_of_c",
    )
    if not 0.0 < major_fraction <= 1.0:
        raise ConfigurationError(
            "major C component fraction must be in (0, 1]"
        )
    major_pixels_at_1024 = _positive_integer(
        major_component["minimum_pixels_at_1024"],
        "decomposed_c_surface_relation.major_component."
        "minimum_pixels_at_1024",
    )
    major_pixels_floor = _positive_integer(
        major_component["minimum_pixels_floor"],
        "decomposed_c_surface_relation.major_component.minimum_pixels_floor",
    )
    if major_pixels_floor > major_pixels_at_1024:
        raise ConfigurationError(
            "major C component pixel floor cannot exceed its 1024 reference"
        )
    major_gap_fraction = _finite_number(
        major_component["maximum_gap_fraction"],
        "decomposed_c_surface_relation.major_component.maximum_gap_fraction",
    )
    if not 0.0 < major_gap_fraction <= 0.10:
        raise ConfigurationError(
            "major C component maximum gap fraction must be in (0, 0.10]"
        )
    overlap_relation = c_surface_relation["overlap"]
    if not isinstance(overlap_relation, dict) or set(overlap_relation) != {
        "minimum_c_overlap_fraction",
        "minimum_c_near_surface_fraction",
        "maximum_c_overlap_fraction",
        "maximum_overlap_exemption_surface_fraction",
    }:
        raise ConfigurationError(
            "decomposed C-surface overlap keys are invalid"
        )
    overlap_minimum = _finite_number(
        overlap_relation["minimum_c_overlap_fraction"],
        "decomposed_c_surface_relation.overlap."
        "minimum_c_overlap_fraction",
    )
    overlap_near_minimum = _finite_number(
        overlap_relation["minimum_c_near_surface_fraction"],
        "decomposed_c_surface_relation.overlap."
        "minimum_c_near_surface_fraction",
    )
    overlap_maximum = _finite_number(
        overlap_relation["maximum_c_overlap_fraction"],
        "decomposed_c_surface_relation.overlap."
        "maximum_c_overlap_fraction",
    )
    overlap_exemption = _finite_number(
        overlap_relation[
            "maximum_overlap_exemption_surface_fraction"
        ],
        "decomposed_c_surface_relation.overlap."
        "maximum_overlap_exemption_surface_fraction",
    )
    if not 0.0 <= overlap_minimum <= overlap_maximum <= 1.0:
        raise ConfigurationError(
            "decomposed C-surface overlap bounds must be ordered in [0, 1]"
        )
    if not 0.0 <= overlap_near_minimum <= 1.0:
        raise ConfigurationError(
            "overlap near-surface fraction must be in [0, 1]"
        )
    if not 0.0 <= overlap_exemption <= 1.0:
        raise ConfigurationError(
            "overlap surface-fraction exemption must be in [0, 1]"
        )
    adjacent_relation = c_surface_relation["adjacent"]
    if not isinstance(adjacent_relation, dict) or set(adjacent_relation) != {
        "maximum_c_overlap_fraction",
        "maximum_minimum_gap_fraction",
        "minimum_c_near_surface_fraction",
    }:
        raise ConfigurationError(
            "decomposed C-surface adjacent keys are invalid"
        )
    adjacent_overlap_maximum = _finite_number(
        adjacent_relation["maximum_c_overlap_fraction"],
        "decomposed_c_surface_relation.adjacent."
        "maximum_c_overlap_fraction",
    )
    adjacent_gap_maximum = _finite_number(
        adjacent_relation["maximum_minimum_gap_fraction"],
        "decomposed_c_surface_relation.adjacent."
        "maximum_minimum_gap_fraction",
    )
    adjacent_near_minimum = _finite_number(
        adjacent_relation["minimum_c_near_surface_fraction"],
        "decomposed_c_surface_relation.adjacent."
        "minimum_c_near_surface_fraction",
    )
    if not 0.0 <= adjacent_overlap_maximum <= 1.0:
        raise ConfigurationError(
            "adjacent C overlap maximum must be in [0, 1]"
        )
    if not 0.0 < adjacent_gap_maximum <= near_distance_fraction:
        raise ConfigurationError(
            "adjacent minimum-gap maximum must be in (0, near distance]"
        )
    if not 0.0 <= adjacent_near_minimum <= 1.0:
        raise ConfigurationError(
            "adjacent near-surface fraction must be in [0, 1]"
        )
    if consistency["clip_unretained_injected_appearance"] is not True:
        raise ConfigurationError(
            "label consistency requires clip_unretained_injected_appearance=true"
        )
    recipient_feather = consistency["recipient_surface_appearance_feather"]
    if not isinstance(recipient_feather, dict) or set(recipient_feather) != {
        "policy_id",
        "width_fraction_of_min_output_dimension",
        "delta_e_threshold",
        "minimum_eafd_delta_e_support_fraction",
        "minimum_factor_delta_e_support_fraction",
    }:
        raise ConfigurationError(
            "recipient_surface_appearance_feather keys are invalid"
        )
    if recipient_feather["policy_id"] != (
        "recipient_surface_inner_cosine_feather_v2"
    ):
        raise ConfigurationError(
            "unsupported recipient surface appearance feather policy"
        )
    recipient_feather_width_fraction = _finite_number(
        recipient_feather["width_fraction_of_min_output_dimension"],
        "synthesis.label_consistency."
        "recipient_surface_appearance_feather."
        "width_fraction_of_min_output_dimension",
    )
    if not 0.0 < recipient_feather_width_fraction <= 0.10:
        raise ConfigurationError(
            "recipient surface appearance feather width fraction must be in "
            "(0, 0.10]"
        )
    recipient_feather_delta_e = _finite_number(
        recipient_feather["delta_e_threshold"],
        "synthesis.label_consistency."
        "recipient_surface_appearance_feather.delta_e_threshold",
    )
    if not 0.0 < recipient_feather_delta_e <= 100.0:
        raise ConfigurationError(
            "recipient surface feather delta_e_threshold must be in (0, 100]"
        )
    for key in (
        "minimum_eafd_delta_e_support_fraction",
        "minimum_factor_delta_e_support_fraction",
    ):
        value = _finite_number(
            recipient_feather[key],
            "synthesis.label_consistency."
            "recipient_surface_appearance_feather." + key,
        )
        if not 0.0 <= value <= 1.0:
            raise ConfigurationError(
                f"recipient surface feather {key} must be in [0, 1]"
            )
    appearance_support = consistency["preobservation_appearance_support"]
    expected_appearance_support_keys = {
        "policy_id",
        "delta_e_threshold",
        "minimum_eafd_delta_e_support_fraction",
        "minimum_factor_delta_e_support_fraction",
        "factor_strength_thresholds",
        "minimum_factor_strength_support_fraction",
    }
    if not isinstance(appearance_support, dict) or set(appearance_support) != (
        expected_appearance_support_keys
    ):
        raise ConfigurationError(
            "preobservation appearance-support keys are invalid"
        )
    if appearance_support["policy_id"] != (
        "retained_injected_preobservation_support_v1"
    ):
        raise ConfigurationError(
            "unsupported preobservation appearance-support policy"
        )
    delta_e_threshold = _finite_number(
        appearance_support["delta_e_threshold"],
        "synthesis.label_consistency.preobservation_appearance_support."
        "delta_e_threshold",
    )
    if not 0.0 < delta_e_threshold <= 100.0:
        raise ConfigurationError("delta_e_threshold must be in (0, 100]")
    for key in (
        "minimum_eafd_delta_e_support_fraction",
        "minimum_factor_delta_e_support_fraction",
        "minimum_factor_strength_support_fraction",
    ):
        value = _finite_number(
            appearance_support[key],
            "synthesis.label_consistency.preobservation_appearance_support."
            + key,
        )
        if not 0.0 <= value <= 1.0:
            raise ConfigurationError(f"{key} must be in [0, 1]")
    strength_thresholds = appearance_support["factor_strength_thresholds"]
    if not isinstance(strength_thresholds, dict) or set(
        strength_thresholds
    ) != set(FACTORS):
        raise ConfigurationError(
            "factor_strength_thresholds must contain exactly C/F/G/D"
        )
    for factor in FACTORS:
        threshold = _finite_number(
            strength_thresholds[factor],
            f"factor_strength_thresholds.{factor}",
        )
        if not 0.0 <= threshold <= 1.0:
            raise ConfigurationError(
                f"factor_strength_thresholds.{factor} must be in [0, 1]"
            )
    surface_union_geometry = consistency[
        "retained_injected_surface_union_geometry"
    ]
    expected_atlas_geometry_keys = {
        "policy_id",
        "required_surface_placement_count",
        "maximum_center_error_pixels",
        "minimum_roi_to_specimen_diameter_ratio",
        "maximum_roi_to_specimen_diameter_ratio",
    }
    if not isinstance(surface_union_geometry, dict) or set(
        surface_union_geometry
    ) != expected_atlas_geometry_keys:
        raise ConfigurationError(
            "retained injected surface-union geometry keys are invalid"
        )
    if surface_union_geometry["policy_id"] != (
        "retained_injected_surface_atlas_alignment_v4"
    ):
        raise ConfigurationError(
            "unsupported retained injected surface-union geometry policy"
        )
    required_surface_placements = _positive_integer(
        surface_union_geometry["required_surface_placement_count"],
        "required_surface_placement_count",
    )
    if required_surface_placements != 1:
        raise ConfigurationError(
            "whole-specimen surface atlas requires exactly one surface placement"
        )
    maximum_center_error = _finite_number(
        surface_union_geometry["maximum_center_error_pixels"],
        "maximum_center_error_pixels",
    )
    if not 0.0 <= maximum_center_error <= 2.0:
        raise ConfigurationError(
            "maximum_center_error_pixels must be in [0, 2]"
        )
    minimum_atlas_ratio = _finite_number(
        surface_union_geometry["minimum_roi_to_specimen_diameter_ratio"],
        "minimum_roi_to_specimen_diameter_ratio",
    )
    maximum_atlas_ratio = _finite_number(
        surface_union_geometry["maximum_roi_to_specimen_diameter_ratio"],
        "maximum_roi_to_specimen_diameter_ratio",
    )
    if not 1.0 <= minimum_atlas_ratio <= maximum_atlas_ratio <= 3.0:
        raise ConfigurationError(
            "surface atlas ROI/specimen ratio bounds must be within [1, 3]"
        )
    if not math.isclose(
        minimum_atlas_ratio,
        atlas_overscan,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ConfigurationError(
            "surface atlas minimum ROI/specimen ratio must equal the configured "
            "overscan fraction"
        )
    probabilities = synthesis["recipe_probabilities"]
    if set(probabilities) != {"inject", "no_injection"}:
        raise ConfigurationError("recipe_probabilities keys are invalid")
    if any(float(value) < 0 for value in probabilities.values()):
        raise ConfigurationError("recipe probabilities cannot be negative")
    if abs(sum(float(value) for value in probabilities.values()) - 1.0) > 1e-6:
        raise ConfigurationError("recipe probabilities must sum to 1")
    if synthesis["output_mask_polarity"] != "black_foreground":
        raise ConfigurationError(
            "the EAFD mask contract requires black_foreground output"
        )
    if synthesis["output_image_format"] != "png":
        raise ConfigurationError(
            "the exact post-seal appearance contract requires lossless PNG output"
        )
    for path in (
        "synthesis.placement_scale_fraction",
        "synthesis.rotation_degrees",
        "synthesis.residual_strength",
        "synthesis.center_fraction",
        "observation.brightness",
        "observation.contrast",
        "observation.gamma",
        "observation.white_balance",
        "observation.gaussian_noise_std",
    ):
        _range(config, path)

    scoring = config["scoring"]
    if scoring.get("policy_id") != "eafd_four_factor_score_v1":
        raise ConfigurationError("unsupported four-factor scoring policy")
    if scoring.get("area_knots") != {
        key: list(value) for key, value in AREA_KNOTS.items()
    }:
        raise ConfigurationError("scoring.area_knots must match the production policy")
    if scoring.get("aggregate_coefficients") != AGGREGATE_COEFFICIENTS:
        raise ConfigurationError(
            "scoring.aggregate_coefficients must match the production policy"
        )
    if scoring.get("d_subset_f_policy") != "promote_F_to_L_when_D_retained":
        raise ConfigurationError("unsupported D subset F scoring policy")
    c_geometry = scoring["c_geometry"]
    if c_geometry.get("policy_id") != "C_source_max_after_geometry_gate_v1":
        raise ConfigurationError("unsupported synthetic C score policy")
    connectivity = _positive_integer(
        c_geometry.get("connectivity"), "scoring.c_geometry.connectivity"
    )
    if connectivity != 8:
        raise ConfigurationError("C geometry requires 8-connectivity")
    for key in (
        "min_component_pixels_at_1024",
        "min_component_pixels_floor",
        "min_components",
    ):
        _positive_integer(c_geometry.get(key), f"scoring.c_geometry.{key}")
    try:
        minimum_span = float(c_geometry.get("min_component_span_fraction_diagonal"))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "scoring.c_geometry.min_component_span_fraction_diagonal "
            "must be in [0, 1]"
        ) from exc
    if not math.isfinite(minimum_span) or not 0.0 <= minimum_span <= 1.0:
        raise ConfigurationError(
            "scoring.c_geometry.min_component_span_fraction_diagonal "
            "must be in [0, 1]"
        )
    if c_geometry != C_GEOMETRY_POLICY:
        raise ConfigurationError(
            "scoring.c_geometry must match the production C policy exactly"
        )
