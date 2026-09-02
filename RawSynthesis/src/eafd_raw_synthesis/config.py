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
    FACTORS,
)
from .errors import ConfigurationError


DEFAULT_CONFIG: dict[str, Any] = {
    "version": 3,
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
        "normalized_size": 256,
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
        "max_injected_assets": 4,
        "avoid_self_donor": True,
        "composite_asset_probability": 0.35,
        "recipe_probabilities": {"inject": 0.95, "no_injection": 0.05},
        "placement_scale_fraction": [0.16, 0.46],
        "rotation_degrees": [-35.0, 35.0],
        "residual_strength": [0.75, 1.25],
        "center_fraction": [0.18, 0.82],
        "asset_cache_items": 512,
        "roi_buckets": [128, 192, 256, 384, 512],
        "occlusion_alpha_threshold": 0.90,
        "writer_workers": 4,
        "output_image_format": "png",
        "output_mask_polarity": "black_foreground",
        "retention_targets": {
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
        "label_consistency": {
            "policy_id": "retry_inject_until_retention_target_v2",
            "max_inject_attempts": 32,
            "clip_unretained_injected_appearance": True,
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
    low, high = float(value[0]), float(value[1])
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


def validate_config(config: dict[str, Any]) -> None:
    if int(config.get("version", -1)) != 3:
        raise ConfigurationError("only configuration version 3 is supported")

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
    if assets.get("semantic_companion_policy") != (
        "intersecting_component_iou_v1"
    ):
        raise ConfigurationError("unsupported semantic companion policy")
    if isinstance(assets.get("overlap_semantic_fraction"), bool):
        raise ConfigurationError(
            "assets.overlap_semantic_fraction must be in (0, 1]"
        )
    try:
        overlap_fraction = float(assets["overlap_semantic_fraction"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(
            "assets.overlap_semantic_fraction must be in (0, 1]"
        ) from exc
    if not math.isfinite(overlap_fraction) or not 0.0 < overlap_fraction <= 1.0:
        raise ConfigurationError(
            "assets.overlap_semantic_fraction must be in (0, 1]"
        )
    transfer_geometry = assets.get("surface_transfer_geometry")
    if not isinstance(transfer_geometry, dict) or set(transfer_geometry) != {
        "policy_id",
        "safety_border_pixels",
        "maximum_zoom",
    }:
        raise ConfigurationError(
            "assets.surface_transfer_geometry keys are invalid"
        )
    if transfer_geometry["policy_id"] != "semantic_union_tight_crop_max2x_v1":
        raise ConfigurationError("unsupported surface transfer geometry policy")
    transfer_border = _positive_integer(
        transfer_geometry["safety_border_pixels"],
        "assets.surface_transfer_geometry.safety_border_pixels",
    )
    if transfer_border > int(assets["normalized_size"]) // 8:
        raise ConfigurationError(
            "surface transfer safety border is too large"
        )
    transfer_zoom = _finite_number(
        transfer_geometry["maximum_zoom"],
        "assets.surface_transfer_geometry.maximum_zoom",
    )
    if not 1.0 <= transfer_zoom <= 2.0:
        raise ConfigurationError(
            "surface transfer maximum_zoom must be in [1, 2]"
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
    threshold = float(synthesis["occlusion_alpha_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ConfigurationError("occlusion_alpha_threshold must be in [0, 1]")
    if isinstance(synthesis.get("composite_asset_probability"), bool):
        raise ConfigurationError(
            "synthesis.composite_asset_probability must be in [0, 1]"
        )
    try:
        composite_probability = float(synthesis["composite_asset_probability"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(
            "synthesis.composite_asset_probability must be in [0, 1]"
        ) from exc
    if not math.isfinite(composite_probability) or not (
        0.0 <= composite_probability <= 1.0
    ):
        raise ConfigurationError(
            "synthesis.composite_asset_probability must be in [0, 1]"
        )
    retention_targets = synthesis.get("retention_targets")
    expected_retention_target_keys = {
        "policy_id",
        "profile_probabilities",
        "surface_factor_probabilities",
        "semantic_density_weight_power",
        "surface_asset_locality_policy_id",
        "surface_asset_minimum_normalized_primary_support_fraction",
        "surface_asset_maximum_source_specimen_area_fraction",
        "surface_asset_maximum_source_dimension_fraction",
        "surface_asset_maximum_semantic_bbox_fraction",
        "surface_asset_maximum_content_edge_run_fraction",
        "surface_target_minimum_total_roi_area_fraction_by_factor",
        "surface_target_minimum_center_distance_fraction",
        "asset_count_by_profile",
        "surface_target_scale_fractions",
        "surface_target_scale_probabilities",
        "surface_target_periphery_probability",
        "surface_target_periphery_band_fraction",
        "c_surface_spatial_coupling_probability",
        "c_surface_spatial_coupling_distance_fraction",
        "prefer_same_source_companion",
    }
    if not isinstance(retention_targets, dict) or set(retention_targets) != (
        expected_retention_target_keys
    ):
        raise ConfigurationError("synthesis.retention_targets keys are invalid")
    if retention_targets["policy_id"] != (
        "deterministic_retained_factor_target_v1"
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
    density_power = _finite_number(
        retention_targets["semantic_density_weight_power"],
        "synthesis.retention_targets.semantic_density_weight_power",
    )
    if not 0.0 <= density_power <= 4.0:
        raise ConfigurationError(
            "semantic_density_weight_power must be in [0, 4]"
        )
    if retention_targets["surface_asset_locality_policy_id"] != (
        "source_local_surface_component_after_tight_crop_v2"
    ):
        raise ConfigurationError("unsupported surface asset locality policy")
    minimum_normalized_support = retention_targets[
        "surface_asset_minimum_normalized_primary_support_fraction"
    ]
    if not isinstance(minimum_normalized_support, dict) or set(
        minimum_normalized_support
    ) != {"F", "G", "D"}:
        raise ConfigurationError(
            "surface_asset_minimum_normalized_primary_support_fraction must "
            "define F/G/D"
        )
    for factor, value in minimum_normalized_support.items():
        resolved = _finite_number(
            value,
            "surface_asset_minimum_normalized_primary_support_fraction."
            + factor,
        )
        if not 0.0 < resolved <= 1.0:
            raise ConfigurationError(
                "surface asset normalized primary support minima must be in "
                "(0, 1]"
            )
    maximum_surface_area = _finite_number(
        retention_targets[
            "surface_asset_maximum_source_specimen_area_fraction"
        ],
        "surface_asset_maximum_source_specimen_area_fraction",
    )
    if not 0.0 < maximum_surface_area <= 1.0:
        raise ConfigurationError(
            "surface_asset_maximum_source_specimen_area_fraction must be in "
            "(0, 1]"
        )
    maximum_surface_dimension = _finite_number(
        retention_targets[
            "surface_asset_maximum_source_dimension_fraction"
        ],
        "surface_asset_maximum_source_dimension_fraction",
    )
    if not 0.0 < maximum_surface_dimension <= 1.0:
        raise ConfigurationError(
            "surface_asset_maximum_source_dimension_fraction must be in (0, 1]"
        )
    maximum_surface_density = _finite_number(
        retention_targets["surface_asset_maximum_semantic_bbox_fraction"],
        "surface_asset_maximum_semantic_bbox_fraction",
    )
    if not 0.0 < maximum_surface_density <= 1.0:
        raise ConfigurationError(
            "surface_asset_maximum_semantic_bbox_fraction must be in (0, 1]"
        )
    maximum_edge_run = _finite_number(
        retention_targets[
            "surface_asset_maximum_content_edge_run_fraction"
        ],
        "surface_asset_maximum_content_edge_run_fraction",
    )
    if not 0.0 <= maximum_edge_run <= 1.0:
        raise ConfigurationError(
            "surface_asset_maximum_content_edge_run_fraction must be in [0, 1]"
        )

    minimum_roi_area_by_factor = retention_targets[
        "surface_target_minimum_total_roi_area_fraction_by_factor"
    ]
    if not isinstance(minimum_roi_area_by_factor, dict) or set(
        minimum_roi_area_by_factor
    ) != {"F", "G", "D"}:
        raise ConfigurationError(
            "surface target minimum ROI area must define F/G/D"
        )
    for factor, value in minimum_roi_area_by_factor.items():
        resolved = _finite_number(
            value,
            f"surface target minimum ROI area {factor}",
        )
        if not 0.0 < resolved <= 1.0:
            raise ConfigurationError(
                "surface target minimum ROI area fractions must be in (0, 1]"
            )
    minimum_center_distance = _finite_number(
        retention_targets["surface_target_minimum_center_distance_fraction"],
        "surface_target_minimum_center_distance_fraction",
    )
    if not 0.0 <= minimum_center_distance <= 0.5:
        raise ConfigurationError(
            "surface target minimum center distance must be in [0, 0.5]"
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
        if profile == "C_WITH_SURFACE" and low < 2:
            raise ConfigurationError(
                "C_WITH_SURFACE asset count must be at least two"
            )
    if count_ranges["C_WITH_SURFACE"] != [4, 4]:
        raise ConfigurationError(
            "C_WITH_SURFACE must use four assets (one C plus three surface)"
        )

    scale_fractions = retention_targets["surface_target_scale_fractions"]
    scale_probabilities = retention_targets[
        "surface_target_scale_probabilities"
    ]
    if (
        not isinstance(scale_fractions, list)
        or len(scale_fractions) < 2
        or not isinstance(scale_probabilities, list)
        or len(scale_probabilities) != len(scale_fractions)
    ):
        raise ConfigurationError(
            "surface target scales/probabilities must be equal-length lists "
            "with at least two entries"
        )
    scales = [
        _finite_number(value, f"surface_target_scale_fractions[{index}]")
        for index, value in enumerate(scale_fractions)
    ]
    if scales != sorted(set(scales)) or any(
        not 0.0 < value <= 1.0 for value in scales
    ):
        raise ConfigurationError(
            "surface_target_scale_fractions must be sorted unique values in (0, 1]"
        )
    scale_weights = [
        _finite_number(value, f"surface_target_scale_probabilities[{index}]")
        for index, value in enumerate(scale_probabilities)
    ]
    if any(value < 0.0 for value in scale_weights) or not math.isclose(
        sum(scale_weights), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ConfigurationError(
            "surface_target_scale_probabilities must be nonnegative and sum to 1"
        )
    output_height = int(synthesis["output_height"])
    output_width = int(synthesis["output_width"])
    output_min = min(output_height, output_width)
    eligible_buckets = [value for value in buckets if value <= output_min]
    if not eligible_buckets:
        eligible_buckets = [output_min]

    def resolved_bucket(scale: float) -> int:
        desired = scale * output_min
        return min(eligible_buckets, key=lambda value: abs(value - desired))

    positive_probability_buckets = [
        resolved_bucket(scale)
        for scale, probability in zip(scales, scale_weights, strict=True)
        if probability > 0.0
    ]
    maximum_reachable_bucket = max(positive_probability_buckets)
    output_area = float(output_height * output_width)
    for profile in ("C_WITH_SURFACE", "SURFACE_ONLY"):
        if profile_probabilities[profile] <= 0.0:
            continue
        minimum_placement_count = int(count_ranges[profile][0])
        minimum_surface_slots = minimum_placement_count - int(
            profile == "C_WITH_SURFACE"
        )
        maximum_reachable_area = (
            minimum_surface_slots * maximum_reachable_bucket**2 / output_area
        )
        for factor, factor_probability in retention_targets[
            "surface_factor_probabilities"
        ].items():
            if float(factor_probability) <= 0.0:
                continue
            minimum_area = float(minimum_roi_area_by_factor[factor])
            if maximum_reachable_area + 1e-12 < minimum_area:
                raise ConfigurationError(
                    "surface target minimum ROI area is unreachable for "
                    f"active {profile}/{factor} at its minimum placement count "
                    "using positive-probability scale buckets"
                )
    periphery_probability = _finite_number(
        retention_targets["surface_target_periphery_probability"],
        "surface_target_periphery_probability",
    )
    if not 0.0 <= periphery_probability <= 1.0:
        raise ConfigurationError(
            "surface_target_periphery_probability must be in [0, 1]"
        )
    periphery_band = _finite_number(
        retention_targets["surface_target_periphery_band_fraction"],
        "surface_target_periphery_band_fraction",
    )
    if not 0.0 < periphery_band < 0.5:
        raise ConfigurationError(
            "surface_target_periphery_band_fraction must be in (0, 0.5)"
        )
    coupling_probability = _finite_number(
        retention_targets["c_surface_spatial_coupling_probability"],
        "c_surface_spatial_coupling_probability",
    )
    if not 0.0 <= coupling_probability <= 1.0:
        raise ConfigurationError(
            "c_surface_spatial_coupling_probability must be in [0, 1]"
        )
    coupling_distance = retention_targets[
        "c_surface_spatial_coupling_distance_fraction"
    ]
    if not isinstance(coupling_distance, list) or len(coupling_distance) != 2:
        raise ConfigurationError(
            "c_surface_spatial_coupling_distance_fraction must contain two values"
        )
    distance_low = _finite_number(
        coupling_distance[0], "c_surface_spatial_coupling_distance_fraction[0]"
    )
    distance_high = _finite_number(
        coupling_distance[1], "c_surface_spatial_coupling_distance_fraction[1]"
    )
    if not 0.0 <= distance_low <= distance_high <= 1.0:
        raise ConfigurationError(
            "c_surface_spatial_coupling_distance_fraction must be ordered in [0, 1]"
        )
    if not isinstance(retention_targets["prefer_same_source_companion"], bool):
        raise ConfigurationError(
            "prefer_same_source_companion must be boolean"
        )
    consistency = synthesis.get("label_consistency")
    expected_consistency_keys = {
        "policy_id",
        "max_inject_attempts",
        "clip_unretained_injected_appearance",
    }
    if not isinstance(consistency, dict) or set(consistency) != (
        expected_consistency_keys
    ):
        raise ConfigurationError("synthesis.label_consistency keys are invalid")
    if consistency["policy_id"] != "retry_inject_until_retention_target_v2":
        raise ConfigurationError("unsupported synthesis label consistency policy")
    maximum_attempts = _positive_integer(
        consistency["max_inject_attempts"],
        "synthesis.label_consistency.max_inject_attempts",
    )
    if maximum_attempts > 128:
        raise ConfigurationError(
            "synthesis.label_consistency.max_inject_attempts must be <= 128"
        )
    if consistency["clip_unretained_injected_appearance"] is not True:
        raise ConfigurationError(
            "label consistency requires clip_unretained_injected_appearance=true"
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
