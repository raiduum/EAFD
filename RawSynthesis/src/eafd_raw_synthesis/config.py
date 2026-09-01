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
    "version": 2,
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
        "injected_asset_count": [1, 4],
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
            "surface_target_min_scale_fraction": 0.46,
            "surface_target_center_fraction": [0.28, 0.72],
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
    if int(config.get("version", -1)) != 2:
        raise ConfigurationError("only configuration version 2 is supported")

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
        "surface_target_min_scale_fraction",
        "surface_target_center_fraction",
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
    minimum_scale = _finite_number(
        retention_targets["surface_target_min_scale_fraction"],
        "synthesis.retention_targets.surface_target_min_scale_fraction",
    )
    if not 0.0 < minimum_scale <= 1.0:
        raise ConfigurationError(
            "surface_target_min_scale_fraction must be in (0, 1]"
        )
    target_center = retention_targets["surface_target_center_fraction"]
    if not isinstance(target_center, list) or len(target_center) != 2:
        raise ConfigurationError(
            "surface_target_center_fraction must contain exactly two values"
        )
    target_center_low = _finite_number(
        target_center[0],
        "synthesis.retention_targets.surface_target_center_fraction[0]",
    )
    target_center_high = _finite_number(
        target_center[1],
        "synthesis.retention_targets.surface_target_center_fraction[1]",
    )
    if not (
        0.0 <= target_center_low <= target_center_high <= 1.0
    ):
        raise ConfigurationError(
            "surface_target_center_fraction must be an ordered range in [0, 1]"
        )
    surface_profiles_enabled = any(
        profile_probabilities[profile] > 0.0
        for profile in ("C_WITH_SURFACE", "SURFACE_ONLY")
    )
    if surface_profiles_enabled:
        base_center_low, base_center_high = _range(
            config, "synthesis.center_fraction"
        )
        if not all(
            math.isfinite(value)
            for value in (base_center_low, base_center_high)
        ):
            raise ConfigurationError(
                "synthesis.center_fraction must contain finite values"
            )
        if max(base_center_low, target_center_low) > min(
            base_center_high, target_center_high
        ):
            raise ConfigurationError(
                "surface_target_center_fraction must intersect "
                "synthesis.center_fraction when a surface profile is enabled"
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
    injected_low, injected_high = _range(config, "synthesis.injected_asset_count")
    if injected_low < 1 or injected_high > int(synthesis["max_injected_assets"]):
        raise ConfigurationError(
            "injected_asset_count must be within [1, max_injected_assets]"
        )
    if (
        profile_probabilities["C_WITH_SURFACE"] > 0.0
        and injected_high < 2.0
    ):
        raise ConfigurationError(
            "C_WITH_SURFACE requires injected_asset_count upper bound >= 2"
        )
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
