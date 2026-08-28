from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigurationError
from .schema_validation import load_packaged_schema, schema_errors
from .utils import stable_hash


DAMAGE_TYPES = (
    "paste_discontinuity",
    "delamination",
    "granulation",
    "crack",
    "surface_loss",
)
HARD_NEGATIVE_TYPES = ("rough_finish", "contamination")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def default_config_path() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / "configs" / "default.yaml",
        Path(__file__).resolve().parent / "resources" / "default.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ConfigurationError("Could not locate the bundled default configuration")


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"Cannot read configuration {path}: {error}") from error
    if not isinstance(value, dict):
        raise ConfigurationError(f"Configuration root must be a mapping: {path}")
    return value


def load_config(path: Path | None = None) -> dict[str, Any]:
    baseline_path = default_config_path()
    config = _read_yaml(baseline_path)
    if path is not None and path.resolve() != baseline_path.resolve():
        config = _deep_merge(config, _read_yaml(path))
    validate_config(config)
    config["_resolved"] = {
        "baseline": str(baseline_path.resolve()),
        "overlay": str(path.resolve()) if path else None,
    }
    refresh_config_hashes(config)
    return config


def refresh_config_hashes(config: dict[str, Any]) -> None:
    """Attach content and execution hashes without coupling worker count to samples."""
    public = public_config(config)
    generation_recipe = {
        key: value for key, value in public.items() if key != "execution"
    }
    synthesis = copy.deepcopy(config.get("synthesis", {}))
    synthesis.pop("variants_per_source", None)
    composition = synthesis.pop("composition", {})
    master_seed = int(config.get("run", {}).get("seed", 0))
    config["_config_sha256"] = stable_hash(public)
    config["_generation_recipe_sha256"] = stable_hash(generation_recipe)
    config["_execution_config_sha256"] = stable_hash(config.get("execution", {}))
    config["_observation_config_sha256"] = stable_hash(
        {"seed": master_seed, "synthesis": synthesis}
    )
    config["_substrate_config_sha256"] = stable_hash(
        {"seed": master_seed, "composition": composition}
    )
    config["_damage_config_sha256"] = stable_hash(
        {"seed": master_seed, "damage": config.get("damage", {})}
    )
    config["_hard_negative_config_sha256"] = stable_hash(
        {"seed": master_seed, "hard_negatives": config.get("hard_negatives", {})}
    )
    config["_constraint_config_sha256"] = stable_hash(config.get("constraints", {}))


def validate_config(config: dict[str, Any]) -> None:
    contract_errors = schema_errors(
        {key: value for key, value in config.items() if not key.startswith("_")},
        load_packaged_schema("config.schema.json"),
    )
    if contract_errors:
        raise ConfigurationError(
            "Configuration does not match config.schema.json: "
            + "; ".join(contract_errors[:5])
        )
    required = [
        "input",
        "metadata",
        "identity",
        "synthesis",
        "damage",
        "hard_negatives",
        "constraints",
        "masks",
        "quality",
        "execution",
        "run",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigurationError(f"Missing configuration sections: {', '.join(missing)}")
    variants = int(config["synthesis"].get("variants_per_source", 0))
    if variants < 1:
        raise ConfigurationError("synthesis.variants_per_source must be >= 1")
    minimum_long_side = int(config["synthesis"]["min_long_side"])
    maximum_long_side = int(config["synthesis"]["max_long_side"])
    if minimum_long_side > maximum_long_side:
        raise ConfigurationError(
            "synthesis.min_long_side cannot exceed synthesis.max_long_side"
        )
    jpeg_minimum, jpeg_maximum = config["synthesis"]["jpeg_quality_range"]
    if int(jpeg_minimum) > int(jpeg_maximum):
        raise ConfigurationError(
            "synthesis.jpeg_quality_range minimum cannot exceed maximum"
        )
    folds = int(config["identity"].get("folds", 0))
    if folds < 2:
        raise ConfigurationError("identity.folds must be >= 2")
    if not config["identity"].get("group_across_elapsed", False):
        raise ConfigurationError(
            "identity.group_across_elapsed must remain true to prevent temporal leakage"
        )
    profiles = config["synthesis"].get("profiles", {})
    if not profiles or sum(float(item.get("weight", 0)) for item in profiles.values()) <= 0:
        raise ConfigurationError("At least one synthesis profile needs a positive weight")
    if not config["synthesis"].get("scenario_bank", False):
        raise ConfigurationError("synthesis.scenario_bank must remain true to prevent label leakage")
    primary_surface_view = str(
        config["input"].get("primary_surface_view", "")
    ).upper()
    if primary_surface_view != "X":
        raise ConfigurationError(
            "input.primary_surface_view must be X for the exposed-surface protocol"
        )
    auxiliary_views = {
        str(value).upper()
        for value in config["input"].get("auxiliary_views", [])
    }
    if auxiliary_views != {"Y", "Y-L"}:
        raise ConfigurationError(
            "input.auxiliary_views must contain Y and Y-L"
        )
    if primary_surface_view in auxiliary_views:
        raise ConfigurationError(
            "input.primary_surface_view cannot also be an auxiliary view"
        )
    include_views = [
        str(value).upper()
        for value in config["synthesis"].get("include_views", [])
    ]
    if include_views != [primary_surface_view]:
        raise ConfigurationError(
            "synthesis.include_views must contain only input.primary_surface_view"
        )
    source_targets = config.get("labels", {}).get(
        "source_damage_target_by_exposure_class", {}
    )
    source_target_bases = config.get("labels", {}).get(
        "source_damage_target_basis_by_exposure_class", {}
    )
    expected_exposure_classes = set(
        config.get("labels", {}).get("temperature_to_class", {}).values()
    )
    if set(source_targets) != expected_exposure_classes:
        raise ConfigurationError(
            "source damage target mappings must cover every exposure class"
        )
    if set(source_targets) != set(source_target_bases):
        raise ConfigurationError(
            "source damage target and basis mappings must have identical keys"
        )
    for exposure_class, target in source_targets.items():
        basis = source_target_bases[exposure_class]
        if isinstance(target, bool) or target not in {0, None}:
            raise ConfigurationError(
                "source damage targets must be 0 or null until source masks are ingested"
            )
        if (target is None) != (basis is None):
            raise ConfigurationError(
                "a source damage target and its basis must either both be set or both be null"
            )
        if basis is not None and not str(basis).strip():
            raise ConfigurationError("source damage target basis cannot be empty")
    minimum_crop = float(config["synthesis"]["limits"].get("minimum_crop_area", 0))
    if not 0 < minimum_crop <= 1:
        raise ConfigurationError("synthesis.limits.minimum_crop_area must be in (0, 1]")

    def probability(value: Any, path: str) -> float:
        number = float(value)
        if not 0.0 <= number <= 1.0:
            raise ConfigurationError(f"{path} must be in [0, 1]")
        return number

    def numeric_range(value: Any, path: str, *, low: float | None = None) -> tuple[float, float]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ConfigurationError(f"{path} must contain [minimum, maximum]")
        minimum, maximum = map(float, value)
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ConfigurationError(f"{path} values must be finite")
        if minimum > maximum:
            raise ConfigurationError(f"{path} minimum cannot exceed maximum")
        if low is not None and minimum < low:
            raise ConfigurationError(f"{path} minimum must be >= {low}")
        return minimum, maximum

    def fraction_range(value: Any, path: str) -> tuple[float, float]:
        minimum, maximum = numeric_range(value, path, low=0.0)
        if maximum > 1.0:
            raise ConfigurationError(f"{path} maximum cannot exceed 1")
        return minimum, maximum

    def integer_range(
        value: Any,
        path: str,
        *,
        low: int = 0,
    ) -> tuple[int, int]:
        minimum, maximum = numeric_range(value, path, low=float(low))
        if not minimum.is_integer() or not maximum.is_integer():
            raise ConfigurationError(f"{path} values must be integers")
        return int(minimum), int(maximum)

    for profile_name, profile in profiles.items():
        probability(profile["weight"], f"synthesis.profiles.{profile_name}.weight")
        _, profile_maximum = fraction_range(
            profile["severity_range"],
            f"synthesis.profiles.{profile_name}.severity_range",
        )
        if profile_maximum > 1.0:
            raise ConfigurationError(
                f"synthesis.profiles.{profile_name}.severity_range cannot exceed 1"
            )

    damage = config["damage"]
    observations_per_asset = int(damage.get("observations_per_asset", 0))
    if observations_per_asset < 1:
        raise ConfigurationError("damage.observations_per_asset must be >= 1")
    role_weights = damage.get("role_weights", {})
    expected_roles = {
        "injected_damage",
        "injected_hard_negative",
        "injected_damage_with_hard_negative",
        "observation_only",
    }
    if set(role_weights) != expected_roles:
        raise ConfigurationError(
            "damage.role_weights must define injected_damage, injected_hard_negative, "
            "injected_damage_with_hard_negative, and observation_only"
        )
    if sum(float(value) for value in role_weights.values()) <= 0:
        raise ConfigurationError("damage.role_weights needs a positive total")
    for name, value in role_weights.items():
        probability(value, f"damage.role_weights.{name}")

    evidence_policy = damage.get("evidence_policy", {})
    expected_evidence_policy = {
        "policy_id": "connected_microcrack_gate_v1",
        "connectivity": 8,
        "min_component_pixels_at_1024": 24,
        "min_component_pixels_floor": 8,
        "min_component_span_fraction_diagonal": 0.025,
        "min_components": 1,
        "failed_definite_action": "review",
    }
    if evidence_policy != expected_evidence_policy:
        raise ConfigurationError(
            "damage.evidence_policy must use the connected_microcrack_gate_v1 "
            "maskability contract"
        )

    type_config = damage.get("types", {})
    if set(type_config) != set(DAMAGE_TYPES):
        raise ConfigurationError(
            "damage.types must define exactly: " + ", ".join(DAMAGE_TYPES)
        )
    recipes = damage.get("recipes", [])
    enabled_recipes = []
    recipe_ids: set[str] = set()
    for recipe in recipes:
        recipe_id = str(recipe.get("id", ""))
        if not recipe_id or recipe_id in recipe_ids:
            raise ConfigurationError("damage recipe ids must be non-empty and unique")
        recipe_ids.add(recipe_id)
        types = recipe.get("types", [])
        if not types or any(item not in DAMAGE_TYPES for item in types):
            raise ConfigurationError(f"damage recipe {recipe_id} contains an unknown type")
        if len(types) != len(set(types)):
            raise ConfigurationError(f"damage recipe {recipe_id} repeats a type")
        expected_evidence_level = "definite" if "crack" in types else "possible"
        if recipe.get("evidence_level") != expected_evidence_level:
            raise ConfigurationError(
                f"damage recipe {recipe_id} must declare evidence_level "
                f"{expected_evidence_level} for its configured types"
            )
        if recipe.get("enabled"):
            if recipe.get("review_status") not in {"engineering_prior", "expert_approved"}:
                raise ConfigurationError(
                    f"enabled damage recipe {recipe_id} needs an explicit review_status"
                )
            enabled_recipes.append(recipe)
    if damage.get("enabled", False) and not enabled_recipes:
        raise ConfigurationError("damage.enabled requires at least one enabled recipe")

    severity_profiles = damage.get("severity_profiles", {})
    if not severity_profiles or sum(
        float(profile.get("weight", 0)) for profile in severity_profiles.values()
    ) <= 0:
        raise ConfigurationError("damage.severity_profiles needs a positive total weight")
    for profile_name, profile in severity_profiles.items():
        probability(profile.get("weight", 0), f"damage.severity_profiles.{profile_name}.weight")
        numeric_range(
            profile.get("severity_range"),
            f"damage.severity_profiles.{profile_name}.severity_range",
            low=0.0,
        )
        if float(profile["severity_range"][1]) > 1.0:
            raise ConfigurationError("damage severity ranges cannot exceed 1")

    damage_fraction_fields = {
        "paste_discontinuity": ("area_fraction_range", "length_fraction_range", "contrast_range"),
        "delamination": ("area_fraction_range", "boundary_jitter_range", "contrast_range"),
        "granulation": ("area_fraction_range", "cluster_fraction_range", "contrast_range"),
        "crack": ("area_fraction_range", "path_length_fraction_range", "tortuosity_range", "contrast_range"),
        "surface_loss": ("area_fraction_range", "boundary_jitter_range", "depth_proxy_range", "contrast_range"),
    }
    damage_positive_fields = {
        "paste_discontinuity": ("width_at_1024_range",),
        "delamination": (),
        "granulation": ("diameter_at_1024_range",),
        "crack": ("width_at_1024_range",),
        "surface_loss": (),
    }
    damage_integer_fields = {
        "paste_discontinuity": (("segment_count_range", 1),),
        "delamination": (("lobe_count_range", 3),),
        "granulation": (("particle_count_range", 1),),
        "crack": (("branch_count_range", 0),),
        "surface_loss": (("lobe_count_range", 3),),
    }
    for damage_type, values in type_config.items():
        prefix = f"damage.types.{damage_type}"
        for field in damage_fraction_fields[damage_type]:
            fraction_range(values.get(field), f"{prefix}.{field}")
        for field in damage_positive_fields[damage_type]:
            numeric_range(values.get(field), f"{prefix}.{field}", low=0.0)
        for field, minimum in damage_integer_fields[damage_type]:
            integer_range(values.get(field), f"{prefix}.{field}", low=minimum)

    hard_negatives = config["hard_negatives"]
    hard_types = hard_negatives.get("types", {})
    if set(hard_types) != set(HARD_NEGATIVE_TYPES):
        raise ConfigurationError(
            "hard_negatives.types must define exactly: " + ", ".join(HARD_NEGATIVE_TYPES)
        )
    hard_recipes = hard_negatives.get("recipes", [])
    hard_recipe_ids: set[str] = set()
    for recipe in hard_recipes:
        recipe_id = str(recipe.get("id", ""))
        if not recipe_id or recipe_id in hard_recipe_ids:
            raise ConfigurationError("hard-negative recipe ids must be non-empty and unique")
        hard_recipe_ids.add(recipe_id)
        recipe_types = recipe.get("types", [])
        if not recipe_types or len(recipe_types) != len(set(recipe_types)):
            raise ConfigurationError(
                f"hard-negative recipe {recipe_id} needs unique, non-empty types"
            )
        if any(item not in HARD_NEGATIVE_TYPES for item in recipe_types):
            raise ConfigurationError(
                f"hard-negative recipe {recipe_id} has an unknown type"
            )
    enabled_hard = [item for item in hard_recipes if item.get("enabled")]
    if hard_negatives.get("enabled", False) and not enabled_hard:
        raise ConfigurationError("hard_negatives.enabled requires an enabled recipe")
    if (
        damage.get("enabled", False)
        and (
            float(role_weights["injected_hard_negative"]) > 0
            or float(role_weights["injected_damage_with_hard_negative"]) > 0
        )
        and not hard_negatives.get("enabled", False)
    ):
        raise ConfigurationError(
            "A positive injected_hard_negative role weight requires hard_negatives.enabled"
        )
    for hard_type, values in hard_types.items():
        prefix = f"hard_negatives.types.{hard_type}"
        fraction_range(values.get("area_fraction_range"), f"{prefix}.area_fraction_range")
        fields = (
            ("strength_range", "grain_at_1024_range")
            if hard_type == "rough_finish"
            else ("opacity_range", "tone_mix_range")
        )
        for field in fields:
            if field == "grain_at_1024_range":
                numeric_range(values.get(field), f"{prefix}.{field}", low=0.0)
            else:
                fraction_range(values.get(field), f"{prefix}.{field}")

    constraints = config["constraints"]
    for name in (
        "minimum_surface_containment_ratio",
        "minimum_realized_damage_area_fraction",
        "max_union_area_fraction",
        "max_pairwise_overlap_ratio",
        "minimum_damage_visible_fraction",
        "minimum_effect_recall",
        "maximum_effect_leakage",
    ):
        probability(constraints.get(name), f"constraints.{name}")
    maximum_area_error = float(
        constraints.get("maximum_requested_area_relative_error", -1)
    )
    if not math.isfinite(maximum_area_error) or maximum_area_error < 0:
        raise ConfigurationError(
            "constraints.maximum_requested_area_relative_error must be finite and >= 0"
        )
    if int(constraints.get("max_attempts", 0)) < 1:
        raise ConfigurationError("constraints.max_attempts must be >= 1")

    execution = config["execution"]
    if execution.get("backend") != "cpu":
        raise ConfigurationError("execution.backend currently supports only cpu")
    if int(execution.get("workers", 0)) < 1:
        raise ConfigurationError("execution.workers must be >= 1")
    if int(execution.get("max_in_flight", 0)) < 1:
        raise ConfigurationError("execution.max_in_flight must be >= 1")
    if execution.get("start_method") not in {"spawn", "forkserver", "fork"}:
        raise ConfigurationError("execution.start_method is invalid")
    if int(execution.get("blas_threads_per_worker", 0)) < 1:
        raise ConfigurationError("execution.blas_threads_per_worker must be >= 1")
    if int(execution.get("max_tasks_per_child", 0)) < 1:
        raise ConfigurationError("execution.max_tasks_per_child must be >= 1")
    masks = config["masks"]
    if not masks.get("save", False):
        raise ConfigurationError("masks.save must remain true for the v3 label contract")
    if masks.get("format") != "semantic_bits_and_binary_png":
        raise ConfigurationError(
            "masks.format must be semantic_bits_and_binary_png"
        )
    if not masks.get("save_factor_masks", False):
        raise ConfigurationError("masks.save_factor_masks must remain true")
    if not masks.get("visible_training_masks", False):
        raise ConfigurationError("masks.visible_training_masks must remain true")
    if masks.get("coordinate_space") != "final_output_pixels":
        raise ConfigurationError("masks.coordinate_space must be final_output_pixels")
    if tuple(masks.get("damage_bit_order", ())) != DAMAGE_TYPES:
        raise ConfigurationError("masks.damage_bit_order must match the canonical damage order")
    if tuple(masks.get("hard_negative_bit_order", ())) != (
        "wetness",
        "contamination",
        "rough_finish",
    ):
        raise ConfigurationError(
            "masks.hard_negative_bit_order must be wetness, contamination, rough_finish"
        )


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def dump_resolved_yaml(config: dict[str, Any]) -> str:
    return yaml.safe_dump(public_config(config), allow_unicode=True, sort_keys=False)
