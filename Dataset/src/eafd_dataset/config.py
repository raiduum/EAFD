from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigurationError
from .utils import canonical_json, stable_hash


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
    config["_config_sha256"] = stable_hash(
        {key: value for key, value in config.items() if not key.startswith("_")}
    )
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = ["input", "metadata", "identity", "synthesis", "quality", "run"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigurationError(f"Missing configuration sections: {', '.join(missing)}")
    variants = int(config["synthesis"].get("variants_per_source", 0))
    if variants < 1:
        raise ConfigurationError("synthesis.variants_per_source must be >= 1")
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
    minimum_crop = float(config["synthesis"]["limits"].get("minimum_crop_area", 0))
    if not 0 < minimum_crop <= 1:
        raise ConfigurationError("synthesis.limits.minimum_crop_area must be in (0, 1]")


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if not key.startswith("_")}


def dump_resolved_yaml(config: dict[str, Any]) -> str:
    return yaml.safe_dump(public_config(config), allow_unicode=True, sort_keys=False)
