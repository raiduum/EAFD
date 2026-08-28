from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import DAMAGE_TYPES, HARD_NEGATIVE_TYPES
from .evidence import evaluate_connected_microcrack
from .utils import stable_hash, stable_id


GENERATOR_VERSION = "parametric_morphology_v2"
RESAMPLING = Image.Resampling
DAMAGE_SAMPLE_ROLES = {
    "injected_damage",
    "injected_damage_with_hard_negative",
}
HARD_NEGATIVE_SAMPLE_ROLES = {
    "injected_hard_negative",
    "injected_damage_with_hard_negative",
}


@dataclass
class MorphologyResult:
    image: Image.Image
    hard_negative_reference: Image.Image
    damage_masks: dict[str, np.ndarray]
    hard_negative_masks: dict[str, np.ndarray]
    damage_instances: list[dict[str, Any]]
    hard_negative_instances: list[dict[str, Any]]
    constraint_trace: list[dict[str, Any]]
    constraint_status: str
    generation_attempt_count: int
    sample_seed: int


def _seed_int(*parts: Any) -> int:
    return int(stable_hash(*parts)[:16], 16)


def _stratified_choice(index: int, weights: Mapping[str, float]) -> str:
    """Deterministic weighted-fair scheduling with no small-bank clumping."""
    names = list(weights)
    values = np.asarray([float(weights[name]) for name in names], dtype=float)
    if not names or float(values.sum()) <= 0:
        raise ValueError("At least one positive schedule weight is required")
    values /= values.sum()
    assigned = np.zeros(len(names), dtype=int)
    selected = 0
    for position in range(index + 1):
        deficit = values * (position + 1) - assigned
        selected = max(
            range(len(names)),
            key=lambda item: (deficit[item], values[item], -item),
        )
        assigned[selected] += 1
    return names[selected]


def _choice_ordinal(index: int, weights: Mapping[str, float], choice: str) -> int:
    return sum(_stratified_choice(item, weights) == choice for item in range(index + 1)) - 1


def _role_set_ordinal(
    index: int,
    weights: Mapping[str, float],
    choices: set[str],
) -> int:
    return (
        sum(
            _stratified_choice(item, weights) in choices
            for item in range(index + 1)
        )
        - 1
    )


def _range_sample(
    generator: np.random.Generator,
    value: list[float] | tuple[float, float],
    severity: float | None = None,
) -> float:
    low, high = map(float, value)
    if severity is None:
        return float(generator.uniform(low, high))
    position = float(np.clip(0.78 * severity + 0.22 * generator.random(), 0.0, 1.0))
    return low + (high - low) * position


def _int_range_sample(
    generator: np.random.Generator,
    value: list[int] | tuple[int, int],
    severity: float,
) -> int:
    low, high = map(int, value)
    position = float(np.clip(0.78 * severity + 0.22 * generator.random(), 0.0, 1.0))
    return int(round(low + (high - low) * position))


def build_morphology_scenario(
    asset_index: int,
    view_type: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build damage/substrate axes independently from observation randomization."""
    master_seed = int(config["run"]["seed"])
    damage_config = config["damage"]
    hard_config = config["hard_negatives"]
    role_weights = damage_config["role_weights"]
    role = (
        _stratified_choice(asset_index, role_weights)
        if damage_config.get("enabled", False)
        else "observation_only"
    )

    damage_seed = _seed_int(
        master_seed,
        config["_damage_config_sha256"],
        "damage-scenario",
        str(view_type).upper(),
        asset_index,
    )
    hard_seed = _seed_int(
        master_seed,
        config["_hard_negative_config_sha256"],
        "hard-negative-scenario",
        str(view_type).upper(),
        asset_index,
    )
    substrate_seed = _seed_int(
        master_seed,
        config["_substrate_config_sha256"],
        "substrate-scenario",
        str(view_type).upper(),
        asset_index,
    )
    damage_generator = np.random.default_rng(damage_seed)
    hard_generator = np.random.default_rng(hard_seed)
    substrate_generator = np.random.default_rng(substrate_seed)

    damage_recipe: dict[str, Any] | None = None
    severity_profile: str | None = None
    severity = 0.0
    damage_parameters: dict[str, dict[str, Any]] = {}
    if role in DAMAGE_SAMPLE_ROLES:
        recipes = [item for item in damage_config["recipes"] if item.get("enabled")]
        ordinal = _role_set_ordinal(asset_index, role_weights, DAMAGE_SAMPLE_ROLES)
        damage_recipe = recipes[ordinal % len(recipes)]
        profiles = damage_config["severity_profiles"]
        profile_weights = {
            name: float(values["weight"]) for name, values in profiles.items()
        }
        severity_profile = _stratified_choice(ordinal, profile_weights)
        severity_range = profiles[severity_profile]["severity_range"]
        severity = float(damage_generator.uniform(*map(float, severity_range)))
        for damage_type in damage_recipe["types"]:
            parameters = damage_config["types"][damage_type]
            damage_parameters[damage_type] = {
                "intensity_control_0_1": round(severity, 6),
                "requested_area_fraction_surface": round(
                    _range_sample(
                        damage_generator,
                        parameters["area_fraction_range"],
                        severity,
                    ),
                    6,
                ),
            }

    hard_recipe: dict[str, Any] | None = None
    hard_parameters: dict[str, dict[str, Any]] = {}
    if role in HARD_NEGATIVE_SAMPLE_ROLES and hard_config.get("enabled", False):
        recipes = [item for item in hard_config["recipes"] if item.get("enabled")]
        ordinal = _role_set_ordinal(
            asset_index,
            role_weights,
            HARD_NEGATIVE_SAMPLE_ROLES,
        )
        hard_recipe = recipes[ordinal % len(recipes)]
        for hard_type in hard_recipe["types"]:
            parameters = hard_config["types"][hard_type]
            hard_parameters[hard_type] = {
                "requested_area_fraction_surface": round(
                    _range_sample(
                        hard_generator,
                        parameters["area_fraction_range"],
                    ),
                    6,
                )
            }

    composition = config["synthesis"].get("composition", {})
    patch_probability = float(composition.get("surface_patch_probability", 0.0))
    patch_low, patch_high = map(
        float, composition.get("patch_scale_range", [0.5, 0.8])
    )
    substrate = {
        "surface_patch": bool(substrate_generator.random() < patch_probability),
        "surface_patch_scale": round(
            float(substrate_generator.uniform(patch_low, patch_high)), 6
        ),
        "minimum_roi_coverage": float(
            composition.get("minimum_roi_coverage", 0.92)
        ),
        "substrate_seed": substrate_seed,
    }

    damage_scenario_id = stable_id(
        "damage",
        GENERATOR_VERSION,
        config["_damage_config_sha256"],
        view_type,
        asset_index,
    )
    hard_scenario_id = stable_id(
        "hardneg",
        GENERATOR_VERSION,
        config["_hard_negative_config_sha256"],
        view_type,
        asset_index,
    )
    return {
        "morphology_scenario_id": stable_id(
            "morphology",
            damage_scenario_id,
            hard_scenario_id,
            config["_substrate_config_sha256"],
            GENERATOR_VERSION,
            asset_index,
        ),
        "asset_index": asset_index,
        "sample_role": role,
        "damage_scenario_id": damage_scenario_id,
        "damage_seed": damage_seed,
        "damage_recipe_id": damage_recipe["id"] if damage_recipe else None,
        "damage_recipe_review_status": (
            damage_recipe.get("review_status") if damage_recipe else None
        ),
        "requested_early_freeze_evidence_level": (
            damage_recipe["evidence_level"] if damage_recipe else "none"
        ),
        "damage_types": list(damage_recipe["types"]) if damage_recipe else [],
        "damage_severity_profile": severity_profile,
        "damage_severity": round(severity, 6),
        "damage_parameters": damage_parameters,
        "hard_negative_scenario_id": hard_scenario_id,
        "hard_negative_seed": hard_seed,
        "hard_negative_recipe_id": hard_recipe["id"] if hard_recipe else None,
        "hard_negative_types": list(hard_recipe["types"]) if hard_recipe else [],
        "hard_negative_parameters": hard_parameters,
        "substrate": substrate,
        "generator_version": GENERATOR_VERSION,
    }


def _surface_bool(surface_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(surface_mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError("surface_mask must be a two-dimensional array")
    return mask >= 0.5


def _pick_center(surface: np.ndarray, generator: np.random.Generator) -> tuple[int, int]:
    height, width = surface.shape
    yy, xx = np.mgrid[0:height, 0:width]
    central = (
        (xx >= width * 0.16)
        & (xx <= width * 0.84)
        & (yy >= height * 0.16)
        & (yy <= height * 0.84)
        & surface
    )
    candidates = np.argwhere(central)
    if len(candidates) == 0:
        candidates = np.argwhere(surface)
    if len(candidates) == 0:
        return width // 2, height // 2
    y, x = candidates[int(generator.integers(0, len(candidates)))]
    return int(x), int(y)


def _mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(np.uint8(np.clip(mask, 0.0, 1.0) * 255.0), mode="L")


def _dilate(mask: np.ndarray, size: int = 5) -> np.ndarray:
    size = max(3, int(size) | 1)
    return np.asarray(_mask_image(mask).filter(ImageFilter.MaxFilter(size)), dtype=np.float32) / 255.0


def _erode(mask: np.ndarray, size: int = 5) -> np.ndarray:
    size = max(3, int(size) | 1)
    return np.asarray(_mask_image(mask).filter(ImageFilter.MinFilter(size)), dtype=np.float32) / 255.0


def _low_frequency_field(
    height: int,
    width: int,
    generator: np.random.Generator,
    grid: int = 7,
) -> np.ndarray:
    values = generator.normal(size=(grid, grid)).astype(np.float32)
    values -= float(values.min())
    span = float(values.max())
    if span > 1e-8:
        values /= span
    return np.asarray(
        Image.fromarray(np.uint8(values * 255), mode="L").resize(
            (width, height), RESAMPLING.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0


def _irregular_blob(
    surface: np.ndarray,
    target_area_fraction: float,
    generator: np.random.Generator,
    lobe_count: int,
    boundary_jitter: float,
) -> np.ndarray:
    height, width = surface.shape
    surface_pixels = max(1.0, float(surface.sum()))
    target_pixels = max(4.0, target_area_fraction * surface_pixels)
    radius = math.sqrt(target_pixels / math.pi)
    aspect = float(generator.uniform(0.55, 1.85))
    radius_x = radius * math.sqrt(aspect)
    radius_y = radius / math.sqrt(aspect)
    center_x, center_y = _pick_center(surface, generator)
    angle_offset = float(generator.uniform(0.0, 2.0 * math.pi))
    points: list[tuple[float, float]] = []
    for index in range(max(6, lobe_count)):
        angle = angle_offset + 2.0 * math.pi * index / max(6, lobe_count)
        jitter = float(np.clip(1.0 + generator.normal(0.0, boundary_jitter), 0.35, 1.75))
        points.append(
            (
                center_x + math.cos(angle) * radius_x * jitter,
                center_y + math.sin(angle) * radius_y * jitter,
            )
        )
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    draw.polygon(points, fill=255)
    for _ in range(max(1, lobe_count // 5)):
        local_x = center_x + generator.normal(0.0, radius_x * 0.40)
        local_y = center_y + generator.normal(0.0, radius_y * 0.40)
        local_radius = radius * float(generator.uniform(0.18, 0.42))
        draw.ellipse(
            (
                local_x - local_radius,
                local_y - local_radius,
                local_x + local_radius,
                local_y + local_radius,
            ),
            fill=255,
        )
    blur = max(0.6, min(width, height) / 1024.0 * 1.4)
    alpha = np.asarray(canvas.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32) / 255.0
    alpha *= surface.astype(np.float32)
    return alpha


def _blend(array: np.ndarray, replacement: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return array * (1.0 - alpha[..., None]) + replacement * alpha[..., None]


def _render_blob_damage(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
    damage_type: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    severity = float(parameters["intensity_control_0_1"])
    target_area = float(parameters["requested_area_fraction_surface"])
    lobes = _int_range_sample(generator, type_config["lobe_count_range"], severity)
    jitter = _range_sample(generator, type_config["boundary_jitter_range"], severity)
    alpha = _irregular_blob(surface, target_area, generator, lobes, jitter)
    support = (alpha > 0.02).astype(np.float32)
    alpha *= support
    contrast = _range_sample(generator, type_config["contrast_range"], severity)
    height, width = surface.shape
    texture = _low_frequency_field(height, width, generator, grid=9)[..., None] - 0.5
    gray = np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2, keepdims=True)
    if damage_type == "delamination":
        direction = -1.0 if generator.random() < 0.7 else 1.0
        replacement = np.clip(gray + direction * contrast * 0.32 + texture * 0.12, 0.0, 1.0)
        replacement = np.repeat(replacement, 3, axis=2)
    else:
        depth = _range_sample(generator, type_config["depth_proxy_range"], severity)
        shifted = np.roll(array, (int(generator.integers(-7, 8)), int(generator.integers(-7, 8))), axis=(0, 1))
        replacement = np.clip(shifted * (1.0 - depth * 0.55) + texture * contrast * 0.18, 0.0, 1.0)
    result = _blend(array, replacement, np.clip(alpha * (0.55 + 0.40 * severity), 0.0, 0.96))
    outer = np.clip(_dilate(support, 5) - support, 0.0, 1.0) * surface
    inner = np.clip(support - _erode(support, 5), 0.0, 1.0) * surface
    result *= 1.0 - inner[..., None] * (0.08 + 0.16 * severity)
    result = np.clip(result + outer[..., None] * (0.04 + 0.08 * severity), 0.0, 1.0)
    semantic = np.logical_or(support > 0, outer > 0).astype(np.uint8) * surface.astype(np.uint8)
    return result, semantic, {
        "lobe_count": lobes,
        "boundary_jitter": round(jitter, 6),
        "contrast": round(contrast, 6),
    }


def _render_crack(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    height, width = surface.shape
    long_side = max(height, width)
    scale = long_side / 1024.0
    severity = float(parameters["intensity_control_0_1"])
    length_fraction = _range_sample(
        generator, type_config["path_length_fraction_range"], severity
    )
    target_length = max(8.0, length_fraction * math.hypot(width, height))
    target_pixels = (
        float(parameters["requested_area_fraction_surface"])
        * max(1.0, float(surface.sum()))
    )
    configured_width_low, configured_width_high = map(
        float, type_config["width_at_1024_range"]
    )
    area_derived_width = target_pixels / max(target_length, 1.0)
    width_px = max(
        1,
        round(
            float(
                np.clip(
                    area_derived_width * generator.uniform(0.94, 1.06),
                    configured_width_low * scale,
                    configured_width_high * scale,
                )
            )
        ),
    )
    branches = _int_range_sample(generator, type_config["branch_count_range"], severity)
    tortuosity = _range_sample(generator, type_config["tortuosity_range"], severity)
    center_x, center_y = _pick_center(surface, generator)
    direction = float(generator.uniform(0.0, 2.0 * math.pi))
    steps = max(12, round(target_length / max(5.0 * scale, 2.0)))
    step_length = target_length / steps
    points = [(float(center_x), float(center_y))]
    for _ in range(steps):
        direction += float(generator.normal(0.0, tortuosity))
        x = float(np.clip(points[-1][0] + math.cos(direction) * step_length, 1, width - 2))
        y = float(np.clip(points[-1][1] + math.sin(direction) * step_length, 1, height - 2))
        if not surface[int(round(y)), int(round(x))]:
            direction += math.pi * float(generator.uniform(0.65, 1.35))
            x = float(np.clip(points[-1][0] + math.cos(direction) * step_length, 1, width - 2))
            y = float(np.clip(points[-1][1] + math.sin(direction) * step_length, 1, height - 2))
        points.append((x, y))
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    draw.line(points, fill=255, width=width_px, joint="curve")
    branch_records = []
    for branch_index in range(branches):
        anchor_index = int(generator.integers(max(1, len(points) // 5), max(2, len(points) - 2)))
        anchor = points[anchor_index]
        local_direction = direction + float(generator.choice([-1, 1])) * float(generator.uniform(0.45, 1.25))
        branch_length = target_length * float(generator.uniform(0.10, 0.28))
        branch_steps = max(3, round(branch_length / max(step_length, 1.0)))
        branch_points = [anchor]
        for _ in range(branch_steps):
            local_direction += float(generator.normal(0.0, tortuosity * 1.2))
            x = float(np.clip(branch_points[-1][0] + math.cos(local_direction) * step_length, 1, width - 2))
            y = float(np.clip(branch_points[-1][1] + math.sin(local_direction) * step_length, 1, height - 2))
            branch_points.append((x, y))
        draw.line(branch_points, fill=255, width=max(1, round(width_px * 0.68)), joint="curve")
        branch_records.append(round(branch_length / max(math.hypot(width, height), 1.0), 6))
    core = np.asarray(canvas, dtype=np.float32) / 255.0
    core *= surface.astype(np.float32)
    soft = np.asarray(
        canvas.filter(ImageFilter.GaussianBlur(max(0.35, 0.55 * scale))),
        dtype=np.float32,
    ) / 255.0
    soft *= surface.astype(np.float32)
    contrast = _range_sample(generator, type_config["contrast_range"], severity)
    replacement = np.clip(array * (1.0 - contrast), 0.0, 1.0)
    result = _blend(array, replacement, soft)
    rim = np.clip(_dilate(core, 3) - core, 0.0, 1.0) * surface
    result = np.clip(result + rim[..., None] * (0.025 + 0.055 * severity), 0.0, 1.0)
    semantic = np.logical_or(soft > 0.02, rim > 0).astype(np.uint8)
    return result, semantic, {
        "path_length_fraction_diagonal": round(length_fraction, 6),
        "width_px": width_px,
        "width_at_1024": round(width_px / max(scale, 1e-6), 6),
        "branch_count": branches,
        "branch_length_fractions": branch_records,
        "tortuosity_control": round(tortuosity, 6),
        "contrast": round(contrast, 6),
        "area_control_basis": "target_area_divided_by_path_length_with_width_bounds",
    }


def _render_paste_discontinuity(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    height, width = surface.shape
    scale = max(height, width) / 1024.0
    severity = float(parameters["intensity_control_0_1"])
    count = _int_range_sample(generator, type_config["segment_count_range"], severity)
    path_jitter_width = max(
        2.0,
        _range_sample(
            generator, type_config["width_at_1024_range"], severity
        )
        * scale,
    )
    length_fraction = _range_sample(generator, type_config["length_fraction_range"], severity)
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    realized_lengths: list[float] = []
    drawable_segments: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
    total_drawn_length = 0.0
    for _ in range(count):
        center_x, center_y = _pick_center(surface, generator)
        angle = float(generator.uniform(0.0, 2.0 * math.pi))
        length = length_fraction * math.hypot(width, height) * float(generator.uniform(0.45, 1.0))
        points = []
        steps = max(3, int(generator.integers(3, 8)))
        for step in range(steps + 1):
            position = (step / steps - 0.5) * length
            normal = float(generator.normal(0.0, path_jitter_width * 0.8))
            x = center_x + math.cos(angle) * position - math.sin(angle) * normal
            y = center_y + math.sin(angle) * position + math.cos(angle) * normal
            points.append((x, y))
        active_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        # Alternating segments deliberately create film discontinuities, not one crack.
        for index in range(len(points) - 1):
            if index % 3 != 1:
                start, end = points[index], points[index + 1]
                active_segments.append((start, end))
                total_drawn_length += math.hypot(
                    end[0] - start[0], end[1] - start[1]
                )
        drawable_segments.append(active_segments)
        realized_lengths.append(round(length / max(math.hypot(width, height), 1.0), 6))
    target_pixels = (
        float(parameters["requested_area_fraction_surface"])
        * max(1.0, float(surface.sum()))
    )
    configured_width_low, configured_width_high = map(
        float, type_config["width_at_1024_range"]
    )
    area_derived_width = target_pixels / max(total_drawn_length, 1.0)
    width_px = max(
        2,
        round(
            float(
                np.clip(
                    area_derived_width * generator.uniform(0.94, 1.06),
                    configured_width_low * scale,
                    configured_width_high * scale,
                )
            )
        ),
    )
    for active_segments in drawable_segments:
        for start, end in active_segments:
            draw.line(
                [start, end],
                fill=255,
                width=max(
                    2,
                    round(width_px * float(generator.uniform(0.85, 1.15))),
                ),
            )
    raw = np.asarray(canvas, dtype=np.float32) / 255.0
    raw *= surface.astype(np.float32)
    soft = np.asarray(
        canvas.filter(ImageFilter.GaussianBlur(max(0.45, scale))),
        dtype=np.float32,
    ) / 255.0
    soft *= surface.astype(np.float32)
    contrast = _range_sample(generator, type_config["contrast_range"], severity)
    gray = np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2, keepdims=True)
    replacement = np.repeat(np.clip(gray * (1.0 - contrast), 0.0, 1.0), 3, axis=2)
    result = _blend(array, replacement, soft * (0.65 + 0.30 * severity))
    semantic = (soft > 0.02).astype(np.uint8)
    return result, semantic, {
        "segment_count": count,
        "width_px": width_px,
        "width_at_1024": round(width_px / max(scale, 1e-6), 6),
        "length_fractions": realized_lengths,
        "contrast": round(contrast, 6),
        "area_control_basis": "target_area_divided_by_drawn_length_with_width_bounds",
    }


def _render_granulation(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    height, width = surface.shape
    scale = max(height, width) / 1024.0
    severity = float(parameters["intensity_control_0_1"])
    diameter = _range_sample(generator, type_config["diameter_at_1024_range"], severity) * scale
    target_pixels = (
        float(parameters["requested_area_fraction_surface"])
        * max(1.0, float(surface.sum()))
    )
    # Diameter is sampled from a log-normal distribution below.  The second
    # moment correction estimates the expected disk area before overlap.
    expected_particle_area = (
        math.pi
        * max(diameter, 1.0) ** 2
        / 4.0
        * math.exp(2.0 * 0.32**2)
    )
    requested_count = target_pixels / max(expected_particle_area, 1.0)
    count_low, count_high = map(int, type_config["particle_count_range"])
    count = int(
        np.clip(
            round(requested_count * generator.uniform(0.94, 1.06)),
            count_low,
            count_high,
        )
    )
    cluster_fraction = _range_sample(generator, type_config["cluster_fraction_range"], severity)
    center_x, center_y = _pick_center(surface, generator)
    cluster_radius = cluster_fraction * min(width, height)
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    diameters: list[float] = []
    for _ in range(count):
        x = float(np.clip(center_x + generator.normal(0.0, cluster_radius * 0.42), 1, width - 2))
        y = float(np.clip(center_y + generator.normal(0.0, cluster_radius * 0.42), 1, height - 2))
        local_diameter = max(1.0, diameter * float(generator.lognormal(0.0, 0.32)))
        radius = local_diameter / 2.0
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        diameters.append(local_diameter / max(scale, 1e-6))
    mask = np.asarray(canvas, dtype=np.float32) / 255.0
    mask *= surface.astype(np.float32)
    contrast = _range_sample(generator, type_config["contrast_range"], severity)
    noise = generator.normal(0.0, 0.06 + 0.10 * severity, size=array.shape).astype(np.float32)
    replacement = np.clip(array * (1.0 - contrast * 0.65) + noise, 0.0, 1.0)
    result = _blend(array, replacement, mask * (0.55 + 0.38 * severity))
    return result, (mask > 0.0).astype(np.uint8), {
        "particle_count": count,
        "diameter_at_1024_p50": round(float(np.quantile(diameters, 0.50)), 6),
        "diameter_at_1024_p95": round(float(np.quantile(diameters, 0.95)), 6),
        "cluster_fraction": round(cluster_fraction, 6),
        "contrast": round(contrast, 6),
        "area_control_basis": "target_area_divided_by_expected_particle_area_with_count_bounds",
    }


def _render_damage_type(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    damage_type: str,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if damage_type == "paste_discontinuity":
        return _render_paste_discontinuity(array, surface, generator, parameters, type_config)
    if damage_type == "delamination":
        return _render_blob_damage(
            array, surface, generator, parameters, type_config, damage_type
        )
    if damage_type == "granulation":
        return _render_granulation(array, surface, generator, parameters, type_config)
    if damage_type == "crack":
        return _render_crack(array, surface, generator, parameters, type_config)
    if damage_type == "surface_loss":
        return _render_blob_damage(
            array, surface, generator, parameters, type_config, damage_type
        )
    raise ValueError(f"Unsupported damage type: {damage_type}")


def _render_rough_finish(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    area = float(parameters["requested_area_fraction_surface"])
    mask = _irregular_blob(surface, area, generator, 18, 0.38)
    support = (mask > 0.03).astype(np.float32)
    strength = _range_sample(generator, type_config["strength_range"])
    height, width = surface.shape
    scale = max(height, width) / 1024.0
    grain = max(0.5, _range_sample(generator, type_config["grain_at_1024_range"]) * scale)
    fine = generator.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
    fine_image = Image.fromarray(np.uint8(np.clip(fine * 32.0 + 128.0, 0, 255)), mode="L")
    low = np.asarray(fine_image.filter(ImageFilter.GaussianBlur(grain)), dtype=np.float32) / 255.0
    high = np.asarray(fine_image, dtype=np.float32) / 255.0 - low
    replacement = np.clip(array + high[..., None] * strength * 1.8, 0.0, 1.0)
    result = _blend(array, replacement, mask * 0.85)
    return result, support.astype(np.uint8), {
        "strength": round(strength, 6),
        "grain_at_1024": round(grain / max(scale, 1e-6), 6),
    }


def _render_contamination(
    array: np.ndarray,
    surface: np.ndarray,
    generator: np.random.Generator,
    parameters: dict[str, Any],
    type_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    area = float(parameters["requested_area_fraction_surface"])
    mask = _irregular_blob(surface, area, generator, 16, 0.42)
    support = (mask > 0.03).astype(np.float32)
    opacity = _range_sample(generator, type_config["opacity_range"])
    tone_mix = _range_sample(generator, type_config["tone_mix_range"])
    earthy = np.asarray([0.43, 0.34, 0.22], dtype=np.float32)
    mineral = np.asarray([0.78, 0.78, 0.70], dtype=np.float32)
    color = earthy * (1.0 - tone_mix) + mineral * tone_mix
    replacement = np.broadcast_to(color, array.shape)
    result = _blend(array, replacement, mask * opacity)
    return result, support.astype(np.uint8), {
        "opacity": round(opacity, 6),
        "tone_mix": round(tone_mix, 6),
        "rgb": [round(float(value), 6) for value in color],
    }


def _realized_area(mask: np.ndarray, surface: np.ndarray) -> float:
    return float(np.logical_and(mask > 0, surface).sum() / max(1, surface.sum()))


def _constraint_evaluation(
    damage_masks: Mapping[str, np.ndarray],
    hard_masks: Mapping[str, np.ndarray],
    surface: np.ndarray,
    scenario: dict[str, Any],
    config: dict[str, Any],
    attempt: int,
) -> tuple[bool, list[dict[str, Any]]]:
    constraints = config["constraints"]
    active_damage = [mask > 0 for mask in damage_masks.values() if np.any(mask)]
    union = np.zeros(surface.shape, dtype=bool)
    for mask in active_damage:
        union |= mask
    union_area = float(union.sum() / max(1, surface.sum()))
    containment = (
        float(np.logical_and(union, surface).sum() / max(1, union.sum()))
        if union.any()
        else 1.0
    )
    maximum_overlap = 0.0
    for first_index, first in enumerate(active_damage):
        for second in active_damage[first_index + 1 :]:
            denominator = max(1, min(int(first.sum()), int(second.sum())))
            maximum_overlap = max(
                maximum_overlap,
                float(np.logical_and(first, second).sum() / denominator),
            )
    requested = scenario.get("damage_parameters", {})
    area_errors = []
    for damage_type, values in requested.items():
        realized = _realized_area(damage_masks[damage_type], surface)
        target = float(values["requested_area_fraction_surface"])
        area_errors.append(abs(realized - target) / max(target, 1e-8))
    maximum_area_error = max(area_errors, default=0.0)
    expected_damage = scenario["sample_role"] in DAMAGE_SAMPLE_ROLES
    expected_hard = scenario["sample_role"] in HARD_NEGATIVE_SAMPLE_ROLES
    hard_nonzero = any(np.any(mask) for mask in hard_masks.values())
    requested_evidence_level = scenario.get(
        "requested_early_freeze_evidence_level", "none"
    )
    requires_connected_microcrack = (
        requested_evidence_level == "definite"
        or "crack" in scenario.get("damage_types", [])
    )
    connected_microcrack = evaluate_connected_microcrack(
        damage_masks["crack"], config["damage"]["evidence_policy"]
    )
    rules = [
        {
            "rule_id": "damage_expected_nonempty",
            "observed": bool(union.any()),
            "required": expected_damage,
            "passed": (not expected_damage) or bool(union.any()),
        },
        {
            "rule_id": "hard_negative_expected_nonempty",
            "observed": hard_nonzero,
            "required": expected_hard,
            "passed": (not expected_hard) or hard_nonzero,
        },
        {
            "rule_id": "definite_early_freeze_requires_connected_microcrack",
            "required": requires_connected_microcrack,
            "requested_early_freeze_evidence_level": requested_evidence_level,
            "connected_microcrack_evidence": connected_microcrack,
            "passed": (not requires_connected_microcrack)
            or bool(connected_microcrack["passed"]),
        },
        {
            "rule_id": "damage_surface_containment",
            "observed": round(containment, 6),
            "minimum": float(constraints["minimum_surface_containment_ratio"]),
            "passed": containment
            >= float(constraints["minimum_surface_containment_ratio"]),
        },
        {
            "rule_id": "damage_union_area",
            "observed": round(union_area, 6),
            "minimum": float(
                constraints["minimum_realized_damage_area_fraction"]
            ),
            "maximum": float(constraints["max_union_area_fraction"]),
            "passed": (not expected_damage)
            or (
                union_area
                >= float(constraints["minimum_realized_damage_area_fraction"])
                and union_area <= float(constraints["max_union_area_fraction"])
            ),
        },
        {
            "rule_id": "damage_pairwise_overlap",
            "observed": round(maximum_overlap, 6),
            "maximum": float(constraints["max_pairwise_overlap_ratio"]),
            "passed": maximum_overlap
            <= float(constraints["max_pairwise_overlap_ratio"]),
        },
        {
            "rule_id": "requested_realized_area",
            "observed_max_relative_error": round(maximum_area_error, 6),
            "maximum": float(constraints["maximum_requested_area_relative_error"]),
            "passed": (not expected_damage)
            or maximum_area_error
            <= float(constraints["maximum_requested_area_relative_error"]),
        },
    ]
    return all(rule["passed"] for rule in rules), [
        {"attempt": attempt, **rule} for rule in rules
    ]


def apply_morphology(
    image: Image.Image,
    surface_mask: np.ndarray,
    source_uid: str,
    scenario: dict[str, Any],
    config: dict[str, Any],
) -> MorphologyResult:
    """Render exact injected masks; source morphology outside them remains unknown."""
    source = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    surface = _surface_bool(surface_mask)
    zero_damage = {
        damage_type: np.zeros(surface.shape, dtype=np.uint8)
        for damage_type in DAMAGE_TYPES
    }
    zero_hard = {
        hard_type: np.zeros(surface.shape, dtype=np.uint8)
        for hard_type in HARD_NEGATIVE_TYPES
    }
    if scenario["sample_role"] == "observation_only":
        seed = _seed_int(
            scenario["morphology_scenario_id"], source_uid, "morphology-spatial", 0
        )
        return MorphologyResult(
            image=image.copy(),
            hard_negative_reference=image.copy(),
            damage_masks=zero_damage,
            hard_negative_masks=zero_hard,
            damage_instances=[],
            hard_negative_instances=[],
            constraint_trace=[],
            constraint_status="pass",
            generation_attempt_count=1,
            sample_seed=seed,
        )

    all_constraint_trace: list[dict[str, Any]] = []
    last: MorphologyResult | None = None
    max_attempts = int(config["constraints"]["max_attempts"])
    for attempt in range(max_attempts):
        damage_sample_seed = _seed_int(
            scenario["damage_scenario_id"],
            source_uid,
            "damage-spatial",
            attempt,
        )
        hard_sample_seed = _seed_int(
            scenario["hard_negative_scenario_id"],
            source_uid,
            "hard-negative-spatial",
            attempt,
        )
        damage_generator = np.random.default_rng(damage_sample_seed)
        hard_generator = np.random.default_rng(hard_sample_seed)
        array = source.copy()
        hard_masks = {name: value.copy() for name, value in zero_hard.items()}
        hard_instances: list[dict[str, Any]] = []
        for hard_type in scenario["hard_negative_types"]:
            parameters = scenario["hard_negative_parameters"][hard_type]
            type_config = config["hard_negatives"]["types"][hard_type]
            if hard_type == "rough_finish":
                array, mask, realized = _render_rough_finish(
                    array, surface, hard_generator, parameters, type_config
                )
            elif hard_type == "contamination":
                array, mask, realized = _render_contamination(
                    array, surface, hard_generator, parameters, type_config
                )
            else:
                raise ValueError(f"Unsupported hard-negative type: {hard_type}")
            hard_masks[hard_type] = mask
            hard_instances.append(
                {
                    "instance_uid": stable_id(
                        "hardinst", scenario["hard_negative_scenario_id"], source_uid, hard_type
                    ),
                    "type": hard_type,
                    "origin": "procedural_parametric",
                    "generator_version": GENERATOR_VERSION,
                    "instance_seed": hard_sample_seed,
                    "requested_parameters": parameters,
                    "realized_metrics": {
                        **realized,
                        "area_fraction_surface": round(
                            _realized_area(mask, surface), 6
                        ),
                    },
                }
            )
        hard_reference = Image.fromarray(
            np.uint8(np.clip(array, 0.0, 1.0) * 255.0), mode="RGB"
        )

        damage_masks = {name: value.copy() for name, value in zero_damage.items()}
        damage_instances: list[dict[str, Any]] = []
        for damage_type in scenario["damage_types"]:
            parameters = scenario["damage_parameters"][damage_type]
            type_config = config["damage"]["types"][damage_type]
            array, mask, realized = _render_damage_type(
                array,
                surface,
                damage_generator,
                damage_type,
                parameters,
                type_config,
            )
            damage_masks[damage_type] = mask
            damage_instances.append(
                {
                    "instance_uid": stable_id(
                        "damageinst", scenario["damage_scenario_id"], source_uid, damage_type
                    ),
                    "asset_uid": stable_id(
                        "asset",
                        scenario["damage_scenario_id"],
                        damage_type,
                        scenario["damage_parameters"][damage_type],
                    ),
                    "damage_type": damage_type,
                    "asset_origin": "procedural_parametric",
                    "asset_review_status": scenario["damage_recipe_review_status"],
                    "generator_version": GENERATOR_VERSION,
                    "instance_seed": damage_sample_seed,
                    "severity": {
                        "score_0_1": parameters["intensity_control_0_1"],
                        "basis": "normalized_generator_parameters_v1",
                    },
                    "requested_parameters": parameters,
                    "realized_metrics": {
                        **realized,
                        "area_fraction_surface": round(
                            _realized_area(mask, surface), 6
                        ),
                    },
                }
            )

        passed, attempt_trace = _constraint_evaluation(
            damage_masks,
            hard_masks,
            surface,
            scenario,
            config,
            attempt,
        )
        all_constraint_trace.extend(attempt_trace)
        last = MorphologyResult(
            image=Image.fromarray(
                np.uint8(np.clip(array, 0.0, 1.0) * 255.0), mode="RGB"
            ),
            hard_negative_reference=hard_reference,
            damage_masks=damage_masks,
            hard_negative_masks=hard_masks,
            damage_instances=damage_instances,
            hard_negative_instances=hard_instances,
            constraint_trace=list(all_constraint_trace),
            constraint_status="pass" if passed else "review",
            generation_attempt_count=attempt + 1,
            sample_seed=(
                damage_sample_seed
                if scenario["damage_types"]
                else hard_sample_seed
            ),
        )
        if passed:
            return last
    assert last is not None
    return last
