from __future__ import annotations

import io
import math
import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .config import DAMAGE_TYPES
from .morphology import MorphologyResult, apply_morphology
from .utils import stable_hash, stable_id


RESAMPLING = Image.Resampling
OBSERVATION_GENERATOR_VERSION = "observation_randomization_v2"


@dataclass
class RandomizedImage:
    image: Image.Image
    base_geometry_reference: Image.Image
    hard_negative_reference: Image.Image
    geometry_reference: Image.Image
    scenario: dict[str, Any]
    morphology_scenario: dict[str, Any] | None
    transform_trace: list[dict[str, Any]]
    visible_surface_ratio: float
    valid_surface_mask: np.ndarray
    damage_masks: dict[str, np.ndarray]
    hard_negative_masks: dict[str, np.ndarray]
    procedural_hard_negative_masks: dict[str, np.ndarray]
    observation_confounder_masks: dict[str, np.ndarray]
    occlusion_mask: np.ndarray
    damage_instances: list[dict[str, Any]]
    hard_negative_instances: list[dict[str, Any]]
    constraint_trace: list[dict[str, Any]]
    constraint_status: str
    generation_attempt_count: int


def _seed_int(*parts: Any) -> int:
    return int(stable_hash(*parts)[:16], 16)


def _rng(*parts: Any) -> np.random.Generator:
    return np.random.default_rng(_seed_int(*parts))


def _stratified_profile(
    scenario_index: int, profiles: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Weighted fair scheduling avoids random profile clumps in small banks."""
    names = list(profiles)
    weights = np.asarray([float(profiles[name].get("weight", 0)) for name in names], dtype=float)
    weights /= weights.sum()
    assigned = np.zeros(len(names), dtype=int)
    selected = 0
    for position in range(scenario_index + 1):
        deficit = weights * (position + 1) - assigned
        selected = max(range(len(names)), key=lambda index: (deficit[index], weights[index], -index))
        assigned[selected] += 1
    name = names[selected]
    return name, profiles[name]


def _probability(generator: np.random.Generator, value: float, severity: float) -> bool:
    adjusted = min(1.0, max(0.0, value * (0.65 + 0.50 * severity)))
    return bool(generator.random() < adjusted)


def _uniform_up_to(
    generator: np.random.Generator,
    maximum: float,
    severity: float,
    floor: float = 0.0,
) -> float:
    upper = max(0.0, float(maximum) * float(severity))
    lower = min(max(0.0, float(floor)), upper)
    if upper <= lower:
        return upper
    return float(generator.uniform(lower, upper))


def build_scenario(
    scenario_index: int,
    view_type: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build a label-independent scenario reused for every source in a view."""
    master_seed = int(config["run"]["seed"])
    observation_hash = config.get(
        "_observation_config_sha256",
        config.get("_config_sha256", "unversioned_config"),
    )
    substrate_hash = config.get("_substrate_config_sha256", "unversioned_substrate")
    generator = _rng(
        master_seed,
        observation_hash,
        OBSERVATION_GENERATOR_VERSION,
        "observation-scenario",
        view_type,
        scenario_index,
    )
    substrate_generator = _rng(
        master_seed,
        substrate_hash,
        "legacy-substrate-scenario",
        view_type,
        scenario_index,
    )
    synthesis = config["synthesis"]
    profile_name, profile = _stratified_profile(scenario_index, synthesis["profiles"])
    severity_low, severity_high = map(float, profile["severity_range"])
    severity = float(generator.uniform(severity_low, severity_high))
    probabilities = synthesis["probabilities"]
    limits = synthesis["limits"]
    quality_min, quality_max = map(int, synthesis["jpeg_quality_range"])

    is_x = str(view_type).upper() == "X"
    rotation_limit = float(limits["x_rotation_deg"] if is_x else limits["y_rotation_deg"])
    if is_x:
        rotation = float(generator.uniform(-rotation_limit, rotation_limit))
    else:
        rotation = float(generator.uniform(-rotation_limit * severity, rotation_limit * severity))

    crop_min = float(limits["minimum_crop_area"])
    crop_floor = 1.0 - (1.0 - crop_min) * severity
    crop_area = float(generator.uniform(crop_floor, 1.0))
    perspective_strength = float(limits["perspective_fraction"]) * severity
    perspective_offsets = (
        generator.uniform(-perspective_strength, perspective_strength, size=(4, 2)).round(6).tolist()
        if _probability(generator, float(probabilities["perspective"]), severity)
        else [[0.0, 0.0]] * 4
    )
    composition = synthesis.get("composition", {})
    patch_probability = float(
        composition.get(
            "x_surface_patch_probability" if is_x else "y_surface_patch_probability",
            0.0,
        )
    )
    patch_low, patch_high = map(float, composition.get("patch_scale_range", [0.5, 0.8]))

    exposure_limit = float(limits["exposure_ev"]) * severity
    gamma_min = float(limits["gamma_min"])
    gamma_max = float(limits["gamma_max"])
    gamma_low = 1.0 - (1.0 - gamma_min) * severity
    gamma_high = 1.0 + (gamma_max - 1.0) * severity
    warm = float(generator.uniform(-0.24, 0.24) * severity)
    tint = float(generator.uniform(-0.10, 0.10) * severity)

    illumination_applied = _probability(
        generator, float(probabilities["spatial_illumination"]), severity
    )
    illumination_min = 1.0 - (1.0 - float(limits["illumination_gain_min"])) * severity
    illumination_max = 1.0 + (float(limits["illumination_gain_max"]) - 1.0) * severity

    def applied(name: str) -> bool:
        return _probability(generator, float(probabilities[name]), severity)

    jpeg_quality = int(round(quality_max - (quality_max - quality_min) * severity * generator.random()))
    jpeg_quality = max(quality_min, min(quality_max, jpeg_quality))
    observation_scenario_id = stable_id(
        "observation",
        OBSERVATION_GENERATOR_VERSION,
        master_seed,
        observation_hash,
        view_type,
        scenario_index,
    )
    observation_seed = _seed_int(
        master_seed,
        observation_hash,
        OBSERVATION_GENERATOR_VERSION,
        "observation-scenario",
        view_type,
        scenario_index,
    )
    scenario = {
        "scenario_id": observation_scenario_id,
        "observation_scenario_id": observation_scenario_id,
        "observation_config_sha256": observation_hash,
        "observation_generator_version": OBSERVATION_GENERATOR_VERSION,
        "scenario_seed": observation_seed,
        "observation_seed": observation_seed,
        "legacy_scenario_id": stable_id(
            "scenario",
            observation_scenario_id,
            substrate_hash,
            view_type,
            scenario_index,
        ),
        "scenario_index": scenario_index,
        "view_policy": str(view_type).upper(),
        "profile": profile_name,
        "severity": round(severity, 6),
        "geometry": {
            "surface_patch": bool(substrate_generator.random() < patch_probability),
            "surface_patch_scale": round(
                float(substrate_generator.uniform(patch_low, patch_high)), 6
            ),
            "minimum_roi_coverage": float(composition.get("minimum_roi_coverage", 0.92)),
            "rotation_deg": round(rotation, 6),
            "horizontal_flip": bool(generator.random() < 0.5),
            "vertical_flip": bool(is_x and generator.random() < 0.25),
            "crop_area_fraction": round(crop_area, 6),
            "crop_center": generator.uniform(0.42, 0.58, size=2).round(6).tolist(),
            "crop_aspect_log": round(float(generator.uniform(-0.16, 0.16) * severity), 6),
            "perspective_offsets": perspective_offsets,
        },
        "photometric": {
            "exposure_ev": round(float(generator.uniform(-exposure_limit, exposure_limit)), 6),
            "gamma": round(float(generator.uniform(gamma_low, gamma_high)), 6),
            "contrast": round(float(generator.uniform(1.0 - 0.35 * severity, 1.0 + 0.35 * severity)), 6),
            "white_balance_rgb": [
                round(1.0 + warm, 6),
                round(1.0 + tint, 6),
                round(1.0 - warm, 6),
            ],
            "spatial_illumination": illumination_applied,
            "illumination_gain_range": [round(illumination_min, 6), round(illumination_max, 6)],
            "shadow": applied("shadow"),
            "shadow_opacity": round(
                _uniform_up_to(generator, float(limits["shadow_opacity"]), severity, floor=0.03), 6
            ),
            "vignette": applied("vignette"),
            "vignette_corner_gain": round(
                float(generator.uniform(1.0 - (1.0 - float(limits["vignette_corner_gain"])) * severity, 1.0)),
                6,
            ),
        },
        "environment": {
            "wetness": applied("wetness"),
            "wet_area_fraction": round(
                _uniform_up_to(generator, float(limits["wet_area_fraction"]), severity, floor=0.02), 6
            ),
            "dust": applied("dust"),
            "dust_area_fraction": round(
                _uniform_up_to(generator, float(limits["dust_area_fraction"]), severity, floor=0.01), 6
            ),
            "occlusion": applied("occlusion"),
            "occlusion_area_fraction": round(
                _uniform_up_to(generator, float(limits["occlusion_area_fraction"]), severity, floor=0.01), 6
            ),
        },
        "camera": {
            "defocus": applied("defocus"),
            "defocus_radius_at_1024": round(
                _uniform_up_to(generator, float(limits["blur_radius_at_1024"]), severity, floor=0.05), 6
            ),
            "motion_blur": applied("motion_blur"),
            "motion_length_at_1024": int(
                max(1, round(_uniform_up_to(generator, float(limits["motion_length_at_1024"]), severity, floor=1.0)))
            ),
            "motion_angle_deg": round(float(generator.uniform(0, 180)), 6),
            "downsample": applied("downsample"),
            "downsample_scale": round(float(generator.uniform(1.0 - (1.0 - float(limits["minimum_downsample_scale"])) * severity, 1.0)), 6),
            "sensor_noise": applied("sensor_noise"),
            "noise_sigma_255": round(
                _uniform_up_to(generator, float(limits["noise_sigma_255"]), severity, floor=0.1), 6
            ),
            "chromatic_shift": applied("chromatic_shift"),
            "chromatic_shift_at_1024": round(
                _uniform_up_to(generator, float(limits["chromatic_shift_at_1024"]), severity, floor=0.1), 6
            ),
            "sharpening": applied("sharpening"),
            "sharpen_percent": int(round(generator.uniform(40, 180) * severity)),
            "jpeg_quality": jpeg_quality,
        },
    }
    return scenario


def _resize_bounds(image: Image.Image, minimum: int, maximum: int) -> Image.Image:
    width, height = image.size
    long_side = max(width, height)
    target = long_side
    if long_side > maximum:
        target = maximum
    elif long_side < minimum:
        target = minimum
    if target == long_side:
        return image
    scale = target / long_side
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, RESAMPLING.LANCZOS)


def load_source_image(path: str | bytes | Any, config: dict[str, Any]) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode == "RGBA":
            background = Image.new("RGBA", image.size, (127, 127, 127, 255))
            image = Image.alpha_composite(background, image).convert("RGB")
        else:
            image = image.convert("RGB")
        image.load()
    return _resize_bounds(
        image,
        int(config["synthesis"]["min_long_side"]),
        int(config["synthesis"]["max_long_side"]),
    )


def _border_color(image: Image.Image) -> tuple[int, int, int]:
    array = np.asarray(image.convert("RGB"))
    border = np.concatenate(
        [array[0], array[-1], array[:, 0], array[:, -1]],
        axis=0,
    )
    return tuple(int(value) for value in np.median(border, axis=0))


def _rotate(
    image: Image.Image,
    angle: float,
    fillcolor: tuple[int, int, int] | None = None,
) -> Image.Image:
    if abs(angle) < 1e-9:
        return image
    return image.rotate(
        angle,
        resample=RESAMPLING.BICUBIC,
        expand=False,
        fillcolor=_border_color(image) if fillcolor is None else fillcolor,
    )


def _texture_rotate(image: Image.Image, angle: float) -> Image.Image:
    if abs(angle) < 1e-9:
        return image
    array = np.asarray(image)
    height, width = array.shape[:2]
    pad_y = max(4, height // 2)
    pad_x = max(4, width // 2)
    padded = np.pad(array, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    rotated = Image.fromarray(padded).rotate(angle, resample=RESAMPLING.BICUBIC, expand=False)
    left = (rotated.width - width) // 2
    top = (rotated.height - height) // 2
    return rotated.crop((left, top, left + width, top + height))


def _perspective_coefficients(
    output_points: list[tuple[float, float]], input_points: list[tuple[float, float]]
) -> list[float]:
    matrix = []
    target = []
    for (x, y), (u, v) in zip(output_points, input_points):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        target.extend([u, v])
    coefficients, *_ = np.linalg.lstsq(np.asarray(matrix), np.asarray(target), rcond=None)
    return coefficients.tolist()


def _perspective(
    image: Image.Image,
    offsets: list[list[float]],
    fillcolor: tuple[int, int, int] | None = None,
) -> Image.Image:
    if not any(abs(value) > 1e-12 for pair in offsets for value in pair):
        return image
    width, height = image.size
    source = [(0.0, 0.0), (width - 1.0, 0.0), (width - 1.0, height - 1.0), (0.0, height - 1.0)]
    destination = [
        (source[index][0] + offsets[index][0] * width, source[index][1] + offsets[index][1] * height)
        for index in range(4)
    ]
    coefficients = _perspective_coefficients(destination, source)
    return image.transform(
        image.size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=RESAMPLING.BICUBIC,
        fillcolor=_border_color(image) if fillcolor is None else fillcolor,
    )


def _crop_and_restore(image: Image.Image, geometry: dict[str, Any]) -> Image.Image:
    area = float(geometry["crop_area_fraction"])
    if area >= 0.999999:
        return image
    width, height = image.size
    aspect_factor = math.exp(float(geometry["crop_aspect_log"]))
    crop_width = min(width, max(2, round(width * math.sqrt(area * aspect_factor))))
    crop_height = min(height, max(2, round(height * math.sqrt(area / aspect_factor))))
    center_x = float(geometry["crop_center"][0]) * width
    center_y = float(geometry["crop_center"][1]) * height
    left = int(round(np.clip(center_x - crop_width / 2, 0, width - crop_width)))
    top = int(round(np.clip(center_y - crop_height / 2, 0, height - crop_height)))
    crop = image.crop((left, top, left + crop_width, top + crop_height))
    return crop.resize((width, height), RESAMPLING.LANCZOS)


def _surface_mask(image: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = array.shape[:2]
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]], axis=0)
    border_color = np.median(border, axis=0)
    color_distance = np.sqrt(np.mean((array - border_color[None, None, :]) ** 2, axis=2))
    gray = np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2)
    border_gray = float(np.sum(border_color * np.asarray([0.2126, 0.7152, 0.0722])))
    raw = np.logical_or(color_distance > 0.075, gray < border_gray - 0.075)
    reduced_size = (min(320, width), min(320, height))
    reduced = Image.fromarray(np.uint8(raw) * 255, mode="L").resize(
        reduced_size, RESAMPLING.NEAREST
    )
    reduced = reduced.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.MaxFilter(5))
    mask_image = reduced.resize((width, height), RESAMPLING.BILINEAR)
    mask = np.asarray(mask_image, dtype=np.float32) / 255.0
    hard = mask >= 0.5
    if float(hard.mean()) < 0.10:
        return np.ones((height, width), dtype=np.float32), None
    ys, xs = np.where(hard)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return mask, bbox


def estimate_surface_mask(
    image: Image.Image,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Public cache boundary for source-major workers."""
    return _surface_mask(image)


def _surface_patch(
    image: Image.Image,
    geometry: dict[str, Any],
    generator: np.random.Generator,
    cached_surface: tuple[np.ndarray, tuple[int, int, int, int] | None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    if not geometry.get("surface_patch"):
        return image, {"name": "surface_roi_patch", "applied": False}
    mask, bbox = cached_surface if cached_surface is not None else _surface_mask(image)
    width, height = image.size
    if bbox is None:
        bbox = (0, 0, width, height)
    left_bound, top_bound, right_bound, bottom_bound = bbox
    bbox_width = max(2, right_bound - left_bound)
    bbox_height = max(2, bottom_bound - top_bound)
    scale = float(geometry["surface_patch_scale"])
    source_aspect = width / max(height, 1)
    crop_width = max(2, round(bbox_width * scale))
    crop_height = max(2, round(crop_width / max(source_aspect, 1e-6)))
    if crop_height > bbox_height:
        crop_height = max(2, round(bbox_height * scale))
        crop_width = max(2, round(crop_height * source_aspect))
    crop_width = min(crop_width, bbox_width)
    crop_height = min(crop_height, bbox_height)
    minimum_coverage = float(geometry.get("minimum_roi_coverage", 0.92))
    best: tuple[float, tuple[int, int, int, int]] | None = None
    max_left = max(left_bound, right_bound - crop_width)
    max_top = max(top_bound, bottom_bound - crop_height)
    for _ in range(32):
        left = (
            int(generator.integers(left_bound, max_left + 1))
            if max_left > left_bound
            else left_bound
        )
        top = (
            int(generator.integers(top_bound, max_top + 1))
            if max_top > top_bound
            else top_bound
        )
        box = (left, top, left + crop_width, top + crop_height)
        coverage = float(mask[top : top + crop_height, left : left + crop_width].mean())
        if best is None or coverage > best[0]:
            best = (coverage, box)
        if coverage >= minimum_coverage:
            break
    assert best is not None
    coverage, box = best
    patch = image.crop(box).resize((width, height), RESAMPLING.LANCZOS)
    source_area = (crop_width * crop_height) / max(width * height, 1)
    return patch, {
        "name": "surface_roi_patch",
        "applied": True,
        "roi_bbox_normalized": [
            round(left_bound / width, 6),
            round(top_bound / height, 6),
            round(right_bound / width, 6),
            round(bottom_bound / height, 6),
        ],
        "crop_box_normalized": [
            round(box[0] / width, 6),
            round(box[1] / height, 6),
            round(box[2] / width, 6),
            round(box[3] / height, 6),
        ],
        "roi_coverage": round(coverage, 6),
        "source_area_fraction": round(source_area, 6),
    }


def _geometry(
    image: Image.Image,
    scenario: dict[str, Any],
    generator: np.random.Generator,
    cached_surface: tuple[np.ndarray, tuple[int, int, int, int] | None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    geometry = scenario["geometry"]
    result, patch_trace = _surface_patch(
        image, geometry, generator, cached_surface=cached_surface
    )
    if patch_trace["applied"]:
        result = _texture_rotate(result, float(geometry["rotation_deg"]))
    else:
        result = _rotate(result, float(geometry["rotation_deg"]))
    result = _perspective(result, geometry["perspective_offsets"])
    result = _crop_and_restore(result, geometry)
    if geometry["horizontal_flip"]:
        result = ImageOps.mirror(result)
    if geometry["vertical_flip"]:
        result = ImageOps.flip(result)
    return result, patch_trace


def _rotate_mask(image: Image.Image, angle: float, texture_patch: bool) -> Image.Image:
    if abs(angle) < 1e-9:
        return image
    if texture_patch:
        array = np.asarray(image.convert("L"))
        height, width = array.shape
        pad_y = max(4, height // 2)
        pad_x = max(4, width // 2)
        padded = np.pad(array, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")
        rotated = Image.fromarray(padded, mode="L").rotate(
            angle, resample=RESAMPLING.NEAREST, expand=False, fillcolor=0
        )
        left = (rotated.width - width) // 2
        top = (rotated.height - height) // 2
        return rotated.crop((left, top, left + width, top + height))
    return image.rotate(
        angle,
        resample=RESAMPLING.NEAREST,
        expand=False,
        fillcolor=0,
    )


def _perspective_mask(image: Image.Image, offsets: list[list[float]]) -> Image.Image:
    if not any(abs(value) > 1e-12 for pair in offsets for value in pair):
        return image
    width, height = image.size
    source = [
        (0.0, 0.0),
        (width - 1.0, 0.0),
        (width - 1.0, height - 1.0),
        (0.0, height - 1.0),
    ]
    destination = [
        (
            source[index][0] + offsets[index][0] * width,
            source[index][1] + offsets[index][1] * height,
        )
        for index in range(4)
    ]
    coefficients = _perspective_coefficients(destination, source)
    return image.transform(
        image.size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=RESAMPLING.NEAREST,
        fillcolor=0,
    )


def _crop_and_restore_mask(image: Image.Image, geometry: dict[str, Any]) -> Image.Image:
    area = float(geometry["crop_area_fraction"])
    if area >= 0.999999:
        return image
    width, height = image.size
    aspect_factor = math.exp(float(geometry["crop_aspect_log"]))
    crop_width = min(width, max(2, round(width * math.sqrt(area * aspect_factor))))
    crop_height = min(height, max(2, round(height * math.sqrt(area / aspect_factor))))
    center_x = float(geometry["crop_center"][0]) * width
    center_y = float(geometry["crop_center"][1]) * height
    left = int(round(np.clip(center_x - crop_width / 2, 0, width - crop_width)))
    top = int(round(np.clip(center_y - crop_height / 2, 0, height - crop_height)))
    return image.crop((left, top, left + crop_width, top + crop_height)).resize(
        (width, height), RESAMPLING.NEAREST
    )


def _post_patch_geometry(
    image: Image.Image,
    geometry: dict[str, Any],
    *,
    texture_patch: bool,
    is_mask: bool = False,
    fillcolor: tuple[int, int, int] | None = None,
) -> Image.Image:
    if is_mask:
        result = _rotate_mask(image.convert("L"), float(geometry["rotation_deg"]), texture_patch)
        result = _perspective_mask(result, geometry["perspective_offsets"])
        result = _crop_and_restore_mask(result, geometry)
    else:
        result = (
            _texture_rotate(image, float(geometry["rotation_deg"]))
            if texture_patch
            else _rotate(
                image,
                float(geometry["rotation_deg"]),
                fillcolor=fillcolor,
            )
        )
        result = _perspective(
            result,
            geometry["perspective_offsets"],
            fillcolor=fillcolor,
        )
        result = _crop_and_restore(result, geometry)
    if geometry["horizontal_flip"]:
        result = ImageOps.mirror(result)
    if geometry["vertical_flip"]:
        result = ImageOps.flip(result)
    return result


def _transform_mask(
    mask: np.ndarray,
    geometry: dict[str, Any],
    *,
    texture_patch: bool,
) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.asarray(mask) > 0) * 255, mode="L")
    transformed = _post_patch_geometry(
        image, geometry, texture_patch=texture_patch, is_mask=True
    )
    return (np.asarray(transformed, dtype=np.uint8) > 0).astype(np.uint8)


def _low_frequency_field(
    height: int,
    width: int,
    generator: np.random.Generator,
    grid: int = 5,
) -> np.ndarray:
    small = generator.normal(0.0, 1.0, size=(grid, grid)).astype(np.float32)
    low = float(small.min())
    high = float(small.max())
    if high > low:
        small = (small - low) / (high - low)
    field = Image.fromarray(np.uint8(np.clip(small * 255.0, 0, 255)), mode="L").resize(
        (width, height), RESAMPLING.BICUBIC
    )
    return np.asarray(field, dtype=np.float32) / 255.0


def _coverage_mask(
    height: int,
    width: int,
    area_fraction: float,
    generator: np.random.Generator,
    softness: float = 0.16,
) -> np.ndarray:
    field = _low_frequency_field(height, width, generator, grid=int(generator.integers(3, 7)))
    threshold = float(np.quantile(field, max(0.0, min(1.0, 1.0 - area_fraction))))
    return np.clip((field - threshold) / max(softness, 1e-4) + 0.5, 0.0, 1.0)


def _apply_wetness(
    array: np.ndarray,
    area_fraction: float,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = array.shape[:2]
    mask = _coverage_mask(height, width, area_fraction, generator, softness=0.12)
    gray = np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2, keepdims=True)
    saturated = gray + (array - gray) * 1.12
    darkened = saturated * float(generator.uniform(0.68, 0.92))
    specular_field = _low_frequency_field(height, width, generator, grid=7)
    specular = np.clip((specular_field - 0.82) * 5.5, 0.0, 1.0)[..., None]
    wet = np.clip(darkened + specular * 0.28, 0.0, 1.0)
    result = array * (1.0 - mask[..., None]) + wet * mask[..., None]
    return result, mask


def _apply_dust(
    array: np.ndarray,
    area_fraction: float,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = array.shape[:2]
    mask = _coverage_mask(height, width, area_fraction, generator, softness=0.20)
    dust_color = np.asarray(
        [generator.uniform(0.46, 0.70), generator.uniform(0.39, 0.61), generator.uniform(0.28, 0.50)],
        dtype=np.float32,
    )
    opacity = float(generator.uniform(0.08, 0.34))
    alpha = mask[..., None] * opacity
    result = array * (1.0 - alpha) + dust_color * alpha
    return result, alpha[..., 0]


def _ellipse_mask(
    height: int,
    width: int,
    generator: np.random.Generator,
    target_area: float,
    softness: float,
) -> np.ndarray:
    center_x, center_y = generator.uniform(-0.1, 1.1, size=2)
    aspect = float(generator.uniform(0.35, 2.8))
    radius_x = math.sqrt(max(target_area, 1e-4) * aspect / math.pi)
    radius_y = math.sqrt(max(target_area, 1e-4) / aspect / math.pi)
    radius_x = float(np.clip(radius_x, 0.05, 0.85))
    radius_y = float(np.clip(radius_y, 0.05, 0.85))
    angle = float(generator.uniform(0, math.pi))
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / max(width - 1, 1) - center_x
    y = yy / max(height - 1, 1) - center_y
    rotated_x = math.cos(angle) * x + math.sin(angle) * y
    rotated_y = -math.sin(angle) * x + math.cos(angle) * y
    distance = np.sqrt((rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2)
    return np.clip((1.0 + softness - distance) / max(softness, 1e-4), 0.0, 1.0).astype(np.float32)


def _boundary_occlusion_mask(
    height: int,
    width: int,
    generator: np.random.Generator,
    target_area: float,
) -> np.ndarray:
    side = int(generator.integers(0, 4))
    span = float(generator.uniform(0.35, 0.80))
    depth = float(np.clip(target_area / max(span, 1e-3), 0.015, 0.30))
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    if side in (0, 1):
        span_px = max(1, round(span * height))
        top = int(generator.integers(0, max(1, height - span_px + 1)))
        depth_px = max(1, round(depth * width))
        if side == 0:
            points = [(0, top), (depth_px, top + round(0.08 * span_px)), (depth_px, top + span_px), (0, top + span_px)]
        else:
            points = [(width, top), (width - depth_px, top + round(0.08 * span_px)), (width - depth_px, top + span_px), (width, top + span_px)]
    else:
        span_px = max(1, round(span * width))
        left = int(generator.integers(0, max(1, width - span_px + 1)))
        depth_px = max(1, round(depth * height))
        if side == 2:
            points = [(left, 0), (left + round(0.08 * span_px), depth_px), (left + span_px, depth_px), (left + span_px, 0)]
        else:
            points = [(left, height), (left + round(0.08 * span_px), height - depth_px), (left + span_px, height - depth_px), (left + span_px, height)]
    draw.polygon(points, fill=255)
    blur_radius = max(1.0, min(width, height) * 0.018)
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(blur_radius)), dtype=np.float32) / 255.0


def _photometric_environment(
    image: Image.Image,
    scenario: dict[str, Any],
    generator: np.random.Generator,
) -> tuple[Image.Image, float, list[dict[str, Any]], dict[str, np.ndarray]]:
    array = np.asarray(image, dtype=np.float32) / 255.0
    height, width = array.shape[:2]
    trace: list[dict[str, Any]] = []
    environment = scenario["environment"]
    environment_masks = {
        "wetness": np.zeros((height, width), dtype=np.uint8),
        "contamination": np.zeros((height, width), dtype=np.uint8),
        "occlusion": np.zeros((height, width), dtype=np.uint8),
    }

    if environment["wetness"]:
        array, wet_mask = _apply_wetness(
            array, float(environment["wet_area_fraction"]), generator
        )
        environment_masks["wetness"] = (wet_mask > 0.05).astype(np.uint8)
        trace.append(
            {
                "name": "wetness",
                "applied": True,
                "coverage": round(float(np.mean(wet_mask)), 6),
            }
        )
    else:
        trace.append({"name": "wetness", "applied": False})
    if environment["dust"]:
        array, dust_alpha = _apply_dust(
            array, float(environment["dust_area_fraction"]), generator
        )
        environment_masks["contamination"] = (dust_alpha > 0.01).astype(np.uint8)
        trace.append(
            {
                "name": "dust",
                "applied": True,
                "opacity_coverage": round(float(np.mean(dust_alpha)), 6),
            }
        )
    else:
        trace.append({"name": "dust", "applied": False})

    visible_surface = 1.0
    if environment["occlusion"]:
        target = float(environment["occlusion_area_fraction"])
        mask = _boundary_occlusion_mask(height, width, generator, target)
        gray = np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2)
        dark_reference = float(np.quantile(gray, 0.12))
        color = np.asarray([dark_reference * 0.95, dark_reference, dark_reference * 1.02])
        opacity = float(generator.uniform(0.72, 0.96))
        alpha = mask[..., None] * opacity
        array = array * (1.0 - alpha) + color * alpha
        realized = float(np.mean(mask > 0.5))
        environment_masks["occlusion"] = (mask > 0.5).astype(np.uint8)
        visible_surface = max(0.0, 1.0 - realized)
        trace.append(
            {"name": "foreground_occlusion", "applied": True, "area_fraction": round(realized, 6), "opacity": round(opacity, 6)}
        )
    else:
        trace.append({"name": "foreground_occlusion", "applied": False})

    photometric = scenario["photometric"]
    if photometric["spatial_illumination"]:
        field = _low_frequency_field(height, width, generator, grid=5)
        low, high = map(float, photometric["illumination_gain_range"])
        gain = low + field * (high - low)
        array *= gain[..., None]
        trace.append(
            {
                "name": "spatial_illumination",
                "applied": True,
                "realized_gain_min": round(float(gain.min()), 6),
                "realized_gain_max": round(float(gain.max()), 6),
            }
        )
    else:
        trace.append({"name": "spatial_illumination", "applied": False})
    if photometric["shadow"]:
        mask = _ellipse_mask(height, width, generator, float(generator.uniform(0.15, 0.70)), 0.55)
        opacity = float(photometric["shadow_opacity"])
        array *= 1.0 - mask[..., None] * opacity
        trace.append(
            {"name": "soft_shadow", "applied": True, "opacity": opacity, "coverage": round(float(mask.mean()), 6)}
        )
    else:
        trace.append({"name": "soft_shadow", "applied": False})

    exposure = float(photometric["exposure_ev"])
    gamma = float(photometric["gamma"])
    contrast = float(photometric["contrast"])
    white_balance = np.asarray(photometric["white_balance_rgb"], dtype=np.float32)
    array = np.clip(array * (2.0**exposure), 0.0, 1.0)
    array = np.power(np.clip(array, 0.0, 1.0), gamma)
    array *= white_balance[None, None, :]
    array = (array - 0.5) * contrast + 0.5
    trace.append(
        {
            "name": "camera_tone",
            "applied": True,
            "exposure_ev": exposure,
            "gamma": gamma,
            "contrast": contrast,
            "white_balance_rgb": photometric["white_balance_rgb"],
        }
    )
    if photometric["vignette"]:
        yy, xx = np.mgrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
        radial = np.clip(np.sqrt(xx * xx + yy * yy) / math.sqrt(2.0), 0.0, 1.0)
        corner_gain = float(photometric["vignette_corner_gain"])
        vignette = 1.0 - (1.0 - corner_gain) * radial**2
        array *= vignette[..., None]
        trace.append({"name": "vignette", "applied": True, "corner_gain": corner_gain})
    else:
        trace.append({"name": "vignette", "applied": False})

    output = Image.fromarray(np.uint8(np.clip(array, 0.0, 1.0) * 255.0), mode="RGB")
    return output, visible_surface, trace, environment_masks


def _motion_blur(image: Image.Image, length: int, angle_deg: float) -> Image.Image:
    length = max(1, int(length))
    if length <= 1:
        return image
    array = np.asarray(image, dtype=np.float32)
    height, width = array.shape[:2]
    pad = length + 2
    padded = np.pad(array, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    angle = math.radians(angle_deg)
    offsets = np.linspace(-(length - 1) / 2, (length - 1) / 2, length)
    accumulator = np.zeros_like(array)
    for offset in offsets:
        dx = int(round(math.cos(angle) * offset))
        dy = int(round(math.sin(angle) * offset))
        top = pad + dy
        left = pad + dx
        accumulator += padded[top : top + height, left : left + width]
    accumulator /= len(offsets)
    return Image.fromarray(np.uint8(np.clip(accumulator, 0, 255)), mode="RGB")


def _shift_channel(channel: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = channel.shape
    pad = max(abs(dx), abs(dy), 1) + 1
    padded = np.pad(channel, ((pad, pad), (pad, pad)), mode="reflect")
    top = pad + dy
    left = pad + dx
    return padded[top : top + height, left : left + width]


def _camera_pipeline(
    image: Image.Image,
    scenario: dict[str, Any],
    generator: np.random.Generator,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    camera = scenario["camera"]
    trace: list[dict[str, Any]] = []
    width, height = image.size
    scale_1024 = max(width, height) / 1024.0

    if camera["defocus"]:
        radius = float(camera["defocus_radius_at_1024"]) * scale_1024
        image = image.filter(ImageFilter.GaussianBlur(radius=max(0.01, radius)))
        trace.append({"name": "defocus", "applied": True, "radius_px": round(radius, 6)})
    else:
        trace.append({"name": "defocus", "applied": False})
    if camera["motion_blur"]:
        length = max(1, round(float(camera["motion_length_at_1024"]) * scale_1024))
        image = _motion_blur(image, length, float(camera["motion_angle_deg"]))
        trace.append(
            {"name": "motion_blur", "applied": True, "length_px": length, "angle_deg": camera["motion_angle_deg"]}
        )
    else:
        trace.append({"name": "motion_blur", "applied": False})
    if camera["downsample"]:
        factor = float(camera["downsample_scale"])
        reduced = (max(1, round(width * factor)), max(1, round(height * factor)))
        image = image.resize(reduced, RESAMPLING.BILINEAR).resize((width, height), RESAMPLING.BICUBIC)
        trace.append({"name": "downsample_restore", "applied": True, "scale": factor, "reduced_size": list(reduced)})
    else:
        trace.append({"name": "downsample_restore", "applied": False})
    if camera["chromatic_shift"]:
        shift = max(1, round(float(camera["chromatic_shift_at_1024"]) * scale_1024))
        array = np.asarray(image)
        red = _shift_channel(array[..., 0], shift, 0)
        blue = _shift_channel(array[..., 2], -shift, 0)
        image = Image.fromarray(np.stack([red, array[..., 1], blue], axis=2), mode="RGB")
        trace.append({"name": "chromatic_shift", "applied": True, "shift_px": shift})
    else:
        trace.append({"name": "chromatic_shift", "applied": False})
    if camera["sensor_noise"]:
        sigma = float(camera["noise_sigma_255"])
        array = np.asarray(image, dtype=np.float32)
        local_sigma = sigma * np.sqrt(np.clip(array / 255.0, 0.05, 1.0))
        noise = generator.normal(0.0, 1.0, size=array.shape) * local_sigma
        image = Image.fromarray(np.uint8(np.clip(array + noise, 0.0, 255.0)), mode="RGB")
        trace.append({"name": "sensor_noise", "applied": True, "sigma_255": sigma})
    else:
        trace.append({"name": "sensor_noise", "applied": False})
    if camera["sharpening"] and int(camera["sharpen_percent"]) > 0:
        percent = int(camera["sharpen_percent"])
        image = image.filter(ImageFilter.UnsharpMask(radius=1.2 * scale_1024, percent=percent, threshold=2))
        trace.append({"name": "unsharp_mask", "applied": True, "percent": percent})
    else:
        trace.append({"name": "unsharp_mask", "applied": False})
    return image, trace


def randomize_image(
    source: Image.Image,
    source_uid: str,
    scenario: dict[str, Any],
    morphology_scenario: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    source_surface: tuple[np.ndarray, tuple[int, int, int, int] | None] | None = None,
) -> RandomizedImage:
    sample_seed = _seed_int(scenario["scenario_seed"], source_uid, "spatial")
    generator = np.random.default_rng(sample_seed)
    geometry = scenario["geometry"]

    morphology_result: MorphologyResult | None = None
    if morphology_scenario is not None:
        if config is None:
            raise ValueError("config is required when morphology_scenario is provided")
        substrate_seed = _seed_int(
            morphology_scenario["substrate"]["substrate_seed"],
            source_uid,
            "substrate-spatial",
        )
        substrate_generator = np.random.default_rng(substrate_seed)
        substrate_image, patch_trace = _surface_patch(
            source,
            morphology_scenario["substrate"],
            substrate_generator,
            cached_surface=source_surface,
        )
        substrate_surface, _ = _surface_mask(substrate_image)
        injection_surface = substrate_surface.copy()
        if patch_trace.get("applied"):
            # Keep procedural assets away from reflected patch borders so a
            # camera rotation cannot mirror a damage instance into the frame.
            margin = max(2, round(min(substrate_image.size) * 0.04))
            injection_surface[:margin] = 0
            injection_surface[-margin:] = 0
            injection_surface[:, :margin] = 0
            injection_surface[:, -margin:] = 0
        morphology_result = apply_morphology(
            substrate_image,
            injection_surface,
            source_uid,
            morphology_scenario,
            config,
        )
        texture_patch = bool(patch_trace.get("applied"))
        # All staged references must use the same extrapolated background.
        # A data-dependent fill computed independently after damage injection
        # would create a false global "damage effect" in perspective padding.
        geometry_fillcolor = _border_color(substrate_image)
        base_geometry = _post_patch_geometry(
            substrate_image,
            geometry,
            texture_patch=texture_patch,
            fillcolor=geometry_fillcolor,
        )
        hard_negative_geometry = _post_patch_geometry(
            morphology_result.hard_negative_reference,
            geometry,
            texture_patch=texture_patch,
            fillcolor=geometry_fillcolor,
        )
        geometry_image = _post_patch_geometry(
            morphology_result.image,
            geometry,
            texture_patch=texture_patch,
            fillcolor=geometry_fillcolor,
        )
        valid_surface_mask = _transform_mask(
            substrate_surface, geometry, texture_patch=texture_patch
        )
        damage_masks = {
            name: _transform_mask(mask, geometry, texture_patch=texture_patch)
            for name, mask in morphology_result.damage_masks.items()
        }
        procedural_hard_masks = {
            name: _transform_mask(mask, geometry, texture_patch=texture_patch)
            for name, mask in morphology_result.hard_negative_masks.items()
        }
        # The surface estimator is heuristic, while injected morphology support
        # is known exactly.  Resampling two nested masks independently can leave
        # a one-pixel ringing fringe outside the estimated surface; preserve the
        # known injected support instead of silently dropping those labels.
        known_morphology_support = np.zeros_like(valid_surface_mask, dtype=bool)
        for mask in [*damage_masks.values(), *procedural_hard_masks.values()]:
            known_morphology_support |= np.asarray(mask) > 0
        valid_surface_mask = np.logical_or(
            valid_surface_mask > 0,
            known_morphology_support,
        ).astype(np.uint8)
    else:
        geometry_image, patch_trace = _geometry(
            source, scenario, generator, cached_surface=source_surface
        )
        base_geometry = geometry_image.copy()
        hard_negative_geometry = geometry_image.copy()
        valid_surface_mask, _ = _surface_mask(geometry_image)
        valid_surface_mask = (valid_surface_mask >= 0.5).astype(np.uint8)
        damage_masks = {
            name: np.zeros((geometry_image.height, geometry_image.width), dtype=np.uint8)
            for name in DAMAGE_TYPES
        }
        procedural_hard_masks = {
            "rough_finish": np.zeros_like(valid_surface_mask, dtype=np.uint8),
            "contamination": np.zeros_like(valid_surface_mask, dtype=np.uint8),
        }

    transformed, visible_after_occlusion, environment_trace, environment_masks = (
        _photometric_environment(geometry_image, scenario, generator)
    )
    transformed, camera_trace = _camera_pipeline(transformed, scenario, generator)
    crop_visible = float(scenario["geometry"]["crop_area_fraction"])
    roi_coverage = float(patch_trace.get("roi_coverage", 1.0))
    visible = max(0.0, min(1.0, roi_coverage * crop_visible * visible_after_occlusion))
    hard_negative_masks = {
        "wetness": environment_masks["wetness"],
        "contamination": np.logical_or(
            procedural_hard_masks["contamination"] > 0,
            environment_masks["contamination"] > 0,
        ).astype(np.uint8),
        "rough_finish": procedural_hard_masks["rough_finish"],
    }
    occlusion_mask = environment_masks["occlusion"]
    damage_instances = (
        copy.deepcopy(morphology_result.damage_instances)
        if morphology_result is not None
        else []
    )
    for instance in damage_instances:
        damage_type = instance["damage_type"]
        mask = damage_masks[damage_type] > 0
        visible_mask = np.logical_and(mask, occlusion_mask == 0)
        instance["realized_metrics"]["output_area_fraction"] = round(
            float(mask.mean()), 6
        )
        instance["realized_metrics"]["visibility_fraction"] = round(
            float(visible_mask.sum() / max(1, mask.sum())), 6
        )
    hard_negative_instances = (
        copy.deepcopy(morphology_result.hard_negative_instances)
        if morphology_result is not None
        else []
    )
    for instance in hard_negative_instances:
        hard_type = instance["type"]
        mask = procedural_hard_masks[hard_type] > 0
        instance["realized_metrics"]["output_area_fraction"] = round(
            float(mask.mean()), 6
        )
        instance["realized_metrics"]["visibility_fraction"] = round(
            float(np.logical_and(mask, occlusion_mask == 0).sum() / max(1, mask.sum())),
            6,
        )
    traced_geometry = dict(scenario["geometry"])
    if morphology_scenario is not None:
        for unused_substrate_key in (
            "surface_patch",
            "surface_patch_scale",
            "minimum_roi_coverage",
        ):
            traced_geometry.pop(unused_substrate_key, None)
    geometry_trace = [
        patch_trace,
        {"name": "geometry", "applied": True, **traced_geometry},
    ]
    if morphology_scenario is not None and morphology_result is not None:
        morphology_trace = [
            {
                "name": "morphology_compositor",
                "applied": morphology_scenario["sample_role"]
                != "observation_only",
                "sample_role": morphology_scenario["sample_role"],
                "morphology_scenario_id": morphology_scenario[
                    "morphology_scenario_id"
                ],
                "damage_recipe_id": morphology_scenario["damage_recipe_id"],
                "hard_negative_recipe_id": morphology_scenario[
                    "hard_negative_recipe_id"
                ],
                "constraint_status": morphology_result.constraint_status,
                "generation_attempt_count": morphology_result.generation_attempt_count,
            }
        ]
    else:
        morphology_trace = [
            {"name": "morphology_compositor", "applied": False}
        ]
    return RandomizedImage(
        image=transformed,
        base_geometry_reference=base_geometry,
        hard_negative_reference=hard_negative_geometry,
        geometry_reference=geometry_image,
        scenario={**scenario, "sample_seed": sample_seed},
        morphology_scenario=morphology_scenario,
        transform_trace=[
            *geometry_trace,
            *morphology_trace,
            *environment_trace,
            *camera_trace,
        ],
        visible_surface_ratio=visible,
        valid_surface_mask=valid_surface_mask,
        damage_masks=damage_masks,
        hard_negative_masks=hard_negative_masks,
        procedural_hard_negative_masks=procedural_hard_masks,
        observation_confounder_masks={
            "wetness": environment_masks["wetness"],
            "contamination": environment_masks["contamination"],
        },
        occlusion_mask=occlusion_mask,
        damage_instances=damage_instances,
        hard_negative_instances=hard_negative_instances,
        constraint_trace=(
            morphology_result.constraint_trace if morphology_result is not None else []
        ),
        constraint_status=(
            morphology_result.constraint_status if morphology_result is not None else "pass"
        ),
        generation_attempt_count=(
            morphology_result.generation_attempt_count if morphology_result is not None else 1
        ),
    )


def encode_output(image: Image.Image, scenario: dict[str, Any], output_format: str) -> bytes:
    stream = io.BytesIO()
    normalized = output_format.casefold().lstrip(".")
    if normalized in {"jpg", "jpeg"}:
        image.save(
            stream,
            format="JPEG",
            quality=int(scenario["camera"]["jpeg_quality"]),
            subsampling=0,
            optimize=True,
        )
    elif normalized == "png":
        image.save(stream, format="PNG", optimize=True)
    else:
        raise ValueError(f"Unsupported synthesis output format: {output_format}")
    return stream.getvalue()


def decode_bytes(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as opened:
        image = opened.convert("RGB")
        image.load()
    return image
