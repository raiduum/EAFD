from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy import ndimage

from .constants import NONCRACK_FACTORS


def minimum_component_pixels(
    shape: tuple[int, int], policy: Mapping[str, Any]
) -> int:
    height, width = shape
    reference = float(policy["min_component_pixels_at_1024"])
    floor = int(policy["min_component_pixels_floor"])
    return max(floor, int(math.ceil(reference * height * width / (1024 * 1024))))


def evaluate_connected_microcrack(
    mask: np.ndarray,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("connected microcrack mask must be two-dimensional")
    if int(policy["connectivity"]) != 8:
        raise ValueError("connected microcrack policy requires 8-connectivity")
    labels, component_count = ndimage.label(
        binary,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    minimum_pixels = minimum_component_pixels(binary.shape, policy)
    minimum_span = float(policy["min_component_span_fraction_diagonal"])
    image_diagonal = max(math.hypot(*binary.shape), 1.0)
    qualifying = 0
    largest_pixels = 0
    largest_span = 0.0
    components: list[dict[str, Any]] = []
    for label_id, component_slice in enumerate(
        ndimage.find_objects(labels), start=1
    ):
        if component_slice is None:
            continue
        pixels = int(np.count_nonzero(labels == label_id))
        height = component_slice[0].stop - component_slice[0].start
        width = component_slice[1].stop - component_slice[1].start
        span_fraction = float(math.hypot(height, width) / image_diagonal)
        passed = pixels >= minimum_pixels and span_fraction >= minimum_span
        qualifying += int(passed)
        largest_pixels = max(largest_pixels, pixels)
        largest_span = max(largest_span, span_fraction)
        components.append(
            {
                "pixel_count": pixels,
                "span_fraction_diagonal": span_fraction,
                "passed": passed,
            }
        )
    minimum_components = int(policy["min_components"])
    return {
        "policy_id": str(policy["policy_id"]),
        "connectivity": 8,
        "component_count": int(component_count),
        "qualifying_component_count": int(qualifying),
        "largest_component_pixel_count": int(largest_pixels),
        "largest_component_span_fraction_diagonal": float(largest_span),
        "minimum_component_pixels": int(minimum_pixels),
        "minimum_component_span_fraction_diagonal": minimum_span,
        "minimum_components": minimum_components,
        "components": components,
        "passed": qualifying >= minimum_components,
    }


def classify_visible_evidence(
    factor_masks: Mapping[str, np.ndarray],
    *,
    source_verified_clean: bool,
    policy: Mapping[str, Any],
    requested_level: str | None = None,
) -> dict[str, Any]:
    crack = evaluate_connected_microcrack(
        factor_masks["connected_microcracks"], policy
    )
    has_noncrack = any(
        np.asarray(factor_masks[name], dtype=bool).any()
        for name in NONCRACK_FACTORS
    )
    has_crack_pixels = bool(
        np.asarray(factor_masks["connected_microcracks"], dtype=bool).any()
    )
    if requested_level == "definite" and not crack["passed"]:
        level, target, basis = (
            "unknown",
            None,
            "requested_definite_microcrack_missing_or_invalid",
        )
    elif crack["passed"]:
        level, target, basis = (
            "definite",
            1,
            "valid_connected_microcrack_component",
        )
    elif has_noncrack or has_crack_pixels:
        level, target, basis = (
            "possible",
            None,
            "noncrack_factor_evidence_only",
        )
    elif source_verified_clean:
        level, target, basis = "none", 0, "verified_clean_source"
    else:
        level, target, basis = "unknown", None, "unverified_without_visible_damage"
    return {
        "early_freeze_evidence_level": level,
        "damage_classification_target": target,
        "damage_classification_basis": basis,
        "connected_microcrack_evidence": crack,
    }

