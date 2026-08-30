from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy import ndimage

from .constants import (
    AGGREGATE_COEFFICIENTS,
    AREA_KNOTS,
    FACTORS,
    OMISSION_THRESHOLD,
)


SCORING_POLICY_ID = "eafd_four_factor_score_v1"
C_SCORE_POLICY_ID = "C_source_max_after_geometry_gate_v1"


def score_level(score: float) -> str | None:
    value = float(score)
    if value >= 0.75:
        return "H"
    if value >= 0.50:
        return "M"
    if value >= OMISSION_THRESHOLD:
        return "L"
    return None


def area_score(ratio: float, factor: str) -> float:
    if factor not in AREA_KNOTS:
        raise ValueError(f"area score is defined only for F/G/D, got {factor!r}")
    t25, t50, t75, t100 = AREA_KNOTS[factor]
    return float(
        np.interp(
            float(np.clip(ratio, 0.0, 1.0)),
            (0.0, t25, t50, t75, t100),
            (0.0, 0.25, 0.50, 0.75, 1.0),
        )
    )


def retained_factor_scores(scores: Mapping[str, float]) -> dict[str, float]:
    missing = set(FACTORS) - set(scores)
    if missing:
        raise ValueError("factor scores are incomplete: " + ", ".join(sorted(missing)))
    return {
        factor: (
            float(scores[factor])
            if float(scores[factor]) >= OMISSION_THRESHOLD
            else 0.0
        )
        for factor in FACTORS
    }


def aggregate_score(scores: Mapping[str, float]) -> float:
    retained = retained_factor_scores(scores)
    c, f, g, d = (retained[factor] for factor in FACTORS)
    weight = AGGREGATE_COEFFICIENTS
    logit = (
        weight["intercept"]
        + weight["C"] * c
        + weight["F"] * f
        + weight["G"] * g
        + weight["D"] * d
        + weight["C_F"] * c * f
        + weight["C_G"] * c * g
    )
    return float(1.0 / (1.0 + math.exp(-logit)))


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
    *,
    reference_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("C mask must be two-dimensional")
    geometry_reference = binary.shape if reference_shape is None else reference_shape
    if len(geometry_reference) != 2 or any(
        int(dimension) <= 0 for dimension in geometry_reference
    ):
        raise ValueError("C geometry reference_shape must be a positive (H, W) pair")
    geometry_reference = tuple(int(dimension) for dimension in geometry_reference)
    if int(policy["connectivity"]) != 8:
        raise ValueError("C geometry policy requires 8-connectivity")
    labels, component_count = ndimage.label(
        binary,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    minimum_pixels = minimum_component_pixels(geometry_reference, policy)
    minimum_span = float(policy["min_component_span_fraction_diagonal"])
    image_diagonal = max(math.hypot(*geometry_reference), 1.0)
    component_pixels = np.bincount(
        labels.ravel(), minlength=int(component_count) + 1
    )
    qualifying = 0
    largest_pixels = 0
    largest_span = 0.0
    for label_id, component_slice in enumerate(ndimage.find_objects(labels), start=1):
        if component_slice is None:
            continue
        pixels = int(component_pixels[label_id])
        height = component_slice[0].stop - component_slice[0].start
        width = component_slice[1].stop - component_slice[1].start
        span_fraction = float(math.hypot(height, width) / image_diagonal)
        passed = pixels >= minimum_pixels and span_fraction >= minimum_span
        qualifying += int(passed)
        largest_pixels = max(largest_pixels, pixels)
        largest_span = max(largest_span, span_fraction)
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
        "reference_height": geometry_reference[0],
        "reference_width": geometry_reference[1],
        "minimum_components": minimum_components,
        "passed": qualifying >= minimum_components,
    }


def score_synthetic_masks(
    factor_masks: np.ndarray,
    surface_mask: np.ndarray,
    *,
    c_source_score: float,
    c_geometry_policy: Mapping[str, Any],
) -> dict[str, Any]:
    masks = np.asarray(factor_masks, dtype=bool).copy()
    surface = np.asarray(surface_mask, dtype=bool)
    if masks.ndim != 3 or masks.shape[0] != len(FACTORS):
        raise ValueError("factor_masks must have shape (4, H, W)")
    if masks.shape[1:] != surface.shape:
        raise ValueError("surface mask and factor masks have different shapes")
    masks &= surface[None]
    surface_pixels = int(np.count_nonzero(surface))
    if surface_pixels == 0:
        raise ValueError("specimen surface mask is empty")
    # D is a physical loss mode within the broader continuity-loss region.
    masks[1] |= masks[3]

    crack = evaluate_connected_microcrack(masks[0], c_geometry_policy)
    scores: dict[str, float] = {
        "C": float(np.clip(c_source_score, 0.0, 1.0)) if crack["passed"] else 0.0
    }
    for index, factor in enumerate(("F", "G", "D"), start=1):
        ratio = int(np.count_nonzero(masks[index])) / float(surface_pixels)
        scores[factor] = area_score(ratio, factor)

    # Retaining D while omitting its containing F plane would violate D subset F.
    if score_level(scores["D"]) and not score_level(scores["F"]):
        scores["F"] = 0.25

    levels = {factor: score_level(scores[factor]) for factor in FACTORS}
    retained = np.stack(
        [masks[index] if levels[factor] else np.zeros_like(surface) for index, factor in enumerate(FACTORS)]
    )

    eafd_score = aggregate_score(scores)
    eafd_level = score_level(eafd_score)
    eafd_mask = retained.any(axis=0) if eafd_level else np.zeros_like(surface)
    return {
        "policy_id": SCORING_POLICY_ID,
        "c_score_policy_id": C_SCORE_POLICY_ID,
        "factor_scores": scores,
        "factor_levels": levels,
        "retained_factor_masks": np.ascontiguousarray(retained, dtype=bool),
        "eafd_score": eafd_score,
        "eafd_level": eafd_level,
        "eafd_mask": np.ascontiguousarray(eafd_mask, dtype=bool),
        "surface_pixel_count": surface_pixels,
        "connected_microcrack_geometry": crack,
    }
