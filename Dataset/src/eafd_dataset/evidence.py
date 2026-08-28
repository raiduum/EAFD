from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage


def _minimum_component_pixels(
    shape: tuple[int, int], policy: dict[str, Any]
) -> int:
    height, width = shape
    reference_pixels = float(
        policy.get(
            "min_component_pixels_at_1024",
            policy.get("minimum_component_pixels_at_1024", 1),
        )
    )
    floor = int(
        policy.get(
            "min_component_pixels_floor",
            policy.get("minimum_component_pixels_floor", 1),
        )
    )
    area_scale = (height * width) / float(1024 * 1024)
    return max(floor, int(math.ceil(reference_pixels * area_scale)))


def evaluate_connected_microcrack(
    mask: np.ndarray, policy: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate whether a binary mask contains a maskable crack component.

    Pixel count is scaled by image area from the 1024-pixel reference policy.
    Component span is the component bounding-box diagonal divided by the image
    diagonal.  Eight-connectivity preserves diagonally continuous crack paths.
    """
    binary = np.asarray(mask) > 0
    if binary.ndim != 2:
        raise ValueError("connected microcrack mask must be two-dimensional")

    connectivity = int(policy.get("connectivity", 8))
    if connectivity != 8:
        raise ValueError("connected microcrack evidence requires 8-connectivity")

    minimum_components = int(
        policy.get("min_components", policy.get("minimum_components", 1))
    )
    minimum_pixels = _minimum_component_pixels(binary.shape, policy)
    minimum_span = float(
        policy.get(
            "min_component_span_fraction_diagonal",
            policy.get("minimum_component_span_fraction_diagonal", 0.0),
        )
    )

    height, width = binary.shape
    image_diagonal = max(math.hypot(height, width), 1.0)
    labels, component_count = ndimage.label(
        binary,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    component_count = int(component_count)
    if component_count:
        pixel_counts = np.bincount(
            labels.reshape(-1), minlength=component_count + 1
        )[1:]
        component_slices = ndimage.find_objects(labels)
        spans = np.asarray(
            [
                math.hypot(
                    component_slice[0].stop - component_slice[0].start - 1,
                    component_slice[1].stop - component_slice[1].start - 1,
                )
                / image_diagonal
                for component_slice in component_slices
            ],
            dtype=np.float64,
        )

        largest_pixels = int(pixel_counts.max(initial=0))
        largest_candidates = spans[pixel_counts == largest_pixels]
        largest_span = float(largest_candidates.max(initial=0.0))
        qualifying_count = int(
            np.count_nonzero(
                np.logical_and(
                    pixel_counts >= minimum_pixels,
                    spans >= minimum_span,
                )
            )
        )
    else:
        largest_pixels = 0
        largest_span = 0.0
        qualifying_count = 0

    return {
        "policy_id": str(policy.get("policy_id", "connected_microcrack_gate_v1")),
        "connectivity": connectivity,
        "component_count": component_count,
        "qualifying_component_count": qualifying_count,
        "largest_component_pixel_count": largest_pixels,
        "largest_component_span_fraction_diagonal": round(largest_span, 8),
        "minimum_components": minimum_components,
        "minimum_component_pixels": minimum_pixels,
        "minimum_component_span_fraction_diagonal": minimum_span,
        "passed": qualifying_count >= minimum_components,
    }
