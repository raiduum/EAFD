from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy import ndimage


_EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)


def _largest_component_outer_contour(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the largest 8-connected component and its outer contour."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("surface geometry mask must be two-dimensional")
    labels, component_count = ndimage.label(
        binary,
        structure=_EIGHT_CONNECTED,
    )
    if component_count <= 0:
        raise ValueError("surface geometry mask must contain foreground")
    component_pixels = np.bincount(labels.ravel())[1:]
    largest_label = int(np.argmax(component_pixels)) + 1
    component_slices = ndimage.find_objects(labels)
    largest_slice = component_slices[largest_label - 1]
    if largest_slice is None:  # pragma: no cover - a label always has a slice
        raise RuntimeError("largest surface component has no bounding box")
    largest = np.ascontiguousarray(
        labels[largest_slice] == largest_label,
        dtype=np.uint8,
    )
    contours, _ = cv2.findContours(
        largest,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:  # pragma: no cover - nonempty label guarantees a contour
        raise RuntimeError("nonempty surface component has no contour")
    contour = max(contours, key=cv2.contourArea)
    return largest, contour, int(component_pixels[largest_label - 1])


def binary_surface_primitive_metrics(mask: np.ndarray) -> dict[str, float]:
    """Measure scale-normalized primitive-shape evidence on a binary mask.

    These metrics intentionally use only the largest 8-connected component and
    its outer contour.  They are donor attestations, not EAFD factors or score
    inputs.  Their sole purpose is to prevent a tightly cropped local surface
    patch from becoming a visibly synthetic straight cut, capsule, U, or
    ribbon after enlargement.
    """

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("surface geometry mask must be two-dimensional")
    height, width = map(int, binary.shape)
    normalized_size = max(height, width, 1)
    if not binary.any():
        return {
            "robust_straight_boundary_fraction": 0.0,
            "oriented_aspect_ratio": 1.0,
            "solidity": 0.0,
            "convexity": 0.0,
            "maximum_convexity_defect_depth_over_feret": 0.0,
        }

    _, contour, _ = _largest_component_outer_contour(binary)
    hull_points = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull_points))
    contour_area = float(cv2.contourArea(contour))
    contour_perimeter = float(cv2.arcLength(contour, closed=True))
    hull_perimeter = float(cv2.arcLength(hull_points, closed=True))
    feret = _maximum_pairwise_distance(hull_points.reshape(-1, 2))

    approximated = cv2.approxPolyDP(
        contour,
        epsilon=3.0,
        closed=True,
    )
    points = np.asarray(approximated, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2:
        maximum_chord = 0.0
    else:
        segments = np.roll(points, -1, axis=0) - points
        maximum_chord = float(
            np.linalg.norm(segments, axis=1).max(initial=0.0)
        )

    rectangle = cv2.minAreaRect(contour)
    rectangle_width, rectangle_height = map(float, rectangle[1])
    minimum_rectangle_dimension = min(rectangle_width, rectangle_height)
    if minimum_rectangle_dimension > 0.0:
        oriented_aspect_ratio = min(
            max(rectangle_width, rectangle_height)
            / minimum_rectangle_dimension,
            float(normalized_size),
        )
    else:
        # A one-pixel-wide line has a degenerate min-area rectangle.  Preserve
        # its extreme slenderness without persisting infinity into the donor
        # manifest, whose numeric attestations are deliberately finite.
        oriented_aspect_ratio = float(normalized_size)

    maximum_defect_depth = 0.0
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is not None and len(hull_indices) >= 4 and len(contour) >= 4:
        # convexityDefects requires monotonic contour indices.  ConvexHull can
        # return a cyclically wrapped sequence for self-touching one-pixel
        # boundaries, which OpenCV rejects even though the hull itself is
        # valid.  Canonical ascending unique indices preserve contour order and
        # make the attestation defined for every binary component.
        monotonic_hull_indices = np.unique(
            np.asarray(hull_indices, dtype=np.int32).reshape(-1)
        ).reshape(-1, 1)
        if len(monotonic_hull_indices) >= 4:
            defects = cv2.convexityDefects(contour, monotonic_hull_indices)
            if defects is not None and defects.size:
                maximum_defect_depth = float(
                    np.asarray(defects[..., 3], dtype=np.float64).max()
                    / 256.0
                )

    return {
        "robust_straight_boundary_fraction": (
            maximum_chord / float(normalized_size)
        ),
        "oriented_aspect_ratio": oriented_aspect_ratio,
        "solidity": (
            contour_area / hull_area if hull_area > 0.0 else 0.0
        ),
        "convexity": (
            hull_perimeter / contour_perimeter
            if contour_perimeter > 0.0
            else 0.0
        ),
        "maximum_convexity_defect_depth_over_feret": (
            maximum_defect_depth / feret if feret > 0.0 else 0.0
        ),
    }


def binary_surface_component_metrics(
    mask: np.ndarray,
    *,
    minimum_pixel_count: int = 1,
) -> tuple[dict[str, Any], ...]:
    """Return per-component output geometry for conjunction-based retry gates."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("surface geometry mask must be two-dimensional")
    if minimum_pixel_count < 1:
        raise ValueError("minimum component pixel count must be positive")
    height, width = map(int, binary.shape)
    diagonal = max(float(math.hypot(height, width)), 1.0)
    labels, component_count = ndimage.label(
        binary,
        structure=_EIGHT_CONNECTED,
    )
    if component_count <= 0:
        return ()
    component_pixels = np.bincount(labels.ravel())[1:]
    component_slices = ndimage.find_objects(labels)
    measured: list[dict[str, Any]] = []
    for component_label, component_slice in enumerate(
        component_slices,
        start=1,
    ):
        if component_slice is None:  # pragma: no cover
            continue
        pixels = int(component_pixels[component_label - 1])
        if pixels < minimum_pixel_count:
            continue
        component = np.ascontiguousarray(
            labels[component_slice] == component_label,
            dtype=np.uint8,
        )
        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )
        if not contours:  # pragma: no cover
            raise RuntimeError("nonempty surface component has no contour")
        contour = max(contours, key=cv2.contourArea)
        perimeter = float(cv2.arcLength(contour, closed=True))
        hull = cv2.convexHull(contour)
        feret = _maximum_pairwise_distance(hull.reshape(-1, 2))
        padded = np.pad(
            component > 0,
            pad_width=1,
            mode="constant",
            constant_values=False,
        )
        distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        mean_thickness = float(2.0 * distance[component > 0].mean())
        measured.append(
            {
                "pixel_count": pixels,
                "feret_fraction_output_diagonal": feret / diagonal,
                "compactness": (
                    perimeter * perimeter / (4.0 * math.pi * pixels)
                    if perimeter > 0.0
                    else 0.0
                ),
                "feret_over_mean_interior_thickness": (
                    feret / max(mean_thickness, 1e-12)
                ),
            }
        )
    return tuple(measured)


def _maximum_pairwise_distance(points: np.ndarray) -> float:
    """Return an exact convex-hull diameter with bounded temporary memory."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(values) < 2:
        return 0.0
    maximum_squared = 0.0
    # Convex hulls from 1024 px masks are normally small.  Chunking still
    # prevents a pathological serrated contour from allocating an NxNx2 cube.
    for start in range(0, len(values), 256):
        delta = values[start : start + 256, None, :] - values[None, :, :]
        maximum_squared = max(
            maximum_squared,
            float(np.square(delta).sum(axis=2).max(initial=0.0)),
        )
    return float(math.sqrt(maximum_squared))


def binary_surface_shape_metrics(mask: np.ndarray) -> dict[str, Any]:
    """Measure the largest 8-connected component of a binary surface union.

    The function is shared by donor-bank attestation and final-output retry
    gating.  Feret diameter is measured on the exact convex hull.  The
    thickness proxy is twice the mean interior Euclidean distance, avoiding a
    skeletonization dependency while remaining deterministic across platforms.
    """

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("surface geometry mask must be two-dimensional")
    height, width = map(int, binary.shape)
    labels, component_count = ndimage.label(
        binary,
        structure=_EIGHT_CONNECTED,
    )
    if component_count <= 0:
        return {
            "component_count": 0,
            "surface_pixel_count": 0,
            "largest_component_pixel_count": 0,
            "largest_component_feret_diameter_pixels": 0.0,
            "largest_component_feret_fraction_output_diagonal": 0.0,
            "largest_component_compactness": 0.0,
            "largest_component_mean_interior_thickness_pixels": 0.0,
            "largest_component_feret_over_mean_interior_thickness": 0.0,
            "maximum_component_feret_diameter_pixels": 0.0,
            "maximum_component_feret_fraction_output_diagonal": 0.0,
        }

    component_pixels = np.bincount(labels.ravel())[1:]
    largest_label = int(np.argmax(component_pixels)) + 1
    component_slices = ndimage.find_objects(labels)
    largest_slice = component_slices[largest_label - 1]
    if largest_slice is None:  # pragma: no cover - label must have a slice
        raise RuntimeError("largest surface component has no bounding box")
    largest = np.ascontiguousarray(
        labels[largest_slice] == largest_label,
        dtype=np.uint8,
    )
    largest_pixels = int(component_pixels[largest_label - 1])
    contours, _ = cv2.findContours(
        largest,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:  # pragma: no cover - nonempty label guarantees a contour
        raise RuntimeError("nonempty surface component has no contour")
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, closed=True))
    hull = cv2.convexHull(contour).reshape(-1, 2)
    feret = _maximum_pairwise_distance(hull)
    # Explicit zero padding makes the exterior background part of the EDT
    # contract even when the tight component crop is foreground at every edge.
    padded_largest = np.pad(
        largest > 0,
        pad_width=1,
        mode="constant",
        constant_values=False,
    )
    padded_distance = ndimage.distance_transform_edt(padded_largest)
    distance = padded_distance[1:-1, 1:-1]
    mean_interior_thickness = float(2.0 * distance[largest > 0].mean())
    diagonal = max(float(math.hypot(height, width)), 1.0)
    maximum_component_feret = feret
    for component_index, component_slice in enumerate(
        component_slices,
        start=1,
    ):
        if component_slice is None or component_index == largest_label:
            continue
        slice_height = component_slice[0].stop - component_slice[0].start
        slice_width = component_slice[1].stop - component_slice[1].start
        # A component cannot have a Feret diameter larger than its pixel-grid
        # bounding-box diagonal.  This cheaply skips the many small islands.
        upper_bound = math.hypot(
            max(slice_height - 1, 0),
            max(slice_width - 1, 0),
        )
        if upper_bound <= maximum_component_feret:
            continue
        component = np.ascontiguousarray(
            labels[component_slice] == component_index,
            dtype=np.uint8,
        )
        component_contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )
        if not component_contours:  # pragma: no cover
            raise RuntimeError("nonempty surface component has no contour")
        component_contour = max(component_contours, key=cv2.contourArea)
        component_hull = cv2.convexHull(component_contour).reshape(-1, 2)
        maximum_component_feret = max(
            maximum_component_feret,
            _maximum_pairwise_distance(component_hull),
        )
    compactness = (
        float(perimeter * perimeter / (4.0 * math.pi * largest_pixels))
        if perimeter > 0.0
        else 0.0
    )
    return {
        "component_count": int(component_count),
        "surface_pixel_count": int(np.count_nonzero(binary)),
        "largest_component_pixel_count": largest_pixels,
        "largest_component_feret_diameter_pixels": feret,
        "largest_component_feret_fraction_output_diagonal": (
            feret / diagonal
        ),
        "largest_component_compactness": compactness,
        "largest_component_mean_interior_thickness_pixels": (
            mean_interior_thickness
        ),
        "largest_component_feret_over_mean_interior_thickness": (
            feret / max(mean_interior_thickness, 1e-12)
        ),
        "maximum_component_feret_diameter_pixels": maximum_component_feret,
        "maximum_component_feret_fraction_output_diagonal": (
            maximum_component_feret / diagonal
        ),
    }
