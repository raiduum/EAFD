from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .color import (
    extract_relative_log_appearance,
    linear_to_srgb,
    srgb_to_linear,
)
from .constants import FACTORS, OVERALL_MASK, SPECIMEN_ROI_POLICY
from .errors import InputContractError
from .mask_io import load_logical_mask
from .records import AssetRecord, RawSampleRecord
from .regions import grouped_regions
from .specimen_roi import load_sealed_production_specimen_roi
from .surface_geometry import (
    binary_surface_primitive_metrics,
    binary_surface_shape_metrics,
)
from .utils import read_json, sha256_file, stable_digest, write_json_atomic


ASSET_BANK_SCHEMA_VERSION = "eafd.factor_asset_bank.v12"
_SEMANTIC_COMPANION_POLICY = "intersecting_component_iou_v1"
_WHOLE_SPECIMEN_SURFACE_ATLAS_POLICY = "whole_specimen_surface_atlas_v1"
SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID = (
    "source_specimen_bbox_native_c_direct_raster_v1"
)
SURFACE_ATLAS_NATIVE_C_RESIZE_COVERAGE_THRESHOLD = 0.33
SURFACE_ATLAS_NATIVE_C_ROTATION_COVERAGE_THRESHOLD = 0.50
SURFACE_ATLAS_NATIVE_C_APPEARANCE_SUPPORT_TOLERANCE_PIXELS = 1
SURFACE_ATLAS_NATIVE_C_MAXIMUM_SUPPORT_CLIP_FRACTION = 0.01
SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID = (
    "source_specimen_bbox_native_relative_log_appearance_v1"
)
_SURFACE_REFERENCE_GRID_MAX_SIZE = 128
_SURFACE_REFERENCE_SIGMA_FRACTION = 1.0 / 16.0
SURFACE_ATLAS_MANIFEST_POLICY: dict[str, Any] = {
    "policy_id": _WHOLE_SPECIMEN_SURFACE_ATLAS_POLICY,
    "coordinate_frame": "source_specimen_bbox_letterbox_v1",
    "semantic_planes": "canonical_C_F_G_D_shared_v1",
    "appearance_reference": "specimen_masked_low_frequency_v1",
    "appearance_reference_grid_max_size": _SURFACE_REFERENCE_GRID_MAX_SIZE,
    "appearance_reference_sigma_fraction": _SURFACE_REFERENCE_SIGMA_FRACTION,
    "appearance_support": "semantic_union_hard_zero_v1",
    "surface_boundary_policy": "overscanned_source_domain_recipient_clip_v1",
    "alpha_policy": "semantic_inner_distance_feather_no_floor_v1",
    "native_appearance": {
        "policy_id": SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
        "coordinate_frame": "source_specimen_bbox_native_v1",
        "luminance_field": "native_relative_log_luminance",
        "chroma_field": "native_relative_log_chroma",
        "support_field": "native_appearance_support",
        "appearance_dtype": "float16",
        "support_dtype": "uint8_binary",
        "support": "semantic_union_intersect_source_specimen_hard_zero_v1",
        "normalized_appearance_role": "preview_and_support_envelope_only_v1",
        "continuous_resize": "native_direct_to_nominal_bilinear_antialias_downscale_v1",
        "continuous_align_corners": False,
        "continuous_downscale_antialias": True,
        "digest_encoding": "c_order_little_endian_f16_u8_sha256_v1",
        "rgb_source": "none_relative_log_fields_only_v1",
    },
    "c_geometry": {
        "policy_id": SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID,
        "coordinate_frame": "source_specimen_bbox_native_v1",
        "normalized_c_plane_role": "appearance_support_envelope_only_v1",
        "resize_interpolation": "area",
        "resize_coverage_threshold": (
            SURFACE_ATLAS_NATIVE_C_RESIZE_COVERAGE_THRESHOLD
        ),
        "upscale_interpolation": "nearest",
        "rotation_interpolation": "bilinear",
        "rotation_coverage_threshold": (
            SURFACE_ATLAS_NATIVE_C_ROTATION_COVERAGE_THRESHOLD
        ),
        "appearance_support_tolerance_pixels": (
            SURFACE_ATLAS_NATIVE_C_APPEARANCE_SUPPORT_TOLERANCE_PIXELS
        ),
        "maximum_appearance_support_clip_fraction": (
            SURFACE_ATLAS_NATIVE_C_MAXIMUM_SUPPORT_CLIP_FRACTION
        ),
        "recipient_clip": "sealed_recipient_specimen_roi_v1",
        "rgb_source": "none_geometry_only_v1",
    },
    "primary_aliases": ["F", "G", "D"],
}
_EIGHT_CONNECTED_STRUCTURE = np.ones((3, 3), dtype=np.uint8)
_ROTATION_INVARIANT_CONTOUR_EPSILON_PIXELS = 2.0
_ASSET_BANK_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "raw_dataset_fingerprint",
    "source_annotation_manifest_sha256",
    "asset_config_fingerprint",
    "factor_order",
    "normalized_size",
    "appearance_encoding",
    "source_scoring_policy",
    "source_specimen_roi_policy",
    "surface_transfer_geometry",
    "surface_atlas_geometry",
    "assets",
)


def asset_bank_fingerprint(manifest: dict[str, Any]) -> str:
    """Return the path-independent canonical identity of a donor bank."""
    try:
        payload = {
            key: manifest[key] for key in _ASSET_BANK_FINGERPRINT_FIELDS
        }
    except KeyError as exc:
        raise InputContractError(
            f"DONOR_BANK_FINGERPRINT_FIELD_MISSING: {exc.args[0]}"
        ) from exc
    return stable_digest(payload)


def native_atlas_appearance_attestation(
    luminance: np.ndarray,
    chroma: np.ndarray,
    support: np.ndarray,
) -> dict[str, Any]:
    """Validate and attest native atlas fields without changing their values.

    Float16 arrays hash as little-endian ``<f2`` and support as ``uint8``,
    always in C order. The combined digest binds the policy, shape, support
    count and all three per-plane hashes, independent of NPZ compression or
    host byte order. This helper is also the loader's verification contract.
    """
    luminance = np.asarray(luminance)
    chroma = np.asarray(chroma)
    support = np.asarray(support)
    if (
        luminance.ndim != 2
        or min(luminance.shape, default=0) <= 0
        or chroma.shape != (*luminance.shape, 3)
        or support.shape != luminance.shape
    ):
        raise InputContractError("ASSET_NATIVE_APPEARANCE_SHAPE_INVALID")
    if (
        luminance.dtype.kind != "f" or luminance.dtype.itemsize != 2
        or chroma.dtype.kind != "f" or chroma.dtype.itemsize != 2
        or support.dtype != np.dtype(np.uint8)
    ):
        raise InputContractError("ASSET_NATIVE_APPEARANCE_DTYPE_INVALID")
    if not (np.isfinite(luminance).all() and np.isfinite(chroma).all()):
        raise InputContractError("ASSET_NATIVE_APPEARANCE_NONFINITE")
    if not np.all((support == 0) | (support == 1)):
        raise InputContractError("ASSET_NATIVE_APPEARANCE_SUPPORT_NOT_BINARY")
    outside = support == 0
    if np.any(luminance[outside] != 0) or np.any(chroma[outside] != 0):
        raise InputContractError("ASSET_NATIVE_APPEARANCE_OUTSIDE_SUPPORT")
    hashes = {
        "luminance_sha256": hashlib.sha256(
            np.ascontiguousarray(luminance, dtype="<f2").tobytes()
        ).hexdigest(),
        "chroma_sha256": hashlib.sha256(
            np.ascontiguousarray(chroma, dtype="<f2").tobytes()
        ).hexdigest(),
        "support_sha256": hashlib.sha256(
            np.ascontiguousarray(support, dtype=np.uint8).tobytes()
        ).hexdigest(),
    }
    shape_hw = [int(value) for value in luminance.shape]
    support_pixel_count = int(np.count_nonzero(support))
    return {
        "native_appearance_policy_id": SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
        "native_appearance_shape_hw": tuple(shape_hw),
        "native_appearance_support_pixel_count": support_pixel_count,
        "native_relative_log_luminance_sha256": hashes["luminance_sha256"],
        "native_relative_log_chroma_sha256": hashes["chroma_sha256"],
        "native_appearance_support_sha256": hashes["support_sha256"],
        "native_appearance_sha256": stable_digest({
            "policy_id": SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
            "shape_hw": shape_hw,
            "support_pixel_count": support_pixel_count,
            **hashes,
        }),
    }


def load_source_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if "A" in image.mode:
            rgba = image.convert("RGBA")
            base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(base, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)


def _expanded_bbox(
    bbox: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    margin: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - margin),
        max(0, y0 - margin),
        min(width, x1 + margin),
        min(height, y1 + margin),
    )


def _healthy_estimate(
    donor_linear: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    if not support.any():
        return donor_linear.copy()
    if support.all():
        raise InputContractError("asset support has no healthy context pixels")
    _, indices = ndimage.distance_transform_edt(
        support,
        return_distances=True,
        return_indices=True,
    )
    healthy = donor_linear[indices[0], indices[1]]
    return ndimage.gaussian_filter(healthy, sigma=(1.2, 1.2, 0.0)).astype(
        np.float32
    )


def _resize_float(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if array.ndim == 2:
        image = Image.fromarray(array.astype(np.float32), mode="F")
        return np.asarray(
            image.resize(size, resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    channels = [_resize_float(array[:, :, index], size) for index in range(array.shape[2])]
    return np.stack(channels, axis=2)


def _resize_binary_conservative(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    source = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    if size[0] < source.width or size[1] < source.height:
        coverage = np.asarray(
            source.resize(size, resample=Image.Resampling.BOX), dtype=np.uint8
        )
        return coverage > 0
    return (
        np.asarray(source.resize(size, resample=Image.Resampling.NEAREST), dtype=np.uint8)
        > 0
    )


def _letterbox_asset(
    donor_rgb: np.ndarray,
    healthy_rgb: np.ndarray,
    log_luminance_ratio: np.ndarray,
    log_chroma_ratio: np.ndarray,
    semantic_masks: np.ndarray,
    alpha: np.ndarray,
    *,
    normalized_size: int,
) -> dict[str, np.ndarray]:
    height, width = donor_rgb.shape[:2]
    inner = max(8, normalized_size - 8)
    scale = min(inner / max(width, 1), inner / max(height, 1))
    resized_width = max(1, min(normalized_size, int(round(width * scale))))
    resized_height = max(1, min(normalized_size, int(round(height * scale))))
    size = (resized_width, resized_height)
    x0 = (normalized_size - resized_width) // 2
    y0 = (normalized_size - resized_height) // 2
    x1, y1 = x0 + resized_width, y0 + resized_height

    donor_canvas = np.zeros((normalized_size, normalized_size, 3), dtype=np.uint8)
    healthy_canvas = np.zeros_like(donor_canvas)
    luminance_canvas = np.zeros((normalized_size, normalized_size), dtype=np.float16)
    chroma_canvas = np.zeros(
        (normalized_size, normalized_size, 3), dtype=np.float16
    )
    semantic_canvas = np.zeros(
        (len(FACTORS), normalized_size, normalized_size), dtype=np.uint8
    )
    alpha_canvas = np.zeros((normalized_size, normalized_size), dtype=np.float16)
    donor_canvas[y0:y1, x0:x1] = np.asarray(
        Image.fromarray(donor_rgb, mode="RGB").resize(
            size, resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    healthy_canvas[y0:y1, x0:x1] = np.asarray(
        Image.fromarray(healthy_rgb, mode="RGB").resize(
            size, resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    luminance_canvas[y0:y1, x0:x1] = _resize_float(
        log_luminance_ratio, size
    ).astype(np.float16)
    chroma_canvas[y0:y1, x0:x1] = _resize_float(
        log_chroma_ratio, size
    ).astype(np.float16)
    alpha_canvas[y0:y1, x0:x1] = _resize_float(alpha, size).astype(np.float16)
    for index in range(len(FACTORS)):
        semantic_canvas[index, y0:y1, x0:x1] = _resize_binary_conservative(
            semantic_masks[index], size
        ).astype(np.uint8)
    semantic_union = np.any(semantic_canvas > 0, axis=0)
    hard_support_2d = semantic_union.astype(np.float16)
    hard_support_3d = hard_support_2d[:, :, None]
    luminance_canvas *= hard_support_2d
    chroma_canvas *= hard_support_3d
    alpha_canvas *= hard_support_2d
    return {
        "donor_rgb": donor_canvas,
        "healthy_rgb": healthy_canvas,
        "relative_log_luminance": luminance_canvas,
        "relative_log_chroma": chroma_canvas,
        "semantic_masks": semantic_canvas,
        "soft_alpha": alpha_canvas,
        "content_box_xyxy": np.asarray([x0, y0, x1, y1], dtype=np.int32),
    }


def _longest_true_run(values: np.ndarray) -> int:
    """Return the longest contiguous run on one binary content-box edge."""

    line = np.asarray(values, dtype=bool).reshape(-1)
    if not line.any():
        return 0
    padded = np.pad(line.astype(np.int8), (1, 1))
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    return int(np.max(stops - starts, initial=0))


def _normalized_frame_maximum_run_fraction(mask: np.ndarray) -> float:
    """Measure persistent primary support on the final normalized frame."""

    primary = np.asarray(mask, dtype=bool)
    horizontal = max(primary.shape[1], 1)
    vertical = max(primary.shape[0], 1)
    fractions = (
        _longest_true_run(primary[0]) / horizontal,
        _longest_true_run(primary[-1]) / horizontal,
        _longest_true_run(primary[:, 0]) / vertical,
        _longest_true_run(primary[:, -1]) / vertical,
    )
    return float(max(fractions))


def _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
    mask: np.ndarray,
) -> float:
    """Measure the longest horizontal or vertical run on the union boundary.

    The boundary is defined by an eight-connected one-pixel erosion with a
    zero-valued exterior.  Measuring every row and column catches internal
    crop/block edges as well as normalized-frame contact, while remaining a
    deterministic property of the exact persisted semantic tensor.
    """

    semantic_union = np.asarray(mask, dtype=bool)
    if semantic_union.ndim != 2 or (
        semantic_union.shape[0] != semantic_union.shape[1]
    ):
        raise ValueError("normalized semantic union must be a square 2D mask")
    normalized_size = max(int(semantic_union.shape[0]), 1)
    eroded = ndimage.binary_erosion(
        semantic_union,
        structure=_EIGHT_CONNECTED_STRUCTURE,
        border_value=0,
    )
    boundary = semantic_union & ~eroded
    longest_horizontal = max(
        (_longest_true_run(row) for row in boundary),
        default=0,
    )
    longest_vertical = max(
        (_longest_true_run(column) for column in boundary.T),
        default=0,
    )
    return float(max(longest_horizontal, longest_vertical) / normalized_size)


def _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
    mask: np.ndarray,
) -> float:
    """Return the longest simplified contour segment divided by frame size.

    Unlike row/column runs, Euclidean segments from an approximated contour
    retain their physical length when the same donor geometry is rotated.  All
    outer and hole contours are inspected so a long donor crop/ribbon boundary
    cannot hide behind its orientation.
    """

    semantic_union = np.asarray(mask, dtype=bool)
    if semantic_union.ndim != 2 or (
        semantic_union.shape[0] != semantic_union.shape[1]
    ):
        raise ValueError("normalized semantic union must be a square 2D mask")
    normalized_size = max(int(semantic_union.shape[0]), 1)
    contours, _ = cv2.findContours(
        np.ascontiguousarray(semantic_union, dtype=np.uint8),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    maximum_segment_length = 0.0
    for contour in contours:
        approximated = cv2.approxPolyDP(
            contour,
            epsilon=_ROTATION_INVARIANT_CONTOUR_EPSILON_PIXELS,
            closed=True,
        )
        points = np.asarray(approximated, dtype=np.float64).reshape(-1, 2)
        if len(points) < 2:
            continue
        segments = np.roll(points, -1, axis=0) - points
        maximum_segment_length = max(
            maximum_segment_length,
            float(np.linalg.norm(segments, axis=1).max(initial=0.0)),
        )
    return float(maximum_segment_length / normalized_size)


def _square_interval(
    low: int,
    high: int,
    *,
    side: int,
    limit: int,
) -> tuple[int, int]:
    """Center a fixed interval around support while keeping it in bounds."""

    start = int(round((low + high - side) / 2.0))
    start = min(max(start, 0), max(limit - side, 0))
    stop = start + side
    if start > low or stop < high:
        raise ValueError("tight crop does not contain semantic support")
    return start, stop


def _compact_surface_transfer(
    arrays: dict[str, np.ndarray],
    *,
    primary_factor: str,
    policy: dict[str, Any],
) -> tuple[dict[str, np.ndarray], tuple[int, int, int, int], float, bool]:
    """Tight-crop F/G/D transfer tensors without deleting semantic support.

    Compaction is performed only after the relative appearance and healthy
    estimate have been computed on the expanded source crop.  The semantic
    union defines one square crop with a fixed safety border.  Every appearance
    plane, alpha plane, and semantic plane receives the same crop and resize.
    C assets return byte-identical arrays and geometry.
    """

    size = int(arrays["semantic_masks"].shape[-1])
    full_crop = (0, 0, size, size)
    if primary_factor == "C":
        return arrays, full_crop, 1.0, False
    semantic = np.asarray(arrays["semantic_masks"], dtype=np.uint8)
    union = np.any(semantic > 0, axis=0)
    ys, xs = np.nonzero(union)
    if xs.size == 0:
        raise ValueError("surface asset semantic union is empty")
    border = int(policy["safety_border_pixels"])
    maximum_zoom = float(policy["maximum_zoom"])
    minimum_side_from_zoom = int(np.ceil(size / maximum_zoom))
    support_width = int(xs.max() - xs.min() + 1)
    support_height = int(ys.max() - ys.min() + 1)
    side = min(
        size,
        max(
            minimum_side_from_zoom,
            support_width + 2 * border,
            support_height + 2 * border,
        ),
    )
    x0, x1 = _square_interval(
        int(xs.min()), int(xs.max()) + 1, side=side, limit=size
    )
    y0, y1 = _square_interval(
        int(ys.min()), int(ys.max()) + 1, side=side, limit=size
    )
    crop = (x0, y0, x1, y1)
    if crop == full_crop:
        return arrays, crop, 1.0, True

    compacted: dict[str, np.ndarray] = {}
    for key in ("donor_rgb", "healthy_rgb"):
        source = np.asarray(arrays[key])[y0:y1, x0:x1]
        compacted[key] = np.asarray(
            Image.fromarray(source, mode="RGB").resize(
                (size, size), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    for key in ("relative_log_luminance", "soft_alpha"):
        source = np.asarray(arrays[key])[y0:y1, x0:x1]
        compacted[key] = _resize_float(source, (size, size)).astype(
            arrays[key].dtype
        )
    source_chroma = np.asarray(arrays["relative_log_chroma"])[y0:y1, x0:x1]
    compacted["relative_log_chroma"] = _resize_float(
        source_chroma, (size, size)
    ).astype(arrays["relative_log_chroma"].dtype)
    compacted_semantic = np.zeros_like(semantic)
    for index in range(len(FACTORS)):
        compacted_semantic[index] = _resize_binary_conservative(
            semantic[index, y0:y1, x0:x1],
            (size, size),
        ).astype(np.uint8)
    nonempty_before = semantic.reshape(len(FACTORS), -1).any(axis=1)
    nonempty_after = compacted_semantic.reshape(len(FACTORS), -1).any(axis=1)
    if not np.array_equal(nonempty_before, nonempty_after):
        raise ValueError("surface compaction changed semantic plane presence")
    compacted["semantic_masks"] = compacted_semantic
    compacted_union = np.any(compacted_semantic > 0, axis=0)
    compacted["relative_log_luminance"] = (
        np.asarray(compacted["relative_log_luminance"], dtype=np.float32)
        * compacted_union.astype(np.float32)
    ).astype(arrays["relative_log_luminance"].dtype)
    compacted["relative_log_chroma"] = (
        np.asarray(compacted["relative_log_chroma"], dtype=np.float32)
        * compacted_union[:, :, None].astype(np.float32)
    ).astype(arrays["relative_log_chroma"].dtype)
    compacted["soft_alpha"] = (
        np.asarray(compacted["soft_alpha"], dtype=np.float32)
        * compacted_union.astype(np.float32)
    ).astype(arrays["soft_alpha"].dtype)
    compacted["content_box_xyxy"] = np.asarray(
        [0, 0, size, size], dtype=np.int32
    )
    return compacted, crop, float(size / side), True


def _primary_region_crop(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    region_support: np.ndarray | None = None,
) -> np.ndarray:
    x0, y0, x1, y1 = crop_bbox
    rx0, ry0, rx1, ry1 = region_bbox
    primary_region = np.zeros_like(masks[primary_factor], dtype=bool)
    if region_support is None:
        selected = masks[primary_factor][ry0:ry1, rx0:rx1]
    else:
        selected = np.asarray(region_support, dtype=bool)
        expected_shape = (ry1 - ry0, rx1 - rx0)
        if selected.shape != expected_shape:
            raise ValueError("region support and region bbox dimensions differ")
        if np.any(selected & ~masks[primary_factor][ry0:ry1, rx0:rx1]):
            raise ValueError("region support is not a subset of the primary mask")
    primary_region[ry0:ry1, rx0:rx1] = selected
    return np.ascontiguousarray(primary_region[y0:y1, x0:x1], dtype=bool)


def _primary_only_semantic_planes(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    region_support: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    """Return the mandatory base variant for one primary region.

    D is structurally a subset of F throughout the four-factor contract.  Its
    base variant therefore carries an identical F plane while remaining free
    of any unrelated F component from the surrounding crop.
    """
    primary_crop = _primary_region_crop(
        primary_factor,
        masks,
        crop_bbox,
        region_bbox,
        region_support,
    )
    planes = np.zeros(
        (len(FACTORS), *primary_crop.shape),
        dtype=bool,
    )
    planes[FACTORS.index(primary_factor)] = primary_crop
    if primary_factor == "D":
        planes[FACTORS.index("F")] = primary_crop
    semantic_factors = tuple(
        factor for index, factor in enumerate(FACTORS) if planes[index].any()
    )
    overlap_fractions = {factor: 1.0 for factor in semantic_factors}
    return planes, semantic_factors, overlap_fractions


def _qualifying_intersecting_components(
    candidate: np.ndarray,
    primary: np.ndarray,
    *,
    overlap_threshold: float,
) -> tuple[np.ndarray, float]:
    """Keep only 8-connected candidate components associated with primary.

    Association is deliberately component-local: a component must intersect
    the primary support and its intersection-over-union with that support must
    meet the configured threshold.  Spatially unrelated components elsewhere
    in the expanded crop can therefore never leak into a composite asset.
    """
    binary = np.asarray(candidate, dtype=bool)
    labels, component_count = ndimage.label(
        binary,
        structure=_EIGHT_CONNECTED_STRUCTURE,
    )
    retained = np.zeros_like(binary)
    maximum_iou = 0.0
    for label_id in range(1, int(component_count) + 1):
        component = labels == label_id
        intersection = int(np.count_nonzero(component & primary))
        if intersection == 0:
            continue
        union = int(np.count_nonzero(component | primary))
        iou = intersection / float(max(union, 1))
        maximum_iou = max(maximum_iou, iou)
        if iou >= overlap_threshold:
            retained |= component
    return np.ascontiguousarray(retained), maximum_iou


def _semantic_planes_for_region(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    *,
    region_support: np.ndarray | None = None,
    overlap_threshold: float,
    semantic_companion_policy: str = _SEMANTIC_COMPANION_POLICY,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    if semantic_companion_policy != _SEMANTIC_COMPANION_POLICY:
        raise InputContractError(
            "UNSUPPORTED_SEMANTIC_COMPANION_POLICY: "
            f"{semantic_companion_policy}"
        )
    planes, _, overlap_fractions = _primary_only_semantic_planes(
        primary_factor,
        masks,
        crop_bbox,
        region_bbox,
        region_support,
    )
    primary_crop = planes[FACTORS.index(primary_factor)]
    x0, y0, x1, y1 = crop_bbox
    for index, factor in enumerate(FACTORS):
        if factor == primary_factor:
            continue
        candidate = masks[factor][y0:y1, x0:x1]
        plane, maximum_iou = _qualifying_intersecting_components(
            candidate,
            primary_crop,
            overlap_threshold=overlap_threshold,
        )
        overlap_fractions[factor] = maximum_iou
        if plane.any():
            planes[index] |= plane

    # Preserve the global D subset F invariant even when D entered as a
    # qualified secondary companion rather than as the primary factor.
    d_index = FACTORS.index("D")
    f_index = FACTORS.index("F")
    f_had_support = bool(planes[f_index].any())
    if planes[d_index].any():
        planes[f_index] |= planes[d_index]
        if not f_had_support:
            overlap_fractions["F"] = overlap_fractions.get("D", 0.0)
    semantic_factors = tuple(
        factor for index, factor in enumerate(FACTORS) if planes[index].any()
    )
    return planes, semantic_factors, overlap_fractions


def _write_asset_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _specimen_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return the inclusive-exclusive bounding box of a sealed specimen ROI."""

    specimen = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(specimen)
    if xs.size == 0:
        raise InputContractError("EMPTY_PRODUCTION_SPECIMEN_ROI")
    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )


def _specimen_low_frequency_reference(
    donor_linear: np.ndarray,
    specimen_roi: np.ndarray,
) -> np.ndarray:
    """Return an artifact-free low-frequency specimen appearance reference.

    A whole-specimen F/G/D annotation can legitimately cover nearly all of a
    donor.  Expanding the few remaining unannotated pixels by nearest-neighbor
    assignment creates Voronoi sectors that become visible as radial seams in
    a composite.  Instead, this reference removes only the donor's smooth
    specimen-scale illumination field.  The normalized convolution is formed
    from specimen pixels only, so the photographic background can never leak
    into the transfer.  It is evaluated on a bounded grid for deterministic,
    practical full-bank preparation cost.
    """

    specimen = np.asarray(specimen_roi, dtype=bool)
    donor = np.asarray(donor_linear, dtype=np.float32)
    if specimen.shape != donor.shape[:2] or donor.ndim != 3 or donor.shape[2] != 3:
        raise ValueError("specimen and donor dimensions must match")
    if not specimen.any():
        raise ValueError("specimen reference requires nonempty specimen pixels")

    height, width = specimen.shape
    scale = min(
        1.0,
        _SURFACE_REFERENCE_GRID_MAX_SIZE / float(max(height, width, 1)),
    )
    work_width = max(1, int(round(width * scale)))
    work_height = max(1, int(round(height * scale)))
    work_size = (work_width, work_height)
    specimen_weight = specimen.astype(np.float32)
    weighted_donor = donor * specimen_weight[:, :, None]
    work_weight = np.clip(
        _resize_float(specimen_weight, work_size),
        0.0,
        1.0,
    )
    work_weighted_donor = _resize_float(weighted_donor, work_size)
    sigma = max(work_height, work_width) * _SURFACE_REFERENCE_SIGMA_FRACTION
    sigma = max(float(sigma), 1.0)
    denominator = ndimage.gaussian_filter(
        work_weight,
        sigma=sigma,
        mode="nearest",
    ).astype(np.float32)
    numerator = ndimage.gaussian_filter(
        work_weighted_donor,
        sigma=(sigma, sigma, 0.0),
        mode="nearest",
    ).astype(np.float32)
    specimen_mean = donor[specimen].mean(axis=0, dtype=np.float64).astype(
        np.float32
    )
    work_reference = np.where(
        denominator[:, :, None] > 1e-6,
        numerator / np.maximum(denominator[:, :, None], 1e-6),
        specimen_mean[None, None, :],
    ).astype(np.float32)
    reference = _resize_float(work_reference, (width, height))
    if not np.isfinite(reference).all():
        raise ValueError("specimen reference produced non-finite values")
    return np.ascontiguousarray(np.clip(reference, 0.0, 1.0), dtype=np.float32)


def _whole_specimen_atlas_arrays(
    image: np.ndarray,
    specimen_roi: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    normalized_size: int,
    feather_pixels: float,
    epsilon: float,
    shadow_chroma_floor: float,
) -> tuple[
    dict[str, np.ndarray],
    tuple[int, int, int, int],
] | None:
    """Encode native relative appearance with a normalized semantic atlas.

    The specimen ROI bounding box is letterboxed into one global coordinate
    frame.  All emitted semantic planes use that exact transform, so F/G/D
    aliases can share one physical tensor without coordinate drift.  Relative
    appearance is encoded relative to a specimen-only low-frequency field, so
    sparse unannotated pixels cannot create radial nearest-neighbor seams.
    The source specimen domain remains a separate plane.  Generation must
    overscan and prove that its transformed domain fully covers the recipient,
    so the recipient ROI—not a donor circle or rounded-square edge—is the sole
    visible outer clip.  The normalized alpha is recomputed after resampling
    as a true distance taper; unlike the legacy patch path it has no fixed
    positive boundary floor. Relative appearance is also stored in the
    native specimen-bbox frame so rendering can avoid the normalized preview
    bottleneck without introducing photographic RGB or changing any mask.
    """

    bbox = _specimen_bbox(specimen_roi)
    x0, y0, x1, y1 = bbox
    donor_rgb = np.ascontiguousarray(image[y0:y1, x0:x1], dtype=np.uint8)
    specimen_crop = np.ascontiguousarray(
        specimen_roi[y0:y1, x0:x1],
        dtype=bool,
    )
    semantic_masks = np.stack(
        [masks[factor][y0:y1, x0:x1] for factor in FACTORS],
        axis=0,
    ).astype(bool, copy=False)
    support = np.any(semantic_masks, axis=0) & specimen_crop
    if not support.any():
        return None
    donor_linear = srgb_to_linear(donor_rgb)
    healthy_linear = _specimen_low_frequency_reference(
        donor_linear,
        specimen_crop,
    )
    log_luminance_ratio, log_chroma_ratio = extract_relative_log_appearance(
        donor_linear,
        healthy_linear,
        support,
        epsilon=epsilon,
        shadow_chroma_floor=shadow_chroma_floor,
    )
    arrays = _letterbox_asset(
        donor_rgb,
        linear_to_srgb(healthy_linear),
        log_luminance_ratio,
        log_chroma_ratio,
        semantic_masks,
        np.zeros_like(support, dtype=np.float32),
        normalized_size=normalized_size,
    )
    # Persist the exact specimen-bbox C annotation separately from the 512 px
    # atlas.  The normalized C plane above is still needed to bound relative
    # appearance, but it is not authoritative label geometry: conservative
    # whole-specimen downsampling necessarily widens thin cracks.  Generation
    # consumes this native binary plane only as geometry and never as RGB.
    arrays["native_c_geometry_mask"] = np.ascontiguousarray(
        semantic_masks[FACTORS.index("C")],
        dtype=np.uint8,
    )
    # The appearance itself must bypass the normalized atlas too. Preserve
    # relative fields, not donor RGB/background, in exactly the same native
    # specimen-bbox frame as C. Explicit hard-zeroing happens before float16
    # storage; aliases below all share these three physical payload planes.
    arrays["native_relative_log_luminance"] = np.ascontiguousarray(
        np.where(support, log_luminance_ratio, 0.0), dtype=np.float16,
    )
    arrays["native_relative_log_chroma"] = np.ascontiguousarray(
        np.where(support[:, :, None], log_chroma_ratio, 0.0), dtype=np.float16,
    )
    arrays["native_appearance_support"] = np.ascontiguousarray(
        support, dtype=np.uint8,
    )
    native_atlas_appearance_attestation(
        arrays["native_relative_log_luminance"],
        arrays["native_relative_log_chroma"],
        arrays["native_appearance_support"],
    )
    content_box = tuple(
        int(value) for value in arrays["content_box_xyxy"].tolist()
    )
    cx0, cy0, cx1, cy1 = content_box
    specimen_canvas = np.zeros(
        (normalized_size, normalized_size),
        dtype=np.uint8,
    )
    specimen_canvas[cy0:cy1, cx0:cx1] = _resize_binary_conservative(
        specimen_crop,
        (cx1 - cx0, cy1 - cy0),
    ).astype(np.uint8)
    normalized_semantic = np.asarray(arrays["semantic_masks"], dtype=np.uint8)
    normalized_semantic *= specimen_canvas[None, :, :]
    # The structural invariant is asserted again after conservative resampling.
    d_index = FACTORS.index("D")
    f_index = FACTORS.index("F")
    normalized_semantic[f_index] |= normalized_semantic[d_index]
    arrays["semantic_masks"] = normalized_semantic
    arrays["specimen_roi"] = specimen_canvas

    normalized_union = np.any(normalized_semantic > 0, axis=0)
    arrays["relative_log_luminance"] = (
        np.asarray(arrays["relative_log_luminance"], dtype=np.float32)
        * normalized_union.astype(np.float32)
    ).astype(np.float16)
    arrays["relative_log_chroma"] = (
        np.asarray(arrays["relative_log_chroma"], dtype=np.float32)
        * normalized_union[:, :, None].astype(np.float32)
    ).astype(np.float16)
    inner_distance = ndimage.distance_transform_edt(normalized_union)
    normalized_feather = max(float(feather_pixels), 1.0)
    soft_alpha = np.where(
        normalized_union,
        np.clip(inner_distance / normalized_feather, 0.0, 1.0),
        0.0,
    ).astype(np.float16)
    arrays["soft_alpha"] = soft_alpha
    return arrays, bbox


def build_asset_bank(
    raw_manifest: str | Path | dict[str, Any],
    *,
    output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    manifest = read_json(raw_manifest) if isinstance(raw_manifest, (str, Path)) else raw_manifest
    if manifest.get("schema_version") != "eafd.raw_manifest.v3":
        raise InputContractError("unsupported raw manifest schema")
    if manifest.get("factor_order") != list(FACTORS):
        raise InputContractError("RAW_FACTOR_ORDER_MISMATCH")
    if (
        manifest.get("index_config_fingerprint")
        != stable_digest(config["index"])
    ):
        raise InputContractError("RAW_INDEX_POLICY_MISMATCH")
    if (
        manifest.get("scoring_policy") != config["scoring"]
        or manifest.get("scoring_policy_fingerprint")
        != stable_digest(config["scoring"])
    ):
        raise InputContractError("RAW_SCORING_POLICY_MISMATCH")
    if (
        manifest.get("specimen_roi_policy") != SPECIMEN_ROI_POLICY
        or manifest.get("specimen_roi_policy_fingerprint")
        != stable_digest(SPECIMEN_ROI_POLICY)
    ):
        raise InputContractError("RAW_SPECIMEN_ROI_POLICY_MISMATCH")
    raw_root = Path(manifest["raw_root"])
    destination = Path(output_root).resolve()
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise InputContractError(
                f"ASSET_BANK_OUTPUT_NOT_EMPTY: {destination}"
            )
    else:
        destination.mkdir(parents=True, exist_ok=False)
    index_config = config["index"]
    asset_config = config["assets"]
    surface_transfer_policy = asset_config["surface_transfer_geometry"]
    harmonization_config = config["harmonization"]
    normalized_size = int(asset_config["normalized_size"])
    semantic_companion_policy = str(asset_config["semantic_companion_policy"])
    if semantic_companion_policy != _SEMANTIC_COMPANION_POLICY:
        raise InputContractError(
            "UNSUPPORTED_SEMANTIC_COMPANION_POLICY: "
            f"{semantic_companion_policy}"
        )
    config_fingerprint = stable_digest(
        {
            "assets": asset_config,
            "appearance_encoding": {
                "mode": harmonization_config["mode"],
                "epsilon": harmonization_config["epsilon"],
                "shadow_chroma_floor": harmonization_config[
                    "shadow_chroma_floor"
                ],
            },
            "scoring": config["scoring"],
            "specimen_roi": SPECIMEN_ROI_POLICY,
        }
    )
    records: list[AssetRecord] = []
    dedupe: set[str] = set()

    for sample_data in manifest["samples"]:
        sample = RawSampleRecord.from_dict(sample_data)
        image_path = raw_root / sample.image_path
        if not image_path.is_file():
            raise InputContractError(f"RAW_FILE_MISSING: {sample.image_path}")
        if sha256_file(image_path) != sample.image_sha256:
            raise InputContractError(
                f"RAW_HASH_MISMATCH_AFTER_INDEX: {sample.image_path}"
            )
        image = load_source_rgb(image_path)
        height, width = image.shape[:2]
        masks: dict[str, np.ndarray] = {}
        for factor in FACTORS:
            record = sample.masks[factor]
            masks[factor] = load_logical_mask(
                raw_root,
                record,
                expected_size=(width, height),
                config=index_config,
            )
        overall_mask = load_logical_mask(
            raw_root,
            sample.masks[OVERALL_MASK],
            expected_size=(width, height),
            config=index_config,
        )
        if sample.specimen_roi_policy_id != SPECIMEN_ROI_POLICY["policy_id"]:
            raise InputContractError(
                f"SPECIMEN_ROI_POLICY_MISMATCH: {sample.sample_id}"
            )
        specimen_roi = load_sealed_production_specimen_roi(
            raw_root,
            sample.specimen_roi_path,
            expected_size=(width, height),
            expected_file_sha256=sample.specimen_roi_file_sha256,
            expected_canonical_sha256=sample.specimen_roi_sha256,
            expected_pixel_count=sample.specimen_pixel_count,
            expected_policy_id=sample.specimen_roi_policy_id,
        )
        for factor, mask in masks.items():
            if np.any(mask & ~specimen_roi):
                raise InputContractError(
                    f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                    f"{sample.sample_id}/{factor}"
                )
        if np.any(overall_mask & ~specimen_roi):
            raise InputContractError(
                f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                f"{sample.sample_id}/{OVERALL_MASK}"
            )

        if np.any(masks["D"] & ~masks["F"]):
            raise InputContractError(
                f"SOURCE_D_WITHOUT_STRUCTURAL_F: {sample.sample_id}"
            )

        # F/G/D are transferred as one specimen-coordinate surface atlas.
        # Every surface-primary alias below points to the same physical NPZ;
        # the alias only changes sampling provenance and primary-factor score.
        surface_primary_factors = tuple(
            factor for factor in ("F", "G", "D") if masks[factor].any()
        )
        if surface_primary_factors:
            atlas_result = _whole_specimen_atlas_arrays(
                image,
                specimen_roi,
                masks,
                normalized_size=normalized_size,
                feather_pixels=float(asset_config["feather_pixels"]),
                epsilon=float(harmonization_config["epsilon"]),
                shadow_chroma_floor=float(
                    harmonization_config["shadow_chroma_floor"]
                ),
            )
            if atlas_result is not None:
                atlas_arrays, specimen_bbox = atlas_result
                normalized_semantic = np.asarray(
                    atlas_arrays["semantic_masks"],
                    dtype=np.uint8,
                )
                semantic_factors = tuple(
                    factor
                    for index, factor in enumerate(FACTORS)
                    if normalized_semantic[index].any()
                )
                normalized_semantic_pixel_counts = {
                    factor: int(np.count_nonzero(normalized_semantic[index]))
                    for index, factor in enumerate(FACTORS)
                    if normalized_semantic[index].any()
                }
                semantic_pixel_counts = {
                    factor: int(np.count_nonzero(masks[factor]))
                    for factor in semantic_factors
                }
                normalized_semantic_union = np.any(
                    normalized_semantic > 0,
                    axis=0,
                )
                normalized_semantic_union_pixel_count = int(
                    np.count_nonzero(normalized_semantic_union)
                )
                normalized_union_shape = binary_surface_shape_metrics(
                    normalized_semantic_union
                )
                normalized_union_primitives = binary_surface_primitive_metrics(
                    normalized_semantic_union
                )
                native_c_geometry = np.asarray(
                    atlas_arrays["native_c_geometry_mask"],
                    dtype=np.uint8,
                )
                native_c_geometry_sha256 = hashlib.sha256(
                    np.ascontiguousarray(
                        native_c_geometry,
                        dtype=np.uint8,
                    ).tobytes()
                ).hexdigest()
                native_appearance_metadata = native_atlas_appearance_attestation(
                    atlas_arrays["native_relative_log_luminance"],
                    atlas_arrays["native_relative_log_chroma"],
                    atlas_arrays["native_appearance_support"],
                )
                atlas_geometry_sha256 = stable_digest(
                    {
                        "policy_id": _WHOLE_SPECIMEN_SURFACE_ATLAS_POLICY,
                        "crop_xyxy": [
                            0,
                            0,
                            normalized_size,
                            normalized_size,
                        ],
                        "zoom_factor": 1.0,
                        "normalized_semantic_geometry_sha256": hashlib.sha256(
                            np.ascontiguousarray(
                                normalized_semantic,
                                dtype=np.uint8,
                            ).tobytes()
                        ).hexdigest(),
                    }
                )
                atlas_signature = stable_digest(
                    {
                        "source_dataset_fingerprint": manifest[
                            "dataset_fingerprint"
                        ],
                        "sample": sample.sample_id,
                        "source_image_sha256": sample.image_sha256,
                        "asset_kind": "surface_atlas",
                        "source_specimen_bbox_xyxy": list(specimen_bbox),
                        "semantics": list(semantic_factors),
                        "semantic_geometry_sha256": {
                            factor: hashlib.sha256(
                                np.ascontiguousarray(
                                    masks[factor],
                                    dtype=np.uint8,
                                ).tobytes()
                            ).hexdigest()
                            for factor in semantic_factors
                        },
                        "semantic_scores": {
                            factor: sample.masks[factor].score
                            for factor in semantic_factors
                        },
                        "semantic_mask_sha256": {
                            factor: sample.masks[factor].sha256
                            for factor in semantic_factors
                        },
                        "config": config_fingerprint,
                        "transfer_policy": (
                            _WHOLE_SPECIMEN_SURFACE_ATLAS_POLICY
                        ),
                        "native_appearance_policy": (
                            SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID
                        ),
                        "native_appearance_sha256": native_appearance_metadata[
                            "native_appearance_sha256"
                        ],
                    }
                )
                atlas_relative_path = (
                    Path("assets")
                    / "surface_atlas"
                    / f"atlas_{atlas_signature}.npz"
                )
                atlas_path = destination / atlas_relative_path
                _write_asset_npz(atlas_path, atlas_arrays)
                atlas_sha256 = sha256_file(atlas_path)
                full_transfer_crop = (
                    0,
                    0,
                    normalized_size,
                    normalized_size,
                )
                for primary_factor in surface_primary_factors:
                    primary_index = FACTORS.index(primary_factor)
                    normalized_primary = np.asarray(
                        normalized_semantic[primary_index],
                        dtype=bool,
                    )
                    if not normalized_primary.any():
                        raise InputContractError(
                            "SURFACE_ATLAS_PRIMARY_LOST_DURING_NORMALIZATION: "
                            f"{sample.sample_id}/{primary_factor}"
                        )
                    alias_signature = stable_digest(
                        {
                            "surface_atlas_signature": atlas_signature,
                            "primary_factor": primary_factor,
                        }
                    )
                    asset_id = f"asset_{alias_signature}"
                    if asset_id in dedupe:
                        continue
                    dedupe.add(asset_id)
                    primary_mask = masks[primary_factor]
                    overlap_fractions: dict[str, float] = {}
                    for factor in semantic_factors:
                        candidate = masks[factor]
                        intersection = int(
                            np.count_nonzero(primary_mask & candidate)
                        )
                        union = int(np.count_nonzero(primary_mask | candidate))
                        overlap_fractions[factor] = intersection / float(
                            max(union, 1)
                        )
                    records.append(
                        AssetRecord(
                            asset_id=asset_id,
                            primary_factor=primary_factor,
                            semantic_factors=semantic_factors,
                            asset_kind="surface_atlas",
                            source_sample_id=sample.sample_id,
                            source_mask_path=str(
                                sample.masks[primary_factor].path
                            ),
                            source_level=str(
                                sample.masks[primary_factor].level
                            ),
                            source_score=float(
                                sample.masks[primary_factor].score
                            ),
                            sampling_weight=max(
                                float(sample.masks[primary_factor].score),
                                0.25,
                            ),
                            semantic_factor_scores={
                                factor: float(sample.masks[factor].score)
                                for factor in semantic_factors
                            },
                            path=atlas_relative_path.as_posix(),
                            sha256=atlas_sha256,
                            source_bbox_xyxy=specimen_bbox,
                            source_pixel_count=int(
                                np.count_nonzero(primary_mask)
                            ),
                            source_width=width,
                            source_height=height,
                            normalized_size=normalized_size,
                            source_specimen_area_fraction=(
                                np.count_nonzero(primary_mask)
                                / float(sample.specimen_pixel_count)
                            ),
                            semantic_pixel_counts=semantic_pixel_counts,
                            overlap_fractions=overlap_fractions,
                            normalized_primary_support_fraction=(
                                np.count_nonzero(normalized_primary)
                                / float(normalized_size * normalized_size)
                            ),
                            normalized_semantic_pixel_counts=(
                                normalized_semantic_pixel_counts
                            ),
                            normalized_semantic_union_pixel_count=(
                                normalized_semantic_union_pixel_count
                            ),
                            normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                                _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                                    normalized_semantic_union
                                )
                            ),
                            normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                                _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                                    normalized_semantic_union
                                )
                            ),
                            normalized_semantic_union_compactness=float(
                                normalized_union_shape[
                                    "largest_component_compactness"
                                ]
                            ),
                            normalized_semantic_union_feret_over_mean_interior_thickness=float(
                                normalized_union_shape[
                                    "largest_component_feret_over_mean_interior_thickness"
                                ]
                            ),
                            normalized_semantic_union_robust_straight_boundary_fraction=float(
                                normalized_union_primitives[
                                    "robust_straight_boundary_fraction"
                                ]
                            ),
                            normalized_semantic_union_oriented_aspect_ratio=float(
                                normalized_union_primitives[
                                    "oriented_aspect_ratio"
                                ]
                            ),
                            normalized_semantic_union_solidity=float(
                                normalized_union_primitives["solidity"]
                            ),
                            normalized_semantic_union_convexity=float(
                                normalized_union_primitives["convexity"]
                            ),
                            normalized_semantic_union_maximum_convexity_defect_depth_over_feret=float(
                                normalized_union_primitives[
                                    "maximum_convexity_defect_depth_over_feret"
                                ]
                            ),
                            primary_normalized_frame_maximum_run_fraction=(
                                _normalized_frame_maximum_run_fraction(
                                    normalized_primary
                                )
                            ),
                            transfer_crop_xyxy=full_transfer_crop,
                            transfer_zoom_factor=1.0,
                            surface_transfer_applied=True,
                            transfer_geometry_policy_id=(
                                _WHOLE_SPECIMEN_SURFACE_ATLAS_POLICY
                            ),
                            transfer_geometry_sha256=atlas_geometry_sha256,
                            source_dataset_fingerprint=manifest[
                                "dataset_fingerprint"
                            ],
                            source_image_sha256=sample.image_sha256,
                            native_c_geometry_policy_id=(
                                SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID
                            ),
                            native_c_geometry_shape_hw=tuple(
                                int(value) for value in native_c_geometry.shape
                            ),
                            native_c_geometry_pixel_count=int(
                                np.count_nonzero(native_c_geometry)
                            ),
                            native_c_geometry_sha256=(
                                native_c_geometry_sha256
                            ),
                            **native_appearance_metadata,
                        )
                    )

        # C retains the existing local connected-region transfer path.  Local
        # grouped F/G/D assets are deliberately not emitted in production.
        for primary_factor in ("C",):
            binary = masks[primary_factor]
            if not binary.any():
                continue
            maximum_assets = int(
                asset_config["maximum_assets_per_factor_per_source"]
            )
            emitted_for_primary = 0
            regions = grouped_regions(
                binary,
                grouping_gap_pixels=int(
                    asset_config["grouping_gap_pixels"][primary_factor]
                ),
                minimum_pixels=int(asset_config["minimum_pixels"][primary_factor]),
            )[:maximum_assets]
            for region in regions:
                if emitted_for_primary >= maximum_assets:
                    break
                margin = max(
                    int(asset_config["context_margin_min_pixels"]),
                    int(
                        round(
                            max(width, height)
                            * float(asset_config["context_margin_fraction"])
                        )
                    ),
                )
                crop_bbox = _expanded_bbox(
                    region.bbox_xyxy,
                    width=width,
                    height=height,
                    margin=margin,
                )
                primary_masks, primary_factors, primary_overlap = (
                    _primary_only_semantic_planes(
                        primary_factor,
                        masks,
                        crop_bbox,
                        region.bbox_xyxy,
                        region.support_mask,
                    )
                )
                variants = [
                    (
                        "primary_only",
                        primary_masks,
                        primary_factors,
                        primary_overlap,
                    )
                ]
                x0, y0, x1, y1 = crop_bbox
                donor_rgb = image[y0:y1, x0:x1]
                donor_linear = srgb_to_linear(donor_rgb)
                all_factor_damage = np.logical_or.reduce(
                    [masks[factor][y0:y1, x0:x1] for factor in FACTORS]
                )
                context_exclusion = all_factor_damage | overall_mask[y0:y1, x0:x1]
                if context_exclusion.all():
                    continue
                healthy_linear = _healthy_estimate(
                    donor_linear, context_exclusion
                )

                remaining_assets = maximum_assets - emitted_for_primary
                for variant_kind, semantic_masks, semantic_factors, overlap in variants[
                    :remaining_assets
                ]:
                    support = np.any(semantic_masks, axis=0)
                    if not support.any() or support.all():
                        continue
                    log_luminance_ratio, log_chroma_ratio = (
                        extract_relative_log_appearance(
                            donor_linear,
                            healthy_linear,
                            support,
                            epsilon=float(harmonization_config["epsilon"]),
                            shadow_chroma_floor=float(
                                harmonization_config["shadow_chroma_floor"]
                            ),
                        )
                    )
                    if primary_factor == "C":
                        alpha = support.astype(np.float32)
                    else:
                        inner_distance = ndimage.distance_transform_edt(support)
                        feather = max(float(asset_config["feather_pixels"]), 1.0)
                        alpha = np.where(
                            support,
                            np.clip(inner_distance / feather, 0.35, 1.0),
                            0.0,
                        ).astype(np.float32)
                    arrays = _letterbox_asset(
                        donor_rgb,
                        linear_to_srgb(healthy_linear),
                        log_luminance_ratio,
                        log_chroma_ratio,
                        semantic_masks,
                        alpha,
                        normalized_size=normalized_size,
                    )
                    (
                        arrays,
                        transfer_crop_xyxy,
                        transfer_zoom_factor,
                        surface_transfer_applied,
                    ) = _compact_surface_transfer(
                        arrays,
                        primary_factor=primary_factor,
                        policy=surface_transfer_policy,
                    )
                    primary_index = FACTORS.index(primary_factor)
                    normalized_semantic = np.asarray(
                        arrays["semantic_masks"], dtype=np.uint8
                    )
                    normalized_primary = np.asarray(
                        normalized_semantic[primary_index],
                        dtype=bool,
                    )
                    normalized_primary_support_fraction = float(
                        np.count_nonzero(normalized_primary)
                        / float(normalized_size * normalized_size)
                    )
                    primary_normalized_frame_maximum_run_fraction = (
                        _normalized_frame_maximum_run_fraction(
                            normalized_primary
                        )
                    )
                    normalized_semantic_pixel_counts = {
                        factor: int(
                            np.count_nonzero(normalized_semantic[index])
                        )
                        for index, factor in enumerate(FACTORS)
                        if normalized_semantic[index].any()
                    }
                    normalized_semantic_union_pixel_count = int(
                        np.count_nonzero(
                            np.any(normalized_semantic > 0, axis=0)
                        )
                    )
                    normalized_semantic_union = np.any(
                        normalized_semantic > 0,
                        axis=0,
                    )
                    normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction = (
                        _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                            normalized_semantic_union
                        )
                    )
                    normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction = (
                        _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                            normalized_semantic_union
                        )
                    )
                    normalized_union_shape = binary_surface_shape_metrics(
                        normalized_semantic_union
                    )
                    normalized_union_primitives = (
                        binary_surface_primitive_metrics(
                            normalized_semantic_union
                        )
                    )
                    transfer_geometry_policy_id = (
                        str(surface_transfer_policy["policy_id"])
                        if surface_transfer_applied
                        else "identity_C_unmodified_v1"
                    )
                    transfer_geometry_sha256 = stable_digest(
                        {
                            "policy_id": transfer_geometry_policy_id,
                            "crop_xyxy": list(transfer_crop_xyxy),
                            "zoom_factor": transfer_zoom_factor,
                            "normalized_semantic_geometry_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    normalized_semantic,
                                    dtype=np.uint8,
                                ).tobytes()
                            ).hexdigest(),
                        }
                    )
                    signature = stable_digest(
                        {
                            "source_dataset_fingerprint": manifest[
                                "dataset_fingerprint"
                            ],
                            "sample": sample.sample_id,
                            "source_image_sha256": sample.image_sha256,
                            "primary": primary_factor,
                            "variant": variant_kind,
                            "bbox": list(crop_bbox),
                            "semantics": list(semantic_factors),
                            "selected_semantic_geometry_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    semantic_masks,
                                    dtype=np.uint8,
                                ).tobytes()
                            ).hexdigest(),
                            "semantic_scores": {
                                factor: sample.masks[factor].score
                                for factor in semantic_factors
                            },
                            "semantic_mask_sha256": {
                                factor: sample.masks[factor].sha256
                                for factor in semantic_factors
                            },
                            "config": config_fingerprint,
                        }
                    )
                    if signature in dedupe:
                        continue
                    dedupe.add(signature)
                    asset_id = f"asset_{signature}"
                    relative_path = (
                        Path("assets") / primary_factor / f"{asset_id}.npz"
                    )
                    asset_path = destination / relative_path
                    _write_asset_npz(asset_path, arrays)
                    semantic_pixel_counts = {
                        factor: int(np.count_nonzero(semantic_masks[index]))
                        for index, factor in enumerate(FACTORS)
                        if semantic_masks[index].any()
                    }
                    records.append(
                        AssetRecord(
                            asset_id=asset_id,
                            primary_factor=primary_factor,
                            semantic_factors=semantic_factors,
                            asset_kind=(
                                "factor_patch"
                                if variant_kind == "primary_only"
                                else "composite_patch"
                            ),
                            source_sample_id=sample.sample_id,
                            source_mask_path=sample.masks[primary_factor].path,
                            source_level=str(sample.masks[primary_factor].level),
                            source_score=float(sample.masks[primary_factor].score),
                            sampling_weight=max(
                                float(sample.masks[primary_factor].score), 0.25
                            ),
                            semantic_factor_scores={
                                factor: float(sample.masks[factor].score)
                                for factor in semantic_factors
                            },
                            path=relative_path.as_posix(),
                            sha256=sha256_file(asset_path),
                            source_bbox_xyxy=crop_bbox,
                            source_pixel_count=region.pixel_count,
                            source_width=width,
                            source_height=height,
                            normalized_size=normalized_size,
                            source_specimen_area_fraction=(
                                region.pixel_count
                                / float(sample.specimen_pixel_count)
                            ),
                            semantic_pixel_counts=semantic_pixel_counts,
                            overlap_fractions={
                                key: float(value)
                                for key, value in overlap.items()
                            },
                            normalized_primary_support_fraction=(
                                normalized_primary_support_fraction
                            ),
                            normalized_semantic_pixel_counts=(
                                normalized_semantic_pixel_counts
                            ),
                            normalized_semantic_union_pixel_count=(
                                normalized_semantic_union_pixel_count
                            ),
                            normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction=(
                                normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction
                            ),
                            normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction=(
                                normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction
                            ),
                            normalized_semantic_union_compactness=float(
                                normalized_union_shape[
                                    "largest_component_compactness"
                                ]
                            ),
                            normalized_semantic_union_feret_over_mean_interior_thickness=float(
                                normalized_union_shape[
                                    "largest_component_feret_over_mean_interior_thickness"
                                ]
                            ),
                            normalized_semantic_union_robust_straight_boundary_fraction=float(
                                normalized_union_primitives[
                                    "robust_straight_boundary_fraction"
                                ]
                            ),
                            normalized_semantic_union_oriented_aspect_ratio=float(
                                normalized_union_primitives[
                                    "oriented_aspect_ratio"
                                ]
                            ),
                            normalized_semantic_union_solidity=float(
                                normalized_union_primitives["solidity"]
                            ),
                            normalized_semantic_union_convexity=float(
                                normalized_union_primitives["convexity"]
                            ),
                            normalized_semantic_union_maximum_convexity_defect_depth_over_feret=float(
                                normalized_union_primitives[
                                    "maximum_convexity_defect_depth_over_feret"
                                ]
                            ),
                            primary_normalized_frame_maximum_run_fraction=(
                                primary_normalized_frame_maximum_run_fraction
                            ),
                            transfer_crop_xyxy=transfer_crop_xyxy,
                            transfer_zoom_factor=transfer_zoom_factor,
                            surface_transfer_applied=surface_transfer_applied,
                            transfer_geometry_policy_id=(
                                transfer_geometry_policy_id
                            ),
                            transfer_geometry_sha256=(
                                transfer_geometry_sha256
                            ),
                            source_dataset_fingerprint=manifest[
                                "dataset_fingerprint"
                            ],
                            source_image_sha256=sample.image_sha256,
                        )
                    )
                    emitted_for_primary += 1

    records.sort(key=lambda record: record.asset_id)
    asset_manifest = {
        "schema_version": ASSET_BANK_SCHEMA_VERSION,
        "raw_dataset_fingerprint": manifest["dataset_fingerprint"],
        "source_annotation_manifest_sha256": manifest[
            "annotation_manifest_sha256"
        ],
        "asset_config_fingerprint": config_fingerprint,
        "factor_order": list(FACTORS),
        "normalized_size": normalized_size,
        "appearance_encoding": {
            "mode": harmonization_config["mode"],
            "epsilon": float(harmonization_config["epsilon"]),
            "shadow_chroma_floor": float(
                harmonization_config["shadow_chroma_floor"]
            ),
        },
        "source_scoring_policy": dict(config["scoring"]),
        "source_specimen_roi_policy": dict(SPECIMEN_ROI_POLICY),
        "surface_transfer_geometry": dict(surface_transfer_policy),
        "surface_atlas_geometry": dict(SURFACE_ATLAS_MANIFEST_POLICY),
        "assets": [record.to_dict() for record in records],
    }
    asset_manifest["asset_bank_fingerprint"] = asset_bank_fingerprint(
        asset_manifest
    )
    asset_manifest["summary"] = {
        "asset_count": len(records),
        "physical_asset_file_count": len(
            {record.path for record in records}
        ),
        "factor_patch_count": sum(
            record.asset_kind == "factor_patch" for record in records
        ),
        "composite_patch_count": sum(
            record.asset_kind == "composite_patch" for record in records
        ),
        "surface_atlas_alias_count": sum(
            record.asset_kind == "surface_atlas" for record in records
        ),
        "surface_atlas_file_count": len(
            {
                record.path
                for record in records
                if record.asset_kind == "surface_atlas"
            }
        ),
        "surface_atlas_source_count": len(
            {
                record.source_sample_id
                for record in records
                if record.asset_kind == "surface_atlas"
            }
        ),
        "assets_containing_factor": {
            factor: sum(factor in record.semantic_factors for record in records)
            for factor in FACTORS
        },
    }
    write_json_atomic(destination / "asset_manifest.json", asset_manifest)
    return asset_manifest
