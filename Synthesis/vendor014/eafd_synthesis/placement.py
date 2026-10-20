"""Whole-component, native-scale placement inside a 2048 pixel specimen circle.

Only D-only bundles may use a bounded similarity transform for boundary fitting.
The primary retains its whole mask; companions retain whole overlapping
8-connected components. Their union forms one nonoverlapping patch. No
component clipping or disconnected companion fallback is allowed.
"""
from __future__ import annotations

import math
import copy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label, find_objects
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError

from .coarse_fft023 import find_native_cfg_after_legacy_miss
from .surface import match_appearance


class PlacementError(RuntimeError):
    """The complete supplied factors cannot be placed under the contract."""


class _ComponentLossError(PlacementError):
    """A D-only resize would erase a complete source component."""


@dataclass
class _View:
    rgb: np.ndarray | None
    mask: np.ndarray
    context: np.ndarray
    ys: np.ndarray
    xs: np.ndarray
    hull: np.ndarray
    affine: np.ndarray
    scale: float
    scale_xy: tuple[float, float]
    rotation: int
    flip_lr: bool
    enclosing_center_xy: np.ndarray
    enclosing_radius: float
    factor_masks: dict[str, np.ndarray]
    component_preservation: dict[str, Any]
    d_anchors: np.ndarray | None
    d_anchor_metadata: dict[str, Any] | None
    source_roi_center_xy: np.ndarray
    anchor_origins: list[tuple[int, int]] | None = None
    rasterization: dict[str, Any] | None = None
    # A view's support geometry is immutable after construction. These bounded
    # view-local caches avoid rescanning the same raster in every placement try.
    support_bounds_xyxy: tuple[int, int, int, int] | None = None
    d_support_yx: tuple[np.ndarray, np.ndarray] | None = None
    d_anchors_yx: tuple[np.ndarray, np.ndarray] | None = None


@lru_cache(maxsize=2)
def _circle_template(size: int) -> np.ndarray:
    y, x = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    result = (x - c) ** 2 + (y - c) ** 2 <= (size / 2.0) ** 2
    result.flags.writeable = False
    return result


def _circle(size: int = 2048) -> np.ndarray:
    # Retain the original ownership contract: each caller gets a writable copy.
    return _circle_template(size).copy()


def _support_bounds(view: _View) -> tuple[int, int, int, int]:
    if view.support_bounds_xyxy is None:
        view.support_bounds_xyxy = (int(view.xs.min()), int(view.ys.min()),
                                   int(view.xs.max()), int(view.ys.max()))
    return view.support_bounds_xyxy


def _d_coordinates(view: _View) -> tuple[np.ndarray, np.ndarray]:
    if view.d_support_yx is None:
        # For a D-only view these are already the identical row-major support
        # coordinates, so do not duplicate two potentially large int64 arrays.
        view.d_support_yx = ((view.ys, view.xs) if set(view.factor_masks) == {'D'}
                             else np.nonzero(view.factor_masks['D']))
    return view.d_support_yx


def _anchor_coordinates(view: _View) -> tuple[np.ndarray, np.ndarray]:
    if view.d_anchors_yx is None:
        view.d_anchors_yx = np.nonzero(view.d_anchors)
    return view.d_anchors_yx


def _factor_masks(asset: dict[str, Any]) -> dict[str, np.ndarray]:
    return asset.get("factor_masks", {asset["factor"]: asset["mask"]})


def source_D_boundary_anchors(roi: np.ndarray, selected_d: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Derive source anchors from full native ROI, never from a cropped ROI.

    Thresholds32/2/64 are explicit implementation choices, not learned or
    physical boundary measurements. Every selected D component gets anchors.
    """
    if not isinstance(roi, np.ndarray) or roi.dtype != bool or roi.ndim != 2 or not roi.any():
        raise PlacementError("D anchor construction requires a nonempty full native bool ROI")
    if not isinstance(selected_d, np.ndarray) or selected_d.dtype != bool or selected_d.shape != roi.shape:
        raise PlacementError("Selected D must be bool in the full native ROI frame")
    if not selected_d.any() or (selected_d & ~roi).any():
        raise PlacementError("D anchor construction requires nonempty D entirely within source ROI")
    distance = distance_transform_edt(np.pad(roi, 1, mode="constant"))[1:-1, 1:-1]
    labels, count = label(selected_d, structure=np.ones((3, 3), dtype=np.uint8))
    anchors = np.zeros_like(selected_d)
    rows = []
    for cid, region in enumerate(find_objects(labels, max_label=count), 1):
        component = labels[region] == cid
        local_distance = distance[region]
        minimum = float(local_distance[component].min())
        current = component & (local_distance <= 32.0)
        fallback = not current.any()
        threshold = minimum + 2.0 if fallback else 32.0
        if fallback:
            current = component & (local_distance <= threshold)
        anchors[region] |= current
        rows.append({"selected_D_component_id": cid, "component_pixels": int(component.sum()),
                     "anchor_pixels": int(current.sum()), "minimum_source_ROI_boundary_distance_px": minimum,
                     "anchor_distance_threshold_px": threshold,
                     "fallback_closest_component_band_used": fallback})
    return anchors, {"policy": "source_roi_D_anchor_all_within_output64_v1",
                     "source_boundary_distance_method": "EDT of full native ROI with one zero padding pixel",
                     "source_boundary_band_px": 32.0, "fallback_minimum_distance_plus_px": 2.0,
                     "output_boundary_band_px": 64.0, "required_fraction": 1.0,
                     "thresholds_are_implementation_choices": True,
                     "connectivity": 8, "source_anchor_pixels": int(anchors.sum()),
                     "selected_D_component_count": int(count), "components": rows}


def _validate_asset(asset: dict[str, Any]) -> None:
    for key in ("factor", "donor_id", "rgb", "mask", "context_mask",
                "original_bbox_xyxy", "native_shape_hw", "source_roi_bbox_xyxy"):
        if key not in asset:
            raise PlacementError(f"Asset lacks required field {key}")
    rgb, mask, context = asset["rgb"], asset["mask"], asset["context_mask"]
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise PlacementError("Asset rgb must be uint8 HWC RGB")
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != rgb.shape[:2]:
        raise PlacementError("Asset mask must be bool HW matching RGB")
    if not isinstance(context, np.ndarray) or context.dtype != bool or context.shape != mask.shape:
        raise PlacementError("Asset context_mask must be bool HW matching RGB")
    if not mask.any():
        raise PlacementError("Empty factor support is not a transferable asset")
    if (mask & ~context).any():
        raise PlacementError("Factor support extends outside valid source context/ROI")
    if asset.get("companion_masks"):
        raise PlacementError("Partial companion_masks are no longer accepted; supply selected whole-component factor_masks")
    factors = _factor_masks(asset)
    if not isinstance(factors, dict) or asset["factor"] not in factors:
        raise PlacementError("factor_masks must include the primary factor")
    full_counts = asset.get("source_full_factor_pixels", {})
    if not isinstance(full_counts, dict):
        raise PlacementError("source_full_factor_pixels must map factors to native pixel counts")
    selected_counts = asset.get("source_selected_factor_pixels", {})
    component_ids = asset.get("selected_factor_component_ids", {})
    component_counts = asset.get("source_factor_component_count", {})
    if not all(isinstance(value, dict) for value in (selected_counts, component_ids, component_counts)):
        raise PlacementError("Selected pixel counts and component metadata must map factors to values")
    union = np.zeros(mask.shape, dtype=bool)
    components = {}
    for factor, support in factors.items():
        if factor not in ("C", "F", "G", "D"):
            raise PlacementError("Included factors must be C/F/G/D")
        if not isinstance(support, np.ndarray) or support.dtype != bool or support.shape != mask.shape or not support.any():
            raise PlacementError("Each included factor must be a nonempty bool HW mask matching the crop")
        count = int(support.sum())
        if "factor_masks" in asset:
            if any(factor not in values for values in (full_counts, selected_counts, component_ids, component_counts)):
                raise PlacementError("Each included factor needs native full/selected counts and component metadata")
            for value in (full_counts[factor], selected_counts[factor], component_counts[factor]):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
                    raise PlacementError("Native pixel and component counts must be positive integers")
            if int(selected_counts[factor]) != count:
                raise PlacementError("Selected factor mask must equal source_selected_factor_pixels exactly")
            if count > int(full_counts[factor]):
                raise PlacementError("Selected factor pixels cannot exceed native full-factor pixels")
            ids = component_ids[factor]
            total_components = int(component_counts[factor])
            if not isinstance(ids, (list, tuple)) or not ids or any(
                    isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or
                    i < 1 or i > total_components for i in ids) or len(set(ids)) != len(ids):
                raise PlacementError("Selected component IDs must be unique positive source IDs within the full component count")
            components[factor], selected_component_count = label(support, structure=np.ones((3, 3), dtype=np.uint8))
            if len(ids) != selected_component_count:
                raise PlacementError("Selected component ID count must equal the selected mask's 8-connected component count")
            if factor == asset["factor"] and (count != int(full_counts[factor]) or len(ids) != total_components):
                raise PlacementError("The primary factor must retain all native pixels and components")
        union |= support
    if not np.array_equal(union, mask):
        raise PlacementError("Patch core must be exactly the union of the selected whole-component factor masks")
    if "D" in factors:
        anchors = asset.get("source_d_boundary_anchors")
        definition = asset.get("source_d_boundary_anchor_metadata")
        if (not isinstance(anchors, np.ndarray) or anchors.dtype != bool or anchors.shape != mask.shape
                or not anchors.any() or (anchors & ~factors["D"]).any()):
            raise PlacementError("Every D bundle needs nonempty source ROI boundary anchors within its selected D mask")
        if (not isinstance(definition, dict) or definition.get("policy") != "source_roi_D_anchor_all_within_output64_v1"
                or definition.get("source_anchor_pixels") != int(anchors.sum())
                or definition.get("source_boundary_band_px") != 32.0
                or definition.get("fallback_minimum_distance_plus_px") != 2.0
                or definition.get("output_boundary_band_px") != 64.0 or definition.get("required_fraction") != 1.0):
            raise PlacementError("D source boundary anchor definition or count is inconsistent")
        d_ids, d_count = label(factors["D"], structure=np.ones((3, 3), dtype=np.uint8))
        anchored = np.bincount(d_ids[anchors], minlength=d_count + 1)
        if (anchored[1:] == 0).any():
            raise PlacementError("Every selected D component must retain source ROI boundary anchors")
    if "factor_masks" in asset:
        primary = asset.get("primary_mask")
        if not isinstance(primary, np.ndarray) or primary.dtype != bool or not np.array_equal(primary, factors[asset["factor"]]):
            raise PlacementError("primary_mask must equal the complete primary factor mask")
        connected = primary.copy()
        while True:
            before = int(connected.sum())
            for labels in components.values():
                touched = np.unique(labels[connected])
                touched = touched[touched != 0]
                if len(touched):
                    connected |= np.isin(labels, touched)
            if int(connected.sum()) == before:
                break
        if not np.array_equal(connected, mask):
            raise PlacementError("Selected components must form an overlap-connected bundle from the primary")
    x0, y0, x1, y1 = map(int, asset["original_bbox_xyxy"])
    nh, nw = map(int, asset["native_shape_hw"])
    if (y1 - y0, x1 - x0) != mask.shape or not (0 <= x0 < x1 <= nw and 0 <= y0 < y1 <= nh):
        raise PlacementError("Crop bbox and native source dimensions disagree")


def _resize_valid_rgb(rgb: np.ndarray, valid: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Positive-weight premultiplied interpolation never samples invalid colors."""
    resample = Image.Resampling.BILINEAR
    weight = np.asarray(Image.fromarray(valid.astype(np.float32)).resize(size, resample), dtype=np.float32)
    out = np.zeros((size[1], size[0], 3), dtype=np.float32)
    for channel in range(3):
        premul = rgb[:, :, channel].astype(np.float32) * valid
        value = np.asarray(Image.fromarray(premul).resize(size, resample), dtype=np.float32)
        np.divide(value, weight, out=out[:, :, channel], where=weight > 1e-7)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _affine_array(a: np.ndarray, shape_hw: tuple[int, int], coefficients: list[float],
                  resample: Image.Resampling) -> np.ndarray:
    """One explicitly recorded Pillow affine, also used for component labels."""
    return np.asarray(Image.fromarray(a).transform((shape_hw[1], shape_hw[0]),
        Image.Transform.AFFINE, coefficients, resample=resample, fillcolor=0))


def _affine_valid_rgb(rgb: np.ndarray, valid: np.ndarray, shape_hw: tuple[int, int],
                      coefficients: list[float]) -> np.ndarray:
    weight = _affine_array(valid.astype(np.float32), shape_hw, coefficients, Image.Resampling.BILINEAR)
    out = np.zeros((*shape_hw, 3), np.float32)
    for channel in range(3):
        premul = rgb[:, :, channel].astype(np.float32) * valid
        value = _affine_array(premul, shape_hw, coefficients, Image.Resampling.BILINEAR)
        np.divide(value, weight, out=out[:, :, channel], where=weight > 1e-7)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _enclosing_circle(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Smallest circle of the support hull; prevents unnecessary D reduction.

    The incremental boundary construction examines only convex-hull vertices.
    It has deterministic order and does not depend on temperature or scores.
    """
    points = np.asarray(points, dtype=np.float64)

    def contains(circle, p):
        return circle is not None and np.linalg.norm(p - circle[0]) <= circle[1] + 1e-8

    def diameter(p, q):
        center = (p + q) / 2
        return center, float(np.linalg.norm(p - q) / 2)

    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    def circumcircle(p, q, r):
        a, b = q - p, r - p
        det = 2 * cross(a, b)
        if abs(det) < 1e-12:
            return None
        aa, bb = float(a @ a), float(b @ b)
        center = p + np.array([(b[1] * aa - a[1] * bb) / det,
                               (a[0] * bb - b[0] * aa) / det])
        return center, max(float(np.linalg.norm(center - v)) for v in (p, q, r))

    def two_boundary(prefix, p, q):
        base = diameter(p, q)
        left = right = None
        direction = q - p
        for r in prefix:
            if contains(base, r):
                continue
            side = cross(direction, r - p)
            candidate = circumcircle(p, q, r)
            if candidate is None:
                continue
            if side > 0 and (left is None or cross(direction, candidate[0] - p) > cross(direction, left[0] - p)):
                left = candidate
            elif side < 0 and (right is None or cross(direction, candidate[0] - p) < cross(direction, right[0] - p)):
                right = candidate
        if left is None and right is None:
            return base
        if left is None:
            return right
        if right is None:
            return left
        return left if left[1] <= right[1] else right

    result = None
    for i, p in enumerate(points):
        if contains(result, p):
            continue
        result = (p, 0.0)
        for j, q in enumerate(points[:i + 1]):
            if not contains(result, q):
                result = diameter(p, q) if result[1] == 0 else two_boundary(points[:j + 1], p, q)
    return result


def _prepare_scale_base(asset: dict[str, Any], scale: float, *, render_rgb: bool = True) -> dict[str, Any]:
    """Prepare exact scale-only rasters once, before any orientation.

    The caller retains this base only for its current scale. No persistent
    donor bank or cross-worker mutable state is introduced.
    """
    rgb, mask, context = asset["rgb"], asset["mask"], asset["context_mask"]
    factors = _factor_masks(asset)
    d_anchors = asset.get("source_d_boundary_anchors") if "D" in factors else None
    anchor_metadata = asset.get("source_d_boundary_anchor_metadata") if "D" in factors else None
    if scale != 1 and set(factors) != {"D"}:
        raise PlacementError("Bundle scaling would change native F/G/C sizes")
    h, w = mask.shape
    component_preservation = {"required": scale != 1.0, "all_selected_components_retained": True,
                              "method": "native pixel bijection"}
    if scale != 1.0:
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        source_ids, component_count = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        resized_ids = np.asarray(Image.fromarray(source_ids.astype(np.int32)).resize(
            (nw, nh), Image.Resampling.NEAREST), dtype=np.int32)
        counts = np.bincount(resized_ids.ravel(), minlength=component_count + 1)
        missing = (np.flatnonzero(counts[1:] == 0) + 1).tolist()
        if missing:
            raise _ComponentLossError(f"D scale {scale} would remove complete source components {missing}")
        if d_anchors is not None:
            d_anchors = np.asarray(Image.fromarray(d_anchors).resize((nw, nh), Image.Resampling.NEAREST), dtype=bool)
            anchor_counts = np.bincount(resized_ids[d_anchors], minlength=component_count + 1)
            missing_anchor_ids = (np.flatnonzero(anchor_counts[1:] == 0) + 1).tolist()
            if missing_anchor_ids:
                raise _ComponentLossError(f"D scale {scale} would remove all boundary anchors of source components {missing_anchor_ids}")
        component_preservation = {"required": True, "all_selected_components_retained": True,
                                  "connectivity": 8, "source_component_count": int(component_count),
                                  "visible_source_component_count": int(component_count),
                                  "method": "nearest transform of source 8-connected component ID raster",
                                  "source_components": [{"source_component_id": i,
                                      "transformed_visible_pixels": int(counts[i])}
                                      for i in range(1, component_count + 1)]}
        rgb = _resize_valid_rgb(rgb, context, (nw, nh)) if render_rgb else None
        mask = np.asarray(Image.fromarray(mask).resize((nw, nh), Image.Resampling.NEAREST), dtype=bool)
        if not np.array_equal(mask, resized_ids > 0):
            raise PlacementError("D nearest component-ID transform disagrees with binary support")
        context = np.asarray(Image.fromarray(context).resize((nw, nh), Image.Resampling.NEAREST), dtype=bool)
        factors = {"D": mask}
        sx, sy = nw / w, nh / h
        # Pillow's pixel-center resize transform; integer output dimensions are recorded.
        affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
        h, w = nh, nw
    else:
        if not render_rgb:
            rgb = None
        sx = sy = 1.0
        affine = np.eye(3)
    return {"rgb": rgb, "mask": mask, "context": context, "factor_masks": factors,
            "d_anchors": d_anchors, "d_anchor_metadata": anchor_metadata,
            "component_preservation": component_preservation, "affine": affine,
            "scale": float(scale), "scale_xy": (sx, sy)}


def _orient_scale_base(asset: dict[str, Any], base: dict[str, Any],
                       rotation: int, flip_lr: bool) -> _View:
    """Original orientation/nonzero/hull/MEC arithmetic; no analytic shortcut."""
    rgb, mask, context = base["rgb"], base["mask"], base["context"]
    factors = base["factor_masks"]
    d_anchors, anchor_metadata = base["d_anchors"], base["d_anchor_metadata"]
    # Each returned shell owns mutable metadata/caches, even when raster
    # storage is shared by its rotation/flip views within this one search.
    component_preservation = copy.deepcopy(base["component_preservation"])
    affine = base["affine"].copy()
    scale = base["scale"]; sx, sy = base["scale_xy"]
    h, w = mask.shape
    matrices = (
        np.eye(3),
        np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1.0]]),
        np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]]),
        np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1.0]]),
    )
    rgb = np.rot90(rgb, rotation) if rgb is not None else None
    mask, context = (np.rot90(a, rotation) for a in (mask, context))
    factors = {f: np.rot90(m, rotation) for f, m in factors.items()}
    if d_anchors is not None:
        d_anchors = np.rot90(d_anchors, rotation)
    affine = matrices[rotation] @ affine
    if flip_lr:
        rgb = np.fliplr(rgb) if rgb is not None else None
        mask, context = (np.fliplr(a) for a in (mask, context))
        factors = {f: np.fliplr(m) for f, m in factors.items()}
        if d_anchors is not None:
            d_anchors = np.fliplr(d_anchors)
        affine = np.array([[-1, 0, mask.shape[1] - 1], [0, 1, 0], [0, 0, 1.0]]) @ affine
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise PlacementError("D resize removed the complete support")
    # Row endpoints contain every extreme point, avoiding a hull over millions of pixels.
    rows = np.flatnonzero(mask.any(axis=1))
    left = mask[rows].argmax(axis=1)
    right = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    endpoints = np.concatenate((np.column_stack((left, rows)), np.column_stack((right, rows))))
    try:
        hull = endpoints[ConvexHull(endpoints).vertices]
    except QhullError:
        hull = endpoints
    center, radius = _enclosing_circle(hull)
    rx0, ry0, rx1, ry1 = asset["source_roi_bbox_xyxy"]
    x0, y0, _, _ = asset["original_bbox_xyxy"]
    source_center = affine @ np.array([(rx0 + rx1 - 1) / 2 - x0,
                                      (ry0 + ry1 - 1) / 2 - y0, 1.0])
    return _View(rgb, mask, context, ys, xs, hull, affine, float(scale), (sx, sy), rotation, flip_lr,
                 center, radius, factors, component_preservation, d_anchors, anchor_metadata, source_center[:2])


def _view(asset: dict[str, Any], scale: float, rotation: int, flip_lr: bool) -> _View:
    """Public exact materialized view; audit and native CFG retain this path."""
    return _orient_scale_base(asset, _prepare_scale_base(asset, scale), rotation, flip_lr)


def _materialize_legacy_rgb(asset: dict[str, Any], view: _View) -> None:
    """Restore the original resize -> rot90 -> flip RGB, once after selection."""
    if view.rgb is not None:
        return
    if view.rasterization is not None:
        raise PlacementError("Legacy RGB materialization cannot handle fine affine views")
    rgb = asset["rgb"]
    if view.scale != 1.0:
        h, w = asset["mask"].shape
        nw, nh = max(1, round(w * view.scale)), max(1, round(h * view.scale))
        rgb = _resize_valid_rgb(rgb, asset["context_mask"], (nw, nh))
    rgb = np.rot90(rgb, view.rotation)
    if view.flip_lr:
        rgb = np.fliplr(rgb)
    if rgb.dtype != np.uint8 or rgb.shape != (*view.mask.shape, 3):
        raise PlacementError("Deferred legacy RGB frame differs from selected geometry")
    view.rgb = rgb


def _fine_view(asset: dict[str, Any], scale: float, clockwise_degrees: float,
               render_rgb: bool = True) -> _View:
    """D-only similarity raster, with no source-support crop or silent clipping.

    Source pixel centers map by affine. Pillow evaluates output pixel centers
    using corner coordinates, so its inverse offset includes the declared .5
    correction. The complete transformed crop canvas is retained, including its
    invalid zero padding; circle containment is checked afterwards.
    """
    if set(_factor_masks(asset)) != {"D"}:
        raise PlacementError("Fine rotation/scaling is permitted only for D-only bundles; native F/G/C must not change")
    if not np.isfinite(scale) or not 0 < scale <= 1.10 or not np.isfinite(clockwise_degrees):
        raise PlacementError("Invalid bounded D-only similarity transform")
    mask, context = asset["mask"], asset["context_mask"]
    h, w = mask.shape
    theta = math.radians(clockwise_degrees)
    linear = scale*np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    linear[np.abs(linear) < 1e-12] = 0
    corners = np.array([[-.5, -.5], [w-.5, -.5], [-.5, h-.5], [w-.5, h-.5]]) @ linear.T
    low = np.floor(corners.min(axis=0)-2).astype(int)
    high = np.ceil(corners.max(axis=0)+2).astype(int)
    shape_hw = (int(high[1]-low[1]+1), int(high[0]-low[0]+1))
    affine = np.eye(3); affine[:2, :2] = linear; affine[:2, 2] = -low
    inverse = np.linalg.inv(linear)
    offset = inverse @ low + .5 - .5*inverse.sum(axis=1)
    coefficients = [float(inverse[0,0]), float(inverse[0,1]), float(offset[0]),
                    float(inverse[1,0]), float(inverse[1,1]), float(offset[1])]
    ids, count = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    transformed_ids = _affine_array(ids.astype(np.int32), shape_hw, coefficients, Image.Resampling.NEAREST)
    counts = np.bincount(transformed_ids.ravel(), minlength=count+1)
    missing = (np.flatnonzero(counts[1:] == 0)+1).tolist()
    if missing:
        raise _ComponentLossError(f"D fine affine would remove complete source components {missing}")
    support = transformed_ids > 0
    anchors = _affine_array(asset["source_d_boundary_anchors"].astype(np.uint8), shape_hw,
                            coefficients, Image.Resampling.NEAREST) > 0
    missing_anchors = (np.flatnonzero(np.bincount(transformed_ids[anchors], minlength=count+1)[1:] == 0)+1).tolist()
    if missing_anchors:
        raise _ComponentLossError(f"D fine affine would remove source component boundary anchors {missing_anchors}")
    valid = _affine_array(context.astype(np.uint8), shape_hw, coefficients, Image.Resampling.NEAREST) > 0
    if (support & ~valid).any():
        raise PlacementError("Fine affine mask/context nearest maps disagree")
    ys, xs = np.nonzero(support)
    rows = np.flatnonzero(support.any(axis=1))
    ends = np.concatenate((np.column_stack((support[rows].argmax(axis=1), rows)),
        np.column_stack((support.shape[1]-1-support[rows, ::-1].argmax(axis=1), rows))))
    try:
        hull = ends[ConvexHull(ends).vertices]
    except QhullError:
        hull = ends
    enclosing_center, enclosing_radius = _enclosing_circle(hull)
    rgb = (_affine_valid_rgb(asset["rgb"], context, shape_hw, coefficients) if render_rgb
           else np.zeros((*shape_hw, 3), np.uint8))
    rx0, ry0, rx1, ry1 = asset["source_roi_bbox_xyxy"]
    x0, y0, _, _ = asset["original_bbox_xyxy"]
    source_center = affine @ np.array([(rx0+rx1-1)/2-x0, (ry0+ry1-1)/2-y0, 1.])
    preservation = {"required": True, "all_selected_components_retained": True, "connectivity": 8,
        "source_component_count": int(count), "visible_source_component_count": int(count),
        "method": "same Pillow affine NEAREST transform of source 8-connected component ID raster",
        "source_components": [{"source_component_id": i, "transformed_visible_pixels": int(counts[i])}
                              for i in range(1, count+1)],
        "output_8connected_region_count": int(label(support, structure=np.ones((3,3), np.uint8))[1]),
        "all_component_boundary_anchors_retained": True}
    rasterization = {"schema": "eafd.D_similarity_Pillow_affine.v1",
        "source_crop_shape_hw": [h, w], "output_shape_hw": list(shape_hw),
        "pillow_inverse_affine_coefficients": coefficients,
        "source_crop_to_view_affine": affine.tolist(),
        "rotation_degrees_clockwise_image": float(clockwise_degrees), "uniform_scale": float(scale),
        "mask_sampling": "Pillow AFFINE NEAREST mode I; source and output pixel centers",
        "Pillow_offset_rule": "inverse forward affine offset +0.5 -0.5*inverse_linear_row_sum",
        "rgb_sampling": "premultiplied valid-only BILINEAR; normalize by interpolated source-valid weights",
        "context_sampling": "same affine NEAREST as labels",
        "full_transformed_crop_canvas_retained": True, "source_mask_fill_trim_or_warp": False}
    return _View(rgb, support, valid, ys, xs, hull, affine, float(scale), (float(scale), float(scale)),
        -float(clockwise_degrees)/90, False, enclosing_center, enclosing_radius, {"D": support},
        preservation, anchors, asset["source_d_boundary_anchor_metadata"], source_center[:2],
        rasterization=rasterization)


def _inside_circle(view: _View, origin: tuple[int, int], size: int) -> bool:
    p = view.hull + np.asarray(origin)
    if (p < 0).any() or (p >= size).any():
        return False
    return bool((((p - (size - 1) / 2) ** 2).sum(axis=1) <= (size / 2) ** 2).all())


def _edge_origin(view: _View, start: tuple[int, int], direction: float, size: int) -> tuple[int, int] | None:
    if not _inside_circle(view, start, size):
        return None
    dx, dy = math.cos(direction), math.sin(direction)
    lo, hi, best = 0.0, size * 2.0, start
    for _ in range(16):
        step = (lo + hi) / 2
        origin = (round(start[0] + dx * step), round(start[1] + dy * step))
        if _inside_circle(view, origin, size):
            best, lo = origin, step
        else:
            hi = step
    return best


def _origin(view: _View, rng: np.random.Generator, attempt: int, size: int, edge: bool,
            specific_d: bool = False, boundary_band: float = 32) -> tuple[int, int] | None:
    support_xmin, support_ymin, support_xmax, support_ymax = _support_bounds(view)
    xmin, xmax = -support_xmin, size - 1 - support_xmax
    ymin, ymax = -support_ymin, size - 1 - support_ymax
    if xmin > xmax or ymin > ymax:
        return None
    center = (round((size - 1) / 2 - view.enclosing_center_xy[0]),
              round((size - 1) / 2 - view.enclosing_center_xy[1]))
    if edge and view.d_anchors is not None:
        if view.anchor_origins is None:
            ay, ax = _anchor_coordinates(view)
            points = np.column_stack((ax, ay)).astype(np.float64)
            # Deterministic fit sample only; the acceptance check uses every
            # transformed anchor, including unsampled pixels.
            if len(points) > 2048:
                points = points[np.linspace(0, len(points) - 1, 2048, dtype=int)]
            target_center = np.array([(size - 1) / 2] * 2)
            start = target_center - view.source_roi_center_xy
            candidates = [tuple(int(round(v)) for v in start)]
            mean_delta = points.mean(axis=0) - view.source_roi_center_xy
            initial_radius = float(np.linalg.norm(mean_delta))
            fit_start = start
            if float(np.median(np.linalg.norm(points - view.source_roi_center_xy, axis=1))) < size / 4:
                # For a compact closest-band fallback, avoid the stationary
                # circle-center solution of radial least squares. Keep the
                # source radial direction when available.
                direction = mean_delta / initial_radius if initial_radius > 1e-8 else np.array([1.0, 0.0])
                fit_start = start + direction * (size / 2 - 24 - initial_radius)
            fitted = []
            for gap in (16.0, 24.0, 32.0, 8.0, 40.0):
                optimum = least_squares(lambda origin: np.linalg.norm(points + origin - target_center, axis=1)
                                        - (size / 2 - gap), fit_start, max_nfev=80,
                                        loss="soft_l1", f_scale=8.0)
                base = np.rint(optimum.x).astype(int)
                fitted.append(base)
                candidate = tuple(map(int, base))
                if candidate not in candidates:
                    candidates.append(candidate)
            for dx, dy in ((4, 0), (-4, 0), (0, 4), (0, -4), (8, 0), (-8, 0), (0, 8), (0, -8)):
                for base in fitted:
                    candidate = (int(base[0] + dx), int(base[1] + dy))
                    if candidate not in candidates:
                        candidates.append(candidate)
            view.anchor_origins = candidates
        if attempt < len(view.anchor_origins):
            return view.anchor_origins[attempt]
        return None
    if specific_d:
        d = view.factor_masks["D"]
        rows = np.flatnonzero(d.any(axis=1))
        endpoints = np.concatenate((np.column_stack((d[rows].argmax(axis=1), rows)),
                                    np.column_stack((d.shape[1] - 1 - d[rows, ::-1].argmax(axis=1), rows))))
        try:
            endpoints = endpoints[ConvexHull(endpoints).vertices]
        except QhullError:
            pass
        # Anchor an actual transferred D endpoint near the target rim. The full
        # complete bundle still has to pass containment and collision checks.
        radii = ((endpoints - view.enclosing_center_xy) ** 2).sum(axis=1)
        order = np.argsort(-radii, kind="stable")
        point = endpoints[order[(attempt // 2) % len(order)]]
        delta = point - view.enclosing_center_xy
        angle = float(math.atan2(delta[1], delta[0])) if np.any(delta) else float(rng.uniform(0, 2 * math.pi))
        if attempt % 2 == 0:
            depth = min(boundary_band / 2, 16.0)
            target = (size - 1) / 2 + (size / 2 - depth) * np.array([math.cos(angle), math.sin(angle)])
            return tuple(int(round(q)) for q in target - point)
        return _edge_origin(view, center, angle + float(rng.uniform(-0.35, 0.35)), size)
    if edge:
        # Centred full support first, then alternate with random feasible translations.
        start = center if attempt % 2 == 0 else (int(rng.integers(xmin, xmax + 1)), int(rng.integers(ymin, ymax + 1)))
        return _edge_origin(view, start, float(rng.uniform(0, 2 * math.pi)), size)
    if attempt == 0:
        return center
    return int(rng.integers(xmin, xmax + 1)), int(rng.integers(ymin, ymax + 1))


def _raster_rejection026(view, origin, occupied, circle):
    """Exact circle-first support tests with bounded temporary raster memory.

    Called only after _inside_circle validates support bounds. A context crop
    may extend beyond the canvas, therefore slices use the SUPPORT bbox only.
    False mask pixels never reject. Source arrays and RNG are never modified.
    """
    n = len(view.xs)
    xmin, ymin, xmax, ymax = _support_bounds(view)
    bbox_pixels = (xmax - xmin + 1) * (ymax - ymin + 1)
    if n <= 8192 or n * 32 < bbox_pixels:
        px, py = view.xs + origin[0], view.ys + origin[1]
        if not circle[py, px].all():
            return "geometry"
        return "overlap" if occupied[py, px].any() else None
    ox, oy = origin
    width = xmax - xmin + 1
    # At most 64 KiB per boolean temporary regardless of source dimensions.
    rows_per_chunk = max(1, 65536 // width)
    for y in range(ymin, ymax + 1, rows_per_chunk):
        stop = min(ymax + 1, y + rows_per_chunk)
        support = view.mask[y:stop, xmin:xmax + 1]
        target = circle[y + oy:stop + oy, xmin + ox:xmax + 1 + ox]
        if (support & ~target).any():
            return "geometry"
    for y in range(ymin, ymax + 1, rows_per_chunk):
        stop = min(ymax + 1, y + rows_per_chunk)
        support = view.mask[y:stop, xmin:xmax + 1]
        target = occupied[y + oy:stop + oy, xmin + ox:xmax + 1 + ox]
        if (support & target).any():
            return "overlap"
    return None


def _find_legacy(asset: dict[str, Any], occupied: np.ndarray, circle: np.ndarray,
          rng: np.random.Generator, config: dict[str, Any], *,
          defer_D_rgb: bool = False) -> tuple[_View, tuple[int, int], dict[str, Any]]:
    factor, size = asset["factor"], occupied.shape[0]
    attempts = int(config.get("max_attempts", 96))
    if attempts < 8:
        raise PlacementError("max_attempts must be at least eight to examine native orientations")
    coarse_cfg_fallback023 = config.get("coarse_cfg_fallback023", False)
    if not isinstance(coarse_cfg_fallback023, bool):
        raise PlacementError("coarse_cfg_fallback023 must be a boolean")
    min_scale = float(config.get("d_min_scale", 0.65))
    step = float(config.get("d_scale_step", 0.025))
    if not 0 < min_scale <= 1 or not 0 < step <= 0.25:
        raise PlacementError("Invalid bounded D scaling policy")
    scales = [1.0]
    included = _factor_masks(asset)
    has_cfg = bool(set(included) & {"C", "F", "G"})
    has_companion_d = factor != "D" and "D" in included
    needs_edge = "D" in included
    specific_d = needs_edge and not np.array_equal(included["D"], asset["mask"])
    boundary_band = float(config.get("d_boundary_band_px", 32))
    if not 0 < boundary_band <= 32:
        raise PlacementError("D boundary band must be positive and at most32 pixels")
    if set(included) == {"D"}:
        scales.extend(float(round(q, 8)) for q in np.arange(1 - step, min_scale - 1e-8, -step))
        if scales[-1] > min_scale + 1e-8:
            scales.append(min_scale)
        if "_bounded_D_legacy_scales" in config:
            scales = [float(s) for s in config["_bounded_D_legacy_scales"]]
            if not scales or scales[0] != 1.0 or any(not min_scale <= s <= 1.0 for s in scales):
                raise PlacementError("Invalid bounded legacy D fallback scales")
    orientation_order = rng.permutation(8).tolist()
    tried = 0
    failures = {"geometry": 0, "overlap": 0, "boundary": 0, "boundary_anchor": 0,
                "component_loss": 0, "enclosing_circle_impossible": 0}
    rejected_component_loss_scales = []
    for scale in scales:
        views: dict[int, _View] = {}
        prepared_scale = None
        for attempt in range(attempts):
            tried += 1
            orientation = orientation_order[attempt % 8]
            if orientation not in views:
                try:
                    if set(included) == {"D"}:
                        if prepared_scale is None:
                            prepared_scale = _prepare_scale_base(asset, scale, render_rgb=not defer_D_rgb)
                        views[orientation] = _orient_scale_base(asset, prepared_scale, orientation // 2, bool(orientation % 2))
                    else:
                        views[orientation] = _view(asset, scale, orientation // 2, bool(orientation % 2))
                except _ComponentLossError as exc:
                    failures["component_loss"] += 1
                    rejected_component_loss_scales.append({"scale": scale, "reason": str(exc)})
                    # Resize precedes rotation/flip, so all orientations at this
                    # scale lose the same component. Try the next bounded scale.
                    break
            view = views[orientation]
            if view.enclosing_radius > size/2 + 1e-8:
                # Exact current raster MEC is invariant to all remaining 90deg
                # rotations/flips. No translation can fit this tested scale.
                failures["enclosing_circle_impossible"] += 1
                break
            origin = _origin(view, rng, attempt // 8, size, needs_edge, specific_d, boundary_band)
            if origin is None or not _inside_circle(view, origin, size):
                failures["geometry"] += 1
                continue
            rejection026 = _raster_rejection026(view, origin, occupied, circle)
            if rejection026 is not None:
                failures[rejection026] += 1
                continue
            px, py = view.xs + origin[0], view.ys + origin[1]
            radius = np.hypot(px - (size - 1) / 2, py - (size - 1) / 2)
            edge_radius = radius
            if needs_edge:
                dy, dx = _d_coordinates(view)
                edge_radius = np.hypot(dx + origin[0] - (size - 1) / 2, dy + origin[1] - (size - 1) / 2)
            edge_pixels = int((size / 2 - edge_radius <= boundary_band).sum())
            if needs_edge and edge_pixels == 0:
                failures["boundary"] += 1
                continue
            anchor_validation = None
            if needs_edge:
                ay, ax = _anchor_coordinates(view)
                anchor_gap = size / 2 - np.hypot(ax + origin[0] - (size - 1) / 2,
                                               ay + origin[1] - (size - 1) / 2)
                inside_anchor_band = (anchor_gap >= 0) & (anchor_gap <= 64.0)
                if not inside_anchor_band.all():
                    failures["boundary_anchor"] += 1
                    continue
                anchor_validation = {
                    "policy": "source_roi_D_anchor_all_within_output64_v1",
                    "source_anchor_pixels": int(asset["source_d_boundary_anchors"].sum()),
                    "transformed_anchor_pixels": len(ax), "anchor_boundary_band_px": 64.0,
                    "required_fraction": 1.0, "inside_band_pixels": int(inside_anchor_band.sum()),
                    "inside_band_fraction": 1.0,
                    "minimum_radial_boundary_gap_pixels": float(anchor_gap.min()),
                    "maximum_radial_boundary_gap_pixels": float(anchor_gap.max()),
                    "mean_radial_boundary_gap_pixels": float(anchor_gap.mean()),
                    "source_anchor_definition": view.d_anchor_metadata,
                    "all_transformed_anchors_checked": True,
                    "source_anchor_completeness_requires_independent_source_validation": True,
                    "candidate_origin_method": "source ROI bbox center then robust radial anchor fit; no factor warping",
                    "fit_sample_limit": 2048,
                }
            return view, origin, {
                "placement_attempts": tried,
                "attempts_at_selected_scale": attempt + 1,
                "attempts_per_scale_limit": attempts,
                "failed_candidate_reasons": failures,
                "rejected_component_loss_scales": rejected_component_loss_scales,
                "D_boundary_anchor_validation": anchor_validation,
                "native_scale_attempts": min(tried, attempts),
                "edge_fit": needs_edge,
                "edge_fit_reason": ("native_scale_companion_D_boundary_placement" if has_companion_d else
                                    "native_scale_interior_placement" if factor != "D" else
                                    "native_scale_boundary_placement" if scale == 1 else
                                    "native_and_larger_tested_scales_failed_complete_mask_circle_edge_fit"),
                "edge_required_by": "companion_D" if has_companion_d else "primary_D" if factor == "D" else None,
                "d_scaling_forbidden_by_native_companions": factor == "D" and has_cfg,
                "native_CFG_included": has_cfg,
                "patch_scaling_permitted": set(included) == {"D"},
                "d_scale_search_step": step if set(included) == {"D"} else None,
                "d_min_scale": (1.0 if has_cfg else min_scale) if needs_edge else None,
                "d_boundary_band_pixels": edge_pixels if needs_edge else None,
                "d_boundary_band_px": boundary_band if needs_edge else None,
                "D_support_minimum_radial_boundary_gap_pixels": float(size / 2 - edge_radius.max()) if needs_edge else None,
                "minimum_radial_boundary_gap_pixels": float(size / 2 - radius.max()),
                "support_minimum_enclosing_circle_radius_pixels": float(view.enclosing_radius),
            }
    if coarse_cfg_fallback023 and not needs_edge and has_cfg and set(included).issubset({"C", "F", "G"}):
        return find_native_cfg_after_legacy_miss(
            asset, occupied, circle, rng, legacy_attempts=tried,
            legacy_failure_reasons=failures, block=8, exact_trials_per_orientation=8)
    companion_reason = " D scaling is forbidden because included F/G/C factors must retain native scale." if factor == "D" and has_cfg else ""
    raise PlacementError(f"{factor} donor {asset['donor_id']} cannot fit without clipping or overlap; "
                         f"tested {tried} placements, scale range {scales[0]}..{scales[-1]}; {failures}.{companion_reason}")


def _D_rim_details(view: _View, origin: tuple[int, int], circle: np.ndarray) -> dict[str, Any]:
    # Shared public raster definition; the texture extension and validator use
    # this same function. No separate angular-bin approximation is accepted.
    from .d_boundary_fill import radial_rim_metrics
    d = np.zeros_like(circle)
    yy, xx = np.nonzero(view.factor_masks["D"])
    d[yy+origin[1], xx+origin[0]] = True
    metrics, support = radial_rim_metrics(d, circle, include_support=True)
    result = dict(metrics)
    result["candidate_radial_rim_support_pixels"] = int(support.sum())
    result["candidate_radial_rim_support_over_base_D"] = float(support.sum()/d.sum())
    result["one_pass_support_is_not_final_extension_acceptance"] = True
    return result


def _rim_rank(metrics: dict[str, Any]) -> tuple:
    gap = float(metrics["radial_gap_px"]["max"])
    area = float(metrics["candidate_radial_rim_support_over_base_D"])
    return (not metrics["strict_zero_rim"], not (gap <= 32.0 and area <= .25), gap, area,
            -int(metrics["contact_rays"]))


def _find_D_fine(asset: dict[str, Any], occupied: np.ndarray, circle: np.ndarray,
                  rng: np.random.Generator, config: dict[str, Any]) -> tuple[_View, tuple[int, int], dict[str, Any]]:
    """Bounded fine search plus a measured feasible legacy fallback.

    No rim is filled here. The later extension stage must independently enforce
    its limits and reach exact rim0; a partial best result is honestly marked.
    """
    size = len(circle); radius = size/2; c = (size-1)/2
    contact = asset.get("source_d_roi_contact_mask")
    if not isinstance(contact, np.ndarray) or contact.dtype != bool or contact.shape != asset["mask"].shape:
        raise PlacementError("Fine D fit requires source_d_roi_contact_mask from full-native ROI 4-neighbour boundary")
    if (contact & ~asset["mask"]).any():
        raise PlacementError("D source ROI contact pixels must belong to selected D")
    minimum = float(config.get("d_min_scale", .65))
    maximum = float(config.get("d_fine_max_scale", 1.10))
    limit = int(config.get("d_fine_max_candidates", 54))
    if not 0 < minimum <= 1 <= maximum <= 1.10 or not 1 <= limit <= 81:
        raise PlacementError("Invalid bounded D fine-fit scale/candidate policy")
    native = _view(asset, 1.0, 0, False)
    fit_info = {"policy": "native_D_exterior_similarity_fine_v1", "source_contact_pixels": int(contact.sum()),
                "source_contact_definition": "full native selected D intersect ROI 4-neighbour inner boundary; zero padding",
                "fitting_thick32px_anchors": False, "min_scale": minimum, "max_scale": maximum,
                "candidate_limit": limit, "fine_angles_clockwise_degrees": [0.0, -1.0, 1.0],
                "uniform_scale_only": True, "no_crop_fill_or_warp": True,
                "circle_fit_rotation_invariant": True, "angle_purpose": "raster phase and future arrangement only",
                "partial_fit_does_not_establish_zero_rim": True}
    centers = []
    if contact.any():
        cy, cx = np.nonzero(contact); points = np.column_stack((cx,cy)).astype(float)
        if len(points) > 2048:
            points = points[np.linspace(0,len(points)-1,2048,dtype=int)]
        start = native.source_roi_center_xy
        rlo, rhi = radius/maximum, radius/minimum
        initial = float(np.clip(np.linalg.norm(points-start,axis=1).mean(),rlo,rhi))
        def objective(v):
            residual = np.linalg.norm(points-v[:2],axis=1)-v[2]
            outside = np.maximum(np.linalg.norm(native.hull-v[:2],axis=1)-v[2],0)
            return np.r_[residual, 50*outside]
        opt = least_squares(objective, np.r_[start,initial],
                            bounds=(np.r_[start-300,rlo],np.r_[start+300,rhi]), max_nfev=60)
        rr = max(float(opt.x[2]),float(np.linalg.norm(native.hull-opt.x[:2],axis=1).max()))
        centers = [(opt.x[:2],rr,"source_contact_circle_fit"),
                   (start,max(initial,float(np.linalg.norm(native.hull-start,axis=1).max())),"source_ROI_center")]
        fit_info.update({"fit_success":bool(opt.success),"fit_nfev":int(opt.nfev),
                         "fit_center_source_crop_xy":opt.x[:2].tolist(),"fit_radius_source_px":rr,
                         "sampled_contact_pixels":len(points)})
    else:
        fit_info["fine_fit_skipped_reason"] = "No actual source D/ROI boundary-contact pixels; no invented exterior evidence"
    # Keep a feasible old-style result as a comparison/control. This is bounded
    # to three scales and 16 origins/scale, not an unbounded retry fallback.
    legacy_scales = [1.0]
    for scale in (.95,.90):
        if scale >= minimum:
            legacy_scales.append(scale)
    fallback_config = dict(config, max_attempts=16, _bounded_D_legacy_scales=legacy_scales)
    best = None; best_key = None; legacy_error = None
    try:
        vv, oo, ss = _find_legacy(asset,occupied,circle,rng,fallback_config,defer_D_rgb=True)
        mm = _D_rim_details(vv,oo,circle)
        best=(vv,oo,ss,mm);best_key=_rim_rank(mm)
    except PlacementError as exc:
        legacy_error=str(exc)
    cache = {}; rejected = {}; attempted=0; exact=0
    angles=(0.,-1.,1.)
    jitter=((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1))
    candidates=[]
    # Rotate the padding choice through each angle/center/jitter tuple. The
    # first54 candidates cover all nine XY jitters rather than accidentally
    # spending the entire default budget on X-only translations.
    for padding_round in range(3):
        for ji,(dx,dy) in enumerate(jitter):
            for ci,(center,rr,reason) in enumerate(centers):
                for ai,angle in enumerate(angles):
                    padding=(0.,.5,1.)[(ji+ci+ai+padding_round)%3]
                    scale=(radius-padding)/rr
                    if minimum <= scale <= maximum:
                        candidates.append((center,scale,angle,dx,dy,reason,padding))
    for center,scale,angle,dx,dy,reason,padding in candidates[:limit]:
        attempted += 1; key=(scale,angle)
        if key not in cache:
            try:
                cache[key]=_fine_view(asset,scale,angle,render_rgb=False)
            except _ComponentLossError:
                cache[key]=None
        view=cache[key]
        failure=None
        if view is None:
            failure="source_component_or_anchor_loss"
        elif view.enclosing_radius > radius+1e-8:
            failure="enclosing_circle_impossible"
        if failure:
            rejected[failure]=rejected.get(failure,0)+1;continue
        mapped=view.affine@np.r_[center,1.]
        origin=(int(round(c-mapped[0]))+dx,int(round(c-mapped[1]))+dy)
        if not _inside_circle(view,origin,size):
            rejected["geometry"]=rejected.get("geometry",0)+1;continue
        py,px=view.ys+origin[1],view.xs+origin[0]
        if not circle[py,px].all() or occupied[py,px].any():
            rejected["outside_or_overlap"]=rejected.get("outside_or_overlap",0)+1;continue
        ay,ax=_anchor_coordinates(view)
        gaps=radius-np.hypot(ax+origin[0]-c,ay+origin[1]-c)
        if not ((gaps>=0)&(gaps<=64)).all():
            rejected["boundary_anchor"]=rejected.get("boundary_anchor",0)+1;continue
        edge=radius-np.hypot(px-c,py-c)
        if not (edge<=32).any():
            rejected["boundary"]=rejected.get("boundary",0)+1;continue
        mm=_D_rim_details(view,origin,circle);rank=_rim_rank(mm)
        exact += int(mm["strict_zero_rim"])
        if best_key is not None and rank >= best_key:
            continue
        anchor_check={"policy":"source_roi_D_anchor_all_within_output64_v1",
            "source_anchor_pixels":int(asset["source_d_boundary_anchors"].sum()),
            "transformed_anchor_pixels":len(ax),"anchor_boundary_band_px":64.,"required_fraction":1.,
            "inside_band_pixels":len(ax),"inside_band_fraction":1.,
            "minimum_radial_boundary_gap_pixels":float(gaps.min()),
            "maximum_radial_boundary_gap_pixels":float(gaps.max()),
            "mean_radial_boundary_gap_pixels":float(gaps.mean()),
            "source_anchor_definition":view.d_anchor_metadata,"all_transformed_anchors_checked":True,
            "source_anchor_completeness_requires_independent_source_validation":True,
            "candidate_origin_method":"fit actual D/source ROI exterior contact; bounded similarity affine",
            "fit_sample_limit":2048}
        ss={"placement_attempts":attempted,"attempts_at_selected_scale":attempted,
            "attempts_per_scale_limit":limit,"failed_candidate_reasons":dict(rejected),
            "rejected_component_loss_scales":[],"D_boundary_anchor_validation":anchor_check,
            "native_scale_attempts":None,"native_legacy_attempt_limit":16,
            "edge_fit":True,"edge_fit_reason":"bounded_D_only_exterior_similarity_fit",
            "edge_required_by":"primary_D","d_scaling_forbidden_by_native_companions":False,
            "native_CFG_included":False,"patch_scaling_permitted":True,
            "d_scale_search_step":None,"d_min_scale":minimum,"d_max_scale":maximum,
            "d_boundary_band_pixels":int((edge<=32).sum()),"d_boundary_band_px":32.,
            "D_support_minimum_radial_boundary_gap_pixels":float(edge.min()),
            "minimum_radial_boundary_gap_pixels":float(edge.min()),
            "support_minimum_enclosing_circle_radius_pixels":float(view.enclosing_radius),
            "fine_fit_center_choice":reason,"fine_fit_radius_padding_output_px":padding}
        best=(view,origin,ss,mm);best_key=rank
    fit_info.update({"fine_candidates_attempted":attempted,"unique_fine_rasters":len(cache),
                    "rejected_fine_candidates":rejected,"exact_zero_rim_candidates":exact,
                    "legacy_fallback_scales":legacy_scales,"legacy_fallback_error":legacy_error,
                    "ranking":"exact rim0, then within proposed32px/25percent one-pass support bounds, then max radial gap, support area fraction, contact rays",
                    "one_pass_rim_bounds_do_not_authorize_final_extension":True})
    if best is None:
        raise PlacementError(f"D fine and bounded legacy searches found no nonclipping component-preserving candidate: {fit_info}")
    view,origin,search,metrics=best
    if view.rasterization is not None:
        view.rgb=_affine_valid_rgb(asset["rgb"],asset["context_mask"],view.mask.shape,
                                  view.rasterization["pillow_inverse_affine_coefficients"])
    else:
        _materialize_legacy_rgb(asset, view)
    search["D_fine_fit_search"]=fit_info
    search["D_boundary_rim_before_fill"]=metrics
    search["D_boundary_exact_zero_rim_before_fill"]=bool(metrics["strict_zero_rim"])
    return view,origin,search


def _find(asset: dict[str, Any], occupied: np.ndarray, circle: np.ndarray,
          rng: np.random.Generator, config: dict[str, Any]) -> tuple[_View, tuple[int, int], dict[str, Any]]:
    included=_factor_masks(asset)
    if config.get("d_fine_fit_enabled", False) and set(included)=={"D"}:
        return _find_D_fine(asset,occupied,circle,rng,config)
    view,origin,search=_find_legacy(asset,occupied,circle,rng,config)
    if config.get("d_fine_fit_enabled", False) and "D" in included:
        metrics=_D_rim_details(view,origin,circle)
        search["D_boundary_rim_before_fill"]=metrics
        search["D_boundary_exact_zero_rim_before_fill"]=bool(metrics["strict_zero_rim"])
        search["D_fine_fit_search"]={"fine_candidates_attempted":0,
            "fine_fit_skipped_reason":"Native C/F/G companions forbid scaling and arbitrary-angle raster transforms"}
    return view,origin,search


def _blend(canvas: np.ndarray, view: _View, origin: tuple[int, int], occupied: np.ndarray,
           circle: np.ndarray, feather: float, *,
           actual_valid_surface: np.ndarray | None = None,
           pasted_context_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Paste real source support without blending against provisional RGB.

    If supplied, actual_valid_surface is updated in place for exactly those
    previously empty pixels receiving a complete source RGB value. The caller
    owns this internal working mask; public input validity is copied first.
    """
    if actual_valid_surface is None:
        actual_valid_surface = circle.copy()
    if (not isinstance(actual_valid_surface, np.ndarray) or actual_valid_surface.dtype != bool
            or actual_valid_surface.shape != circle.shape or (actual_valid_surface & ~circle).any()):
        raise PlacementError("actual_valid_surface must be bool HW entirely within the circle")
    if pasted_context_mask is not None and (not isinstance(pasted_context_mask,np.ndarray)
            or pasted_context_mask.dtype != bool or pasted_context_mask.shape != circle.shape
            or pasted_context_mask.any()):
        raise PlacementError("pasted_context_mask collector must be an empty bool HW mask")
    ox, oy = origin
    h, w = view.mask.shape
    size = len(circle)
    x0, y0, x1, y1 = max(0, ox), max(0, oy), min(size, ox + w), min(size, oy + h)
    sx0, sy0 = x0 - ox, y0 - oy
    sl = np.s_[sy0:sy0 + y1 - y0, sx0:sx0 + x1 - x0]
    src, core, context = view.rgb[sl], view.mask[sl], view.context[sl]
    destination = canvas[y0:y1, x0:x1]
    existing = occupied[y0:y1, x0:x1]
    valid = circle[y0:y1, x0:x1]
    actual = actual_valid_surface[y0:y1, x0:x1]
    actual_before = actual.copy()
    clean_donor = context & ~core
    reference = actual & valid & ~existing & ~core
    local_reference_pixels = int(reference.sum())
    reference_rgb = destination
    reference_scope = "local_actual_valid_clean_surface"
    if local_reference_pixels < 16:
        # The source patch can legitimately land in a still-empty area. Use
        # real clean pixels elsewhere, never the provisional nearest RGB under
        # the patch and never previously pasted factor cores.
        reference = actual_valid_surface & circle & ~occupied
        reference[y0:y1, x0:x1] &= ~core
        reference_rgb = canvas
        reference_scope = "global_actual_valid_clean_surface_fallback"
    if int(clean_donor.sum()) < 16 or int(reference.sum()) < 16:
        raise PlacementError("Insufficient clean surface context; factor pixels are never a statistics fallback")
    try:
        adjusted, appearance = match_appearance(src, clean_donor, reference_rgb, reference,
                                                factor_core_mask=core, source_valid_mask=context)
    except ValueError as exc:
        raise PlacementError(f"Surface matching rejected the placement: {exc}") from exc
    if adjusted.shape != src.shape or adjusted.dtype != np.uint8:
        raise PlacementError("Surface matcher returned invalid RGB")
    if feather <= 0:
        alpha = core.astype(np.float32)
    else:
        distance = distance_transform_edt(~core)
        alpha = np.maximum(0.0, 1.0 - distance / feather).astype(np.float32)
        alpha[~context | ~valid | existing] = 0.0
        alpha[core] = 1.0
    if (core & (~valid | existing | ~context)).any():
        raise PlacementError("Attempted factor core clipping, occlusion, or invalid-source blend")
    # Feather against a real destination only. Where a genuine source-context
    # pixel reaches an empty destination, paste its full adjusted RGB instead
    # of mixing it with a temporary nearest-color placeholder.
    new_actual = (alpha > 0) & ~actual_before
    alpha[new_actual] = 1.0
    protected_before = destination[existing].copy()
    composited = np.clip(np.rint(adjusted * alpha[:, :, None] + destination * (1 - alpha[:, :, None])), 0, 255).astype(np.uint8)
    luma_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    core_luma_delta = (composited[core].astype(np.float64) - src[core].astype(np.float64)) @ luma_weights
    if core_luma_delta.size and float(np.max(np.abs(core_luma_delta))) > 1.0:
        raise PlacementError("Appearance changed original factor-core luminance beyond RGB rounding tolerance")
    if not np.array_equal(composited[existing], protected_before):
        raise PlacementError("Context changed a previously placed factor")
    canvas[y0:y1, x0:x1] = composited
    actual |= alpha > 0
    if pasted_context_mask is not None:
        pasted_context_mask[y0:y1,x0:x1] = (alpha > 0) & ~core
    return canvas, {"appearance": appearance,
                    "factor_core_luminance": {"policy": "preserve_geometry_transformed_original_Rec709_luma",
                        "intentional_brightening": False, "intentional_darkening": False,
                        "tolerance_from_RGB_rounding": 1.0,
                        "maximum_absolute_delta": float(np.max(np.abs(core_luma_delta))) if core_luma_delta.size else 0.0,
                        "brightened_over_tolerance_pixels": int((core_luma_delta > 1.0).sum()),
                        "darkened_over_tolerance_pixels": int((core_luma_delta < -1.0).sum())},
                    "clean_donor_context_pixels": int(clean_donor.sum()),
                    "clean_background_reference_pixels": int(reference.sum()),
                    "background_reference_scope": reference_scope,
                    "local_actual_clean_reference_pixels": local_reference_pixels,
                    "provisional_background_pixels_used_as_reference": 0,
                    "surface_validity": {
                        "policy": "actual_source_support_only_until_final_nearest_completion",
                        "actual_valid_pixels_in_crop_before": int(actual_before.sum()),
                        "actual_valid_pixels_in_crop_after": int(actual.sum()),
                        "new_actual_core_pixels": int((new_actual & core).sum()),
                        "new_actual_source_context_pixels": int((new_actual & ~core).sum()),
                        "new_actual_pixels_receive_full_source_RGB": True,
                        "new_actual_alpha_below_one_pixels": int((new_actual & (alpha != 1)).sum()),
                        "existing_actual_context_keeps_feather_blend": True,
                        "unfilled_pixels_in_crop_after": int((valid & ~actual).sum())},
                    "context_feather_pixels": float(feather),
                    "context_pasted_pixels": int(((alpha > 0) & ~core).sum()),
                    "factor_core_alpha": 1.0, "previous_factor_pixels_changed_by_context": 0,
                    "source_valid_context_enforced": True,
                    "source_context_definition": "native ROI excluding union of all four full score-evidence masks, with selected whole-component patch core restored; crop then same nearest geometry transform",
                    "pasted_context_geometry_definition": "EDT(~transformed_patch_core)<context_feather_px intersect transformed_source_context intersect circle excluding previous_patch_cores and current_core; empty when feather<=0",
                    "pasted_crop_xyxy": [x0, y0, x1, y1],
                    "transformed_context_crop_xyxy": [sx0, sy0, sx0 + x1 - x0, sy0 + y1 - y0]}


def _validate_planned_blend(view: _View, origin: tuple[int, int],
                            occupied: np.ndarray, circle: np.ndarray) -> None:
    """Cheap transformed-input checks before any later geometry can reject.

    Appearance's numerical/gamut checks remain in _blend and are not replaced
    by this preflight. No RGB, validity, RNG or mask is changed here.
    """
    if (not isinstance(view.rgb, np.ndarray) or view.rgb.dtype != np.uint8
            or view.rgb.ndim != 3 or view.rgb.shape[2] != 3):
        raise PlacementError("Planned factor RGB must be uint8 HWC RGB")
    if (not isinstance(view.mask, np.ndarray) or view.mask.dtype != bool
            or view.mask.shape != view.rgb.shape[:2]
            or not isinstance(view.context, np.ndarray) or view.context.dtype != bool
            or view.context.shape != view.mask.shape):
        raise PlacementError("Planned factor mask/context must be bool HW matching RGB")
    py, px = view.ys + origin[1], view.xs + origin[0]
    size = len(circle)
    if ((view.mask & ~view.context).any() or (py < 0).any() or (px < 0).any()
            or (py >= size).any() or (px >= size).any()
            or not circle[py, px].all() or occupied[py, px].any()):
        raise PlacementError("Attempted factor core clipping, occlusion, or invalid-source blend")


def _preflight_planned_D(planned, masks, circle, policy):
    """Bind the exact final contribution-ID owner order before RGB work."""
    from .d_boundary_fill import preflight_d_boundary, DBoundaryFillError
    for _, _, view, origin, _ in planned:
        for factor, support in view.factor_masks.items():
            yy, xx = np.nonzero(support)
            masks[factor][yy + origin[1], xx + origin[0]] = True
    owners = np.full(circle.shape, -1, np.int32)
    d_patches = sorted(((factor + "__D", view, origin)
                        for factor, _, view, origin, _ in planned if "D" in view.factor_masks),
                       key=lambda row: row[0])
    for owner, (_, view, origin) in enumerate(d_patches):
        yy, xx = np.nonzero(view.factor_masks["D"])
        yy, xx = yy + origin[1], xx + origin[0]
        if np.any(owners[yy, xx] >= 0):
            raise DBoundaryFillError("D_OWNER_COLLISION: base D parents overlap")
        owners[yy, xx] = owner
    if not np.array_equal(owners >= 0, masks["D"]):
        raise DBoundaryFillError("D_OWNER_COVERAGE: parent D masks do not cover base D")
    pure_d = masks["D"] & ~(masks["C"] | masks["F"] | masks["G"])
    return preflight_d_boundary(masks, circle, d_owner_map=owners, source_pure_d_mask=pure_d,
                               max_radial_gap_px=policy["max_radial_gap_px"],
                               max_extension_fraction=policy["max_extension_fraction"])


def place_factors(background_rgb: np.ndarray, assets: list[dict[str, Any]], seed: int,
                  config: dict[str, Any] | None = None, *,
                  background_valid_mask: np.ndarray | None = None,
                  d_boundary_policy: dict[str, Any] | None = None,
                  score_preflight_threshold: float | None = None) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Place full primaries and selected whole companions without relaxation.

    F/G/C use only 90 degree rotations, flips, and integer translations. With
    d_fine_fit_enabled, D-only patches compare bounded exterior-fit similarity
    candidates with a bounded legacy fallback and disclose their remaining rim.
    Otherwise D uses the legacy descending scale search. Neither search claims
    a global optimum. D with any included C/F/G cannot scale or use arbitrary
    rotations. Private provenance array maps must be
    removed and stored separately by the caller before JSON serialization.

    Geometry is planned for every factor before costly RGB matching. Successful
    plans replay the original blending order with the original preceding-core
    occupancy and actual-surface validity. On discarded combinations, a later
    geometry failure can now precede an earlier appearance numerical failure;
    source assets and cheap transformed-input invariants are still checked
    before rejection, and successful plans retain every strict _blend check.
    An optional D policy also runs mask-only boundary feasibility before RGB.
    Its private _D_boundary_preflight result must be removed from metadata and
    passed to fill_d_boundary by the caller; it is not a persisted authority.
    """
    config = dict(config or {})
    if not isinstance(background_rgb, np.ndarray) or background_rgb.dtype != np.uint8 or background_rgb.shape != (2048, 2048, 3):
        raise PlacementError("background_rgb must be uint8 RGB with shape (2048,2048,3)")
    if config.get("allow_factor_overlap", False) or config.get("placement_policy", {}).get("allow_factor_overlap", False):
        raise PlacementError("This placement implementation requires zero cross-patch primary-core overlap")
    factors = [a.get("factor") for a in assets]
    if len(factors) not in (3, 4) or set(factors) not in ({"D", "F", "G"}, {"D", "F", "G", "C"}) or len(set(factors)) != len(factors):
        raise PlacementError("Exactly one D, F and G, plus optional C, is required")
    by_factor = {a["factor"]: a for a in assets}
    if len({str(by_factor[f]["donor_id"]) for f in ("D", "F", "G")}) != 3:
        raise PlacementError("F, G and D must come from three distinct original donor IDs")
    for asset in assets:
        _validate_asset(asset)
    circle = _circle()
    if "circle_mask" in config:
        supplied = np.asarray(config["circle_mask"])
        if supplied.dtype != bool or supplied.shape != circle.shape or not np.array_equal(supplied, circle):
            raise PlacementError("circle_mask must match center=(size-1)/2,radius=size/2")
    if background_valid_mask is None:
        actual_valid_surface = circle.copy()
    else:
        if (not isinstance(background_valid_mask, np.ndarray) or background_valid_mask.dtype != bool
                or background_valid_mask.shape != circle.shape or not background_valid_mask.any()
                or (background_valid_mask & ~circle).any()):
            raise PlacementError("background_valid_mask must be nonempty bool HW entirely within the circle")
        actual_valid_surface = background_valid_mask.copy()
    initial_valid_pixels = int(actual_valid_surface.sum())
    feather = float(config.get("context_feather_px", 12))
    occupied = np.zeros(circle.shape, dtype=bool)
    rng = np.random.default_rng(seed)
    planned = []
    for factor in ("D", "F", "G", "C"):
        if factor not in by_factor:
            continue
        asset = by_factor[factor]
        view, origin, search = _find(asset, occupied, circle, rng, config)
        _validate_planned_blend(view, origin, occupied, circle)
        occupied[view.ys + origin[1], view.xs + origin[0]] = True
        planned.append((factor, asset, view, origin, search))

    # Geometry depends only on preceding cores, not on canvas RGB or pasted
    # context. Rebuild those same preceding cores during the original replay.
    occupied.fill(False)
    masks = {f: np.zeros(circle.shape, dtype=bool) for f in "CFGD"}
    boundary_preflight = (_preflight_planned_D(planned, masks, circle, d_boundary_policy)
                          if d_boundary_policy is not None else None)
    if score_preflight_threshold is not None:
        from .score_preflight import require_C_if_impossible, EarlyCRequired
        if d_boundary_policy is None:
            for _, _, view, origin, _ in planned:
                for factor, support in view.factor_masks.items():
                    yy, xx = np.nonzero(support)
                    masks[factor][yy + origin[1], xx + origin[0]] = True
        valid_lower = actual_valid_surface.copy()
        for mask in masks.values():
            valid_lower |= mask
        if boundary_preflight is not None:
            valid_lower |= boundary_preflight['extension']
        try:
            require_C_if_impossible(masks,circle,valid_lower,score_preflight_threshold)
        except EarlyCRequired as exc:
            exc.planned_sources = [{'primary_factor':factor,'donor_id':str(asset['donor_id']),
                                    'origin_xy':list(origin),'scale':view.scale}
                                   for factor,asset,view,origin,_ in planned]
            raise
        del valid_lower
    result = background_rgb.copy()
    placements = []
    contribution_masks: dict[str, np.ndarray] = {}
    primary_core_masks: dict[str, np.ndarray] = {}
    pasted_context_masks: dict[str, np.ndarray] = {}
    while planned:
        factor, asset, view, origin, search = planned.pop(0)
        pasted_context = np.zeros(circle.shape,dtype=bool)
        result, blending = _blend(result, view, origin, occupied, circle, feather,
                                  actual_valid_surface=actual_valid_surface,pasted_context_mask=pasted_context)
        pasted_context_masks[factor] = pasted_context
        py, px = view.ys + origin[1], view.xs + origin[0]
        occupied[py, px] = True
        primary_core = np.zeros(circle.shape, dtype=bool)
        primary_core[py, px] = True
        primary_core_masks[factor] = primary_core
        full_counts = asset.get("source_full_factor_pixels", {})
        component_ids = asset.get("selected_factor_component_ids", {})
        component_counts = asset.get("source_factor_component_count", {})
        source_full_scores = asset.get("source_full_factor_scores", {})
        originals = _factor_masks(asset)
        contributions = []
        for included, support in view.factor_masks.items():
            cy, cx = np.nonzero(support)
            masks[included][cy + origin[1], cx + origin[0]] = True
            transferred = np.zeros(circle.shape, dtype=bool)
            transferred[cy + origin[1], cx + origin[0]] = True
            contribution_masks[f"{factor}__{included}"] = transferred
            selected_count = int(originals[included].sum())
            full_count = int(full_counts.get(included, selected_count))
            primary = included == factor
            contributions.append({"id": f"{factor}__{included}", "patch_id": factor, "primary_factor": factor,
                                  "factor": included, "role": "primary" if primary else "companion",
                                  "source_selected_pixels": selected_count,
                                  "source_full_mask_pixels": full_count,
                                  "visible_pixels": int(support.sum()), "scale": view.scale,
                                  "source_selected_fraction": selected_count / full_count,
                                  "selected_factor_component_ids": [int(i) for i in component_ids.get(included, [])],
                                  "source_factor_component_count": (int(component_counts[included])
                                                                    if included in component_counts else None),
                                  "visibility_fraction_of_transformed_subset": 1.0,
                                  "complete_source_factor_transferred": selected_count == full_count,
                                  "complete_selected_components_transferred": True,
                                  "source_score": source_full_scores.get(included, asset.get("score") if primary else None),
                                  "score_evidence_layer": asset.get("score_evidence_layer") if primary else
                                                          "selected_whole_component_evidence_in_overlap_connected_bundle"})
        translation = np.array([[1, 0, origin[0]], [0, 1, origin[1]], [0, 0, 1.0]])
        full_offset = np.array([[1, 0, -asset["original_bbox_xyxy"][0]], [0, 1, -asset["original_bbox_xyxy"][1]], [0, 0, 1.0]])
        transform = translation @ view.affine
        placements.append({
            "factor": factor, "donor_id": str(asset["donor_id"]),
            "source_mask_pixels": int(asset["mask"].sum()),
            "primary_factor_source_mask_pixels": int(originals[factor].sum()),
            "transformed_mask_pixels": int(view.mask.sum()), "visible_pixels": int(view.mask.sum()),
            "visibility_fraction": 1.0, "overlap_pixels": 0, "outside_circle_pixels": 0,
            "source_mask_scope": "whole_primary_plus_overlap_connected_whole_companion_components",
            "included_factors": sorted(originals),
            "primary_full_factor_preserved": True,
            "full_factor_contributions_only": all(c["complete_source_factor_transferred"] for c in contributions),
            "whole_selected_component_contributions_only": True,
            "selected_factor_component_ids": {f: [int(i) for i in ids] for f, ids in component_ids.items() if f in originals},
            "source_factor_component_count": {f: int(n) for f, n in component_counts.items() if f in originals},
            "scale": view.scale, "scale_xy": list(view.scale_xy),
            "native_scale_preserved": view.scale == 1.0,
            "scale_integer_rounding_recorded": view.scale != 1.0,
            "transform": {"rotation_degrees_ccw": view.rotation * 90, "flip_lr": view.flip_lr,
                          "origin_xy": list(origin), "source_crop_shape_hw": list(asset["mask"].shape),
                          "transformed_crop_shape_hw": list(view.mask.shape),
                          "original_bbox_xyxy": list(asset["original_bbox_xyxy"]),
                          "native_shape_hw": list(asset["native_shape_hw"]),
                          "source_roi_bbox_xyxy": list(asset["source_roi_bbox_xyxy"]),
                          "source_crop_to_output_affine": transform.tolist(),
                          "source_native_to_output_affine": (transform @ full_offset).tolist(),
                          "rasterization": view.rasterization},
            "source_score": asset.get("score"), "score_evidence_layer": asset.get("score_evidence_layer"),
            "metadata_refs": asset.get("metadata_refs"), "source_authority_changed": False,
            "contributions": contributions,
            "within_patch_companion_labels_allowed": True,
            "D_resize_component_validation": view.component_preservation,
            **search, **blending,
        })
    multilabel_pixels = int((sum(m.astype(np.uint8) for m in masks.values()) > 1).sum())
    metadata = {"schema": "eafd.whole_component_circle_placement.v4", "seed": int(seed),
                           "canvas_shape_hw": [2048, 2048], "circle_center_xy": [1023.5, 1023.5],
                           "circle_radius": 1024.0, "placements": placements,
                           "masks_overlap_pixels": multilabel_pixels, "masks_outside_circle_pixels": 0,
                           "primary_core_overlap_pixels": 0, "cross_patch_mask_overlap_pixels": 0,
                           "within_patch_multilabel_allowed": True,
                           "whole_overlap_connected_component_bundles": True,
                           "primary_core_masks_meaning": "whole bundle patch core union keyed by primary factor",
                           "primary_all_components_preserved": True,
                           "companion_component_selection": "recursive 8-connected whole-component overlap closure from all primary pixels",
                           "component_clipping_permitted": False,
                           "source_component_completeness_requires_independent_source_validation": True,
                           "d_scale_search_is_discrete_not_global_optimum": True,
                           "original_source_scores_preserved": True,
                           "positive_output_scores_require_final_mask_ROI_recalculation": True,
                           "score_calculation_performed_by_placement": False,
                           "actual_surface_validity": {
                               "input_validity_supplied": background_valid_mask is not None,
                               "initial_actual_valid_pixels": initial_valid_pixels,
                               "after_factor_paste_actual_valid_pixels": int(actual_valid_surface.sum()),
                               "still_empty_circle_pixels": int((circle & ~actual_valid_surface).sum()),
                               "provisional_RGB_never_marks_surface_valid": True,
                               "final_nearest_completion_not_performed_by_placement": True},
                           "_contribution_masks": contribution_masks,
                           "_primary_core_masks": primary_core_masks,
                           "_pasted_context_masks": pasted_context_masks,
                           "_valid_surface": actual_valid_surface}
    if d_boundary_policy is not None:
        metadata["_D_boundary_preflight"] = boundary_preflight
    return result, masks, metadata
