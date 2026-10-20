"""Native-surface normalization and conservative clean-context appearance matching.

No source pixel outside ``roi`` is used by normalization.  Factor masks are
independent channels; unlabelled pixels are not asserted physical negatives.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def circle_mask(size: int = 2048) -> np.ndarray:
    """Circle at integer pixel coordinates, center=(size-1)/2, radius=size/2."""
    if isinstance(size, bool) or int(size) != size or size < 16:
        raise ValueError("size must be an integer >=16")
    size = int(size)
    y, x = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    return (x - c) ** 2 + (y - c) ** 2 <= (size / 2.0) ** 2


def _rgb(value: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
        raise ValueError(f"{name} must be uint8 HxWx3")
    return value


def _mask(value: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    value = np.asarray(value)
    if value.dtype != np.bool_ or value.shape != shape:
        raise ValueError(f"{name} must be a boolean mask with shape {shape}")
    return value


def _nearest_valid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Extend using only valid samples, including interpolation's source halo."""
    if not valid.any():
        raise ValueError("cannot extend an empty valid surface")
    if valid.all():
        return values.copy()
    iy, ix = ndi.distance_transform_edt(~valid, return_distances=False,
                                      return_indices=True)
    return values[iy, ix]


def _clean_starts(clean: np.ndarray, edge: int) -> tuple[np.ndarray, np.ndarray]:
    """All top-left positions whose *entire* square is clean, exact integers."""
    if edge > min(clean.shape):
        return np.array([], dtype=np.intp), np.array([], dtype=np.intp)
    summed = np.pad(clean.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    counts = (summed[edge:, edge:] - summed[:-edge, edge:]
              - summed[edge:, :-edge] + summed[:-edge, :-edge])
    return np.nonzero(counts == edge * edge)


def _patch_texture(rgb: np.ndarray, clean: np.ndarray, scale: float,
                   size: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Feather overlapping, same-source clean patches at the resolution scale."""
    minimum = max(8, int(math.ceil(16.0 / scale)))
    edge = max(minimum, min(int(round(128.0 / scale)), min(clean.shape)))
    while True:
        ys, xs = _clean_starts(clean, edge)
        if len(xs):
            break
        if edge <= minimum:
            raise ValueError("insufficient clean ROI for a complete clean texture patch")
        edge = max(minimum, edge // 2)
    out_edge = max(2, int(round(edge * scale)))
    # At least a 16-output-pixel patch is required; do not upsize a tiny donor
    # to conceal absence of usable clean texture.
    if out_edge < 16:
        raise ValueError("clean texture patches are too small at the requested scale")
    pool_size = min(64, len(xs))
    selected = rng.choice(len(xs), size=pool_size, replace=False)
    clean_rgb = rgb[clean]
    median = np.median(clean_rgb, axis=0).astype(np.float32)
    pool, boxes = [], []
    for pick in selected:
        y, x = int(ys[pick]), int(xs[pick])
        if not clean[y:y + edge, x:x + edge].all():
            raise RuntimeError("clean patch validation failed")
        patch = rgb[y:y + edge, x:x + edge]
        resized = np.asarray(Image.fromarray(patch).resize(
            (out_edge, out_edge), Image.Resampling.LANCZOS), dtype=np.float32)
        # Bounded clean-patch color alignment limits conspicuous tile seams.
        offset = np.clip(median - np.median(resized, axis=(0, 1)), -18., 18.)
        pool.append(np.clip(resized + offset, 0., 255.))
        boxes.append([x, y, x + edge, y + edge])
    overlap = max(4, out_edge // 4)
    step = max(1, out_edge - overlap)
    ramp = np.ones(out_edge, dtype=np.float32)
    feather = np.sin(np.linspace(0., math.pi / 2., overlap + 2)[1:-1]) ** 2
    ramp[:overlap] = feather
    ramp[-overlap:] = feather[::-1]
    weights = ramp[:, None] * ramp[None, :]
    accumulated = np.zeros((size, size, 3), dtype=np.float32)
    total = np.zeros((size, size), dtype=np.float32)
    tile_count = 0
    for oy in range(-overlap, size, step):
        for ox in range(-overlap, size, step):
            patch = pool[int(rng.integers(pool_size))]
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(size, ox + out_edge), min(size, oy + out_edge)
            if x0 >= x1 or y0 >= y1:
                continue
            sx, sy = x0 - ox, y0 - oy
            ww = weights[sy:sy + y1 - y0, sx:sx + x1 - x0]
            accumulated[y0:y1, x0:x1] += patch[sy:sy + y1 - y0, sx:sx + x1 - x0] * ww[..., None]
            total[y0:y1, x0:x1] += ww
            tile_count += 1
    if not np.all(total > 0):
        raise RuntimeError("texture quilting left uncovered pixels")
    texture = accumulated / total[..., None]
    return texture, {
        "source_patch_boxes_xyxy": boxes,
        "patch_pool_size": pool_size,
        "native_patch_edge": edge,
        "output_patch_edge": out_edge,
        "patch_effective_scale": out_edge / edge,
        "native_resolution_scale": scale,
        "patch_rounding_scale_error": out_edge / edge - scale,
        "tiles_blended": tile_count,
        "minimum_accumulated_patch_weight": float(total.min()),
        "uncovered_output_pixels": 0,
        "source_patch_clean_pixels_only": True,
        "patch_color_offset_bound": 18.,
        "factor_exclusion_relaxed": False,
    }


def normalize_surface(rgb: np.ndarray, roi: np.ndarray,
                      masks: Mapping[str, np.ndarray], size: int = 2048,
                      angle_degrees: float = 0., brightness_gain: float = 1.,
                      seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Fit native ROI isotropically; clean-patch-fill the circle; rotate together.

    Positive angles use Pillow's counter-clockwise convention. ``masks`` are
    full-native independent labels; all keys except case-insensitive ``ROI``
    are excluded from texture donors, with a source-pixel ring. No mask is
    cropped to the circle after transformation: an invariant failure raises.
    """
    rgb = _rgb(rgb, "rgb")
    roi = _mask(roi, rgb.shape[:2], "roi")
    circle = circle_mask(size)
    size = int(size)
    if not roi.any():
        raise ValueError("roi must not be empty")
    if not math.isfinite(angle_degrees) or not math.isfinite(brightness_gain) or brightness_gain <= 0:
        raise ValueError("angle must be finite and brightness_gain finite and positive")
    labels = {str(k): _mask(v, roi.shape, str(k)) for k, v in masks.items()}
    for name, value in labels.items():
        if np.any(value & ~roi):
            raise ValueError(f"mask {name} contains pixels outside source ROI")
    factor_union = np.zeros_like(roi)
    for name, value in labels.items():
        if name.casefold() != "roi":
            factor_union |= value
    # The margin includes the LANCZOS interpolation footprint. It is never
    # relaxed to obtain more donor material, even if no patch can be found.
    ring = max(3, int(math.ceil(min(roi.shape) * .003)))
    excluded = (ndi.distance_transform_edt(~factor_union) <= ring
                if factor_union.any() else np.zeros_like(roi))
    clean = roi & ~excluded
    if not clean.any():
        raise ValueError("no clean source ROI remains after factor/ring exclusion")
    yy, xx = np.nonzero(roi)
    x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    cx, cy = (x0 + x1 - 1) / 2., (y0 + y1 - 1) / 2.
    # Farthest pixel *corner*, not just its center. A 3-output-pixel margin
    # also covers nearest-neighbor sampling/rotation quantization.
    radial = float(np.sqrt((np.abs(xx - cx) + .5) ** 2
                           + (np.abs(yy - cy) + .5) ** 2).max())
    scale = (size / 2. - 3.) / radial
    if scale <= 0:
        raise ValueError("requested size has no room for the safety margin")
    side = size / scale
    left, top = cx + .5 - side / 2., cy + .5 - side / 2.
    right, bottom = left + side, top + side
    h, w = roi.shape
    pad_l, pad_t = max(0, int(math.ceil(-left)) + 4), max(0, int(math.ceil(-top)) + 4)
    pad_r, pad_b = max(0, int(math.ceil(right - w)) + 4), max(0, int(math.ceil(bottom - h)) + 4)
    padding = ((pad_t, pad_b), (pad_l, pad_r))
    safe_rgb = _nearest_valid(rgb, roi)
    safe_rgb = np.pad(safe_rgb, (*padding, (0, 0)), mode="edge")
    box = (left + pad_l, top + pad_t, right + pad_l, bottom + pad_t)
    fitted_rgb = np.asarray(Image.fromarray(safe_rgb).resize(
        (size, size), Image.Resampling.LANCZOS, box=box), dtype=np.float32)

    def fitted_mask(mask: np.ndarray) -> np.ndarray:
        padded = np.pad(mask.astype(np.uint8) * 255, padding)
        return np.asarray(Image.fromarray(padded, "L").resize(
            (size, size), Image.Resampling.NEAREST, box=box)) > 0

    fitted_roi = fitted_mask(roi)
    fitted_labels = {name: fitted_mask(value) for name, value in labels.items()}
    if np.any(fitted_roi & ~circle):
        raise RuntimeError("isotropic fit exceeded the circle; no clipping applied")
    protected = np.zeros_like(circle)
    for name, value in fitted_labels.items():
        if name.casefold() != "roi":
            protected |= value
    protected = ndi.binary_dilation(protected, iterations=2) if protected.any() else protected
    texture, patch_stats = _patch_texture(rgb, clean, scale, size, np.random.default_rng(seed))
    distance_inside = ndi.distance_transform_edt(fitted_roi)
    direct_weight = np.minimum(distance_inside / 6., 1.).astype(np.float32)
    direct_weight[protected & fitted_roi] = 1.
    base = fitted_rgb * direct_weight[..., None] + texture * (1. - direct_weight[..., None])
    base = np.rint(np.clip(base, 0, 255)).astype(np.uint8)
    # Circle is complete before the requested augmentation. Extend the circle
    # using its own pixels so BICUBIC never mixes a black outside boundary in.
    angle = float(angle_degrees) % 360.
    if angle:
        extended = _nearest_valid(base, circle)
        result = np.asarray(Image.fromarray(extended).rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=False), dtype=np.uint8)
        transformed = {name: np.asarray(Image.fromarray(value.astype(np.uint8) * 255, "L").rotate(
            angle, resample=Image.Resampling.NEAREST, expand=False)) > 0
            for name, value in fitted_labels.items()}
    else:
        result, transformed = base, fitted_labels
    for name, mask in transformed.items():
        if np.any(mask & ~circle):
            raise RuntimeError(f"rotation placed {name} outside circle; no clipping applied")
        if labels[name].any() and not mask.any():
            raise ValueError(f"{name} disappeared under nearest-neighbor resolution matching")
    unclipped = result.astype(np.float32) * float(brightness_gain)
    clipped_fraction = float(np.mean(np.any(unclipped[circle] > 255., axis=1)))
    result = np.rint(np.clip(unclipped, 0., 255.)).astype(np.uint8)
    result[~circle] = 0
    c = (size - 1) / 2.
    a = math.radians(angle)
    linear = scale * np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    translation = np.array([c, c]) - linear @ np.array([cx, cy])
    forward = np.eye(3)
    forward[:2, :2], forward[:2, 2] = linear, translation
    counts = {}
    for name, mask in transformed.items():
        source_components, component_count = ndi.label(labels[name], np.ones((3, 3)))
        # Track source component IDs through exactly the same NN geometry.
        # Comparing only total output CC count would miss a lost component or
        # falsely reject a legitimate contact/alias split after resampling.
        if component_count:
            ids_padded = np.pad(source_components.astype(np.int32), padding)
            ids_image = Image.fromarray(ids_padded, "I").resize(
                (size, size), Image.Resampling.NEAREST, box=box)
            if angle:
                ids_image = ids_image.rotate(angle, resample=Image.Resampling.NEAREST,
                                             expand=False)
            ids = np.asarray(ids_image)
            surviving = np.bincount(ids.ravel(), minlength=component_count + 1)[1:]
            missing = (np.flatnonzero(surviving == 0) + 1).tolist()
            if missing:
                raise ValueError(f"{name} source components disappeared under nearest-neighbor resolution matching: {missing}")
            if not np.array_equal(ids > 0, mask):
                raise RuntimeError("component-ID tracking and binary mask geometry differ")
        counts[name] = {"source_pixels": int(labels[name].sum()), "output_pixels": int(mask.sum()),
                        "source_components_8": int(component_count),
                        "output_components_8": int(ndi.label(mask, np.ones((3, 3)))[1]),
                        "source_components_without_output_support": 0}
    provenance = {
        "schema": "eafd.surface_normalization.v1", "seed": int(seed),
        "native_shape_hw": [h, w], "output_shape_hw": [size, size],
        "native_ROI_bbox_xyxy": [x0, y0, x1, y1], "native_bbox_center_xy": [cx, cy],
        "scale": float(scale), "angle_degrees_counterclockwise": angle,
        "brightness_gain": float(brightness_gain), "forward_affine_pixel_centers": forward.tolist(),
        "inverse_affine_pixel_centers": np.linalg.inv(forward).tolist(),
        "resampling": {"RGB_resolution": "LANCZOS", "RGB_rotation": "BICUBIC", "masks": "NEAREST"},
        "geometry_operations": ["isotropic_native_ROI_bbox_center_fit", "clean_patch_circle_fill", "whole_circle_rotation", "brightness_gain"],
        "circle_center_xy": [c, c], "circle_radius": size / 2.,
        "circle_pixels": int(circle.sum()), "native_roi_pixels": int(roi.sum()),
        "fitted_source_roi_pixels": int(fitted_roi.sum()),
        "filled_circle_pixels_before_rotation": int((circle & ~fitted_roi).sum()),
        "filled_circle_fraction_before_rotation": float((circle & ~fitted_roi).sum() / circle.sum()),
        "source_surface_fraction_before_rotation": float(fitted_roi.sum() / circle.sum()),
        "boundary_blend_pixels_before_rotation": int(((direct_weight > 0) & (direct_weight < 1) & circle).sum()),
        "factor_exclusion_ring_native_pixels": ring, "clean_donor_pixels": int(clean.sum()),
        "clean_donor_factor_overlap_pixels": int((clean & factor_union).sum()),
        "source_outside_roi_rgb_used": False, "mask_clipping_performed": False,
        "all_masks_inside_circle": True, "outside_circle_RGB": [0, 0, 0],
        "brightness_clipped_circle_fraction": clipped_fraction, "mask_counts": counts,
        "patch_fill": patch_stats,
        "limits": ["Clean means outside supplied factor labels plus ring, not independently certified absence of physical damage.",
                   "Patch blending does not establish semantic quality; inspect representative full-size outputs.",
                   "Nearest-neighbor resolution matching can change area and connected-component count; labels are not rescored here."],
    }
    return result, transformed, provenance


def prepare_surface(rgb: np.ndarray, roi: np.ndarray,
                    masks: Mapping[str, np.ndarray], size: int = 2048,
                    angle_degrees: float = 0., brightness_gain: float = 1.,
                    seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Fit/rotate the native surface and retain an explicit actual-valid mask.

    The same native bbox-center isotropic geometry as ``normalize_surface`` is
    used. No random texture, clean-pool selection, or boundary blend is used.
    RGB outside the transformed native ROI has nearest-valid provisional values
    only to provide a safe interpolation/reference canvas. Those values are NOT
    original surface coverage: callers must use ``meta['_valid_surface']`` and
    complete the remaining circle after composition. Labels use NN geometry.
    """
    rgb = _rgb(rgb, "rgb")
    roi = _mask(roi, rgb.shape[:2], "roi")
    circle = circle_mask(size)
    size = int(size)
    if not roi.any():
        raise ValueError("roi must not be empty")
    if not math.isfinite(angle_degrees) or not math.isfinite(brightness_gain) or brightness_gain <= 0:
        raise ValueError("angle must be finite and brightness_gain finite and positive")
    labels = {str(k): _mask(v, roi.shape, str(k)) for k, v in masks.items()}
    for name, value in labels.items():
        if np.any(value & ~roi):
            raise ValueError(f"mask {name} contains pixels outside source ROI")
    yy, xx = np.nonzero(roi)
    x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    cx, cy = (x0 + x1 - 1) / 2., (y0 + y1 - 1) / 2.
    # Farthest pixel *corner*, not just its center. A 3-output-pixel margin
    # also covers nearest-neighbor sampling/rotation quantization.
    radial = float(np.sqrt((np.abs(xx - cx) + .5) ** 2
                           + (np.abs(yy - cy) + .5) ** 2).max())
    scale = (size / 2. - 3.) / radial
    if scale <= 0:
        raise ValueError("requested size has no room for the safety margin")
    side = size / scale
    left, top = cx + .5 - side / 2., cy + .5 - side / 2.
    right, bottom = left + side, top + side
    h, w = roi.shape
    pad_l, pad_t = max(0, int(math.ceil(-left)) + 4), max(0, int(math.ceil(-top)) + 4)
    pad_r, pad_b = max(0, int(math.ceil(right - w)) + 4), max(0, int(math.ceil(bottom - h)) + 4)
    padding = ((pad_t, pad_b), (pad_l, pad_r))
    safe_rgb = _nearest_valid(rgb, roi)
    safe_rgb = np.pad(safe_rgb, (*padding, (0, 0)), mode="edge")
    box = (left + pad_l, top + pad_t, right + pad_l, bottom + pad_t)
    fitted_rgb = np.asarray(Image.fromarray(safe_rgb).resize(
        (size, size), Image.Resampling.LANCZOS, box=box), dtype=np.float32)

    def fitted_mask(mask: np.ndarray) -> np.ndarray:
        padded = np.pad(mask.astype(np.uint8) * 255, padding)
        return np.asarray(Image.fromarray(padded, "L").resize(
            (size, size), Image.Resampling.NEAREST, box=box)) > 0

    fitted_roi = fitted_mask(roi)
    fitted_labels = {name: fitted_mask(value) for name, value in labels.items()}
    if np.any(fitted_roi & ~circle):
        raise RuntimeError("isotropic fit exceeded the circle; no clipping applied")
    base = np.rint(np.clip(fitted_rgb, 0., 255.)).astype(np.uint8)
    angle = float(angle_degrees) % 360.
    if angle:
        extended = _nearest_valid(base, fitted_roi)
        result = np.asarray(Image.fromarray(extended).rotate(
            angle, resample=Image.Resampling.BICUBIC, expand=False), dtype=np.uint8)
        actual_valid = np.asarray(Image.fromarray(
            fitted_roi.astype(np.uint8) * 255, "L").rotate(
                angle, resample=Image.Resampling.NEAREST, expand=False)) > 0
        transformed = {name: np.asarray(Image.fromarray(
            value.astype(np.uint8) * 255, "L").rotate(
                angle, resample=Image.Resampling.NEAREST, expand=False)) > 0
            for name, value in fitted_labels.items()}
    else:
        result, actual_valid, transformed = base, fitted_roi, fitted_labels
    if not actual_valid.any() or np.any(actual_valid & ~circle):
        raise RuntimeError("actual transformed source ROI empty or outside circle; no clipping applied")
    for name, mask in transformed.items():
        if np.any(mask & ~actual_valid):
            raise RuntimeError(f"{name} is outside transformed actual source ROI")
        if labels[name].any() and not mask.any():
            raise ValueError(f"{name} disappeared under nearest-neighbor resolution matching")
    # This provisional extension is not membership and never enters the valid
    # donor set. Final gap completion independently copies RGB AND factor labels.
    result = _nearest_valid(result, actual_valid)
    unclipped = result.astype(np.float32) * float(brightness_gain)
    clipped_fraction = float(np.mean(np.any(unclipped[actual_valid] > 255., axis=1)))
    result = np.rint(np.clip(unclipped, 0., 255.)).astype(np.uint8)
    result[~circle] = 0
    c = (size - 1) / 2.
    a = math.radians(angle)
    linear = scale * np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    translation = np.array([c, c]) - linear @ np.array([cx, cy])
    forward = np.eye(3)
    forward[:2, :2], forward[:2, 2] = linear, translation
    counts = {}
    for name, mask in transformed.items():
        source_components, component_count = ndi.label(labels[name], np.ones((3, 3)))
        # Track source component IDs through exactly the same NN geometry.
        # Comparing only total output CC count would miss a lost component or
        # falsely reject a legitimate contact/alias split after resampling.
        if component_count:
            ids_padded = np.pad(source_components.astype(np.int32), padding)
            ids_image = Image.fromarray(ids_padded, "I").resize(
                (size, size), Image.Resampling.NEAREST, box=box)
            if angle:
                ids_image = ids_image.rotate(angle, resample=Image.Resampling.NEAREST,
                                             expand=False)
            ids = np.asarray(ids_image)
            surviving = np.bincount(ids.ravel(), minlength=component_count + 1)[1:]
            missing = (np.flatnonzero(surviving == 0) + 1).tolist()
            if missing:
                raise ValueError(f"{name} source components disappeared under nearest-neighbor resolution matching: {missing}")
            if not np.array_equal(ids > 0, mask):
                raise RuntimeError("component-ID tracking and binary mask geometry differ")
        counts[name] = {"source_pixels": int(labels[name].sum()), "output_pixels": int(mask.sum()),
                        "source_components_8": int(component_count),
                        "output_components_8": int(ndi.label(mask, np.ones((3, 3)))[1]),
                        "source_components_without_output_support": 0}
    provenance = {
        "schema": "eafd.partial_surface_preparation.v1", "seed": int(seed),
        "native_shape_hw": [h, w], "output_shape_hw": [size, size],
        "native_ROI_bbox_xyxy": [x0, y0, x1, y1], "native_bbox_center_xy": [cx, cy],
        "scale": float(scale), "angle_degrees_counterclockwise": angle,
        "brightness_gain": float(brightness_gain), "forward_affine_pixel_centers": forward.tolist(),
        "inverse_affine_pixel_centers": np.linalg.inv(forward).tolist(),
        "resize_box_padded_xyxy": list(box),
        "padding_tblr": [pad_t, pad_b, pad_l, pad_r],
        "resampling": {"RGB_resolution": "LANCZOS", "RGB_rotation": "BICUBIC", "masks": "NEAREST", "valid_surface": "NEAREST"},
        "geometry_operations": ["isotropic_native_ROI_bbox_center_fit", "whole_surface_rotation", "brightness_gain"],
        "circle_center_xy": [c, c], "circle_radius": size / 2.,
        "circle_pixels": int(circle.sum()), "native_roi_pixels": int(roi.sum()),
        "fitted_source_roi_pixels": int(fitted_roi.sum()),
        "actual_valid_surface_pixels": int(actual_valid.sum()),
        "unfilled_circle_pixels": int((circle & ~actual_valid).sum()),
        "unfilled_circle_fraction": float((circle & ~actual_valid).sum() / circle.sum()),
        "actual_valid_definition": "source_ROI_through_same_NN_resize_and_rotation_as_labels",
        "random_patch_fill_performed": False, "boundary_blend_performed": False,
        "provisional_RGB_policy": "nearest_actual_valid_pixel_reference_only_not_membership",
        "provisional_RGB_is_valid_surface": False,
        "source_outside_roi_rgb_used": False, "mask_clipping_performed": False,
        "all_masks_inside_actual_valid": True, "outside_circle_RGB": [0, 0, 0],
        "brightness_clipped_actual_valid_fraction": clipped_fraction, "mask_counts": counts,
        "limits": ["Provisional RGB does not fill geometry; callers must propagate the explicit valid mask.",
                   "Interpolation is resolution matching, not native-byte copy; final nearest completion copies the composed output pixels exactly.",
                   "Nearest-neighbor resolution matching can change area and connected-component count; labels are not rescored here."],
        "_valid_surface": actual_valid.copy(),
    }
    return result, transformed, provenance


def _clean_low_field(rgb: np.ndarray, support: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
    # CPU audit uninstall disables this path without sharing producer results.
    import sys
    backend = sys.modules.get("gpu_gaussian020")
    if backend is not None and ndi.gaussian_filter is backend.gaussian_filter:
        from gpu_surface021 import clean_low_field
        from gpu_distance020 import CPU_EDT
        return clean_low_field(rgb, support, sigma, cpu_fallback=lambda:
            _clean_low_field_cpu(rgb, support, sigma,
                _gaussian=backend.CPU_GAUSSIAN, _edt=CPU_EDT))
    return _clean_low_field_cpu(rgb, support, sigma)


def _clean_low_field_cpu(rgb: np.ndarray, support: np.ndarray, sigma: float,
                         *, _gaussian=None, _edt=None) -> tuple[np.ndarray, dict]:
    """Smooth clean evidence before extrapolation; never propagate raw pores."""
    gaussian = ndi.gaussian_filter if _gaussian is None else _gaussian
    edt = ndi.distance_transform_edt if _edt is None else _edt
    values = rgb[support].astype(np.float32)
    q02, median, q98 = np.percentile(values, [2, 50, 98], axis=0)
    # Excluded pixels are zero in the Gaussian input.  Clip only observed
    # samples rather than materializing two full RGB floating-point arrays.
    weighted = np.zeros(rgb.shape, dtype=np.result_type(values.dtype, q02.dtype))
    weighted[support] = np.clip(values, q02, q98)
    mass = gaussian(support.astype(np.float32), sigma=sigma, mode="nearest")
    numerator = gaussian(weighted,
                                   sigma=(sigma, sigma, 0.), mode="nearest")
    del weighted, values
    # A reliable estimate combines many clean pixels before nearest extension.
    trusted = mass >= .20
    if not np.any(trusted):
        return np.broadcast_to(median, rgb.shape).astype(np.float32).copy(), {
            "method": "global_clean_median_no_local_mass", "trusted_fraction": 0.,
            "global_fallback_fraction": 1., "winsor_percentiles": [2, 98],
            "minimum_clean_gaussian_mass": .20, "distance_decay_sigma_multiplier": 6.}
    # This buffer has no other reader.  Preserve the float64 divide/multiply/
    # add order while reusing it, reducing peak live full-frame RGB storage.
    normalized = numerator
    normalized /= np.maximum(mass[..., None], 1e-6)
    distance, indices = edt(~trusted, return_indices=True)
    extended = normalized[tuple(indices)]
    del normalized, numerator, indices, mass
    confidence = np.exp(-distance / (6. * sigma)).astype(np.float32)
    del distance
    extended -= median
    extended *= confidence[..., None]
    extended += median
    return extended.astype(np.float32), {
        "method": "clean_only_winsorized_normalized_Gaussian_then_smooth_field_extension",
        "trusted_fraction": float(np.mean(trusted)),
        "global_fallback_fraction": float(np.mean(confidence < .1)),
        "winsor_percentiles": [2, 98], "minimum_clean_gaussian_mass": .20,
        "distance_decay_sigma_multiplier": 6.,
        "low_evidence_policy": "smooth clean baseline tends to global clean RGB median with distance"}


def _context_stats(rgb: np.ndarray, support: np.ndarray, *, robust: bool = False,
                   _rgbf: np.ndarray | None = None,
                   _luminance: np.ndarray | None = None):
    rgbf = rgb.astype(np.float32) if _rgbf is None else _rgbf
    luminance = (rgbf @ np.array([.2126, .7152, .0722], dtype=np.float32)
                 if _luminance is None else _luminance)
    sigma = max(2., min(12., min(support.shape) / 12.))
    if robust:
        rgb_low, field_info = _clean_low_field(rgb, support, sigma)
        low = rgb_low @ np.array([.2126, .7152, .0722], dtype=np.float32)
    else:
        low = ndi.gaussian_filter(_nearest_valid(luminance, support), sigma=sigma, mode="nearest")
        rgb_low, field_info = None, {"method": "legacy_raw_nearest_then_Gaussian"}
    residual = luminance - low
    values = luminance[support]
    q10, median, q90 = np.percentile(values, [10, 50, 90])
    selected_residual = residual[support]
    mad = float(np.median(np.abs(selected_residual - np.median(selected_residual))))
    chroma = rgbf[support] - values[:, None]
    chroma_median = np.median(chroma, axis=0)
    chroma_spread = float(np.median(np.linalg.norm(chroma - chroma_median, axis=1)))
    return low, residual, {"pixels": int(support.sum()), "luminance_median": float(median),
        "luminance_p90_p10": float(q90 - q10), "texture_residual_MAD": mad,
        "chroma_median": chroma_median.tolist(), "chroma_spread": chroma_spread,
        "low_frequency_sigma": sigma, "clean_field": field_info}, rgb_low


def _core_endpoint_stats(source: np.ndarray, output: np.ndarray | None,
                         core: np.ndarray, *, _selected_output: np.ndarray | None = None) -> dict:
    # Counts concern only selected pixels.  Connectedness still uses their
    # original 2-D coordinates, never adjacency in the compact sample array.
    source = source[core]
    output = output[core] if _selected_output is None else _selected_output
    new_high = (output == 255) & (source < 255)
    new_low = (output == 0) & (source > 0)
    new_channel = np.any(new_high | new_low, axis=1)
    new_white = np.all(output == 255, axis=1) & ~np.all(source == 255, axis=1)
    new_black = np.all(output == 0, axis=1) & ~np.all(source == 0, axis=1)
    new_count = int(new_channel.sum())
    largest = 0
    if new_count:
        endpoint_mask = np.zeros(core.shape, dtype=bool)
        endpoint_mask[core] = new_channel
        yy, xx = np.nonzero(endpoint_mask)
        labels, count = ndi.label(endpoint_mask[yy.min():yy.max()+1, xx.min():xx.max()+1],
                                  structure=np.ones((3, 3), bool))
        largest = int(np.bincount(labels.ravel())[1:].max()) if count else 0
    n = len(source)
    return {"pixels": n, "source_any_endpoint_pixels": int(np.sum(np.any((source == 0) | (source == 255), axis=1))),
            "source_all255_pixels": int(np.sum(np.all(source == 255, axis=1))),
            "new_any_channel_endpoint_pixels": new_count,
            "new_any_channel_endpoint_fraction": float(new_count / n) if n else 0.,
            "new_all255_pixels": int(new_white.sum()), "new_all0_pixels": int(new_black.sum()),
            "largest_8_connected_new_channel_endpoint_pixels": largest}


def _match_context_pixels(rgb: np.ndarray, proposed_y: np.ndarray,
                          proposed_chroma: np.ndarray, target_low: np.ndarray,
                          context: np.ndarray, *, _selected_only: bool = False) -> tuple[np.ndarray, dict]:
    """Match each clean-context baseline without global outlier attenuation."""
    # Keep the original HxWx3 matrix shape for BLAS.  Compact Nx1x3 inputs
    # select a different Linux BLAS kernel and change diagnostic luminance
    # errors by ~1e-14 despite identical uint8 pixels.  Selection is therefore
    # an output-storage choice only; arithmetic and reduction order stay exact.
    weights = np.array([.2126, .7152, .0722], dtype=np.float64)
    # Only clean texture residuals may be compressed. Factor cores use a
    # separate function and never receive this baseline or these bounds.
    baseline = np.clip(target_low.astype(np.float64), 1., 254.)
    requested_residual = proposed_y.astype(np.float64) - target_low
    bounded_residual = np.clip(requested_residual, 1. - baseline, 254. - baseline)
    target_y = baseline + bounded_residual
    chroma = proposed_chroma.astype(np.float64).copy()
    chroma -= (chroma @ weights)[..., None]
    bounds = np.ones_like(chroma)
    np.divide(255. - target_y[..., None], chroma, out=bounds, where=chroma > 1e-9)
    np.divide(-target_y[..., None], chroma, out=bounds, where=chroma < -1e-9)
    strength = np.minimum(1., np.maximum(0., bounds.min(axis=2)))
    strength = np.where(strength < 1., strength * (1. - 1e-9), strength)
    candidate = target_y[..., None] + strength[..., None] * chroma
    if np.any(candidate[context] < -1e-6) or np.any(candidate[context] > 255. + 1e-6):
        raise ValueError("clean context chroma cannot be represented without clipping")
    output = np.rint(candidate).astype(np.uint8)
    final_y = output.astype(np.float64) @ weights
    error = (final_y - target_y)[context]
    if error.size and np.max(np.abs(error)) > 1.:
        raise ValueError("clean context luminance representation failed")
    residual_limited = np.abs(bounded_residual - requested_residual) > 1e-6
    baseline_limited = np.abs(baseline - target_low) > 1e-6
    endpoint_stats = _core_endpoint_stats(rgb, output, context)
    return output[context] if _selected_only else output, {"enabled": True, "status": "PASS_CONTEXT_PER_PIXEL_BASELINE_AND_GAMUT",
        "scope": "source-valid clean surrounding context only; factor core excluded",
        "factor_core_affected": False, "global_correction_attenuation_applied": False,
        "formula": "Ycontext=bounded_proposed_context_baseline+bounded(source_clean_Y_residual*local_clean_texture_gain); RGB=Ycontext+per_pixel_chroma_scale*Y_neutral_chroma",
        "context_Y_safe_bounds": [1., 254.],
        "bounds_are_implementation_choices": True,
        "context_pixels_evaluated": int(context.sum()),
        "context_pixels_scope": "all source-valid clean crop pixels; only caller feather alpha selects pixels actually pasted",
        "baseline_constrained_pixel_fraction": float(np.mean(baseline_limited[context])) if np.any(context) else 0.,
        "texture_residual_constrained_pixel_fraction": float(np.mean(residual_limited[context])) if np.any(context) else 0.,
        "chroma_constrained_pixel_fraction": float(np.mean(strength[context] < 1.)) if np.any(context) else 0.,
        "final_context_Y_vs_proposed_safe_Y_max_abs_error": float(np.max(np.abs(error))) if error.size else 0.,
        "channel_clipping_applied": False,
        "final_context_endpoint_stats": endpoint_stats,
        "exact_destination_pixel_match_claimed": False,
        "limits": ["Clean source texture residual is retained unless that individual pixel cannot fit the Y range.",
                   "Destination low-frequency Y is estimated, not an exact background pixel copy.",
                   "Feathering and retained texture may leave visible differences; inspect actual pasted context."]}


def _preserve_core_luminance(rgb: np.ndarray, proposed_chroma: np.ndarray,
                             core: np.ndarray, *, _selected_only: bool = False) -> tuple[np.ndarray, dict]:
    """Adapt only chroma along a Y-neutral line inside the RGB gamut."""
    # Preserve full-frame BLAS dispatch as in the frozen020 implementation;
    # compact the returned pixels only, after all diagnostics are measured.
    rgbf = rgb.astype(np.float64)
    weights = np.array([.2126, .7152, .0722], dtype=np.float64)
    source_y = rgbf @ weights
    source_chroma = rgbf - source_y[..., None]
    target_chroma = proposed_chroma.astype(np.float64)
    target_chroma -= (target_chroma @ weights)[..., None]
    delta = target_chroma - source_chroma
    delta -= (delta @ weights)[..., None]
    bounds = np.ones_like(rgbf)
    np.divide(255. - rgbf, delta, out=bounds, where=delta > 1e-9)
    np.divide(-rgbf, delta, out=bounds, where=delta < -1e-9)
    strength = np.minimum(1., np.maximum(0., bounds.min(axis=2)))
    # A small margin avoids floating-point channel overshoot, not RGB clipping.
    strength = np.where(strength < 1., strength * (1. - 1e-9), strength)
    candidate = rgbf + strength[..., None] * delta
    # A near-white original can round a neutralized colour to full255. Back off
    # chroma movement on that pixel, preserving original Y at every iteration.
    rounded = np.rint(candidate)
    for _ in range(20):
        new_white = np.all(rounded == 255, axis=2) & ~np.all(rgb == 255, axis=2)
        new_black = np.all(rounded == 0, axis=2) & ~np.all(rgb == 0, axis=2)
        bad = core & (new_white | new_black)
        if not np.any(bad):
            break
        strength[bad] *= .5
        candidate[bad] = rgbf[bad] + strength[bad, None] * delta[bad]
        rounded[bad] = np.rint(candidate[bad])
    else:
        strength[bad] = 0.
        candidate[bad] = rgbf[bad]
        rounded[bad] = rgbf[bad]
    if np.any(candidate[core] < -1e-6) or np.any(candidate[core] > 255. + 1e-6):
        raise ValueError("core chroma correction cannot be represented without clipping")
    result = rounded.astype(np.uint8)
    error = (result.astype(np.float64) @ weights - source_y)[core]
    if error.size and np.max(np.abs(error)) > 1.:
        raise ValueError("core source luminance preservation failed")
    values = strength[core]
    endpoint_stats = _core_endpoint_stats(rgb, result, core)
    return result[core] if _selected_only else result, {"policy": "original_donor_Rec709_Y_preserved_chroma_only_v1",
        "formula": "RGBcore=RGBsource+per_pixel_lambda*(target_chroma-source_chroma); chroma_delta dot Rec709=0",
        "luminance_weights_RGB": weights.tolist(), "core_luminance_offset": 0.,
        "core_luminance_gain": 1., "core_brightness_matching_applied": False,
        "core_texture_gain_applied": False, "channel_clipping_applied": False,
        "chroma_movement_scale_min_median_max": [float(np.min(values)), float(np.median(values)), float(np.max(values))] if values.size else None,
        "chroma_movement_reduced_pixel_fraction": float(np.mean(values < 1.)) if values.size else 0.,
        "source_to_final_luma_max_abs_error": float(np.max(np.abs(error))) if error.size else 0.,
        "source_to_final_luma_mean_abs_error": float(np.mean(np.abs(error))) if error.size else 0.,
        "luma_error_scope": "actual factor core, after RGB uint8 rounding; exact before rounding",
        "luma_error_allowed_max": 1.,
        "final_core_endpoint_stats": endpoint_stats,
        "limits": ["Luminance is preserved; colour/chroma is intentionally adapted.",
                   "Uint8 rounding permits at most1 Rec709 luminance unit; no deliberate brightening or darkening."]}


def match_appearance(donor_rgb: np.ndarray, support: np.ndarray,
                     background_rgb: np.ndarray, reference_mask: np.ndarray, *,
                     factor_core_mask: np.ndarray | None = None,
                     source_valid_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Replace clean surface baselines, retaining the donor damage residual.

    ``support`` and ``reference_mask`` are clean context for statistics, not
    factor cores. Same-shape inputs share destination coordinates, allowing a
    spatial target baseline. Different shapes explicitly use the legacy global
    fallback. Apply RGB only using the caller's source-valid composition alpha.
    Excluded donor pixels are not all damage: some can be invalid crop pixels.
    Actual composition must provide both explicit masks. Its factor core keeps
    original donor Rec709 luminance; only chroma adapts without channel clipping.
    """
    donor_rgb, background_rgb = _rgb(donor_rgb, "donor_rgb"), _rgb(background_rgb, "background_rgb")
    support = _mask(support, donor_rgb.shape[:2], "support")
    reference_mask = _mask(reference_mask, background_rgb.shape[:2], "reference_mask")
    if support.sum() < 16 or reference_mask.sum() < 16:
        raise ValueError("appearance matching requires >=16 clean pixels in each context")
    spatial = donor_rgb.shape == background_rgb.shape
    core = None if factor_core_mask is None else _mask(factor_core_mask, donor_rgb.shape[:2], "factor_core_mask")
    valid = None if source_valid_mask is None else _mask(source_valid_mask, donor_rgb.shape[:2], "source_valid_mask")
    if (core is None) != (valid is None):
        raise ValueError("factor_core_mask and source_valid_mask must be supplied together")
    if core is not None and (np.any(core & ~valid) or np.any(support & ~valid) or np.any(core & support)):
        raise ValueError("factor core and clean context must be disjoint and source-valid")
    rgbf = donor_rgb.astype(np.float32)
    luma_weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    y = rgbf @ luma_weights
    low, residual, source, source_rgb_low = _context_stats(donor_rgb, support, robust=spatial,
                                                          _rgbf=rgbf, _luminance=y)
    target_low, _, target, target_rgb_low = _context_stats(background_rgb, reference_mask, robust=spatial)
    texture_bounds = (.9, 1.1) if spatial else (.75, 1.25)
    chroma_bounds = (.9, 1.1) if spatial else (.4, 1.6)
    texture_gain = float(np.clip(target["texture_residual_MAD"] / max(source["texture_residual_MAD"], 1.), *texture_bounds))
    chroma_gain = float(np.clip(target["chroma_spread"] / max(source["chroma_spread"], 1.), *chroma_bounds))
    # Only known clean context gets texture-statistic adaptation. The factor
    # core lies outside support and retains its full original luma residual.
    clean_weight = np.minimum(ndi.distance_transform_edt(support) / 3., 1.).astype(np.float32)
    chroma = rgbf - y[..., None]
    if spatial:
        # A global median offset leaves the donor's illumination slope visible
        # as a pasted island. Use the destination field at the same coordinates.
        # Both fields are estimated solely from clean pixels; dark cracks and
        # broad powder/loss contrast remain in the donor residual, not the field.
        corrected_low = target_low
        source_chroma_low = source_rgb_low - low[..., None]
        target_chroma_low = target_rgb_low - target_low[..., None]
        # Chroma residual is also unchanged on factor cores. Only clean texture
        # receives a narrow gain; no core equalization or histogram flattening.
        chroma_residual_gain = 1. + (chroma_gain - 1.) * clean_weight
        adjusted_chroma = target_chroma_low + (chroma - source_chroma_low) * chroma_residual_gain[..., None]
        low_gain, offset, chroma_offset = None, None, None
        mode = "same_shape_target_spatial_clean_context_baseline"
        formula = "Yout=target_clean_low+(donor_Y-source_clean_low)*clean_weighted_texture_gain; core_gain=1"
        chroma_formula = "Cout=target_clean_chroma_low+(donor_chroma-source_clean_chroma_low)*clean_weighted_chroma_gain; core_gain=1"
    else:
        # Legacy callers with unrelated image shapes have no pointwise target
        # coordinate correspondence, so only global statistics are meaningful.
        low_gain = float(np.clip(target["luminance_p90_p10"] / max(source["luminance_p90_p10"], 4.), .85, 1.15))
        offset = float(np.clip(target["luminance_median"] - source["luminance_median"], -64., 64.))
        corrected_low = source["luminance_median"] + offset + low_gain * (low - source["luminance_median"])
        source_chroma = np.array(source["chroma_median"], dtype=np.float32)
        target_chroma = np.array(target["chroma_median"], dtype=np.float32)
        chroma_offset = np.clip(target_chroma - source_chroma, -32., 32.)
        adjusted_chroma = source_chroma + chroma_offset + chroma_gain * (chroma - source_chroma)
        mode = "different_shape_legacy_global_statistics_fallback"
        formula = "Yout=source_median+clamped_median_offset+low_gain*(source_clean_low-source_median)+(donor_Y-source_clean_low)*clean_weighted_texture_gain; core_gain=1"
        chroma_formula = "Cout=source_median_chroma+clamped_median_chroma_offset+chroma_gain*(donor_chroma-source_median_chroma)"
    corrected_y = corrected_low + residual * (1. + (texture_gain - 1.) * clean_weight)
    # Median chroma vector need not have zero weighted luminance. Remove that
    # small component so chroma matching cannot alter the retained luma term.
    adjusted_chroma -= (adjusted_chroma @ luma_weights)[..., None]
    adjusted = corrected_y[..., None] + adjusted_chroma
    gamut = {"enabled": False, "status": "NOT_RUN_NO_EXPLICIT_PASTED_CORE"}
    core_luma = {"enabled": False, "status": "NOT_RUN_NO_EXPLICIT_PASTED_CORE"}
    core_rgb, context_rgb, context_only = None, None, None
    if core is not None:
        context_only = valid & ~core
        if np.any(context_only):
            context_rgb, gamut = _match_context_pixels(donor_rgb, corrected_y, adjusted_chroma,
                                                       corrected_low, context_only, _selected_only=True)
        if np.any(core):
            core_rgb, core_luma = _preserve_core_luminance(donor_rgb, adjusted_chroma, core, _selected_only=True)
            core_luma["enabled"] = True
            core_luma["status"] = "PASS_SOURCE_CORE_LUMINANCE_PRESERVED"
    output = np.rint(np.clip(adjusted, 0., 255.)).astype(np.uint8)
    clipped = np.any((adjusted < 0.) | (adjusted > 255.), axis=2)
    if context_rgb is not None:
        output[context_only] = context_rgb
        clipped[context_only] = False
    if core_rgb is not None:
        output[core] = core_rgb
        clipped[core] = False
    field_delta = corrected_low - low
    return output, {"schema": "eafd.clean_context_appearance.v5", "mode": mode,
        "source": source, "target": target,
        "luminance_formula": formula if core is None else "context: " + formula + "; actual factor core: Yout=Ysource, no intensity matching",
        "chroma_formula": chroma_formula if core is None else chroma_formula + "; core chroma movement is Y-neutral and reduced to remain in RGB gamut",
        "spatial_target_baseline": spatial,
        "clean_field_method": source["clean_field"]["method"],
        "gamut_control": gamut,
        "core_luminance_policy": core_luma,
        "explicit_pasted_core_supplied": core is not None,
        "source_valid_pixels": int(valid.sum()) if valid is not None else None,
        "clean_texture_gain_bounds": list(texture_bounds), "chroma_gain_bounds": list(chroma_bounds),
        "low_frequency_gain": low_gain, "luminance_offset": offset,
        "clean_context_texture_gain": texture_gain, "factor_luma_residual_gain": 1.,
        "factor_chroma_residual_gain": 1. if spatial else chroma_gain,
        "chroma_gain": chroma_gain, "chroma_offset": chroma_offset.tolist() if chroma_offset is not None else None,
        "luminance_baseline_delta_min_median_max": [float(np.min(field_delta)), float(np.median(field_delta)), float(np.max(field_delta))],
        "luminance_baseline_delta_scope": "pre-constraint context proposal across the returned crop; not applied to explicit factor core and not the final feathered intensity change",
        "clipped_pixel_fraction": float(np.mean(clipped)),
        "clipped_clean_context_fraction": float(np.mean(clipped[support])),
        "clipped_pixel_fraction_scope": "entire returned crop including excluded pixels that composition may never use; not final pasted-image clipping",
        "statistics_use_clean_context_only": True,
        "non_context_luminance_residual_preserved_before_gamut_control": True,
        "non_context_luminance_residual_preserved_before_clipping": core_luma["enabled"] or not gamut["enabled"],
        "no_geometry_transform": True,
        "limits": ["Context masks must exclude factor cores and invalid source pixels.",
                   "Large excluded regions tend to global clean RGB median; this conservative extrapolation is not a known physical surface field.",
                   "Factor brightness and grain residuals retain gain1; clean-context texture gains do not guarantee invisible donor/background texture boundaries.",
                   "Actual factor core luminance stays at source Y; only chroma changes and its displacement is reduced before gamut overflow.",
                   "Context baseline correction is pixel-local; only a gamut-limited pixel has its residual/chroma constrained. Core Y is unchanged before rounding and within1 unit after rounding.",
                   "This is bounded appearance adaptation, not calibrated physical/material matching."]}
