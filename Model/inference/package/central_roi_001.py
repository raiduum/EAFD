"""Inference-only central specimen crop. No masks, labels, or synthesis inputs.

prepare_image(path) returns RGB uint8 HWC, bool ROI HW, and JSON metadata.
The source image is never changed. A native square of at most 2048 pixels is
selected; only a square smaller than 2048 is enlarged for this inference path.
"""
from pathlib import Path
import math
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

VERSION = "central_rgb_texture_radial_native_crop_001"
OUTPUT_SIDE = 2048


class UnreadableImageError(ValueError):
    """The source cannot be decoded as a complete, usable image."""


class ROIError(ValueError):
    """The central specimen cannot be isolated under the stated geometry."""


def _smooth_periodic(values, median_size=15, sigma=2):
    pad = max(median_size, int(4 * sigma))
    extended = np.pad(values, pad, mode="wrap")
    filtered = ndi.median_filter(extended, size=median_size)
    return ndi.gaussian_filter1d(filtered, sigma)[pad:-pad]


def detect_specimen(rgb, working_max=900, angular_rays=720):
    """Derive a star-shaped central silhouette from source RGB alone.

    Boundary detection runs on a bounded working image, while crop sampling
    uses native source pixels. Low confidence is recorded and extreme invalid
    geometry raises ROIError rather than using a whole-image fallback.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ROIError("EXPECTED_UINT8_RGB_HWC")
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        raise ROIError("SOURCE_TOO_SMALL_FOR_CENTRAL_SPECIMEN")
    scale = min(1.0, float(working_max) / max(h, w))
    ww, wh = max(32, round(w * scale)), max(32, round(h * scale))
    small = np.asarray(Image.fromarray(rgb).resize((ww, wh), Image.Resampling.LANCZOS), dtype=np.float32)
    sx, sy = ww / w, wh / h
    gray = .299 * small[..., 0] + .587 * small[..., 1] + .114 * small[..., 2]
    smooth = ndi.gaussian_filter(gray, .5)
    mean = ndi.uniform_filter(smooth, 7)
    texture = np.sqrt(np.maximum(ndi.uniform_filter(smooth * smooth, 7) - mean * mean, 0))
    ch, cw = max(1, wh // 10), max(1, ww // 10)
    corners = np.concatenate([texture[:ch, :cw].ravel(), texture[-ch:, :cw].ravel(),
                              texture[:ch, -cw:].ravel(), texture[-ch:, -cw:].ravel()])
    middle = texture[wh // 3:2 * wh // 3, ww // 3:2 * ww // 3]
    central_texture = float(np.percentile(middle, 60))
    # A tray frame in a corner must not set a threshold above the actual
    # specimen's texture and erase the entire central component.
    corner_threshold = min(float(np.percentile(corners, 90)) * 1.2,
                           central_texture * .70)
    threshold = max(1.8, corner_threshold, central_texture * .20)
    observed = texture > threshold
    coarse = ndi.binary_closing(observed, structure=np.ones((9, 9), bool))
    # Closing must not discard a specimen genuinely touching the raster edge.
    coarse[:5] |= observed[:5]
    coarse[-5:] |= observed[-5:]
    coarse[:, :5] |= observed[:, :5]
    coarse[:, -5:] |= observed[:, -5:]
    # Remove thin tray-frame edges before hole filling; otherwise a connected
    # paper frame could fill its interior and masquerade as the specimen.
    dy, dx = np.mgrid[-10:11, -10:11]
    coarse = ndi.binary_opening(np.pad(coarse, 12, mode="edge"),
                                structure=dx * dx + dy * dy <= 100)[12:-12, 12:-12]
    labels, _ = ndi.label(coarse)
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    central_labels = np.unique(labels[wh // 3:2 * wh // 3, ww // 3:2 * ww // 3])
    central_labels = central_labels[central_labels > 0]
    if not len(central_labels):
        raise ROIError("NO_RGB_CENTER_FOREGROUND")
    # The largest component intersecting the central third is the specimen.
    coarse = ndi.binary_fill_holes(labels == central_labels[np.argmax(areas[central_labels])])
    coarse = ndi.binary_opening(np.pad(coarse, 12, mode="edge"),
                                structure=dx * dx + dy * dy <= 100)[12:-12, 12:-12]
    ay, ax = np.nonzero(coarse)
    if len(ax) < wh * ww * .08:
        raise ROIError("INSUFFICIENT_CENTRAL_FOREGROUND")
    # A bbox center tolerates a moderately off-center specimen without following
    # paper-frame or shadow appendages through a free global shape fit.
    cx = (float(ax.min()) + float(ax.max())) / 2
    cy = (float(ay.min()) + float(ay.max())) / 2
    if math.hypot((cx - (ww - 1) / 2), (cy - (wh - 1) / 2)) > .20 * min(wh, ww):
        raise ROIError("FOREGROUND_NOT_CENTRAL")
    if not coarse[round(cy), round(cx)]:
        raise ROIError("CENTER_NOT_INSIDE_FOREGROUND")
    n = int(angular_rays)
    bins = np.floor(np.mod(np.arctan2(ay - cy, ax - cx), 2 * np.pi) * n / (2 * np.pi)).astype(int)
    seed = np.zeros(n, dtype=float)
    np.maximum.at(seed, bins, np.hypot(ay - cy, ax - cx))
    typical = float(np.median(seed[seed > 0]))
    good = (seed > .65 * typical) & (seed < 1.30 * typical)
    angular_coverage = float(good.mean())
    observed_bins = np.flatnonzero(good)
    if angular_coverage < .75:
        raise ROIError("INSUFFICIENT_RGB_ANGULAR_COVERAGE")
    seed = np.interp(np.arange(n), np.r_[observed_bins - n, observed_bins, observed_bins + n],
                     np.tile(seed[observed_bins], 3))
    seed = _smooth_periodic(seed)
    theta = np.arange(n) * 2 * np.pi / n
    ct, st = np.cos(theta), np.sin(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        fx = np.where(ct >= 0, (ww - 1 - cx) / np.maximum(ct, 1e-12),
                      (0 - cx) / np.minimum(ct, -1e-12))
        fy = np.where(st >= 0, (wh - 1 - cy) / np.maximum(st, 1e-12),
                      (0 - cy) / np.minimum(st, -1e-12))
    frame = np.minimum(fx, fy)
    span = max(12, round(min(wh, ww) * .10))
    lo = max(8, math.floor(float(np.percentile(seed, 5))) - span)
    hi = min(math.ceil(float(frame.max())), math.ceil(float(np.percentile(seed, 95))) + span)
    if hi <= lo:
        raise ROIError("NO_BOUNDARY_SEARCH_INTERVAL")
    radii = np.broadcast_to(np.arange(lo, hi + 1, dtype=float)[None, :], (n, hi - lo + 1))
    def sample(a, offset):
        r = radii + offset
        return ndi.map_coordinates(a, [cy + st[:, None] * r, cx + ct[:, None] * r],
                                   order=1, mode="nearest")
    inner = (sample(texture, -3) + sample(texture, -6) + sample(texture, -9)) / 3
    outer = (sample(texture, 3) + sample(texture, 6) + sample(texture, 9)) / 3
    drop = np.log((inner + 1.5) / (outer + 1.5))
    edge = (sample(gray, 2) - sample(gray, -2)) / 15
    scores = (np.clip(drop, -2.5, 2.5) + 1.5 * np.tanh(np.abs(edge))
              - .15 * np.log1p(outer) - .005 * np.abs(radii - seed[:, None]))
    scores[radii > frame[:, None] + .5] = -1e4
    near_frame = (seed >= frame - 5) & (frame < min(wh, ww) * .48)
    for i in np.flatnonzero(near_frame):
        j = int(np.argmin(abs(radii[i] - frame[i])))
        scores[i, j] = max(scores[i, j], 2.0)
    # Smoothness is part of boundary estimation, not morphological erosion.
    cost = -scores
    prev = cost[0].copy()
    back = np.zeros(cost.shape, dtype=np.int16)
    width = cost.shape[1]
    js = np.arange(width)
    for i in range(1, n):
        best = np.full(width, np.inf)
        arg = np.zeros(width, dtype=np.int16)
        for shift in range(-6, 7):
            ix = js - shift
            valid = (ix >= 0) & (ix < width)
            candidate = np.full(width, np.inf)
            candidate[valid] = prev[ix[valid]] + .05 * abs(shift)
            take = candidate < best
            best[take] = candidate[take]
            arg[take] = ix[take]
        prev = cost[i] + best
        back[i] = arg
    idx = np.zeros(n, dtype=int)
    idx[-1] = int(np.argmin(prev))
    for i in range(n - 1, 0, -1):
        idx[i - 1] = back[i, idx[i]]
    contour = radii[np.arange(n), idx]
    contour = ndi.median_filter(np.pad(contour, 1, mode="wrap"), size=3)[1:-1]
    contour = np.minimum(contour, frame)
    boundary_xy = np.c_[(cx + ct * contour + .5) / sx - .5,
                         (cy + st * contour + .5) / sy - .5]
    x0 = max(0, int(math.floor(float(boundary_xy[:, 0].min()))))
    y0 = max(0, int(math.floor(float(boundary_xy[:, 1].min()))))
    x1 = min(w, int(math.ceil(float(boundary_xy[:, 0].max()))) + 1)
    y1 = min(h, int(math.ceil(float(boundary_xy[:, 1].max()))) + 1)
    if min(x1 - x0, y1 - y0) < min(h, w) * .25:
        raise ROIError("IMPLAUSIBLY_SMALL_SPECIMEN_BOUNDARY")
    weak_fraction = float((scores[np.arange(n), idx] < .3).mean())
    return {
        "working_shape_hw": [wh, ww], "working_scale_xy": [sx, sy],
        "working_center_xy": [cx, cy], "working_contour_radii": contour,
        "detected_bbox_xyxy": [x0, y0, x1, y1], "boundary_xy": boundary_xy,
        "diagnostics": {
            "algorithm": VERSION, "RGB_only": True, "old_masks_or_ROI_read": False,
            "coarse_texture_threshold": threshold, "coarse_angular_coverage": angular_coverage,
            "weak_boundary_fraction": weak_fraction,
            "search_limit_fraction": float(((idx < 2) | (idx >= width - 2)).mean()),
            "detection_review_required": bool(weak_fraction > .25 or
                                               ((idx < 2) | (idx >= width - 2)).mean() > .10),
            "angular_rays": n, "native_silhouette_erosion": False,
        },
    }


def prepare_rgb(rgb, source_path=None, *, native_output=False):
    """Prepare an already decoded, EXIF-oriented RGB source for inference."""
    rgb = np.asarray(rgb)
    detection = detect_specimen(rgb)
    h, w = rgb.shape[:2]
    dx0, dy0, dx1, dy1 = detection["detected_bbox_xyxy"]
    side = min(OUTPUT_SIDE, h, w, max(dx1 - dx0, dy1 - dy0))
    if side < 32:
        raise ROIError("NO_USABLE_NATIVE_SQUARE")
    cx, cy = (dx0 + dx1 - 1) / 2, (dy0 + dy1 - 1) / 2
    x0 = min(max(0, round(cx - (side - 1) / 2)), w - side)
    y0 = min(max(0, round(cy - (side - 1) / 2)), h - side)
    crop = rgb[y0:y0 + side, x0:x0 + side].copy()
    sx, sy = detection["working_scale_xy"]
    wcx, wcy = detection["working_center_xy"]
    # Evaluate the same boundary at native pixel centers inside the actual crop.
    yy, xx = np.indices((side, side), dtype=np.float32)
    wx, wy = (xx + x0 + .5) * sx - .5, (yy + y0 + .5) * sy - .5
    rays = detection["working_contour_radii"]
    angles = np.mod(np.arctan2(wy - wcy, wx - wcx), 2 * np.pi) * len(rays) / (2 * np.pi)
    limit = np.interp(angles.ravel(), np.arange(len(rays) + 1), np.r_[rays, rays[0]]).reshape(side, side)
    native_roi = np.hypot(wx - wcx, wy - wcy) <= limit + .5 * min(sx, sy)
    if not .20 < float(native_roi.mean()) <= 1.0:
        raise ROIError("IMPLAUSIBLE_CROPPED_SPECIMEN_AREA")
    if side < OUTPUT_SIDE:
        out_rgb = (crop if native_output else
                   np.asarray(Image.fromarray(crop).resize((OUTPUT_SIDE, OUTPUT_SIDE),
                                                          Image.Resampling.LANCZOS)).copy())
        out_roi = np.asarray(Image.fromarray(native_roi).resize((OUTPUT_SIDE, OUTPUT_SIDE),
                                                               Image.Resampling.NEAREST), dtype=bool)
    else:
        out_rgb, out_roi = crop, native_roi
    out_rgb[~native_roi if native_output else ~out_roi] = 0
    cropped_sides = {"left": dx0 < x0, "top": dy0 < y0,
                     "right": dx1 > x0 + side, "bottom": dy1 > y0 + side}
    vertices = detection["boundary_xy"]
    polygon_area = float(abs(np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1)) -
                             np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))) / 2)
    meta = {
        "schema": "eafd.central_specimen_inference_preprocessing.v1",
        "algorithm": VERSION, "source_path": None if source_path is None else str(source_path),
        "source_shape_hw": [int(h), int(w)], "bbox_xyxy": [int(x0), int(y0), int(x0 + side), int(y0 + side)],
        "native_crop_bbox_xyxy": [int(x0), int(y0), int(x0 + side), int(y0 + side)],
        "detected_bbox_xyxy": detection["detected_bbox_xyxy"],
        "native_crop_side": int(side), "output_shape_hw": [OUTPUT_SIDE, OUTPUT_SIDE],
        "resize_scale": float(OUTPUT_SIDE / side), "upsampled": side < OUTPUT_SIDE,
        "downsampled": False, "inference_only_resize": True,
        "source_pixel_coordinate_map": "source_x=(out_x+0.5)/resize_scale-0.5+bbox_x0; same for y",
        "source_pixels_only": True, "synthesis_or_inpainting": False,
        "outside_detected_specimen_rgb": [0, 0, 0],
        "ROI_pixels": int(out_roi.sum()), "ROI_fraction": float(out_roi.mean()),
        "native_crop_ROI_pixels": int(native_roi.sum()),
        "detected_polygon_area_native_pixels_estimate": polygon_area,
        "detected_silhouette_cropped_fraction_estimate": float(
            max(0.0, 1.0 - float(native_roi.sum()) / max(1.0, polygon_area))),
        "native_crop_ROI_frame_touch_pixels": {
            "left": int(native_roi[:, 0].sum()), "top": int(native_roi[0].sum()),
            "right": int(native_roi[:, -1].sum()), "bottom": int(native_roi[-1].sum()),
        },
        "returned_frame": "native_crop" if native_output else "2048_preview",
        "native_crop_rgb_uint8_resize_before_gray": False if native_output else side < OUTPUT_SIDE,
        "detected_specimen_cropped_sides": cropped_sides,
        "detected_specimen_partially_cropped": any(cropped_sides.values()),
        "working_shape_hw": detection["working_shape_hw"],
        "working_scale_xy": detection["working_scale_xy"],
        "native_detected_boundary_xy": detection["boundary_xy"].round(3).tolist(),
        "diagnostics": detection["diagnostics"],
    }
    return (np.ascontiguousarray(out_rgb),
            np.ascontiguousarray(native_roi if native_output else out_roi, dtype=bool), meta)


def _prepare_image(path, native_output):
    path = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as source:
                source.load()
                stored_shape = [int(source.height), int(source.width)]
                orientation = int(source.getexif().get(274, 1))
                oriented = ImageOps.exif_transpose(source)
                rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise UnreadableImageError(f"SOURCE_DECODE_FAILED:{type(exc).__name__}:{exc}") from exc
    out_rgb, out_roi, meta = prepare_rgb(rgb, source_path=path, native_output=native_output)
    meta["stored_source_shape_hw"] = stored_shape
    meta["source_EXIF_orientation"] = orientation
    meta["EXIF_orientation_applied"] = orientation not in (0, 1)
    return out_rgb, out_roi, meta


def prepare_image(path):
    """Decode a source and return a 2048 RGB preview plus its 2048 ROI.

    The inference engine should use prepare_image_native for gray-before-resize
    FP32 preprocessing. This RGB helper is for previews and geometry consumers.
    """
    return _prepare_image(path, native_output=False)


def prepare_image_native(path):
    """Return native square RGB/ROI before any interpolation or uint8 resize.

    The engine converts this RGB to FP32 gray first, then performs ROI-weighted
    LANCZOS interpolation to the explicit 2048 frame when native_side < 2048.
    Metadata records the final intended frame and exact native source mapping.
    """
    return _prepare_image(path, native_output=True)
