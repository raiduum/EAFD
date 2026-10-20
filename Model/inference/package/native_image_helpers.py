"""Current native-image preprocessing and output helpers. No previous inference runner or probability converter."""

from __future__ import annotations

from datetime import datetime, timezone

import hashlib

import json

import os

from pathlib import Path

import threading

import numpy as np

from PIL import Image, ImageDraw, ImageOps

GRAY_COEFFICIENTS = (.299, .587, .114)

COLORS = np.array([[255, 45, 60], [255, 165, 30], [30, 205, 115], [35, 125, 255]], np.uint8)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def utc():
    return datetime.now(timezone.utc).isoformat()

def raw_pin(path, expected=None):
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), 'REGULAR_FILE_REQUIRED:' + str(p))
    before = p.stat(); h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    after = p.stat()
    require(all(getattr(before, k) == getattr(after, k) for k in
                ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')),
            'FILE_CHANGED_DURING_READ:' + str(p))
    ref = {'path': str(p), 'sha256': h.hexdigest(), 'bytes': after.st_size}
    if expected is not None:
        require(all(ref[k] == expected[k] for k in ('sha256', 'bytes')),
                'RAW_PIN_MISMATCH:' + str(p))
    return ref

def atomic_json(path, value, *, replace=False):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.tmp-{os.getpid()}-{threading.get_ident()}')
    with tmp.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(tmp, p)
    else:
        try:
            os.link(tmp, p)
        finally:
            tmp.unlink()
    return raw_pin(p)

def image_file(path, array, *, format='PNG', max_side=None):
    p = Path(path); require(not p.exists(), 'IMAGE_OUTPUT_EXISTS:' + str(p))
    picture = Image.fromarray(array)
    if max_side is not None:
        picture.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    tmp = p.with_name(p.name + f'.tmp-{os.getpid()}-{threading.get_ident()}')
    options = {'compress_level': 1} if format == 'PNG' else {'quality': 90, 'subsampling': 0}
    with tmp.open('xb') as stream:
        picture.save(stream, format=format, **options)
        stream.flush(); os.fsync(stream.fileno())
    try:
        os.link(tmp, p)
    finally:
        tmp.unlink()
    return raw_pin(p)

def fixed_gray(rgb, roi):
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8
            and rgb.shape == (2048, 2048, 3), 'FIXED_2048_RGB_UINT8_REQUIRED')
    require(isinstance(roi, np.ndarray) and roi.dtype == np.bool_
            and roi.shape == (2048, 2048) and roi.any(), 'FIXED_2048_BOOL_ROI_REQUIRED')
    # Exact same FP32 arithmetic as gray_roi_030 scale=1, retaining the entire
    # requested crop frame instead of automatically cropping the ROI bbox again.
    source = rgb.astype(np.float32)
    source /= np.float32(255.)
    source *= np.asarray(GRAY_COEFFICIENTS, dtype=np.float32)
    gray = source.sum(-1)
    gray *= roi
    return np.ascontiguousarray(gray[None]), np.ascontiguousarray(roi[None])

def prepare_native_crop(rgb, roi):
    """Resize only short native crops, converting grayscale before interpolation.

    Keep the full central crop frame. Outside-specimen pixels never enter the
    grayscale interpolation; signed LANCZOS coverage uses the frozen positive
    BILINEAR fallback. RGB resampling below is only for user-facing previews.
    """
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
            and rgb.shape[2] == 3 and rgb.shape[0] == rgb.shape[1]
            and 0 < rgb.shape[0] <= 2048, 'NATIVE_SQUARE_CROP_AT_MOST_2048_REQUIRED')
    require(isinstance(roi, np.ndarray) and roi.dtype == np.bool_
            and roi.shape == rgb.shape[:2] and roi.any(), 'NATIVE_CROP_BOOLEAN_ROI_REQUIRED')
    if roi.shape == (2048, 2048):
        image, valid = fixed_gray(rgb, roi)
        return rgb, roi, image, valid, {'kernel': 'none', 'gray_before_resize': True,
                                     'uint8_roundtrip_for_model': False, 'fallback_pixels': 0}
    resized_roi = np.asarray(Image.fromarray(roi.astype(np.uint8)).resize(
        (2048, 2048), Image.Resampling.NEAREST)).astype(bool)
    source = rgb.astype(np.float32) / np.float32(255.)
    source *= np.asarray(GRAY_COEFFICIENTS, dtype=np.float32)
    gray = source.sum(-1); gray *= roi

    def resample(value, kernel):
        return np.asarray(Image.fromarray(np.asarray(value, np.float32)).resize(
            (2048, 2048), kernel), dtype=np.float32)

    numerator = resample(gray, Image.Resampling.LANCZOS)
    coverage = resample(roi.astype(np.float32), Image.Resampling.LANCZOS)
    require(np.isfinite(numerator).all() and np.isfinite(coverage).all(), 'FINITE_GRAY_RESAMPLE_REQUIRED')
    safe = resized_roi & (coverage > 1e-6); fallback = resized_roi & ~safe
    enlarged = np.zeros((2048, 2048), np.float32)
    np.divide(numerator, coverage, out=enlarged, where=safe)
    if fallback.any():
        positive_numerator = resample(gray, Image.Resampling.BILINEAR)
        positive_coverage = resample(roi.astype(np.float32), Image.Resampling.BILINEAR)
        require(np.isfinite(positive_numerator).all() and np.isfinite(positive_coverage).all()
                and (positive_coverage[fallback] > 1e-6).all(), 'FINITE_POSITIVE_COVERAGE_REQUIRED')
        np.divide(positive_numerator, positive_coverage, out=enlarged, where=fallback)
    require(np.isfinite(enlarged).all(), 'FINITE_GRAY_MODEL_INPUT_REQUIRED')
    np.clip(enlarged, 0., 1., out=enlarged)
    display_rgb = np.asarray(Image.fromarray(rgb).resize((2048, 2048), Image.Resampling.LANCZOS)).copy()
    display_rgb[~resized_roi] = 0
    return display_rgb, resized_roi, np.ascontiguousarray(enlarged[None]), np.ascontiguousarray(resized_roi[None]), {
        'kernel': 'masked_FP32_LANCZOS_positive_BILINEAR_coverage_guard', 'gray_before_resize': True,
        'uint8_roundtrip_for_model': False, 'fallback_pixels': int(fallback.sum()),
        'native_crop_shape_hw': list(roi.shape), 'model_shape_hw': [2048, 2048]}

def membership_from_logits(logits, roi):
    value = np.asarray(logits)
    require(value.shape == (4, *roi.shape) and value.dtype.kind == 'f'
            and np.isfinite(value).all(), 'FINITE_FOUR_FACTOR_LOGITS_REQUIRED')
    # sigmoid(logit)>=.5 iff logit>=0; threshold before any display resize.
    planes = (value >= 0) & roi[None]
    return np.sum(planes.astype(np.uint8) * np.array([1, 2, 4, 8], np.uint8)[:, None, None],
                  axis=0, dtype=np.uint8)

def overlay(rgb, membership):
    palette = np.zeros((16, 3), np.uint8)
    for code in range(1, 16):
        palette[code] = np.rint(COLORS[[j for j in range(4) if code & (1 << j)]].mean(0))
    active = membership > 0; canvas = rgb.copy()
    canvas[active] = np.rint(.35 * canvas[active] + .65 * palette[membership[active]]).astype(np.uint8)
    return canvas

def source_context(path, geometry):
    with Image.open(path) as original:
        picture = ImageOps.exif_transpose(original).convert('RGB')
        # ROI helper stores the source-oriented crop bbox; no coordinates are
        # guessed when an optional overlay field is unavailable.
        box = next((geometry[k] for k in ('native_crop_bbox_xyxy', 'crop_box_xyxy', 'crop_xyxy',
                                        'crop_bbox_xyxy', 'source_crop_xyxy', 'bbox_xyxy')
                    if k in geometry), None)
        if box is not None:
            ImageDraw.Draw(picture).rectangle(tuple(box), outline=(255, 64, 64), width=max(2, min(picture.size) // 250))
        picture.thumbnail((640, 640), Image.Resampling.LANCZOS)
        return np.asarray(picture, dtype=np.uint8)
