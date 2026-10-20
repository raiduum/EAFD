"""One grayscale whole-ROI view, fixed intensity, explicit native geometry.

JPEG-decoded RGB uint8 is converted to float32 Y before enlargement. Masked
Lanczos numerator/coverage resampling excludes outside RGB without creating a
dark zero-padding fringe. Coverage remains signed (Lanczos has negative lobes);
nonpositive/near-zero valid coverage uses a normalized nonnegative BILINEAR
fallback at those pixels only. Finite data is still required. Final intensity overshoot is
clipped to [0,1]. This is interpolation, not per-image photometric equalization.
"""
import hashlib
import math
import numpy as np
from PIL import Image
import torch

import whole_roi_float_023 as _native_geometry

FACTORS = ("C", "F", "G", "D")
TRANSFORM_VERSION = "whole_gray_roi_float_LANCZOS_positive_coverage_guard_032_v1"
GRAY_COEFFICIENTS = (.299, .587, .114)
GRAY_DEFINITION = "fixed_weighted_gamma_encoded_RGB_not_linear_light"
RESAMPLE_POLICY = "float32_signed_LANCZOS_ROI_weighted_normalization_with_local_BILINEAR_positive_coverage_fallback_then_clip01"
MINIMUM_VALID_COVERAGE = 1e-6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _roi_sha(roi):
    return hashlib.sha256(np.ascontiguousarray(roi).tobytes()).hexdigest()


def prepare_whole_roi(rgb, roi, *, scale=1.5, storage_dtype="float32",
                      target=None, valid=None, image_class=None,
                      maximum_side=4096, maximum_pixels=16777216):
    _require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
             and rgb.shape[-1] == 3, "NATIVE_HWC_RGB_UINT8_REQUIRED")
    _require(isinstance(roi, np.ndarray) and roi.dtype == np.bool_
             and roi.shape == rgb.shape[:2] and roi.any(), "NONEMPTY_NATIVE_BOOLEAN_RGB_ROI_REQUIRED")
    _require(isinstance(scale, (int, float)) and not isinstance(scale, bool)
             and math.isfinite(scale) and scale >= 1, "FINITE_SCALE_AT_LEAST_ONE")
    _require(storage_dtype == "float32", "030_REQUIRES_FLOAT32_GRAY_STORAGE")
    _require(type(maximum_side) is int and maximum_side > 0 and type(maximum_pixels) is int
             and maximum_pixels > 0, "EXPLICIT_POSITIVE_SIZE_CAP_REQUIRED")
    _require((target is None) == (valid is None), "PAIRED_TARGET_VALIDITY_REQUIRED")
    if target is not None:
        _require(target.dtype == valid.dtype == np.bool_ and target.shape == valid.shape == (4, *roi.shape),
                 "BOOLEAN_NATIVE_FOUR_FACTOR_TARGET_AND_VALID_REQUIRED")
        _require(isinstance(image_class, (int, np.integer)) and not isinstance(image_class, bool)
                 and image_class in (0, 1), "EXPLICIT_CLASS_REQUIRED_WITH_TARGET")
        _require(image_class != 0 or not valid[0].any(), "NEGATIVE_C_MUST_REMAIN_UNOBSERVED")
    # Row/column occupancy gives the exact same bbox without materializing two
    # int64 coordinates for every foreground pixel in a multi-megapixel ROI.
    ys, xs = np.flatnonzero(roi.any(axis=1)), np.flatnonzero(roi.any(axis=0))
    x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
    h, w = y1 - y0, x1 - x0
    sh, sw = math.ceil(h * scale), math.ceil(w * scale)
    ph, pw = math.ceil(sh / 4) * 4, math.ceil(sw / 4) * 4
    _require(max(ph, pw) <= maximum_side and ph * pw <= maximum_pixels,
             "WHOLE_ROI_SIZE_CAP_NO_HIDDEN_DOWNSCALE_OR_TILE_FALLBACK")
    foreground = roi[y0:y1, x0:x1]

    def nearest(value):
        return np.asarray(Image.fromarray(value.astype(np.uint8)).resize(
            (sw, sh), Image.Resampling.NEAREST)).astype(bool)

    def lanczos(value):
        return np.asarray(Image.fromarray(np.asarray(value, dtype=np.float32)).resize(
            (sw, sh), Image.Resampling.LANCZOS), dtype=np.float32)

    resized_roi = nearest(foreground)
    rgb_float = rgb[y0:y1, x0:x1].astype(np.float32)
    rgb_float /= np.float32(255.)
    rgb_float *= np.asarray(GRAY_COEFFICIENTS, dtype=np.float32)
    gray = rgb_float.sum(-1)
    del rgb_float
    gray *= foreground
    numerator = lanczos(gray)
    coverage = lanczos(foreground.astype(np.float32))
    _require(np.isfinite(numerator).all() and np.isfinite(coverage).all(),
             "MASKED_LANCZOS_NUMERATOR_AND_COVERAGE_MUST_BE_FINITE")
    # Signed Lanczos can cancel even at a NEAREST-valid foreground pixel.
    # Preserve its exact historical result on safe pixels. For cancellation
    # pixels only, resample the SAME masked numerator and mask coverage with
    # nonnegative bilinear weights, then normalize. Never abs/clamp the signed
    # denominator alone, expand ROI authority, or sample outside-ROI RGB.
    safe = resized_roi & (coverage > MINIMUM_VALID_COVERAGE)
    fallback = resized_roi & ~safe
    enlarged = np.zeros((sh, sw), dtype=np.float32)
    np.divide(numerator, coverage, out=enlarged, where=safe)
    fallback_count = int(fallback.sum())
    fallback_minimum_coverage = None
    if fallback_count:
        def bilinear(value):
            return np.asarray(Image.fromarray(np.asarray(value, dtype=np.float32)).resize(
                (sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
        positive_numerator = bilinear(gray)
        positive_coverage = bilinear(foreground.astype(np.float32))
        _require(np.isfinite(positive_numerator).all() and np.isfinite(positive_coverage).all()
                 and (positive_coverage[fallback] > MINIMUM_VALID_COVERAGE).all(),
                 "POSITIVE_KERNEL_FALLBACK_VALID_COVERAGE_MUST_BE_FINITE_AND_POSITIVE")
        fallback_minimum_coverage = float(positive_coverage[fallback].min())
        np.divide(positive_numerator, positive_coverage, out=enlarged, where=fallback)
    _require(np.isfinite(enlarged).all(), "NORMALIZED_GRAY_OUTPUT_MUST_BE_FINITE")
    np.clip(enlarged, 0., 1., out=enlarged)
    output = np.zeros((1, ph, pw), dtype=np.float32)
    output[0, :sh, :sw] = enlarged
    feature_valid = np.zeros((1, ph, pw), dtype=bool)
    feature_valid[0, :sh, :sw] = resized_roi
    geometry = dict(
        transform_version=TRANSFORM_VERSION, box_xyxy=[x0, y0, x1, y1],
        native_shape_hw=list(roi.shape), native_crop_hw=[h, w],
        resized_hw=[sh, sw], padded_hw=[ph, pw], padding_bottom_right=[ph-sh, pw-sw],
        requested_scale=float(scale), effective_scale_yx=[sh/h, sw/w],
        native_roi_pixels=int(roi.sum()), native_roi_pixel_sha256=_roi_sha(roi),
        rgb_resample="none_grayscale_before_resize", gray_resample=RESAMPLE_POLICY,
        gray_coefficients=list(GRAY_COEFFICIENTS), gray_definition=GRAY_DEFINITION,
        gray_channels=1, gray_conversion_before_resize=True,
        masked_resample_minimum_valid_coverage=MINIMUM_VALID_COVERAGE,
        masked_resample_fallback_kernel="BILINEAR_nonnegative_weights",
        masked_resample_fallback_scope="only_nearest_valid_pixels_with_signed_LANCZOS_coverage_at_or_below_threshold",
        masked_resample_fallback_pixels=fallback_count,
        masked_resample_fallback_minimum_positive_coverage=fallback_minimum_coverage,
        masked_resample_minimum_signed_valid_coverage=float(coverage[resized_roi].min()),
        photometric_equalization=False, per_image_intensity_normalization=False,
        authority_resample="nearest", float_storage_dtype="float32",
        uint8_roundtrip_after_resize=False, source_native_uint8_cache_reused=True,
        source_labels_modified=False, source_target_selects_bbox=False,
        spatial_inputs_per_image=1, tiles=0)
    result = dict(image=output, feature_valid=feature_valid, geometry=geometry)
    if target is not None:
        aligned_target = np.zeros((4, ph, pw), dtype=bool)
        aligned_valid = np.zeros_like(aligned_target)
        # NEAREST selects the same source pixel for all eight Boolean planes.
        # Pack them into one byte to perform one exact categorical resample;
        # no interpolation or competition is introduced between factor bits.
        planes = np.concatenate((target[:, y0:y1, x0:x1], valid[:, y0:y1, x0:x1] & foreground), axis=0)
        codes = np.packbits(planes, axis=0, bitorder='little')[0]
        del planes
        resized_codes = np.asarray(Image.fromarray(codes).resize((sw, sh), Image.Resampling.NEAREST))
        for c in range(4):
            aligned_target[c, :sh, :sw] = (resized_codes & (1 << c)) != 0
            aligned_valid[c, :sh, :sw] = ((resized_codes & (1 << (c+4))) != 0) & resized_roi
        result.update(mask_target=aligned_target, mask_valid=aligned_valid)
    return result


def restore_native_confidence(mask_logits, geometry, native_roi):
    """Use the frozen023 inverse geometry after explicitly validating gray030."""
    _require(geometry.get("transform_version") == TRANSFORM_VERSION
             and geometry.get("gray_coefficients") == list(GRAY_COEFFICIENTS)
             and geometry.get("gray_definition") == GRAY_DEFINITION
             and geometry.get("gray_resample") == RESAMPLE_POLICY
             and geometry.get("gray_channels") == 1
             and geometry.get("gray_conversion_before_resize") is True
             and geometry.get("photometric_equalization") is False
             and geometry.get("per_image_intensity_normalization") is False
             and geometry.get("float_storage_dtype") == "float32",
             "EXACT_GRAY032_TRANSFORM_REQUIRED")
    mapped = dict(geometry)
    # Geometry and confidence interpolation are unchanged. Only the recognized
    # transform name is adapted for the immutable RGB023 inverse implementation.
    mapped["transform_version"] = _native_geometry.TRANSFORM_VERSION
    return _native_geometry.restore_native_confidence(mask_logits, mapped, native_roi)


def predict_native(model, prepared, native_roi):
    _require(not model.training, "EVAL_MODE_REQUIRED")
    device = next(model.parameters()).device
    image = torch.from_numpy(prepared["image"]).unsqueeze(0).to(device)
    valid = torch.from_numpy(prepared["feature_valid"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model(image, valid, return_masks=True)
    scores = prediction["scores"][0].float()
    _require(scores.shape == (4,) and bool(torch.isfinite(scores).all()),
             "FOUR_FINITE_SCORES_REQUIRED")
    _require(torch.equal(prediction["score_sum"], (prediction["scores"] * model.factor_weights).sum(1)),
             "EXACT_FIXED_WEIGHTED_SUM_REQUIRED")
    return dict(mask_confidence=restore_native_confidence(
                    prediction["mask_logits"], prepared["geometry"], native_roi),
                scores=dict(zip(FACTORS, scores.cpu().tolist())), geometry=prepared["geometry"],
                probabilities=None, probability_status="pending_new_checkpoint_bound_train_only_fit",
                EAFD_independent_head=None)


export_native_result = _native_geometry.export_native_result
