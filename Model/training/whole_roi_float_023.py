"""Float whole-ROI transforms and native-output bridge, with no source mutation.

The native JPEG-decoded uint8 cache is an input, not an enlarged cache. RGB
resampling runs in float32 and does not round back to uint8. Optional float16
storage is a separate, explicit quantization step. Labels/ROI use nearest.
"""
from __future__ import annotations
import hashlib
import math
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

FACTORS = ('C', 'F', 'G', 'D')
TRANSFORM_VERSION = 'whole_rgb_roi_float_LANCZOS_023_v1'

def _require(condition, message):
    if not condition:
        raise ValueError(message)

def _roi_sha(roi):
    return hashlib.sha256(np.ascontiguousarray(roi).tobytes()).hexdigest()

def prepare_whole_roi(rgb, roi, *, scale=1.5, storage_dtype='float32',
                      target=None, valid=None, image_class=None,
                      maximum_side=3232, maximum_pixels=10445824):
    """Return one enlarged CHW input and aligned boolean supervision, no tiles.

    The caller supplies the previously approved RGB-only ROI. Factor targets
    cannot select the bbox. No labels, source cores or score targets are changed.
    """
    _require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
             and rgb.shape[-1] == 3, 'NATIVE_HWC_RGB_UINT8_REQUIRED')
    _require(isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.shape == rgb.shape[:2]
             and roi.any(), 'NONEMPTY_NATIVE_BOOLEAN_RGB_ROI_REQUIRED')
    _require(isinstance(scale, (int, float)) and not isinstance(scale, bool)
             and math.isfinite(scale) and scale >= 1, 'FINITE_SCALE_AT_LEAST_ONE')
    _require(storage_dtype in ('float16', 'float32'), 'EXPLICIT_FLOAT_STORAGE_REQUIRED')
    _require((target is None) == (valid is None), 'PAIRED_TARGET_VALIDITY_REQUIRED')
    if target is not None:
        _require(target.dtype == valid.dtype == np.bool_ and target.shape == valid.shape == (4, *roi.shape),
                 'BOOLEAN_NATIVE_FOUR_FACTOR_TARGET_AND_VALID_REQUIRED')
        _require(isinstance(image_class, (int, np.integer)) and not isinstance(image_class, (bool, np.bool_))
                 and image_class in (0, 1), 'EXPLICIT_CLASS_REQUIRED_WITH_TARGET')
        _require(image_class != 0 or not valid[0].any(), 'NEGATIVE_C_MUST_REMAIN_UNOBSERVED')
    y, x = np.nonzero(roi)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1
    h, w = y1-y0, x1-x0
    sh, sw = math.ceil(h*scale), math.ceil(w*scale)
    ph, pw = math.ceil(sh/4)*4, math.ceil(sw/4)*4
    _require(max(ph, pw) <= maximum_side and ph*pw <= maximum_pixels,
             'WHOLE_ROI_SIZE_CAP_NO_HIDDEN_DOWNSCALE_OR_TILE_FALLBACK')
    foreground = roi[y0:y1, x0:x1]
    def nearest(array):
        return np.asarray(Image.fromarray(array.astype(np.uint8)).resize((sw, sh), Image.Resampling.NEAREST)).astype(bool)
    resized_roi = nearest(foreground)
    # Pixel integers are converted exactly before normalization or resampling.
    source = rgb[y0:y1, x0:x1].astype(np.float32) / np.float32(255.)
    source[~foreground] = 0
    channels = [np.asarray(Image.fromarray(source[..., c]).resize((sw, sh), Image.Resampling.LANCZOS), dtype=np.float32)
                for c in range(3)]
    image = np.stack(channels)
    # Lanczos can overshoot the numeric RGB range; range clipping is explicit.
    image = np.clip(image, 0., 1.)
    image[:, ~resized_roi] = 0
    output = np.zeros((3, ph, pw), dtype=np.dtype(storage_dtype))
    output[:, :sh, :sw] = image.astype(storage_dtype)
    feature_valid = np.zeros((1, ph, pw), dtype=bool)
    feature_valid[0, :sh, :sw] = resized_roi
    geometry = dict(transform_version=TRANSFORM_VERSION, box_xyxy=[x0,y0,x1,y1],
        native_shape_hw=list(roi.shape), native_crop_hw=[h,w], resized_hw=[sh,sw], padded_hw=[ph,pw],
        padding_bottom_right=[ph-sh,pw-sw], requested_scale=float(scale), effective_scale_yx=[sh/h,sw/w],
        native_roi_pixels=int(roi.sum()), native_roi_pixel_sha256=_roi_sha(roi),
        rgb_resample='Pillow_F_float32_LANCZOS_then_clip_zero_one', authority_resample='nearest',
        float_storage_dtype=storage_dtype, uint8_roundtrip_after_resize=False,
        source_native_uint8_cache_reused=True, source_labels_modified=False,
        source_target_selects_bbox=False, spatial_inputs_per_image=1, tiles=0)
    result = dict(image=output, feature_valid=feature_valid, geometry=geometry)
    if target is not None:
        aligned_target = np.zeros((4,ph,pw),dtype=bool)
        aligned_valid = np.zeros_like(aligned_target)
        for c in range(4):
            aligned_target[c,:sh,:sw] = nearest(target[c,y0:y1,x0:x1])
            aligned_valid[c,:sh,:sw] = nearest(valid[c,y0:y1,x0:x1] & foreground) & resized_roi
        result.update(mask_target=aligned_target, mask_valid=aligned_valid)
    return result

def restore_native_confidence(mask_logits, geometry, native_roi):
    """Inverse geometry on confidence, then gate original ROI; never threshold first."""
    _require(geometry.get('transform_version') == TRANSFORM_VERSION, 'EXACT_TRANSFORM_VERSION_REQUIRED')
    _require(native_roi.dtype == np.bool_ and list(native_roi.shape) == geometry['native_shape_hw']
             and _roi_sha(native_roi) == geometry['native_roi_pixel_sha256'], 'EXACT_NATIVE_RGB_ROI_REQUIRED')
    _require(bool(native_roi.any()), 'NONEMPTY_NATIVE_RGB_ROI_REQUIRED')
    y, x = np.nonzero(native_roi)
    expected_box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
    expected_h, expected_w = expected_box[3]-expected_box[1], expected_box[2]-expected_box[0]
    scale = geometry['requested_scale']
    _require(isinstance(scale, (int,float)) and not isinstance(scale,bool)
             and math.isfinite(scale) and scale >= 1, 'EXACT_RESIZE_SCALE_REQUIRED')
    expected_sh, expected_sw = math.ceil(expected_h*scale), math.ceil(expected_w*scale)
    expected_ph, expected_pw = math.ceil(expected_sh/4)*4, math.ceil(expected_sw/4)*4
    _require(geometry['box_xyxy'] == expected_box
             and geometry['native_crop_hw'] == [expected_h,expected_w]
             and geometry['resized_hw'] == [expected_sh,expected_sw]
             and geometry['padded_hw'] == [expected_ph,expected_pw]
             and geometry['padding_bottom_right'] == [expected_ph-expected_sh,expected_pw-expected_sw]
             and geometry['effective_scale_yx'] == [expected_sh/expected_h,expected_sw/expected_w]
             and geometry['native_roi_pixels'] == int(native_roi.sum())
             and geometry['spatial_inputs_per_image'] == 1 and geometry['tiles'] == 0,
             'GEOMETRY_MUST_MATCH_EXACT_NATIVE_ROI_AND_SCALE')
    ph,pw = geometry['padded_hw']; sh,sw = geometry['resized_hw']
    _require(mask_logits.shape == (1,4,ph,pw) and mask_logits.is_floating_point()
             and bool(torch.isfinite(mask_logits).all()), 'FINITE_ONE_WHOLE_FOUR_FACTOR_LOGITS_REQUIRED')
    x0,y0,x1,y1 = geometry['box_xyxy']
    _require(0 <= x0 < x1 <= native_roi.shape[1] and 0 <= y0 < y1 <= native_roi.shape[0]
             and [y1-y0,x1-x0] == geometry['native_crop_hw'] and 0 < sh <= ph and 0 < sw <= pw,
             'CONSISTENT_WHOLE_GEOMETRY_REQUIRED')
    with torch.autocast(device_type=mask_logits.device.type, enabled=False):
        probability = mask_logits.float().sigmoid()[:,:,:sh,:sw]
        crop = F.interpolate(probability, size=(y1-y0,x1-x0), mode='bilinear', align_corners=False)
    native = np.zeros((4,*native_roi.shape),dtype=np.float32)
    native[:,y0:y1,x0:x1] = crop[0].detach().cpu().numpy()
    native[:,~native_roi] = 0
    return native

def predict_native(model, prepared, native_roi):
    """Single whole-image inference bridge; no checkpoint loading/probability fit."""
    _require(not model.training, 'EVAL_MODE_REQUIRED')
    device = next(model.parameters()).device
    image = torch.from_numpy(prepared['image'].astype(np.float32)).unsqueeze(0).to(device)
    feature = torch.from_numpy(prepared['feature_valid']).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model(image, feature, return_masks=True)
    _require(prediction['scores'].shape == (1,4) and prediction['score_sum'].shape == (1,), 'FOUR_SCORE_OUTPUT_REQUIRED')
    scores = prediction['scores'][0].float()
    _require(bool(torch.isfinite(scores).all()) and bool(((scores>=0)&(scores<=1)).all()), 'FINITE_NORMALIZED_SCORES_REQUIRED')
    _require(torch.allclose(prediction['score_sum'].float(), (prediction['scores'].float()*model.factor_weights).sum(1), atol=1e-6, rtol=1e-6), 'FIXED_WEIGHTED_SUM_REQUIRED')
    return dict(mask_confidence=restore_native_confidence(prediction['mask_logits'], prepared['geometry'], native_roi),
                scores=dict(zip(FACTORS, scores.cpu().tolist())), geometry=prepared['geometry'],
                probabilities=None, probability_status='pending_new_checkpoint_bound_train_only_fit',
                EAFD_independent_head=None)

def export_native_result(export_image, output, name, rgb, roi, native_prediction, factor_weights, **kwargs):
    """Reuse the approved per-image exporter, not its old five-view inference path.

    A new probability fit must be bound to the new selected checkpoint before
    probabilities can be attached; this prototype bridge intentionally emits null.
    """
    _require('probabilities' not in kwargs and 'geometry' not in kwargs, 'BRIDGE_OWNS_PROBABILITY_AND_GEOMETRY')
    return export_image(output, name, rgb, native_prediction['mask_confidence'],
        native_prediction['scores'], factor_weights, roi=roi, geometry=native_prediction['geometry'],
        probabilities=None, **kwargs)
