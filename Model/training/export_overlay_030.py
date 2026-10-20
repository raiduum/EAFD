"""One native grayscale/color overlay and lossless four-bit membership per image.

PNG is a visualization only. Every overlap is retained in a packed-nibble NPZ;
zero membership never implies a physical negative annotation. No grade gating,
factor-specific PNG, resizing, inference or probability fitting occurs here.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import re
import numpy as np
from PIL import Image

FACTORS = ('C', 'F', 'G', 'D')
BASE_COLORS = np.array([[255, 48, 48], [32, 208, 96], [32, 112, 255], [216, 64, 224]], dtype=np.uint8)
OVERLAY_ALPHA = 0.70
GRAY_COEFFICIENTS = (0.299, 0.587, 0.114)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def palette_legend():
    rows = []
    for membership in range(1, 16):
        members = [j for j in range(4) if membership & (1 << j)]
        color = np.rint(BASE_COLORS[members].astype(np.float64).mean(0)).astype(np.uint8)
        rows.append(dict(membership=membership, factors=[FACTORS[j] for j in members], palette_RGB=color.tolist()))
    require(len({tuple(r['palette_RGB']) for r in rows}) == 15, 'PALETTE_COMBINATION_COLLISION')
    return rows


def membership_from_confidence(confidence, roi, threshold=.5):
    a = np.asarray(confidence)
    require(type(threshold) is float and threshold == .5, 'FIXED_HALF_THRESHOLD_REQUIRED')
    require(isinstance(roi, np.ndarray) and roi.dtype == np.bool_ and roi.ndim == 2 and roi.any(), 'BOOLEAN_NONEMPTY_NATIVE_ROI_REQUIRED')
    require(a.shape == (4, *roi.shape) and a.dtype.kind == 'f' and np.isfinite(a).all()
            and ((a >= 0) & (a <= 1)).all() and not a[:, ~roi].any(), 'FINITE_ROI_CLIPPED_NATIVE_CONFIDENCE_REQUIRED')
    selected = a >= threshold
    return np.sum(selected.astype(np.uint8) * np.array([1, 2, 4, 8], np.uint8)[:, None, None], axis=0, dtype=np.uint8)


def pack_membership(membership):
    require(isinstance(membership, np.ndarray) and membership.dtype == np.uint8 and membership.ndim == 2
            and (membership < 16).all(), 'NATIVE_FOUR_BIT_MEMBERSHIP_REQUIRED')
    flat = membership.ravel(order='C')
    packed = flat[::2].copy()
    packed[:len(flat)//2] |= flat[1::2] << 4
    return packed


def unpack_membership(packed, shape_hw):
    require(isinstance(shape_hw, (tuple, list, np.ndarray)) and len(shape_hw) == 2
            and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and v > 0 for v in shape_hw), 'POSITIVE_NATIVE_SHAPE_REQUIRED')
    n = int(shape_hw[0]) * int(shape_hw[1]); a = np.asarray(packed)
    require(a.dtype == np.uint8 and a.ndim == 1 and len(a) == (n + 1)//2, 'PACKED_NIBBLE_BYTES_DIFFER')
    require(n % 2 == 0 or int(a[-1] >> 4) == 0, 'UNUSED_HIGH_NIBBLE_MUST_BE_ZERO')
    flat = np.empty(len(a)*2, np.uint8); flat[::2] = a & 15; flat[1::2] = a >> 4
    return flat[:n].reshape(tuple(map(int, shape_hw)))


def render_overlay(rgb, roi, membership):
    require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (*roi.shape, 3), 'NATIVE_UINT8_RGB_REQUIRED_FOR_DISPLAY')
    require(membership.dtype == np.uint8 and membership.shape == roi.shape and (membership < 16).all()
            and not membership[~roi].any(), 'NATIVE_ROI_MEMBERSHIP_REQUIRED')
    # This rounding is display-only, never the grayscale model input.
    gray = np.rint(np.sum(rgb.astype(np.float64) * np.array(GRAY_COEFFICIENTS), axis=-1)).clip(0, 255).astype(np.uint8)
    canvas = np.repeat(gray[..., None], 3, axis=-1)
    legend = palette_legend(); palette = np.zeros((16, 3), np.uint8)
    for row in legend:
        palette[row['membership']] = row['palette_RGB']
    active = membership > 0
    canvas[active] = np.rint((1 - OVERLAY_ALPHA) * canvas[active].astype(float)
                            + OVERLAY_ALPHA * palette[membership[active]]).clip(0, 255).astype(np.uint8)
    return canvas


def artifact_ref(path):
    path = Path(path); raw = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def export_overlay(output, name, rgb, roi, confidence, *, geometry, checkpoint_ref,
                   transform_ref, score_probability_output, metrics, source_refs,
                   image_class, reference_scores):
    """Append native artifacts for an already evaluated selected-checkpoint row."""
    from scores_probability_030 import verify_raw_reference
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', name)
            and '..' not in name, 'SAFE_SAMPLE_ID_REQUIRED')
    require(type(image_class) is int and image_class in (0, 1), 'INTEGER_BINARY_CLASS_REQUIRED')
    require(set(metrics) == set(FACTORS) and len(reference_scores) == 4, 'FOUR_FACTOR_METRICS_AND_REFERENCE_SCORES_REQUIRED')
    require(image_class != 0 or (reference_scores[0] is None and metrics['C']['valid'] == 0), 'NEGATIVE_C_MUST_BE_UNOBSERVED')
    cp, tr = verify_raw_reference(checkpoint_ref), verify_raw_reference(transform_ref)
    require(score_probability_output['checkpoint_ref'] == cp and score_probability_output['transform_ref'] == tr
            and score_probability_output['probability_primary_head'] == 'weighted_sum'
            and len(score_probability_output['probability_heads']) == 7, 'BOUND_SEVEN_HEAD_PREDICTION_REQUIRED')
    require(geometry['native_shape_hw'] == list(roi.shape)
            and geometry['native_roi_pixel_sha256'] == hashlib.sha256(np.ascontiguousarray(roi).tobytes()).hexdigest(), 'NATIVE_ROI_GEOMETRY_HASH_DIFFERS')
    membership = membership_from_confidence(confidence, roi)
    canvas = render_overlay(rgb, roi, membership)
    packed = pack_membership(membership)
    require(np.array_equal(unpack_membership(packed, roi.shape), membership), 'FOUR_BIT_ROUNDTRIP_FAILED')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / (name + suffix) for k, suffix in (('overlay', '_overlay.png'), ('membership', '_membership.npz'), ('record', '_output.json'))}
    require(not any(p.exists() for p in paths.values()), 'OUTPUT_ALREADY_EXISTS')
    with paths['overlay'].open('xb') as stream:
        Image.fromarray(canvas, mode='RGB').save(stream, format='PNG', compress_level=6)
        stream.flush(); os.fsync(stream.fileno())
    with paths['membership'].open('xb') as stream:
        np.savez_compressed(stream, membership_4bit_packed=packed, shape_hw=np.asarray(roi.shape, np.int64),
            roi_packbits_little=np.packbits(roi.ravel(order='C'), bitorder='little'),
            factor_bit_values=np.array([1, 2, 4, 8], np.uint8), threshold=np.asarray(.5, np.float64))
        stream.flush(); os.fsync(stream.fileno())
    counts = {f: int(((membership & (1 << j)) != 0).sum()) for j, f in enumerate(FACTORS)}
    histogram = np.bincount(membership.ravel(), minlength=16).tolist()
    row = dict(schema='eafd.grayscale030.native_combined_overlay.v1', status='PASS_ONE_NATIVE_OVERLAY_AND_PACKED_MEMBERSHIP',
        sample_id=name, image_class=image_class, native_shape_hw=list(roi.shape), native_roi_pixels=int(roi.sum()),
        checkpoint_ref=cp, transform_ref=tr, source_refs=source_refs, geometry=geometry,
        overlay_ref=artifact_ref(paths['overlay']), membership_ref=artifact_ref(paths['membership']),
        png_count=1, png_mode='RGB', mask_metrics=metrics, reference_scores=list(reference_scores),
        complete_weighted_sum_GT_observed=image_class == 1,
        reference_weighted_sum=None if image_class == 0 else math.fsum(score_probability_output['factor_weights'][f]*reference_scores[j] for j,f in enumerate(FACTORS)),
        metrics_scope='candidate_reference_membership_inside_native_RGB_ROI',
        predicted_factor_pixels=counts, membership_histogram_all_native=histogram,
        overlap_pixels=sum(histogram[i] for i in range(1, 16) if bin(i).count('1') > 1), outside_ROI_selection_pixels=0,
        native_membership_pixel_sha256=hashlib.sha256(membership.tobytes(order='C')).hexdigest(),
        mask_encoding=dict(array='membership_4bit_packed', dtype='uint8', factor_bits=dict(zip(FACTORS, [1, 2, 4, 8])),
            packing='row-major pixels; even pixel in low nibble, odd pixel in high nibble; odd final padding nibble zero',
            unpack_count=int(roi.size), zero='no predicted factor membership; not physical negative GT',
            overlap='bitwise union; each of all four factors independently retained', threshold=.5,
            ROI_array='roi_packbits_little', ROI_packing='C order, little bit order, exact native pixel count'),
        visualization=dict(background='native grayscale Y=0.299R+0.587G+0.114B, display rounding only',
            alpha=OVERLAY_ALPHA, legend=palette_legend(), composition='each nonzero bit combination has one unique mixed palette color; alpha blended over grayscale',
            PNG_color_is_not_machine_mask=True, RGB_used_as_model_input=False, native_resolution=True,
            per_factor_or_grade_PNGs=False, embedded_legend_outside_native_frame=False))
    row.update(score_probability_output)
    with paths['record'].open('xb') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n')
        stream.flush(); os.fsync(stream.fileno())
    row['record_ref'] = artifact_ref(paths['record'])
    return row
