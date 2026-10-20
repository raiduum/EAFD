"""Bounded low-frequency tone joining in NORMAL pixels of saved014 images.

This does not regenerate images, relabel damage, or alter any CFGD core RGB.
The source texture residual is retained relative to a local median tone estimate;
it is not a claim that every spatial frequency is mathematically unchanged.
"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import ndimage as ndi


POLICY = {
    'version': 'eafd.normal_appearance_join.v1',
    'normal_definition': 'ROI_and_not_any_C_F_G_D',
    'factor_geometry_seeds': ['F', 'G', 'D'],
    'factor_component_connectivity': 8,
    'minimum_FGD_union_component_pixels': 64,
    'normal_band_radius_pixels': 48.0,
    'band_taper': 'raised_cosine_one_at_seed_zero_at_radius',
    'source_tone_estimator': 'channelwise_8x8_median_of_nearest_NORMAL_extended_RGB',
    'median_window_pixels': 8,
    'target_tone_estimator': 'normalized_Gaussian_of_source_tone_with_NORMAL_weights_only',
    'target_sigma_pixels': 16.0,
    'target_Gaussian_truncate': 3.0,
    'correction_channel_limit': 24.0,
    'RGB_rule': 'rint(original_RGB_plus_bounded_tapered_tone_correction)',
    'new_RGB_endpoint_policy': 'do_not_create_new_zero_or_255_channel_endpoints',
    'factor_RGB_used_in_tone_estimation': False,
    'C_boundary_used_as_seed': False,
    'new_texture_copy_or_blur_of_output_RGB': False,
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _boundary(values, roi):
    edge = np.zeros(roi.shape, bool)
    change = (values[1:] != values[:-1]) & roi[1:] & roi[:-1]
    edge[1:] |= change
    edge[:-1] |= change
    change = (values[:, 1:] != values[:, :-1]) & roi[:, 1:] & roi[:, :-1]
    edge[:, 1:] |= change
    edge[:, :-1] |= change
    return edge


def _patch_owner(roi, valid, patches):
    """Validate final surviving runs, without inferring validity from RGB."""
    h, w = roi.shape
    owner = np.full((h, w), -1, np.int32)
    seen = set()
    gap = roi & ~valid
    _require(isinstance(patches, (list, tuple)), 'patches must be final011 patch records')
    for patch in patches:
        ident = patch.get('patch_id')
        _require(type(ident) is int and 0 <= ident < np.iinfo(np.int32).max and ident not in seen,
                 'Patch IDs must be unique nonnegative int32 values')
        seen.add(ident)
        count = 0
        runs = patch.get('target_runs_y_x0_x1')
        _require(isinstance(runs, list), 'Patch final surviving row runs are required')
        for run in runs:
            _require(isinstance(run, (list, tuple)) and len(run) == 3
                     and all(type(v) is int for v in run), 'Invalid patch run')
            y, x0, x1 = run
            _require(0 <= y < h and 0 <= x0 < x1 <= w, 'Patch run outside image')
            _require(gap[y, x0:x1].all(), 'Patch runs must lie inside original011 gap')
            _require((owner[y, x0:x1] == -1).all(), 'Overlapping final patch runs')
            owner[y, x0:x1] = ident
            count += x1 - x0
        if 'final_surviving_pixels' in patch:
            _require(type(patch['final_surviving_pixels']) is int
                     and patch['final_surviving_pixels'] == count, 'Patch surviving count differs')
    _require((owner[gap] >= 0).all(), 'Final patch runs do not cover the original011 gap')
    return owner


def _empty_proof(shape):
    return {'repair_mask': np.zeros(shape, bool), 'geometry_seed_mask': np.zeros(shape, bool),
            'source_tone_rgb': np.empty((0, 3), np.float32),
            'target_tone_rgb': np.empty((0, 3), np.float32),
            'taper': np.empty(0, np.float32),
            'correction_rgb': np.empty((0, 3), np.float32),
            'applied_delta_rgb': np.empty((0, 3), np.int16)}


def repair_normal(rgb, masks, roi, valid, patches):
    """Return (uint8 RGB, proof arrays, JSON-compatible stats), without input edits.

    All N-length proof arrays follow np.flatnonzero(repair_mask) row-major order.
    Replay exactly with np.rint(original[repair_mask].astype(np.float32) +
    proof['correction_rgb']).astype(np.uint8). Masks are read-only inputs; this
    function never returns a replacement label mask.
    """
    _require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
             and rgb.shape[2] == 3, 'rgb must be uint8 HxWx3')
    shape = rgb.shape[:2]
    for name, a in [('roi', roi), ('valid', valid)] + [(k, masks.get(k)) for k in 'CFGD']:
        _require(isinstance(a, np.ndarray) and a.dtype == bool and a.shape == shape,
                 name + ' must be bool HxW')
    _require(not np.any(valid & ~roi), 'valid must be contained in ROI')
    _require(all(not np.any(masks[k] & ~roi) for k in 'CFGD'), 'Factor masks must be contained in ROI')
    factor = np.logical_or.reduce([masks[k] for k in 'CFGD'])
    normal = roi & ~factor
    owner = _patch_owner(roi, valid, patches)
    interface = _boundary(valid, roi)
    piece = _boundary(owner, roi) & (roi & ~valid)
    fgd = np.logical_or.reduce([masks[k] for k in 'FGD'])
    components, count = ndi.label(fgd, structure=np.ones((3, 3), bool))
    areas = np.bincount(components.ravel())
    keep = areas >= POLICY['minimum_FGD_union_component_pixels']
    keep[0] = False
    large_fgd = keep[components]
    factor_boundary = _boundary(large_fgd, roi)
    seed = interface | piece | factor_boundary
    stats = {'schema': 'eafd.normal_appearance_repair.v1', 'policy': dict(POLICY),
             'coordinate_frame': 'immutable_final014_output_pixels',
             'proof_order': 'row_major_np_flatnonzero_repair_mask',
             'immutable_input_RGB_sha256': _hash(rgb),
             'normal_source_RGB_before_sha256': _hash(rgb[normal]),
             'mask_sha256': {k: _hash(masks[k]) for k in 'CFGD'},
             'factor_RGB_before_sha256': _hash(rgb[factor]),
             'ROI_pixels': int(roi.sum()), 'normal_pixels': int(normal.sum()),
             'FGD_union_components': int(count), 'eligible_FGD_union_components': int(keep.sum()),
             'FGD_boundary_seed_pixels': int(factor_boundary.sum()),
             'prefill_interface_seed_pixels': int(interface.sum()), 'copy_piece_seed_pixels': int(piece.sum()),
             'normal_only': True, 'all_factor_RGB_bytes_preserved': True, 'all_masks_unchanged': True,
             'scores_recomputed': False, 'damage_brightness_adjusted': False,
             'limits': ['Geometry selects a normal-only neighborhood; unknown donor context outlines are not reconstructed.',
                        'Source residual is relative to a median tone estimate, not an exact Fourier high-pass invariant.',
                        'The24-level limit can leave a larger original tone step unresolved.',
                        'Factor-labelled seams and factor RGB remain unchanged; numerical checks are not visual approval.']}
    if not seed.any() or not normal.any():
        proof = _empty_proof(shape)
        proof['geometry_seed_mask'] = seed
        stats.update(status='NO_NORMAL_REPAIR_DOMAIN', requested_normal_pixels=0, changed_normal_pixels=0,
                     max_absolute_channel_delta=0, headroom_limited_pixels=0,
                     factor_RGB_after_sha256=stats['factor_RGB_before_sha256'])
        return rgb.copy(), proof, stats
    distance = ndi.distance_transform_edt(~seed)
    radius = POLICY['normal_band_radius_pixels']
    repair = normal & (distance < radius)
    if not repair.any():
        proof = _empty_proof(shape)
        proof['geometry_seed_mask'] = seed
        stats.update(status='NO_NORMAL_REPAIR_DOMAIN', requested_normal_pixels=0, changed_normal_pixels=0,
                     max_absolute_channel_delta=0, headroom_limited_pixels=0,
                     factor_RGB_after_sha256=stats['factor_RGB_before_sha256'])
        return rgb.copy(), proof, stats

    # Extend NORMAL samples solely to define the median near holes/ROI. Damaged
    # pixels and black outsideROI never contribute a color to either tone field.
    nearest = ndi.distance_transform_edt(~normal, return_distances=False, return_indices=True)
    extended = rgb[nearest[0], nearest[1]]
    del nearest
    weights = normal.astype(np.float32)
    sigma = POLICY['target_sigma_pixels']
    truncate = POLICY['target_Gaussian_truncate']
    denominator = ndi.gaussian_filter(weights, sigma=sigma, mode='constant', cval=0., truncate=truncate)
    source_tone = np.empty((int(repair.sum()), 3), np.float32)
    target_tone = np.empty_like(source_tone)
    for ch in range(3):
        # Even8 window avoids phase locking to alternating single-pixel texture.
        low = ndi.median_filter(extended[..., ch], size=POLICY['median_window_pixels'], mode='nearest').astype(np.float32)
        weighted = ndi.gaussian_filter(low * weights, sigma=sigma, mode='constant', cval=0., truncate=truncate)
        source_tone[:, ch] = low[repair]
        target_tone[:, ch] = weighted[repair] / np.maximum(denominator[repair], np.float32(1e-12))
    del extended
    taper = (0.5 * (1. + np.cos(np.pi * distance[repair] / radius))).astype(np.float32)
    limit = np.float32(POLICY['correction_channel_limit'])
    correction = np.clip(target_tone - source_tone, -limit, limit) * taper[:, None]
    original = rgb[repair].astype(np.float32)
    # Clamp the additive correction, not the output image. This deliberately
    # avoids introducing a new0/255 endpoint while leaving source endpoints legal.
    low_room = np.where(original > 0., 1. - original, -original)
    high_room = np.where(original < 255., 254. - original, 255. - original)
    limited = np.maximum(np.minimum(correction, high_room), low_room).astype(np.float32)
    headroom_limited = np.any(limited != correction, axis=1)
    out = rgb.copy()
    out[repair] = np.rint(original + limited).astype(np.uint8)
    actual_delta = out[repair].astype(np.int16) - rgb[repair].astype(np.int16)
    _require(np.array_equal(out[factor], rgb[factor]), 'Factor RGB invariant failed')
    _require(np.array_equal(out[~repair], rgb[~repair]), 'RGB changed outside repair domain')
    _require(np.max(np.abs(actual_delta), initial=0) <= POLICY['correction_channel_limit'], 'Correction cap failed')
    proof = {'repair_mask': repair, 'geometry_seed_mask': seed,
             'source_tone_rgb': source_tone, 'target_tone_rgb': target_tone,
             'taper': taper, 'correction_rgb': limited, 'applied_delta_rgb': actual_delta}
    stats.update(status='PASS_NORMAL_ONLY_BOUNDED_TONE_REPLAY',
                 requested_normal_pixels=int(repair.sum()),
                 changed_normal_pixels=int(np.any(actual_delta != 0, axis=1).sum()),
                 original_prefill_normal_repair_pixels=int((repair & valid).sum()),
                 original_gap_normal_repair_pixels=int((repair & ~valid).sum()),
                 max_absolute_channel_delta=int(np.max(np.abs(actual_delta), initial=0)),
                 mean_absolute_channel_delta=float(np.mean(np.abs(actual_delta))),
                 headroom_limited_pixels=int(headroom_limited.sum()),
                 residual_retention='original minus source_tone, plus target_tone only up to recorded tapered/capped correction',
                 correction_rgb_sha256=_hash(limited), repair_mask_sha256=_hash(repair),
                 factor_RGB_after_sha256=_hash(out[factor]))
    return out, proof, stats
