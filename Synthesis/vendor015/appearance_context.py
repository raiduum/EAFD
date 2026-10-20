"""Reproject full-native clean donor context outside immutable damage cores.

The existing placement affine is the only geometry. Native NORMAL texture is
retained as a local residual; its tone is anchored to the already rendered FGD
edge and blended into destination NORMAL pixels over48px. Damage RGB is fixed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from eafd_synthesis.confidence_inputs import transform_native_component


POLICY = {
    'version': 'eafd.native_clean_context_reprojection.v2',
    'source_scope': 'full_native_original_beyond_saved24px_crop',
    'native_clean_definition': 'native_ROI_and_not_any_full_C_F_G_D_score_evidence_mask',
    'target_definition': 'output_ROI_and_not_any_final_C_F_G_D',
    'patch_scope': 'patch_id_primary_and_all_selected_companion_contributions',
    'selected_component_connectivity': 8,
    'context_width_output_pixels': 48.0,
    'distance_definition': 'Euclidean_EDT_to_reconstructed_patch_core_intersect_final_FGD',
    'sampling': 'inverse_existing_native_to_output_affine_then_floor(native_xy_plus0.5)',
    'source_selection': 'only_the_geometrically_nearest_reprojected_native_pixel_no_clean_neighbor_fallback',
    'source_RGB_adjustment': 'native_normal_texture_residual_plus_rendered_FGD_edge_tone',
    'native_normal_tone_sigma_pixels': 4.0,
    'rendered_core_tone_sigma_pixels': 6.0,
    'tone_Gaussian_truncate': 3.0,
    'tone_weights': 'source_native_clean_for_source_tone_and_patch_FGD_core_excluding_C_for_edge_tone',
    'tone_sampling': 'source_tone_at_NN_native_source_and_rendered_tone_at_nearest_eligible_core_pixel',
    'texture_residual': 'raw_native_RGB_minus_normalized_source_normal_tone',
    'residual_gamut': 'single_per_pixel_gain_in_0_to1_only_as_required_to_fit_core_edge_tone_plus_residual',
    'C_only_branches_create_context': False,
    'alpha': '0.5*(1+cos(pi*distance/48))_for_0<distance<48',
    'overlap_weight': 'source_alpha_squared_divided_by_(distance_plus1)_squared',
    'overlap_proposal': 'normalized_weighted_edge_tone_plus_gamut_safe_native_texture_residual',
    'overlap_opacity': 'maximum_available_source_alpha',
    'RGB_rule': 'rint(before*(1-alpha)+proposal*alpha)_float32',
    'unsupported_source': 'keep_existing_RGB',
    'factor_RGB_policy': 'all_final_C_F_G_D_bytes_immutable',
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def _checked(root, ref):
    _require(isinstance(ref, dict) and isinstance(ref.get('path'), str)
             and type(ref.get('bytes')) is int and ref['bytes'] >= 0, 'Invalid native source reference')
    name = ref['path']
    path = PurePosixPath(name)
    _require(name and not path.is_absolute() and '..' not in path.parts and '\\' not in name
             and path.as_posix() == name, 'Native source ref must remain bundle-relative')
    p = root
    for part in path.parts:
        p = p / part
        _require(not p.is_symlink(), 'Source symlinks are not accepted')
    _require(p.is_file() and root in p.resolve().parents, 'Native source reference escaped or is missing')
    stamp = p.stat()
    raw = p.read_bytes()
    after = p.stat()
    _require((stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)
             == (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
             'Native source changed while reading')
    _require(len(raw) == ref['bytes'] and hashlib.sha256(raw).hexdigest() == ref.get('sha256'),
             'Native source raw pin mismatch: ' + name)
    return p


def _same_ref(a, b, label):
    _require(all(a.get(k) == b.get(k) for k in ('path', 'bytes', 'sha256')), label + ' source reference differs')


def _image(path, mode):
    with Image.open(path) as image:
        result = np.array(image.convert(mode))
    return result


def _load_source(root, contributions):
    first = contributions[0]
    refs = first['source_refs']
    metadata_path = _checked(root, refs['metadata_ref'])
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    _require(metadata['source_key'] == first['donor_key'], 'Donor identity differs from native metadata')
    _same_ref(metadata['original_ref'], refs['original_ref'], 'Native RGB')
    _same_ref(metadata['ROI_ref'], refs['ROI_ref'], 'Native ROI')
    all_refs = {'metadata_ref': refs['metadata_ref'], 'original_ref': metadata['original_ref'],
                'ROI_ref': metadata['ROI_ref'],
                'factor_mask_refs': {f: metadata['factor_score_evidence'][f]['mask_ref'] for f in 'CFGD'}}
    original_path = _checked(root, all_refs['original_ref'])
    roi_path = _checked(root, all_refs['ROI_ref'])
    source_rgb = _image(original_path, 'RGB')
    source_roi = _image(roi_path, 'L') > 0
    _require(source_rgb.dtype == np.uint8 and source_rgb.shape == source_roi.shape + (3,)
             and list(source_roi.shape) == metadata['native_shape_hw'], 'Native RGB/ROI dimensions differ')
    source_masks = {}
    for f in 'CFGD':
        source_masks[f] = _image(_checked(root, all_refs['factor_mask_refs'][f]), 'L') > 0
        _require(source_masks[f].shape == source_roi.shape
                 and not np.any(source_masks[f] & ~source_roi), 'Native factor mask frame/support differs')
    for cp in contributions:
        _require(cp['donor_key'] == first['donor_key'], 'One patch has multiple donors')
        for key in ('metadata_ref', 'original_ref', 'ROI_ref'):
            _same_ref(cp['source_refs'][key], refs[key], 'Patch ' + key)
        _same_ref(cp['source_refs']['score_evidence_mask_ref'], all_refs['factor_mask_refs'][cp['factor']],
                  'Contribution evidence mask')
    clean = source_roi & ~np.logical_or.reduce([source_masks[f] for f in 'CFGD'])
    return source_rgb, source_roi, source_masks, clean, all_refs


def _affine(placement):
    transform = placement['transform']
    matrix = np.asarray(transform['source_native_to_output_affine'], dtype=np.float64)
    _require(matrix.shape == (3, 3) and np.isfinite(matrix).all()
             and np.allclose(matrix[2], [0., 0., 1.], atol=1e-12, rtol=0), 'Invalid native output affine')
    crop_matrix = np.asarray(transform['source_crop_to_output_affine'], dtype=np.float64)
    x0, y0, _, _ = transform['original_bbox_xyxy']
    offset = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    _require(crop_matrix.shape == (3, 3) and np.isfinite(crop_matrix).all()
             and np.allclose(matrix, crop_matrix @ offset, rtol=0, atol=1e-9),
             'Native and saved-crop placement affines disagree')
    linear = matrix[:2, :2]
    gram = linear.T @ linear
    _require(abs(np.linalg.det(linear)) > 1e-12 and np.diag(gram).min() > 0
             and abs(gram[0, 1]) <= 1e-10 * max(1., float(np.diag(gram).max())),
             'Native sampling supports orthogonal scale/rotation/reflection, not shear')
    inverse = np.linalg.inv(matrix)
    corners = np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
    maximum_rounding_distance = float(np.linalg.norm(corners @ linear.T, axis=1).max())
    return matrix, inverse, maximum_rounding_distance


def _patch_core(contributions, source_masks, placement, output_masks, roi):
    core = np.zeros(roi.shape, bool)
    details = []
    seen = set()
    for cp in contributions:
        factor = cp['factor']
        _require(factor in ('C', 'F', 'G', 'D') and factor not in seen, 'Patch has duplicate or invalid factor contributions')
        seen.add(factor)
        _require(_canonical(cp['placement']) == _canonical(placement), 'Companion placement metadata differs')
        labels, n = ndi.label(source_masks[factor], structure=np.ones((3, 3), bool))
        ids = cp['selected_factor_component_ids']
        _require(isinstance(ids, list) and ids and all(type(i) is int and 1 <= i <= n for i in ids)
                 and ids == sorted(set(ids)), 'Selected native component IDs are not canonical')
        selected = np.isin(labels, ids)
        _require(cp['source_factor_component_count'] == n
                 and cp['source_full_mask_pixels'] == int(source_masks[factor].sum())
                 and cp['source_selected_pixels'] == int(selected.sum()), 'Selected native component evidence differs')
        _require(placement['selected_factor_component_ids'][factor] == ids, 'Placement selected component IDs differ')
        transformed = transform_native_component(selected, placement, roi.shape)
        _require(int(transformed.sum()) == cp['visible_pixels'] and transformed.any()
                 and not np.any(transformed & ~roi)
                 and not np.any(transformed & ~output_masks[factor]), 'Reconstructed base contribution differs from final masks')
        core |= transformed
        details.append({'contribution_id': cp['contribution_id'], 'factor': factor,
                        'selected_component_ids': ids, 'native_pixels': int(selected.sum()),
                        'transformed_pixels': int(transformed.sum()), 'transformed_mask_sha256': _hash(transformed)})
    return core, details


def _empty(shape):
    return {'repair_mask': np.zeros(shape, bool), 'proposal_rgb': np.empty((0, 3), np.float32),
            'alpha': np.empty(0, np.float32), 'applied_delta_rgb': np.empty((0, 3), np.int16),
            'target_flat_indices': np.empty(0, np.int32), 'source_native_flat_indices': np.empty(0, np.int32),
            'patch_indices': np.empty(0, np.int16), 'distance_to_patch_core': np.empty(0, np.float32),
            'projection_error_px': np.empty(0, np.float32), 'source_alpha': np.empty(0, np.float32),
            'source_rgb': np.empty((0, 3), np.uint8), 'normalized_weights': np.empty(0, np.float32),
            'native_normal_low_rgb': np.empty((0, 3), np.float32),
            'texture_residual_rgb': np.empty((0, 3), np.float32),
            'core_anchor_flat_indices': np.empty(0, np.int32),
            'core_edge_rgb': np.empty((0, 3), np.float32),
            'residual_gamut_gain': np.empty(0, np.float32),
            'adapted_source_rgb': np.empty((0, 3), np.float32)}


def _tone_at(rgb, support, ys, xs, sigma):
    """Normalized float32 Gaussian: no outside-ROI or excluded-factor colors."""
    result = np.empty((len(ys), 3), np.float32)
    if not len(ys):
        return result
    weights = support.astype(np.float32)
    denom = ndi.gaussian_filter(weights, sigma=sigma, mode='constant', cval=0.,
                                truncate=POLICY['tone_Gaussian_truncate'])
    _require(np.all(denom[ys, xs] > 1e-12), 'Tone anchor has no eligible local support')
    for channel in range(3):
        numerator = ndi.gaussian_filter(rgb[..., channel].astype(np.float32) * weights,
                                        sigma=sigma, mode='constant', cval=0.,
                                        truncate=POLICY['tone_Gaussian_truncate'])
        result[:, channel] = numerator[ys, xs] / denom[ys, xs]
    return np.clip(result, 0., 255.).astype(np.float32)


def _gamut_residual(edge_tone, residual):
    gain = np.ones(len(residual), np.float32)
    for channel in range(3):
        r = residual[:, channel]
        positive, negative = r > 0., r < 0.
        gain[positive] = np.minimum(gain[positive], (255. - edge_tone[positive, channel]) / r[positive])
        gain[negative] = np.minimum(gain[negative], -edge_tone[negative, channel] / r[negative])
    gain = np.clip(gain, 0., 1.).astype(np.float32)
    return (edge_tone + residual * gain[:, None]).astype(np.float32), gain


def repair_context(rgb, masks, roi, input_bundle_root, baseline_metadata):
    """Restore native clean context with unchanged placement, labels and core RGB.

    N-length arrays are ordered by flatnonzero(repair_mask). M-length mapping
    arrays are ordered by patch_index and then target row-major; repeated target
    indices represent smooth overlapping proposals, never successive RGB edits.
    """
    _require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
             and rgb.shape[2] == 3, 'RGB must be uint8 HxWx3')
    shape = rgb.shape[:2]
    _require(isinstance(roi, np.ndarray) and roi.dtype == bool and roi.shape == shape, 'ROI must be bool HxW')
    _require(isinstance(masks, dict) and all(isinstance(masks.get(f), np.ndarray)
             and masks[f].dtype == bool and masks[f].shape == shape for f in 'CFGD'), 'CFGD must be bool HxW')
    _require(all(not np.any(masks[f] & ~roi) for f in 'CFGD'), 'Final masks extend outside ROI')
    root = Path(input_bundle_root).resolve()
    _require(root.is_dir(), 'Native input bundle does not exist')
    union = np.logical_or.reduce([masks[f] for f in 'CFGD'])
    normal = roi & ~union
    contributions = baseline_metadata['contributions']
    _require(isinstance(contributions, list), 'Baseline contribution list missing')
    groups = {}
    for cp in contributions:
        _require(isinstance(cp['patch_id'], str) and cp['patch_id'], 'Invalid patch ID')
        groups.setdefault(cp['patch_id'], []).append(cp)
    _require(len(groups) < np.iinfo(np.int16).max, 'Too many source patches')
    # Stable lexical ordering makes equal-distance overlaps independent of input
    # contribution iteration. The proposals are blended, not applied in sequence.
    order = sorted(groups)
    count = int(np.prod(shape))
    numerator = np.zeros((count, 3), np.float64)
    denominator = np.zeros(count, np.float64)
    opacity = np.zeros(count, np.float32)
    source_count = np.zeros(count, np.int16)
    maps = {k: [] for k in ('target_flat_indices', 'source_native_flat_indices', 'patch_indices',
                            'distance_to_patch_core', 'projection_error_px', 'source_alpha', 'source_rgb',
                            'native_normal_low_rgb', 'texture_residual_rgb', 'core_anchor_flat_indices',
                            'core_edge_rgb', 'residual_gamut_gain', 'adapted_source_rgb')}
    map_weights = []
    requested_union = np.zeros(shape, bool)
    patch_stats = []
    checked_refs = []
    width = POLICY['context_width_output_pixels']
    for patch_index, patch_id in enumerate(order):
        cps = groups[patch_id]
        placement = cps[0]['placement']
        native_rgb, native_roi, native_masks, native_clean, refs = _load_source(root, cps)
        checked_refs.extend([refs[k] for k in ('metadata_ref', 'original_ref', 'ROI_ref')])
        checked_refs.extend(refs['factor_mask_refs'].values())
        matrix, inverse, rounding_bound = _affine(placement)
        core, selections = _patch_core(cps, native_masks, placement, masks, roi)
        context_core = core & (masks['F'] | masks['G'] | masks['D'])
        tone_core = context_core & ~masks['C']
        distance = ndi.distance_transform_edt(~context_core) if context_core.any() else np.full(shape, np.inf)
        requested = normal & (distance > 0.) & (distance < width) & bool(tone_core.any())
        requested_union |= requested
        targets = np.flatnonzero(requested).astype(np.int32)
        yy, xx = np.unravel_index(targets, shape)
        nx = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
        ny = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
        sx, sy = np.floor(nx + .5).astype(np.int64), np.floor(ny + .5).astype(np.int64)
        h, w = native_roi.shape
        inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        in_roi = np.zeros(len(targets), bool)
        clean = np.zeros(len(targets), bool)
        in_roi[inside] = native_roi[sy[inside], sx[inside]]
        clean[inside] = native_clean[sy[inside], sx[inside]]
        selected = np.flatnonzero(clean)
        output_targets = targets[selected]
        xs, ys = sx[selected], sy[selected]
        values = native_rgb[ys, xs]
        native_low = _tone_at(native_rgb, native_clean, ys, xs, POLICY['native_normal_tone_sigma_pixels'])
        residual = values.astype(np.float32) - native_low
        if len(output_targets):
            nearest_anchor = ndi.distance_transform_edt(~tone_core, return_distances=False, return_indices=True)
            anchor_y = nearest_anchor[0].ravel()[output_targets]
            anchor_x = nearest_anchor[1].ravel()[output_targets]
            del nearest_anchor
        else:
            anchor_y, anchor_x = np.empty(0, np.int32), np.empty(0, np.int32)
        edge_tone = _tone_at(rgb, tone_core, anchor_y, anchor_x, POLICY['rendered_core_tone_sigma_pixels'])
        adapted, residual_gain = _gamut_residual(edge_tone, residual)
        d = distance.ravel()[output_targets].astype(np.float32)
        alpha = (.5 * (1. + np.cos(np.pi * d / width))).astype(np.float32)
        forward_x = matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2]
        forward_y = matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2]
        error = np.hypot(forward_x - xx[selected], forward_y - yy[selected])
        _require(np.all(error <= rounding_bound + 1e-7), 'Nearest reprojected pixel exceeds affine rounding bound')
        weights = alpha.astype(np.float64) ** 2 / (d.astype(np.float64) + 1.) ** 2
        numerator[output_targets] += weights[:, None] * adapted
        denominator[output_targets] += weights
        opacity[output_targets] = np.maximum(opacity[output_targets], alpha)
        source_count[output_targets] += 1
        maps['target_flat_indices'].append(output_targets)
        maps['source_native_flat_indices'].append((ys * w + xs).astype(np.int32))
        maps['patch_indices'].append(np.full(len(selected), patch_index, np.int16))
        maps['distance_to_patch_core'].append(d)
        maps['projection_error_px'].append(error.astype(np.float32))
        maps['source_alpha'].append(alpha)
        maps['source_rgb'].append(values)
        maps['native_normal_low_rgb'].append(native_low)
        maps['texture_residual_rgb'].append(residual)
        maps['core_anchor_flat_indices'].append((anchor_y * shape[1] + anchor_x).astype(np.int32))
        maps['core_edge_rgb'].append(edge_tone)
        maps['residual_gamut_gain'].append(residual_gain)
        maps['adapted_source_rgb'].append(adapted)
        map_weights.append(weights)
        x0, y0, x1, y1 = placement['transform']['original_bbox_xyxy']
        beyond_saved_crop = (xs < x0) | (xs >= x1) | (ys < y0) | (ys >= y1)
        patch_stats.append({'patch_index': patch_index, 'patch_id': patch_id, 'donor_key': cps[0]['donor_key'],
                            'source_refs': refs, 'native_shape_hw': list(native_roi.shape),
                            'source_native_to_output_affine': matrix.tolist(),
                            'placement_transform': json.loads(_canonical(placement['transform'])),
                            'placement_scale': placement['scale'], 'placement_scale_xy': placement['scale_xy'],
                            'nearest_pixel_maximum_output_rounding_distance_px': rounding_bound,
                            'selected_contributions': selections, 'core_pixels': int(core.sum()),
                            'core_sha256': _hash(core), 'native_clean_pixels': int(native_clean.sum()),
                            'context_core_pixels': int(context_core.sum()), 'context_core_sha256': _hash(context_core),
                            'tone_core_pixels': int(tone_core.sum()), 'tone_core_sha256': _hash(tone_core),
                            'requested_normal_context_pixels': len(targets),
                            'supported_normal_context_pixels': len(selected),
                            'unsupported_native_image_bounds_pixels': int((~inside).sum()),
                            'unsupported_native_ROI_pixels': int((inside & ~in_roi).sum()),
                            'excluded_native_factor_pixels': int((in_roi & ~clean).sum()),
                            'supported_full_native_pixels_beyond_saved_crop': int(beyond_saved_crop.sum()),
                            'maximum_actual_projection_error_px': float(error.max(initial=0.)),
                            'native_source_RGB_adjusted': True,
                            'native_texture_residual_gain_min': float(residual_gain.min(initial=1.)),
                            'native_texture_gamut_limited_pixels': int((residual_gain < 1.).sum())})
    repair = (denominator > 0).reshape(shape)
    proof = _empty(shape)
    proof['repair_mask'] = repair
    out = rgb.copy()
    if repair.any():
        targets = np.flatnonzero(repair)
        proposal = (numerator[targets] / denominator[targets, None]).astype(np.float32)
        alpha = opacity[targets]
        before = rgb.reshape(-1, 3)[targets].astype(np.float32)
        mixed = before * (np.float32(1.) - alpha[:, None]) + proposal * alpha[:, None]
        _require(np.isfinite(mixed).all() and mixed.min() >= -1e-5 and mixed.max() <= 255.00001,
                 'Native context weighted blend left RGB gamut')
        out.reshape(-1, 3)[targets] = np.rint(mixed).astype(np.uint8)
        proof.update(proposal_rgb=proposal, alpha=alpha,
                     applied_delta_rgb=out[repair].astype(np.int16) - rgb[repair].astype(np.int16))
    if maps['target_flat_indices']:
        proof.update({key: np.concatenate(values, axis=0) for key, values in maps.items()})
        all_weights = np.concatenate(map_weights)
        proof['normalized_weights'] = (all_weights / denominator[proof['target_flat_indices']]).astype(np.float32)
    _require(np.array_equal(out[union], rgb[union]), 'Context changed a protected final factor pixel')
    _require(np.array_equal(out[~repair], rgb[~repair]), 'Context changed unsupported or out-of-band RGB')
    # Recheck the raw source after all decoding/calculation to bind proof pixels
    # to the same immutable files, not merely to an earlier metadata assertion.
    for ref in {r['path']: r for r in checked_refs}.values():
        _checked(root, ref)
    delta = proof['applied_delta_rgb']
    stats = {'schema': 'eafd.native_clean_context_repair.v2',
             'status': 'PASS_NATIVE_CONTEXT_REPROJECTION_CORE_IMMUTABLE' if repair.any() else 'NO_SUPPORTED_CONTEXT',
             'policy': dict(POLICY), 'patches': patch_stats, 'patch_order': order,
             'baseline_metadata_canonical_sha256': hashlib.sha256(_canonical(baseline_metadata).encode()).hexdigest(),
             'immutable_input_RGB_sha256': _hash(rgb), 'output_RGB_sha256': _hash(out),
             'factor_RGB_before_sha256': _hash(rgb[union]), 'factor_RGB_after_sha256': _hash(out[union]),
             'mask_sha256': {f: _hash(masks[f]) for f in 'CFGD'},
             'requested_normal_context_union_pixels': int(requested_union.sum()),
             'supported_normal_context_union_pixels': int(repair.sum()),
             'unsupported_normal_context_union_pixels': int((requested_union & ~repair).sum()),
             'changed_normal_pixels': int(np.any(delta != 0, axis=1).sum()),
             'multiple_supported_patch_pixels': int((source_count > 1).sum()),
             'maximum_supported_patches_at_pixel': int(source_count.max(initial=0)),
             'maximum_absolute_RGB_channel_change': int(np.abs(delta).max(initial=0)),
             'all_factor_RGB_bytes_preserved': True, 'all_masks_unchanged': True, 'scores_recomputed': False,
             'proof_N_order': 'np.flatnonzero(repair_mask)_row_major',
             'proof_M_order': 'patch_index_then_target_row_major_repeated_targets_are_overlap_proposals',
             'source_coordinate_frame': 'full_native_original_pixels_per_stats_patch',
             'output_coordinate_frame': 'immutable_input014_output_pixels',
             'limits': ['Native clean is the supplied fullCFGD mask complement, not an independent physical-normality claim.',
                        'Missing nativeROI or clean source support remains unchanged; no different clean pixel is substituted.',
                        'Normal native low-frequency color is replaced with rendered FGD edge tone; native texture residual is retained up to gamut control.',
                        'Overlapping donor context textures are alpha blended; exact source RGB copy is not claimed after blending.',
                        'Factor-labelled boundaries themselves are immutable and may remain visible.',
                        'Numerical invariants and source pins do not certify visual naturalness.']}
    return out, proof, stats
