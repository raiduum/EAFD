"""Read-only epoch-28 CNN inference on new central-specimen raw-image ROIs.

The 2048 crop/upscale is inference-only. No fitting, target assignment, source
image update, checkpoint update, mask-area score substitution, or training is
performed. Each GPU consumes a disjoint stable manifest shard.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

SCHEMA = 'eafd.raw_originals.inference_spec.v1'
ROW_SCHEMA = 'eafd.raw_originals.inference_row.v1'
FACTORS = ('C', 'F', 'G', 'D')
WEIGHTS = dict(zip(FACTORS, (5.3907350237794, 2.3103150101911716,
                           2.3103150101911716, .7701050033970571)))
CHECKPOINT_SHA = 'c507fb48bbda364eed389865c45bf07e85a93f0d223995461b44d7b68c93ce39'
BINDING_SHA = '12d30d4806ec444c146f6c158799b5fb2d7e9ffa163c876b16a90daa8f1045fa'
PROBABILITY_SHA = '414ea7e558cc87d181fdb76e322bf707a9b28d15220b4576ee54a00ab97a6167'
ANCHOR_CODE_SHA = '0f79b1a4c302a43c3d42bd2ae23a932e409779a92b2f4c5e7a99b9bdbd9fac62'
ANCHOR_RAW = .2585823728247752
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


def bound_json(ref):
    first = raw_pin(ref['path'], ref)
    value = json.loads(Path(ref['path']).read_bytes())
    require(raw_pin(ref['path']) == first, 'JSON_CHANGED_DURING_READ')
    return value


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


def import_path(name, path):
    module_spec = importlib.util.spec_from_file_location(name, path)
    require(module_spec is not None and module_spec.loader is not None, 'IMPORT_SPEC_REQUIRED')
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module; module_spec.loader.exec_module(module)
    return module


def validate_manifest(manifest):
    rows = manifest['rows']; seen = set()
    require(isinstance(rows, list) and rows, 'NONEMPTY_SOURCE_MANIFEST_REQUIRED')
    for row in rows:
        sid = row['id']
        require(isinstance(sid, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,160}', sid)
                and '..' not in sid and sid not in seen, 'UNIQUE_SAFE_SOURCE_ID_REQUIRED')
        seen.add(sid)
        require(isinstance(row['category'], str) and row['category']
                and Path(row['path']).is_absolute(), 'SOURCE_PATH_AND_CATEGORY_REQUIRED')
        if row.get('inventory_read_error') or row.get('read_error'):
            require(row.get('sha256') is None, 'UNREADABLE_SOURCE_CANNOT_HAVE_FABRICATED_PIN')
        else:
            require(isinstance(row['sha256'], str) and re.fullmatch('[0-9a-f]{64}', row['sha256'])
                    and type(row['bytes']) is int and row['bytes'] > 0, 'SOURCE_RAW_PIN_REQUIRED')
    return rows


def load_contract(spec_path, expected_ref):
    spec_ref = raw_pin(spec_path, expected_ref); spec = bound_json(spec_ref)
    require(spec['schema'] == SCHEMA, 'RAW_ORIGINAL_INFERENCE_SPEC_REQUIRED')
    cp = spec['checkpoint_ref']; binding_ref = spec['binding_ref']; pm_ref = spec['probability_model_ref']
    require(cp['sha256'] == CHECKPOINT_SHA and cp['bytes'] == 17455109
            and binding_ref['sha256'] == BINDING_SHA and binding_ref['bytes'] == 8871
            and pm_ref['sha256'] == PROBABILITY_SHA and pm_ref['bytes'] == 25153,
            'IMMUTABLE_EPOCH28_AND_FROZEN_ANCHORED_MODEL_REQUIRED')
    raw_pin(cp['path'], cp); binding = bound_json(binding_ref); model = bound_json(pm_ref)
    require(binding['preprocess']['scale'] == 1.0 and binding['preprocess']['shape_hw'] == [2048, 2048]
            and binding['engine']['model_grouping'] == 'padded32', 'NATIVE2048_MODEL_BINDING_REQUIRED')
    require(model['schema'] == 'eafd.native22k.frozen_original_minimum_anchored_probability.v1'
            and model['anchor']['raw'] == ANCHOR_RAW and model['anchor_probability'] == .5
            and model['public_primary'] == 'weighted_sum' and model['factor_weights'] == WEIGHTS
            and model['selected_checkpoint_ref']['sha256'] == CHECKPOINT_SHA
            and model['selected_binding_ref']['sha256'] == BINDING_SHA,
            'FROZEN_MINIMUM_ANCHORED_PROBABILITY_REQUIRED')
    require(type(spec['shard_count']) is int and 1 <= spec['shard_count'] <= 2,
            'AT_MOST_TWO_GPU_SHARDS_REQUIRED')
    for key, default, lo, hi in (('batch_size', 8, 1, 14), ('cpu_workers', 4, 1, 8), ('main_threads', 16, 1, 32)):
        require(type(spec.get(key, default)) is int and lo <= spec.get(key, default) <= hi,
                'BOUNDED_RESOURCE_SETTING_REQUIRED:' + key)
    package = Path(__file__).resolve().parent
    for name in ('infer_raw_originals_001.py', 'central_roi_001.py'):
        raw_pin(package / name, spec['code_refs'][name])
    shared = Path(spec['shared_package_root']); probability_root = Path(spec['probability_package_root'])
    require(shared.is_absolute() and probability_root.is_absolute(), 'ABSOLUTE_FROZEN_PACKAGE_ROOTS_REQUIRED')
    for name in ('train_engine_030.py', 'task_cnn_033.py'):
        raw_pin(shared / name, binding['code_refs'][name])
    raw_pin(probability_root / 'anchor_probability_package' / 'anchor_frozen_probability_001.py',
            {'sha256': ANCHOR_CODE_SHA, 'bytes': 25627})
    manifest = bound_json(spec['manifest_ref']); rows = validate_manifest(manifest)
    output = Path(spec['output_root'])
    require(output.is_absolute() and output != package and not output.is_relative_to(shared)
            and not shared.is_relative_to(output) and not package.is_relative_to(output)
            and not output.is_relative_to(probability_root) and not probability_root.is_relative_to(output),
            'INFERENCE_OUTPUT_MUST_BE_SEPARATE_FROM_IMMUTABLE_MODEL_PACKAGES')
    for row in rows:
        require(not Path(row['path']).is_relative_to(output), 'SOURCE_IMAGE_CANNOT_BE_INSIDE_OUTPUT')
    return spec, spec_ref, binding, model, rows


def probability_values(probability_module, probability_model, scores):
    f = probability_module.fit_api()
    required_digest = f.digest({key: probability_model[key] for key in (
        'schema', 'heads', 'anchor', 'anchor_report_ref', 'source_probability_model_ref',
        'selected_checkpoint_ref', 'selected_binding_ref', 'split_ref',
        'source_inference_contract_sha256', 'primary_evaluation')})
    require(required_digest == probability_model['inference_contract_sha256'], 'PROBABILITY_CONTRACT_DRIFT')
    values = np.asarray(scores, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] == 4 and np.isfinite(values).all()
            and ((values >= 0) & (values <= 1)).all(), 'FINITE_NORMALIZED_MODEL_SCORE_HEADS_REQUIRED')
    raw = [math.fsum(WEIGHTS[name] * float(row[i]) for i, name in enumerate(FACTORS)) for row in values]
    numeric = {'schema': f.math_api().SCHEMA, 'factor_order': list(FACTORS),
               'primary_head': 'joint_quadratic', 'factor_weights': WEIGHTS,
               'heads': copy.deepcopy(probability_model['heads'])}
    numeric['heads']['weighted_sum'] = copy.deepcopy(probability_model['source_weighted_sum_head'])
    diagnostic = f.math_api().predict_probability_bundle(numeric, values)
    primary, guard = probability_module.anchor_probabilities(
        raw, probability_model['source_weighted_sum_head'], probability_model['anchor']['raw'])
    answer = []
    for i, row in enumerate(values):
        probabilities = {name: float(diagnostic[name][i]) for name in probability_model['head_names']}
        source_unanchored = probabilities['weighted_sum']; probabilities['weighted_sum'] = float(primary[i])
        require(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()), 'FINITE_PROBABILITIES_REQUIRED')
        answer.append({'factor_scores': {name: float(row[j]) for j, name in enumerate(FACTORS)},
            'weighted_sum': raw[i], 'normalized_weighted_sum': raw[i] / f.MAX_SUM,
            'probabilities': probabilities, 'primary_probability': float(primary[i]),
            'initial_frost_probability': float(primary[i]), 'predicted_label': int(primary[i] >= .5),
            'source_unanchored_weighted_sum_probability': source_unanchored})
    return answer, guard


def base_row(row, spec):
    return {'schema': ROW_SCHEMA, 'id': row['id'], 'sample_id': row['id'],
            'category': row['category'], 'source_filename': Path(row['path']).name,
            'source_ref': {k: row.get(k) for k in ('path', 'sha256', 'bytes')},
            'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
            'probability_model_ref': spec['probability_model_ref'], 'anchor_raw': ANCHOR_RAW,
            'ground_truth': None, 'source_category_is_ground_truth': False,
            'model_training': False, 'optimizer_created': False, 'probability_fit': False,
            'source_modified': False}


def prepare_source(row, spec, roi_module):
    base = base_row(row, spec)
    inventory_error = row.get('inventory_read_error') or row.get('read_error')
    if inventory_error:
        return {'skip': {**base, 'status': 'SKIPPED_UNREADABLE', 'reason': str(inventory_error),
                         'error_type': 'InventoryReadError', 'utc': utc()}}
    try:
        # Disappeared or newly inaccessible source files are read failures, while
        # a changed SHA or a substituted symlink remains a fatal custody error.
        if not Path(row['path']).exists():
            raise FileNotFoundError(row['path'])
        raw_pin(row['path'], row)
    except OSError as error:
        return {'skip': {**base, 'status': 'SKIPPED_UNREADABLE', 'reason': str(error),
                         'error_type': type(error).__name__, 'utc': utc()}}
    try:
        native_rgb, native_roi, metadata = roi_module.prepare_image_native(row['path'])
    except roi_module.UnreadableImageError as error:
        return {'skip': {**base, 'status': 'SKIPPED_UNREADABLE', 'reason': str(error),
                         'error_type': type(error).__name__, 'utc': utc()}}
    except roi_module.ROIError as error:
        return {'skip': {**base, 'status': 'SKIPPED_ROI', 'reason': str(error),
                         'error_type': type(error).__name__, 'utc': utc()}}
    raw_pin(row['path'], row)
    rgb, roi, image, valid, gray_geometry = prepare_native_crop(native_rgb, native_roi)
    metadata['gray_model_preprocess'] = gray_geometry
    # Enforce fully serializable geometry before any GPU work or artifact save.
    json.dumps(metadata, allow_nan=False)
    return {'base': base, 'rgb': rgb, 'roi': roi, 'geometry': metadata, 'image': image, 'valid': valid}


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


def save_prediction(item, logits, score, output):
    sid = item['base']['id']; folder = output / 'samples' / sid
    folder.mkdir(parents=True, exist_ok=False)
    rgb, roi = item['rgb'], item['roi']; codes = membership_from_logits(logits, roi)
    refs = {
        'image': image_file(folder / 'image.png', rgb),
        'preview': image_file(folder / 'image.jpg', rgb, format='JPEG', max_side=768),
        'roi': image_file(folder / 'roi.png', roi.astype(np.uint8) * 255),
        'prediction_membership': image_file(folder / 'prediction_membership.png', codes),
        'overlay': image_file(folder / 'overlay.jpg', overlay(rgb, codes), format='JPEG', max_side=768),
        'thumbnail': image_file(folder / 'thumbnail.jpg', rgb, format='JPEG', max_side=256),
        'source_context': image_file(folder / 'source_context.jpg',
            source_context(item['base']['source_ref']['path'], item['geometry']), format='JPEG'),
    }
    raw_pin(item['base']['source_ref']['path'], item['base']['source_ref'])
    metadata = {**item['base'], **score, 'status': 'PASS_RAW_ORIGINAL_INFERENCE', 'utc': utc(),
        'geometry': item['geometry'], 'output_shape_hw': [2048, 2048], 'artifacts': refs,
        'input': {'channels': 1, 'dtype': 'float32', 'gray_coefficients': list(GRAY_COEFFICIENTS),
                  'fixed_crop_frame_preserved': True, 'additional_scale': 1.0,
                  'per_image_intensity_normalization': False, 'photometric_equalization': False,
                  'resize_for_inference_only': True, 'tiles': 0},
        'mask_encoding': {'mode': 'L', 'dtype': 'uint8', 'factor_bits': dict(zip(FACTORS, (1, 2, 4, 8))),
                          'threshold': .5, 'overlap': 'independent bits; no argmax', 'outside_roi': 0},
        'predicted_factor_pixels': {name: int(((codes & (1 << j)) != 0).sum()) for j, name in enumerate(FACTORS)},
        'roi_pixels': int(roi.sum()), 'score_source': 'independent CNN direct score heads; not mask area',
        'probability_scope': 'Frozen-original-minimum anchored model output; no real-original label accuracy measured'}
    return atomic_json(output / 'rows' / (sid + '.json'), metadata), metadata


def run(spec_path, expected_ref, *, gpu, shard_index):
    spec, spec_ref, binding, probability_model, rows = load_contract(spec_path, expected_ref)
    shards = spec['shard_count']; require(type(shard_index) is int and 0 <= shard_index < shards, 'VALID_SHARD_REQUIRED')
    require(type(gpu) is int and gpu in (0, 1), 'GPU_ZERO_OR_ONE_REQUIRED')
    sys.path.insert(0, str(Path(spec['shared_package_root'])))
    roi_module = import_path('_central_roi_raw001', Path(__file__).resolve().parent / 'central_roi_001.py')
    probability_module = import_path('_anchored_raw_probability001',
        Path(spec['probability_package_root']) / 'anchor_probability_package' / 'anchor_frozen_probability_001.py')
    import torch
    from train_engine_030 import load_inference_model_030
    torch.set_num_threads(spec.get('main_threads', 16)); torch.cuda.set_device(gpu)
    device = f'cuda:{gpu}'; started = time.monotonic()
    output = Path(spec['output_root']); (output / 'rows').mkdir(parents=True, exist_ok=True)
    require(not (output / f'shard_{shard_index}_started.json').exists(), 'SHARD_ALREADY_STARTED_NO_IMPLICIT_RESUME')
    assigned = rows[shard_index::shards]; batch_size = spec.get('batch_size', 8)
    atomic_json(output / f'shard_{shard_index}_started.json', {'status': 'RAW_ORIGINAL_INFERENCE_STARTED',
        'spec_ref': spec_ref, 'utc': utc(), 'gpu': gpu, 'shard_index': shard_index, 'assigned': len(assigned),
        'model_training': False, 'probability_fit': False, 'optimizer_created': False})
    model, loaded = load_inference_model_030(spec['checkpoint_ref']['path'], spec['checkpoint_ref'], binding, device)
    model = model.to(memory_format=torch.channels_last).eval()
    model.configure_execution_031(grouping='padded32')
    require(model.factor_weights.detach().cpu().tolist() ==
        [struct.unpack('f', struct.pack('f', WEIGHTS[k]))[0] for k in FACTORS], 'CANONICAL_MODEL_WEIGHTS_DRIFT')
    require(not model.training, 'EVAL_MODE_REQUIRED')
    counters = {'completed': 0, 'success': 0, 'skipped_unreadable': 0, 'skipped_roi': 0,
                'predicted_positive': 0, 'predicted_negative': 0}
    row_refs = []; guards = {'probability_rounding_side_guards': 0, 'exact_rational_logit_fallbacks': 0}

    def progress():
        value = {'status': 'RAW_ORIGINAL_INFERENCE_RUNNING', 'utc': utc(), 'shard_index': shard_index,
                 'gpu': gpu, 'assigned': len(assigned), **counters, 'elapsed_seconds': time.monotonic() - started}
        atomic_json(output / f'progress_{shard_index}.json', value, replace=True)
        print(json.dumps(value), flush=True)

    def flush(batch, writers):
        if not batch:
            return
        image = torch.from_numpy(np.stack([item['image'] for item in batch])).to(
            device, memory_format=torch.channels_last)
        valid = torch.from_numpy(np.stack([item['valid'] for item in batch])).to(device)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(image, valid, return_masks=True, spatial_shapes=[(2048, 2048)] * len(batch))
        require(set(prediction) == {'scores', 'score_sum', 'mask_logits'}, 'MODEL_SCORE_AND_MASK_OUTPUT_REQUIRED')
        scores = prediction['scores'].detach().float().cpu().numpy()
        sums = prediction['score_sum'].detach().float().cpu().reshape(-1).numpy()
        logits = prediction['mask_logits'].detach().float().cpu().numpy()
        require(logits.shape == (len(batch), 4, 2048, 2048), 'FIXED_2048_MASK_OUTPUT_REQUIRED')
        converted, added = probability_values(probability_module, probability_model, scores)
        require(all(math.isclose(float(sums[i]), row['weighted_sum'], rel_tol=1e-6, abs_tol=1e-6)
                    for i, row in enumerate(converted)), 'MODEL_FIXED_WEIGHTED_SUM_DIFFERS')
        for key in guards:
            guards[key] += added[key]
        del prediction, image, valid
        futures = [writers.submit(save_prediction, item, logits[i], converted[i], output) for i, item in enumerate(batch)]
        for future in futures:
            ref, result = future.result(); row_refs.append(ref)
            counters['success'] += 1; counters['completed'] += 1
            counters['predicted_positive' if result['predicted_label'] else 'predicted_negative'] += 1
        progress()

    try:
        with ThreadPoolExecutor(max_workers=spec.get('cpu_workers', 4)) as prep_pool, \
             ThreadPoolExecutor(max_workers=spec.get('cpu_workers', 4)) as writers:
            pending = deque(); iterator = iter(assigned)
            for _ in range(min(len(assigned), batch_size + spec.get('cpu_workers', 4))):
                pending.append(prep_pool.submit(prepare_source, next(iterator), spec, roi_module))
            batch = []
            while pending:
                item = pending.popleft().result()
                next_row = next(iterator, None)
                if next_row is not None:
                    pending.append(prep_pool.submit(prepare_source, next_row, spec, roi_module))
                if 'skip' in item:
                    skipped = item['skip']; row_refs.append(atomic_json(output / 'rows' / (skipped['id'] + '.json'), skipped))
                    counters['completed'] += 1
                    counters['skipped_unreadable' if skipped['status'] == 'SKIPPED_UNREADABLE' else 'skipped_roi'] += 1
                else:
                    batch.append(item)
                    if len(batch) == batch_size:
                        flush(batch, writers); batch = []
            flush(batch, writers)
        require(counters['completed'] == len(assigned) == len(row_refs), 'SHARD_COVERAGE_DIFFERS')
        for key in ('checkpoint_ref', 'binding_ref', 'probability_model_ref', 'manifest_ref'):
            raw_pin(spec[key]['path'], spec[key])
        raw_pin(spec_ref['path'], spec_ref)
        completion = {'status': 'PASS_RAW_ORIGINAL_INFERENCE_SHARD', 'utc': utc(), 'spec_ref': spec_ref,
            'gpu': gpu, 'shard_index': shard_index, 'assigned': len(assigned), **counters, 'row_refs': row_refs,
            'elapsed_seconds': time.monotonic() - started, 'probability_guard_counts': guards,
            'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
            'probability_model_ref': spec['probability_model_ref'], 'manifest_ref': spec['manifest_ref'],
            'model_training': False, 'optimizer_created': False, 'probability_fit': False,
            'source_modified': False, 'ground_truth_accuracy_measured': False,
            'all_assigned_images_accounted_for': True}
        atomic_json(output / f'shard_{shard_index}_completed.json', completion)
        print(json.dumps({k: v for k, v in completion.items() if k != 'row_refs'}), flush=True)
        return completion
    except BaseException as error:
        atomic_json(output / f'shard_{shard_index}_failed.json', {'status': 'FAIL_RAW_ORIGINAL_INFERENCE_SHARD',
            'utc': utc(), 'spec_ref': spec_ref, 'shard_index': shard_index, **counters,
            'error': str(error), 'error_type': type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True); parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--spec-bytes', type=int, required=True); parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    args = parser.parse_args()
    run(args.spec, {'sha256': args.spec_sha256, 'bytes': args.spec_bytes}, gpu=args.gpu, shard_index=args.shard_index)


if __name__ == '__main__':
    main()
