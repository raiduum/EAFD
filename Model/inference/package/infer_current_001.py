"""Epoch-28 central-ROI CNN inference with the approved C2322 public policy.

New images do not need old inference rows or old masks. Source categories are
metadata only. The frozen CNN produces four independent native mask logits;
the approved postprocessor filters C, scores the exported masks, and supplies
the public probability. Direct CNN score heads are diagnostics only.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

import numpy as np
from PIL import Image

SCHEMA = 'eafd.current_inference_spec.v1'
FACTORS = ('C', 'F', 'G', 'D')
CHECKPOINT_SHA = 'c507fb48bbda364eed389865c45bf07e85a93f0d223995461b44d7b68c93ce39'
BINDING_SHA = '12d30d4806ec444c146f6c158799b5fb2d7e9ffa163c876b16a90daa8f1045fa'
FROZEN_MODEL_WEIGHTS = dict(zip(FACTORS, (5.3907350237794, 2.3103150101911716,
    2.3103150101911716, .7701050033970571)))
HELPER_PIN = {'sha256': '8f4738306f7c10923e5e0cdd83ba822085c22121d0363ac7aa9acfaceccd36ad', 'bytes': 28135}
ROI_PIN = {'sha256': '6c237d05c139406c36133c0a7ea40da9ebf930d7d09a9cade31e690839bf78d5', 'bytes': 15667}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path, expected=None):
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), 'REGULAR_FILE_REQUIRED:' + str(p))
    before = p.stat(); raw = p.read_bytes(); after = p.stat()
    require(all(getattr(before, k) == getattr(after, k) for k in (
        'st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')), 'FILE_CHANGED_DURING_READ:' + str(p))
    ref = {'path': str(p), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    if expected is not None:
        require(all(ref[k] == expected[k] for k in ('sha256', 'bytes')), 'RAW_PIN_MISMATCH:' + str(p))
    return ref


def read_json(path, expected=None):
    ref = pin(path, expected); value = json.loads(Path(path).read_bytes())
    pin(path, ref)
    return value, ref


def import_file(name, path, expected=None):
    reference = pin(path, expected)
    raw = Path(path).read_bytes()
    require(len(raw) == reference['bytes'] and hashlib.sha256(raw).hexdigest() == reference['sha256'],
        'IMPORT_BYTES_CHANGED:' + str(path))
    module_spec = importlib.util.spec_from_file_location(name, path)
    require(module_spec is not None and module_spec.loader is not None, 'IMPORT_SPEC_REQUIRED')
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    # Execute the verified source bytes, never an unrelated cached .pyc.
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def runtime_modules(code_refs=None):
    package = Path(__file__).resolve().parent
    pin(package / 'frozen_raw_inference_helpers_001.py', HELPER_PIN)
    pin(package / 'central_roi_001.py', ROI_PIN)
    old = import_file('_current_frozen_raw_helpers001', package / 'frozen_raw_inference_helpers_001.py', HELPER_PIN)
    roi = import_file('_current_central_roi001', package / 'central_roi_001.py', ROI_PIN)
    policy = import_file('_current_public_policy001', package / 'current_inference_policy_001.py',
        None if code_refs is None else code_refs['current_inference_policy_001.py'])
    return old, roi, policy


def validate_rows(rows):
    require(isinstance(rows, list) and rows, 'NONEMPTY_SOURCE_LIST_REQUIRED')
    seen = set()
    for row in rows:
        sid = row.get('id')
        require(isinstance(sid, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,160}', sid)
                and '..' not in sid and sid not in seen, 'UNIQUE_SAFE_SOURCE_ID_REQUIRED')
        seen.add(sid)
        require(Path(row['path']).is_absolute(), 'ABSOLUTE_SOURCE_PATH_REQUIRED')
        row.setdefault('category', 'Unspecified')
        require(isinstance(row['category'], str) and bool(row['category']), 'SOURCE_CATEGORY_METADATA_REQUIRED')
        if row.get('inventory_read_error') or row.get('read_error'):
            require(row.get('sha256') is None, 'UNREADABLE_SOURCE_CANNOT_HAVE_FABRICATED_PIN')
        else:
            require(isinstance(row.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', row['sha256'])
                and type(row.get('bytes')) is int and row['bytes'] > 0, 'SOURCE_RAW_PIN_REQUIRED')
    return rows


def inventory_images(paths):
    rows = []
    for source in paths:
        p = Path(source).expanduser().absolute()
        sid = 'image_' + hashlib.sha256(str(p).encode()).hexdigest()[:20]
        row = {'id': sid, 'path': str(p), 'category': 'Unspecified'}
        try:
            row.update(pin(p))
        except OSError as error:
            row.update(sha256=None, bytes=None, inventory_read_error=str(error))
        rows.append(row)
    return validate_rows(rows)


def load_contract(spec_path, expected=None, *, manifest_path=None, images=None, output_path=None):
    spec, spec_ref = read_json(spec_path, expected)
    require(spec.get('schema') == SCHEMA, 'CURRENT_INFERENCE_SPEC_REQUIRED')
    package = Path(__file__).resolve().parent
    required_code = ('infer_current_001.py', 'frozen_raw_inference_helpers_001.py',
        'central_roi_001.py', 'current_inference_policy_001.py', 'mask_connected_scores_001.py')
    for filename in required_code:
        require(filename in spec['code_refs'], 'FROZEN_CODE_REF_REQUIRED:' + filename)
        pin(package / filename, spec['code_refs'][filename])
    old, roi, policy_module = runtime_modules(spec['code_refs'])
    policy_ref = spec['policy_ref']
    pin(policy_ref['path'], policy_ref)
    policy = policy_module.load_policy(policy_ref['path'])
    cp, br = spec['checkpoint_ref'], spec['binding_ref']
    require(cp['sha256'] == CHECKPOINT_SHA and cp['bytes'] == 17455109
        and br['sha256'] == BINDING_SHA and br['bytes'] == 8871, 'IMMUTABLE_EPOCH28_AND_BINDING_REQUIRED')
    pin(cp['path'], cp); binding, _ = read_json(br['path'], br)
    require(binding['preprocess']['scale'] == 1.0 and binding['preprocess']['shape_hw'] == [2048, 2048]
        and binding['engine']['model_grouping'] == 'padded32', 'NATIVE2048_BINDING_REQUIRED')
    shared = Path(spec['shared_package_root'])
    require(shared.is_absolute(), 'ABSOLUTE_SHARED_MODEL_PACKAGE_REQUIRED')
    for filename in ('train_engine_030.py', 'task_cnn_033.py'):
        pin(shared / filename, binding['code_refs'][filename])
    require(not (images and manifest_path), 'SELECT_IMAGES_OR_MANIFEST')
    manifest_ref = None
    if images:
        rows = inventory_images(images)
    else:
        ref = None if manifest_path else spec.get('manifest_ref')
        path = manifest_path or (ref or {}).get('path')
        require(path is not None, 'MANIFEST_OR_IMAGES_REQUIRED')
        manifest, manifest_ref = read_json(path, ref)
        rows = validate_rows(copy.deepcopy(manifest['rows']))
    output_value = output_path or spec.get('output_root')
    require(output_value is not None, 'EXPLICIT_FRESH_OUTPUT_ROOT_REQUIRED')
    output = Path(output_value)
    require(output.is_absolute(), 'ABSOLUTE_OUTPUT_ROOT_REQUIRED')
    output = output.resolve()
    protected = (package.resolve(), shared.resolve(), Path(cp['path']).resolve().parent,
        Path(br['path']).resolve().parent, Path(policy_ref['path']).resolve().parent)
    require(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in protected),
        'SEPARATE_OUTPUT_ROOT_REQUIRED')
    for row in rows:
        require(not Path(row['path']).resolve().is_relative_to(output), 'SOURCE_IMAGE_CANNOT_BE_INSIDE_OUTPUT')
    for key, default, lo, hi in (('shard_count', 1, 1, 2), ('batch_size', 8, 1, 14),
            ('cpu_workers', 4, 1, 8), ('main_threads', 16, 1, 32)):
        spec.setdefault(key, default)
        require(type(spec[key]) is int and lo <= spec[key] <= hi, 'BOUNDED_RESOURCE_SETTING:' + key)
    return spec, spec_ref, binding, rows, manifest_ref, output, old, roi, policy_module, policy


def base_row(row, spec):
    return {'schema': 'eafd.current_model_inference_row.v1', 'id': row['id'], 'sample_id': row['id'],
        'category': row['category'], 'source_filename': Path(row['path']).name,
        'source_ref': {k: row.get(k) for k in ('path', 'sha256', 'bytes')},
        'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
        'ground_truth': None, 'source_category_is_ground_truth': False,
        'source_category_used_for_decision': False, 'model_training': False,
        'optimizer_created': False, 'probability_fit': False, 'source_modified': False,
        'public_probability_uses_direct_head': False}


def prepare_source(row, spec, old, roi_module):
    base = base_row(row, spec)
    inventory_error = row.get('inventory_read_error') or row.get('read_error')
    if inventory_error:
        return {'skip': {**base, 'status': 'SKIPPED_UNREADABLE', 'reason': str(inventory_error),
            'error_type': 'InventoryReadError', 'utc': old.utc()}}
    try:
        if not Path(row['path']).exists():
            raise FileNotFoundError(row['path'])
        pin(row['path'], row)
        rgb, roi, geometry = roi_module.prepare_image_native(row['path'])
    except (OSError, roi_module.UnreadableImageError) as error:
        return {'skip': {**base, 'status': 'SKIPPED_UNREADABLE', 'reason': str(error),
            'error_type': type(error).__name__, 'utc': old.utc()}}
    except roi_module.ROIError as error:
        return {'skip': {**base, 'status': 'SKIPPED_ROI', 'reason': str(error),
            'error_type': type(error).__name__, 'utc': old.utc()}}
    pin(row['path'], row)
    rgb, roi, image, valid, gray_geometry = old.prepare_native_crop(rgb, roi)
    geometry['gray_model_preprocess'] = gray_geometry
    json.dumps(geometry, allow_nan=False)
    return {'base': base, 'rgb': rgb, 'roi': roi, 'geometry': geometry, 'image': image, 'valid': valid}


def save_prediction(item, logits, direct_scores, direct_sum, spec, old, policy_module, policy, output):
    roi = item['roi']
    raw = old.membership_from_logits(logits, roi)
    result = policy_module.apply_policy(raw, roi, policy=policy)
    codes = result['prediction_membership']
    require(np.array_equal(result['raw_membership'], raw), 'RAW_NATIVE_MEMBERSHIP_DRIFT')
    require(codes.dtype == np.uint8 and codes.shape == (2048, 2048)
        and not codes[~roi].any(), 'FILTERED_NATIVE_MEMBERSHIP_REQUIRED')
    require(np.array_equal(raw & 14, codes & 14), 'FGD_FILTERING_NOT_AUTHORIZED')
    direct = {name: float(direct_scores[j]) for j, name in enumerate(FACTORS)}
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in direct.values())
        and math.isclose(float(direct_sum), math.fsum(FROZEN_MODEL_WEIGHTS[k] * direct[k] for k in FACTORS),
            rel_tol=1e-6, abs_tol=1e-6), 'DIAGNOSTIC_CANONICAL_MODEL_SUM_DRIFT')
    folder = output / 'samples' / item['base']['id']; folder.mkdir(parents=True, exist_ok=False)
    rgb = item['rgb']
    refs = {
        'image': old.image_file(folder / 'image.png', rgb),
        'preview': old.image_file(folder / 'image.jpg', rgb, format='JPEG', max_side=768),
        'roi': old.image_file(folder / 'roi.png', roi.astype(np.uint8) * 255),
        'raw_prediction_membership': old.image_file(folder / 'raw_prediction_membership.png', raw),
        'prediction_membership': old.image_file(folder / 'prediction_membership.png', codes),
        'overlay': old.image_file(folder / 'overlay.jpg', old.overlay(rgb, codes), format='JPEG', max_side=768),
        'thumbnail': old.image_file(folder / 'thumbnail.jpg', rgb, format='JPEG', max_side=256),
        'source_context': old.image_file(folder / 'source_context.jpg', old.source_context(
            item['base']['source_ref']['path'], item['geometry']), format='JPEG'),
    }
    # Public scores are tied to the exact native PNG pixels that were exported.
    with Image.open(refs['prediction_membership']['path']) as picture:
        require(picture.mode == 'L' and np.array_equal(np.asarray(picture), codes), 'EXPORT_MASK_PIXEL_DRIFT')
    with Image.open(refs['roi']['path']) as picture:
        require(np.array_equal(np.asarray(picture) != 0, roi), 'EXPORT_ROI_PIXEL_DRIFT')
    pin(item['base']['source_ref']['path'], item['base']['source_ref'])
    public = {k: copy.deepcopy(v) for k, v in result.items() if k not in
        ('prediction_membership', 'filtered_membership', 'raw_membership', 'roi')}
    row = {**item['base'], **public, 'status': 'PASS_CURRENT_MODEL_INFERENCE', 'utc': old.utc(),
        'geometry': item['geometry'], 'output_shape_hw': [2048, 2048], 'artifacts': refs,
        'input': {'channels': 1, 'dtype': 'float32', 'gray_coefficients': [.299, .587, .114],
            'fixed_crop_frame_preserved': True, 'additional_scale': 1.0,
            'per_image_intensity_normalization': False, 'photometric_equalization': False,
            'resize_for_inference_only': True, 'tiles': 0},
        'mask_encoding': {'mode': 'L', 'dtype': 'uint8', 'factor_bits': dict(zip(FACTORS, (1, 2, 4, 8))),
            'threshold': .5, 'implementation': 'native logit >= 0 before any display resize',
            'overlap': 'independent bits; no argmax', 'outside_roi': 0},
        'predicted_factor_pixels': {name: int(((codes & (1 << j)) != 0).sum()) for j, name in enumerate(FACTORS)},
        'raw_predicted_factor_pixels': {name: int(((raw & (1 << j)) != 0).sum()) for j, name in enumerate(FACTORS)},
        'roi_pixels': int(roi.sum()), 'exported_mask_and_roi_pixels_verified': True,
        'diagnostic_direct_head': {'public_decision_input': False, 'factor_scores': direct,
            'weighted_sum': float(direct_sum), 'canonical_model_weights': FROZEN_MODEL_WEIGHTS},
        'baseline_prediction_required': False}
    return old.atomic_json(output / 'rows' / (row['id'] + '.json'), row), row


def run(spec_path, expected=None, *, device='cuda:0', shard_index=0,
        manifest_path=None, images=None, output_path=None, validate_only=False):
    (spec, spec_ref, binding, rows, manifest_ref, output, old, roi_module,
        policy_module, policy) = load_contract(spec_path, expected, manifest_path=manifest_path,
            images=images, output_path=output_path)
    require(re.fullmatch(r'cpu|cuda:[0-9]+', device), 'EXPLICIT_CPU_OR_CUDA_DEVICE_REQUIRED')
    require(type(shard_index) is int and 0 <= shard_index < spec['shard_count'], 'VALID_SHARD_INDEX_REQUIRED')
    assigned = rows[shard_index::spec['shard_count']]
    require(assigned, 'NONEMPTY_ASSIGNED_SOURCE_SHARD_REQUIRED')
    if validate_only:
        answer = {'status': 'PASS_CURRENT_INFERENCE_CONTRACT_ONLY', 'spec_ref': spec_ref,
            'policy_ref': spec['policy_ref'], 'manifest_ref': manifest_ref, 'source_rows': len(rows),
            'assigned_rows': len(assigned), 'device': device, 'model_loaded': False, 'model_executed': False}
        print(json.dumps(answer), flush=True)
        return answer
    import torch
    sys.path.insert(0, spec['shared_package_root'])
    from train_engine_030 import load_inference_model_030
    torch.set_num_threads(spec['main_threads'])
    if device.startswith('cuda:'):
        torch.cuda.set_device(int(device.split(':')[1]))
    output.mkdir(parents=True, exist_ok=True)
    # Same output may be shared only by explicitly disjoint shards of this run.
    binding_record = {'schema': 'eafd.current_inference_output_binding.v1', 'spec_ref': spec_ref,
        'policy_ref': spec['policy_ref'], 'manifest_ref': manifest_ref, 'source_rows': rows,
        'output_root': str(output)}
    run_ref_path = output / 'run_binding.json'
    try:
        old.atomic_json(run_ref_path, binding_record)
    except FileExistsError:
        existing, _ = read_json(run_ref_path)
        require(existing == binding_record, 'OUTPUT_ALREADY_BOUND_TO_ANOTHER_RUN')
    (output / 'rows').mkdir(exist_ok=True)
    started = time.monotonic()
    old.atomic_json(output / f'shard_{shard_index}_started.json', {'status': 'CURRENT_MODEL_INFERENCE_STARTED',
        'utc': old.utc(), 'spec_ref': spec_ref, 'policy_ref': spec['policy_ref'], 'device': device,
        'shard_index': shard_index, 'assigned': len(assigned), 'model_training': False, 'probability_fit': False})
    counters = {'completed': 0, 'success': 0, 'skipped_unreadable': 0, 'skipped_roi': 0,
        'predicted_positive': 0, 'predicted_negative': 0}
    row_refs = []

    def progress():
        value = {'status': 'CURRENT_MODEL_INFERENCE_RUNNING', 'utc': old.utc(), 'device': device,
            'shard_index': shard_index, 'assigned': len(assigned), **counters,
            'elapsed_seconds': time.monotonic() - started}
        old.atomic_json(output / f'progress_{shard_index}.json', value, replace=True)
        print(json.dumps(value), flush=True)

    try:
        model, loaded = load_inference_model_030(spec['checkpoint_ref']['path'], spec['checkpoint_ref'], binding, device)
        model = model.to(memory_format=torch.channels_last).eval()
        model.configure_execution_031(grouping='padded32')
        require(model.factor_weights.detach().cpu().tolist() == [struct.unpack('f', struct.pack('f',
            FROZEN_MODEL_WEIGHTS[k]))[0] for k in FACTORS], 'CANONICAL_CHECKPOINT_WEIGHTS_DRIFT')
        require(not model.training, 'EVAL_MODE_REQUIRED')

        def flush(batch, writers):
            if not batch:
                return
            image = torch.from_numpy(np.stack([item['image'] for item in batch])).to(device,
                memory_format=torch.channels_last)
            valid = torch.from_numpy(np.stack([item['valid'] for item in batch])).to(device)
            amp = torch.autocast('cuda', dtype=torch.bfloat16) if device.startswith('cuda:') else nullcontext()
            with torch.inference_mode(), amp:
                prediction = model(image, valid, return_masks=True, spatial_shapes=[(2048, 2048)] * len(batch))
            require(set(prediction) == {'scores', 'score_sum', 'mask_logits'}, 'MODEL_OUTPUT_CONTRACT_REQUIRED')
            direct = prediction['scores'].detach().float().cpu().numpy()
            sums = prediction['score_sum'].detach().float().cpu().reshape(-1).numpy()
            logits = prediction['mask_logits'].detach().float().cpu().numpy()
            require(logits.shape == (len(batch), 4, 2048, 2048), 'FIXED_NATIVE_LOGIT_OUTPUT_REQUIRED')
            del prediction, image, valid
            futures = [writers.submit(save_prediction, item, logits[i], direct[i], sums[i],
                spec, old, policy_module, policy, output) for i, item in enumerate(batch)]
            for future in futures:
                ref, result = future.result(); row_refs.append(ref)
                counters['success'] += 1; counters['completed'] += 1
                counters['predicted_positive' if result['predicted_label'] else 'predicted_negative'] += 1
            progress()

        batch_size = spec['batch_size']
        with ThreadPoolExecutor(max_workers=spec['cpu_workers']) as prep_pool, \
                ThreadPoolExecutor(max_workers=spec['cpu_workers']) as writers:
            pending = deque(); iterator = iter(assigned)
            for _ in range(min(len(assigned), batch_size + spec['cpu_workers'])):
                pending.append(prep_pool.submit(prepare_source, next(iterator), spec, old, roi_module))
            batch = []
            while pending:
                item = pending.popleft().result(); following = next(iterator, None)
                if following is not None:
                    pending.append(prep_pool.submit(prepare_source, following, spec, old, roi_module))
                if 'skip' in item:
                    skipped = item['skip']
                    row_refs.append(old.atomic_json(output / 'rows' / (skipped['id'] + '.json'), skipped))
                    counters['completed'] += 1
                    counters['skipped_unreadable' if skipped['status'] == 'SKIPPED_UNREADABLE' else 'skipped_roi'] += 1
                else:
                    batch.append(item)
                    if len(batch) == batch_size:
                        flush(batch, writers); batch = []
            flush(batch, writers)
        require(counters['completed'] == len(assigned) == len(row_refs), 'SHARD_COVERAGE_DIFFERS')
        for key in ('checkpoint_ref', 'binding_ref', 'policy_ref'):
            pin(spec[key]['path'], spec[key])
        pin(spec_ref['path'], spec_ref)
        package = Path(__file__).resolve().parent
        for filename, code_ref in spec['code_refs'].items():
            pin(package / filename, code_ref)
        for filename in ('train_engine_030.py', 'task_cnn_033.py'):
            pin(Path(spec['shared_package_root']) / filename, binding['code_refs'][filename])
        if manifest_ref is not None:
            pin(manifest_ref['path'], manifest_ref)
        completion = {'status': 'PASS_CURRENT_MODEL_INFERENCE_SHARD', 'utc': old.utc(),
            'spec_ref': spec_ref, 'policy_ref': spec['policy_ref'], 'manifest_ref': manifest_ref,
            'device': device, 'shard_index': shard_index, 'assigned': len(assigned), **counters,
            'row_refs': row_refs, 'elapsed_seconds': time.monotonic() - started,
            'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
            'model_training': False, 'optimizer_created': False, 'probability_fit': False,
            'source_modified': False, 'source_category_used_for_decision': False,
            'baseline_prediction_required': False, 'ground_truth_accuracy_measured': False,
            'all_assigned_images_accounted_for': True}
        old.atomic_json(output / f'shard_{shard_index}_completed.json', completion)
        print(json.dumps({k: v for k, v in completion.items() if k != 'row_refs'}), flush=True)
        return completion
    except BaseException as error:
        old.atomic_json(output / f'shard_{shard_index}_failed.json', {'status': 'FAIL_CURRENT_MODEL_INFERENCE_SHARD',
            'utc': old.utc(), 'spec_ref': spec_ref, 'shard_index': shard_index, **counters,
            'error': str(error), 'error_type': type(error).__name__})
        raise


def self_check():
    old, _roi, api = runtime_modules()
    roi = np.ones((2048, 2048), bool)
    logits = np.full((4, 2048, 2048), -1, np.float32)
    logits[0, 10:33, 10:111] = 0  # 2323 pixels: survives.
    logits[0, 50:73, 10:111] = 0  # distinct 2323-pixel component.
    logits[0, 90:113, 10:110] = 0  # 2300 pixels: removed.
    logits[0, 0, 0] = np.nextafter(np.float32(0), np.float32(-1))
    logits[1, 100:110, 150:160] = 0
    logits[2, 120:130, 150:160] = 0
    logits[3, 140:150, 150:160] = 0
    raw = old.membership_from_logits(logits, roi)
    result = api.apply_policy(raw, roi)
    final = result['prediction_membership']
    require(int((raw & 1 != 0).sum()) == 6946 and int((final & 1 != 0).sum()) == 4646,
        'SELF_CHECK_C_AREA_THRESHOLD_FAILED')
    require(raw[0, 0] == 0 and np.array_equal(raw & 14, final & 14), 'SELF_CHECK_RAW_THRESHOLD_OR_FGD_FAILED')
    require(result['factor_scores']['C'] > 0 and math.isfinite(result['primary_probability']),
        'SELF_CHECK_PUBLIC_SCORE_REQUIRED')
    answer = {'status': 'PASS_CURRENT_INFERENCE_SELF_CHECK', 'raw_C_pixels': 6946, 'filtered_C_pixels': 4646,
        'tiny_negative_logit_excluded': True, 'FGD_bits_unchanged': True,
        'actual_model_executed': False, 'baseline_prediction_required': False}
    print(json.dumps(answer), flush=True)
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--spec'); parser.add_argument('--spec-sha256')
    parser.add_argument('--spec-bytes', type=int); parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard-index', type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--manifest'); source.add_argument('--image', action='append')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.self_check:
        self_check(); return
    parser.error('--spec is required unless --self-check') if args.spec is None else None
    require((args.spec_sha256 is None) == (args.spec_bytes is None), 'SPEC_PIN_FIELDS_REQUIRED_TOGETHER')
    expected = None if args.spec_sha256 is None else {'sha256': args.spec_sha256, 'bytes': args.spec_bytes}
    run(args.spec, expected, device=args.device, shard_index=args.shard_index,
        manifest_path=args.manifest, images=args.image, output_path=args.output, validate_only=args.validate_only)


if __name__ == '__main__':
    main()
