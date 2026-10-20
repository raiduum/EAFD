"""Strict selected-checkpoint export of all 2,200 native held-out images.

Inference only: no optimizer, training, probability fit, or new score formula.
The authoritative PNG is grayscale uint8 membership bits C=1,F=2,G=4,D=8.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
from PIL import Image

FACTORS = ('C', 'F', 'G', 'D')
SCORE_NAMES = (*FACTORS, 'normalized_weighted_sum')
WEIGHTS = (5.3907350237794, 2.3103150101911716, 2.3103150101911716, .7701050033970571)
COLORS = np.array([[255, 45, 60], [255, 165, 30], [30, 205, 115], [35, 125, 255]], np.uint8)
ALPHA = .55
SCHEMA = 'eafd.cnn22k.native2048.validation_export_spec.v1'
COMPLETE = 'PASS_NATIVE2048_HELDOUT_VALIDATION_MASK_EXPORT'


def require(value, message):
    if not value:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def raw_pin(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'REGULAR_UNLINKED_FILE_REQUIRED:' + str(path))
    a = path.stat(); digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    b = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    require(tuple(getattr(a, k) for k in fields) == tuple(getattr(b, k) for k in fields), 'FILE_CHANGED_DURING_READ')
    ref = {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': b.st_size}
    if expected is not None:
        require(all(ref[k] == expected[k] for k in ('sha256', 'bytes')), 'RAW_PIN_MISMATCH:' + str(path))
    return ref


def read_bound(ref):
    actual = raw_pin(ref['path'], ref)
    value = json.loads(Path(ref['path']).read_bytes())
    require(raw_pin(ref['path']) == actual, 'JSON_CHANGED_DURING_READ')
    return value


def write_json(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return raw_pin(path)


def ids_sha(ids):
    return hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest()


def same_raw_ref(left, right):
    return all(left.get(key) == right.get(key) for key in ('sha256', 'bytes'))


def heldout_ids(split):
    train, val = split['train_ids'], split['validation_ids']
    expected = {f'positive_{i:06d}' for i in range(20000)} | {f'negative_{i:06d}' for i in range(2000)}
    require(len(train) == len(set(train)) == 19800 and len(val) == len(set(val)) == 2200
            and not set(train) & set(val) and set(train) | set(val) == expected, 'EXACT_90_10_SPLIT_REQUIRED')
    require(sum(s.startswith('positive_') for s in val) == 2000
            and sum(s.startswith('negative_') for s in val) == 200, 'EXACT_HELDOUT_CLASS_COUNTS_REQUIRED')
    return val


def membership_from_planes(planes, roi):
    planes, roi = np.asarray(planes), np.asarray(roi)
    require(planes.dtype == np.bool_ and planes.shape == (4, *roi.shape) and roi.dtype == np.bool_
            and roi.ndim == 2 and not planes[:, ~roi].any(), 'FOUR_INDEPENDENT_ROI_PLANES_REQUIRED')
    return np.sum(planes.astype(np.uint8) * np.array([1, 2, 4, 8], np.uint8)[:, None, None], axis=0, dtype=np.uint8)


def planes_from_membership(codes):
    codes = np.asarray(codes)
    require(codes.dtype == np.uint8 and codes.ndim == 2 and (codes < 16).all(), 'FOUR_BIT_MEMBERSHIP_REQUIRED')
    return (codes[None] & np.array([1, 2, 4, 8], np.uint8)[:, None, None]) != 0


def selected_from_confidence(confidence, roi):
    confidence, roi = np.asarray(confidence), np.asarray(roi)
    require(confidence.shape == (4, *roi.shape) and confidence.dtype.kind == 'f'
            and np.isfinite(confidence).all() and ((confidence >= 0) & (confidence <= 1)).all(),
            'FINITE_NATIVE_CONFIDENCE_REQUIRED')
    return (confidence >= .5) & roi[None]


def color_membership(codes):
    palette = np.zeros((16, 3), np.uint8)
    for code in range(1, 16):
        palette[code] = np.rint(COLORS[[j for j in range(4) if code & (1 << j)]].mean(axis=0)).astype(np.uint8)
    return palette[codes]


def overlay(rgb, codes):
    rgb = np.asarray(rgb)
    require(rgb.dtype == np.uint8 and rgb.shape == (*codes.shape, 3), 'NATIVE_RGB_DISPLAY_REQUIRED')
    result = rgb.copy(); active = codes != 0
    result[active] = np.rint((1 - ALPHA) * result[active].astype(np.float32)
                            + ALPHA * color_membership(codes)[active]).clip(0, 255).astype(np.uint8)
    return result


def pixel_metrics(prediction, truth, roi):
    rows = {}; counts = np.zeros((4, 4), np.int64)
    for j, name in enumerate(FACTORS):
        tp, p, t, valid = (int(np.count_nonzero(prediction[j] & truth[j])), int(prediction[j].sum()),
                            int(truth[j].sum()), int(roi.sum()))
        union = p + t - tp
        rows[name] = {'intersection': tp, 'predicted_pixels': p, 'truth_pixels': t,
                      'valid_unique_native_ROI_pixels': valid, 'IoU': tp / union if union else None,
                      'Dice': 2 * tp / (p + t) if p + t else None,
                      'precision': tp / p if p else None, 'recall': tp / t if t else None}
        counts[j] = [tp, p, t, valid]
    return rows, counts


def save_image(path, value, *, jpeg=False):
    with Path(path).open('xb') as stream:
        image = Image.fromarray(np.asarray(value))
        image.save(stream, format='JPEG' if jpeg else 'PNG', **({'quality': 95, 'subsampling': 0} if jpeg else {'compress_level': 1}))
        stream.flush(); os.fsync(stream.fileno())
    return raw_pin(path)


def emit_sample(output, sid, image_class, rgb, roi, prediction, truth, predicted_scores, reference_scores,
                checkpoint_ref, cache_refs, preview_size=768):
    target = Path(output) / 'samples' / sid
    target.mkdir(exist_ok=False)
    predicted_codes, target_codes = membership_from_planes(prediction, roi), membership_from_planes(truth, roi)
    require(np.array_equal(planes_from_membership(predicted_codes), prediction)
            and np.array_equal(planes_from_membership(target_codes), truth), 'OVERLAP_MEMBERSHIP_ROUNDTRIP_FAILED')
    require(image_class in (0, 1) and (image_class != 0 or (not truth[0].any() and reference_scores['C'] == 0)),
            'NEGATIVE_C_GT_MUST_BE_OBSERVED_ZERO')
    images = {'prediction_membership.png': predicted_codes, 'target_membership.png': target_codes,
              'prediction_mask.png': color_membership(predicted_codes), 'target_mask.png': color_membership(target_codes)}
    prediction_overlay, target_overlay = overlay(rgb, predicted_codes), overlay(rgb, target_codes)
    images['prediction_overlay.png'] = prediction_overlay
    refs = {}
    for name, value in images.items():
        ref = save_image(target / name, value); ref['path'] = str(Path('samples') / sid / name); refs[name] = ref
    for name, value in [('original.jpg', rgb), ('prediction_preview.jpg', prediction_overlay), ('target_preview.jpg', target_overlay)]:
        image = Image.fromarray(np.asarray(value)); image.thumbnail((preview_size, preview_size), Image.Resampling.LANCZOS)
        ref = save_image(target / name, np.asarray(image), jpeg=True); ref['path'] = str(Path('samples') / sid / name); refs[name] = ref
    metrics, counts = pixel_metrics(prediction, truth, roi)
    row = {'schema': 'eafd.cnn22k.native_validation_export_sample.v1', 'id': sid, 'image_class': image_class,
           'relative_dir': str(Path('samples') / sid), 'native_shape_hw': list(roi.shape),
           'ROI_pixels': int(roi.sum()), 'mask_metrics': metrics, 'predicted_scores': predicted_scores,
           'reference_scores': reference_scores,
           'score_absolute_errors': {name: abs(predicted_scores[name] - reference_scores[name]) for name in SCORE_NAMES},
           'checkpoint_ref': checkpoint_ref, 'cache_refs': cache_refs, 'artifact_refs': refs,
           'mask_encoding': {'mode': 'L', 'dtype': 'uint8', 'bits': dict(zip(FACTORS, [1, 2, 4, 8])),
                             'overlaps_preserved': True, 'threshold': .5, 'confidence_restored_before_threshold': True},
           'visualization': {'colors_RGB': COLORS.tolist(), 'alpha': ALPHA, 'original_preview': 'display_only_JPEG_not_model_input'},
           'negative_C': 'GT_observed_zero_predictions_not_forced_zero', 'outside_ROI_selection_pixels': 0,
           'pixel_scope': 'native2048_unique_ROI_candidate_reference_membership_not_physical_damage_accuracy',
           'probability_fit': 'not_requested', 'scores_are_calibrated_probabilities': False}
    row['metrics_ref'] = write_json(target / 'metrics.json', row)
    return row, counts


def load_contract(spec_path, expected_ref=None):
    from train_engine_030 import canonical_digest
    package = Path(__file__).resolve().parent
    export_ref = raw_pin(spec_path, expected_ref); spec = read_bound(export_ref)
    require(spec['schema'] == SCHEMA, 'VALIDATION_EXPORT_SCHEMA_REQUIRED')
    terminal = read_bound(spec['source_completion_ref']); binding = read_bound(spec['binding_ref'])
    require(str(terminal['status']).startswith('PASS_') and not terminal.get('smoke', False)
            and same_raw_ref(terminal['selected_checkpoint_ref'], spec['checkpoint_ref']), 'COMPLETED_SELECTED_CHECKPOINT_REQUIRED')
    if spec.get('source_expected_status'):
        require(terminal['status'] == spec['source_expected_status'], 'SOURCE_TERMINAL_STATUS_DIFFERS')
    require(not binding.get('smoke', False) and binding['preprocess']['scale'] == 1.0
            and binding['preprocess']['shape_hw'] == [2048, 2048] and binding['world_size'] == 2,
            'NATIVE2048_SELECTED_CHECKPOINT_BINDING_REQUIRED')
    source_spec = read_bound(binding['spec_ref'])
    require(binding['code_refs'] == source_spec['code_refs'] and binding['cache_root'] == source_spec['cache_root']
            and binding['cache_completion_ref'] == source_spec['cache_completion_ref']
            and binding['split_ref'] == source_spec['split_ref'], 'SOURCE_BINDING_AND_SPEC_DIFFER')
    source_package = Path(source_spec['package_root'])
    for name, ref in binding['code_refs'].items():
        require(Path(name).name == name, 'UNSAFE_SOURCE_CODE_REF')
        raw_pin(source_package / name, ref)
    for name in ('task_cnn_033.py', 'train_engine_030.py', 'data_22000.py', 'data_030.py',
                 'pipeline_runtime_031.py', 'gray_roi_030.py', 'whole_roi_float_023.py'):
        raw_pin(package / name, binding['code_refs'][name])
    ids = heldout_ids(read_bound(binding['split_ref']))
    require(ids_sha(ids) == binding['validation_ids_sha256'], 'HELDOUT_ORDERED_ID_BINDING_DIFFERS')
    raw_pin(spec['checkpoint_ref']['path'], spec['checkpoint_ref'])
    require(terminal.get('binding_digest') == canonical_digest(binding)
            or same_raw_ref(terminal.get('selected_binding_ref', {}), spec['binding_ref']), 'SELECTED_SOURCE_BINDING_NOT_ESTABLISHED')
    expected_ref = spec.get('expected_validation_ref')
    if expected_ref is None:
        expected_ref = raw_pin(Path(source_spec['output_root']) / f"validation_epoch_{terminal['selected_epoch']:04d}.json")
    expected_document = read_bound(expected_ref)
    expected_metric = expected_document['validation']
    require(expected_metric['images'] == 2200 and expected_metric['class_counts'] == {'0': 200, '1': 2000},
            'EXPECTED_FULL_HELDOUT_METRICS_REQUIRED')
    require(same_raw_ref(expected_document['checkpoint_ref'], spec['checkpoint_ref'])
            and expected_document['binding_digest'] == canonical_digest(binding), 'EXPECTED_METRICS_CHECKPOINT_BINDING_DIFFERS')
    spec['_expected_validation_ref'] = expected_ref
    spec['_expected_validation'] = expected_metric
    require(type(spec.get('batch_size_per_gpu', 16)) is int and 1 <= spec.get('batch_size_per_gpu', 16) <= 31,
            'BOUNDED_NATIVE_INFERENCE_BATCH_REQUIRED')
    require(all(type(spec.get(key, default)) is int for key, default in
                [('num_workers_per_rank', 4), ('main_threads', 8), ('worker_threads', 4)])
            and 0 <= spec.get('num_workers_per_rank', 4) <= 16 and 1 <= spec.get('main_threads', 8) <= 64
            and 1 <= spec.get('worker_threads', 4) <= 16, 'BOUNDED_EXPORT_RESOURCE_SETTINGS_REQUIRED')
    output = Path(spec['output_root'])
    protected = [Path(binding['cache_root']), source_package, Path(spec['source_completion_ref']['path']).parent]
    require(output.is_absolute() and not any(output == path or output.is_relative_to(path)
            or path.is_relative_to(output) for path in protected), 'EXPORT_MUST_BE_SEPARATE_FROM_SOURCES')
    return spec, export_ref, binding, ids


def pooled_metrics(counts, score_errors, class_counts):
    """Same pooled ratios and class-balanced five-score MAE as native training."""
    factors = {}; ious = []; dices = []
    for channel, name in enumerate(FACTORS):
        tp, p, t, valid = [int(x) for x in counts.sum(axis=0)[channel]]
        union = p + t - tp; iou = tp / union if union else None; dice = 2 * tp / (p + t) if p + t else None
        factors[name] = {'intersection': tp, 'predicted_pixels': p, 'truth_pixels': t,
                         'valid_unique_native_ROI_pixels': valid, 'IoU': iou, 'Dice': dice,
                         'precision': tp / p if p else None, 'recall': tp / t if t else None}
        if iou is not None: ious.append(iou)
        if dice is not None: dices.append(dice)
    images = int(class_counts.sum())
    maes = {name: float(score_errors[:, i].sum() / images) for i, name in enumerate(SCORE_NAMES)}
    per_class = {str(c): {'images': int(class_counts[c]), 'score_MAE': {
        name: float(score_errors[c, i] / class_counts[c]) if class_counts[c] else None
        for i, name in enumerate(SCORE_NAMES)}} for c in (0, 1)}
    balanced = [float(np.mean(score_errors[c] / class_counts[c])) for c in (0, 1) if class_counts[c]]
    return {'images': images, 'class_counts': {str(c): int(class_counts[c]) for c in (0, 1)},
            'factors': factors, 'macro_IoU': float(np.mean(ious)) if ious else None,
            'macro_Dice': float(np.mean(dices)) if dices else None, 'score_MAE': maes,
            'mean_five_score_MAE': float(np.mean(list(maes.values()))),
            'balanced_score_MAE': float(np.mean(balanced)) if balanced else None, 'per_class': per_class,
            'outside_ROI_selection_pixels': 0, 'negative_C': 'observed_zero', 'complete_weighted_sum': 'observed_all_classes',
            'threshold': .5, 'confidence_resize_before_threshold': True,
            'pixel_scope': 'native2048_original_unique_ROI_complete_CFGD_all_classes'}


def metric_comparison(actual, expected, expected_ref):
    difference = lambda a, b: a - b if a is not None and b is not None else None
    return {'expected_validation_ref': expected_ref, 'comparison_scope': 'same_selected_checkpoint_all2200_native_unique_ROI',
            'exact_float_equality_required': False,
            'macro_IoU_delta': difference(actual['macro_IoU'], expected['macro_IoU']),
            'macro_Dice_delta': difference(actual['macro_Dice'], expected['macro_Dice']),
            'balanced_score_MAE_delta': difference(actual['balanced_score_MAE'], expected['balanced_score_MAE']),
            'score_MAE_deltas': {name: difference(actual['score_MAE'][name], expected['score_MAE'][name]) for name in SCORE_NAMES},
            'factor_deltas': {name: {key: difference(actual['factors'][name][key], expected['factors'][name][key])
                for key in ('intersection', 'predicted_pixels', 'truth_pixels', 'IoU', 'Dice')}
                for name in FACTORS}}


def collate_export(items):
    from data_030 import collate_batched_whole_roi
    batch = collate_batched_whole_roi(items)
    batch['native_rows'] = [item['native'] for item in items]
    batch['geometries'] = [item['geometry'] for item in items]
    batch['cache_refs'] = [item['cache_refs'] for item in items]
    batch['latest_scores'] = [item['latest_numeric_scores'] for item in items]
    return batch


def worker_init(worker_id, *, threads):
    import torch
    torch.set_num_threads(threads)


def run_export(spec_path, expected_ref=None):
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from data_22000 import NativeCacheDataset
    from gray_roi_030 import restore_native_confidence
    from train_engine_030 import load_inference_model_030, canonical_digest
    from validation_gallery_22000 import build_gallery
    spec, export_ref, binding, expected_ids = load_contract(spec_path, expected_ref)
    rank, local_rank, world = (int(os.environ.get(k, '-1')) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    require(world == 2 and rank in (0, 1) and local_rank in (0, 1), 'EXPLICIT_TWO_GPU_EXPORT_REQUIRED')
    torch.cuda.set_device(local_rank); torch.set_num_threads(spec.get('main_threads', 8))
    dist.init_process_group('gloo', timeout=timedelta(minutes=60))
    output = Path(spec['output_root']); started = time.monotonic()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False); (output / 'samples').mkdir()
        write_json(output / 'export_started.json', {'status': 'NATIVE2048_VALIDATION_EXPORT_STARTED', 'utc': utc(),
                   'spec_ref': export_ref, 'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
                   'exporter_ref': raw_pin(__file__), 'probability_fit': 'not_requested'})
    dist.barrier()
    data = NativeCacheDataset(binding['cache_root'], expected_ids[rank::2],
                              completion_ref=binding['cache_completion_ref'], include_native=True)
    require(data.completion['status'] == 'CACHE22K_COMPLETE', 'COMPLETE_22K_CACHE_REQUIRED')
    workers = spec.get('num_workers_per_rank', 4)
    options = {'num_workers': workers, 'pin_memory': True, 'collate_fn': collate_export,
               'batch_size': spec.get('batch_size_per_gpu', 16), 'shuffle': False, 'drop_last': False}
    if workers:
        options.update(persistent_workers=True, prefetch_factor=1, multiprocessing_context='spawn',
                       worker_init_fn=partial(worker_init, threads=spec.get('worker_threads', 4)))
    loader = DataLoader(data, **options)
    device = f'cuda:{local_rank}'
    model, loaded = load_inference_model_030(spec['checkpoint_ref']['path'], spec['checkpoint_ref'], binding, device)
    model = model.to(memory_format=torch.channels_last).eval()
    model.configure_execution_031(grouping=binding['engine']['model_grouping'])
    require(list(model.factor_weights.detach().cpu().tolist()) == list(np.asarray(WEIGHTS, np.float32).astype(float)),
            'CANONICAL_FACTOR_WEIGHTS_CHANGED')
    entries = []; counts = np.zeros((2, 4, 4), np.int64); score_errors = np.zeros((2, 5), np.float64)
    class_counts = np.zeros(2, np.int64); pending = []
    def collect(future):
        row, pixels = future.result(); cls = row['image_class']; entries.append(row); counts[cls] += pixels
        score_errors[cls] += [row['score_absolute_errors'][name] for name in SCORE_NAMES]; class_counts[cls] += 1
    try:
        with ThreadPoolExecutor(max_workers=2) as writers, torch.no_grad():
            for batch in loader:
                image = batch['image'].to(device, memory_format=torch.channels_last, non_blocking=True)
                valid = batch['feature_valid'].to(device, non_blocking=True)
                require(tuple(image.shape[1:]) == (1, 2048, 2048), 'NATIVE2048_GRAYSCALE_INPUT_REQUIRED')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    prediction = model(image, valid, return_masks=True, spatial_shapes=batch['spatial_shapes'])
                scores = prediction['scores'].float().cpu().numpy().astype(np.float64)
                require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), 'FINITE_FACTOR_SCORES_REQUIRED')
                sums = np.asarray([math.fsum(float(row[j]) * WEIGHTS[j] for j in range(4)) for row in scores])
                model_sums = prediction['score_sum'].float().cpu().numpy().reshape(-1)
                require(np.isfinite(model_sums).all() and np.allclose(model_sums, sums, atol=1e-6, rtol=1e-6),
                        'CANONICAL_MODEL_WEIGHTED_SUM_DIFFERS')
                for i, sid in enumerate(batch['sample_ids']):
                    native = batch['native_rows'][i]; roi = np.asarray(native['roi'])
                    confidence = restore_native_confidence(prediction['mask_logits'][i:i+1], batch['geometries'][i], roi)
                    mask = selected_from_confidence(confidence, roi)
                    reference = batch['latest_scores'][i]
                    reference_scores = {**reference['factor_scores'], 'weighted_sum': reference['weighted_sum'],
                                        'normalized_weighted_sum': reference['normalized_weighted_sum']}
                    predicted_scores = {name: float(scores[i, j]) for j, name in enumerate(FACTORS)}
                    predicted_scores['weighted_sum'] = float(sums[i])
                    predicted_scores['normalized_weighted_sum'] = float(sums[i]) / math.fsum(WEIGHTS)
                    pending.append(writers.submit(emit_sample, output, sid, int(batch['image_class'][i]),
                                   native['rgb'], roi, mask, native['mask_target'], predicted_scores, reference_scores,
                                   spec['checkpoint_ref'], batch['cache_refs'][i]))
                    if len(pending) >= 2:
                        collect(pending.pop(0))
                del prediction, image, valid, batch
                if len(entries) and len(entries) % 50 < spec.get('batch_size_per_gpu', 16):
                    print(json.dumps({'rank': rank, 'exported': len(entries), 'assigned': len(data), 'seconds': time.monotonic() - started}), flush=True)
            for future in pending:
                collect(future)
    finally:
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()
    require(len(entries) == len(data) == 1100 and {r['id'] for r in entries} == set(expected_ids[rank::2]),
            'RANK_HELDOUT_COVERAGE_DIFFERS')
    for ref in (spec['source_completion_ref'], spec['binding_ref'], spec['checkpoint_ref'], binding['split_ref'], binding['cache_completion_ref']):
        raw_pin(ref['path'], ref)
    rank_path = output / f'rank_{rank}_completed.json'
    write_json(rank_path, {'rank': rank, 'entries': entries, 'counts': counts.tolist(),
                          'score_error_sums': score_errors.tolist(), 'class_counts': class_counts.tolist(),
                          'checkpoint_ref': spec['checkpoint_ref'], 'binding_digest': canonical_digest(binding)})
    dist.barrier()
    if rank == 0:
        all_rows = []; pooled = np.zeros_like(counts); errors = np.zeros_like(score_errors); classes = np.zeros_like(class_counts)
        for part in range(2):
            doc = read_bound(raw_pin(output / f'rank_{part}_completed.json'))
            require(doc['rank'] == part and doc['checkpoint_ref'] == spec['checkpoint_ref']
                    and doc['binding_digest'] == canonical_digest(binding), 'RANK_EXPORT_BINDING_DIFFERS')
            all_rows.extend(doc['entries']); pooled += np.asarray(doc['counts'], np.int64)
            errors += np.asarray(doc['score_error_sums'], np.float64); classes += np.asarray(doc['class_counts'], np.int64)
        require(len(all_rows) == len({r['id'] for r in all_rows}) == 2200 and {r['id'] for r in all_rows} == set(expected_ids)
                and classes.tolist() == [200, 2000], 'FULL_2200_HELDOUT_EXPORT_REQUIRED')
        metric = pooled_metrics(pooled, errors, classes)
        comparison = metric_comparison(metric, spec['_expected_validation'], spec['_expected_validation_ref'])
        meta = {'checkpoint_ref': spec['checkpoint_ref'], 'binding_ref': spec['binding_ref'],
                'source_completion_ref': spec['source_completion_ref'], 'validation_metrics': metric,
                'source_validation_comparison': comparison,
                'palette_RGB': COLORS.tolist(), 'alpha': ALPHA, 'mask_bits': dict(zip(FACTORS, [1, 2, 4, 8])),
                'threshold': .5, 'confidence_restored_before_threshold': True,
                'negative_C': 'GT_observed_zero_predictions_not_forced_zero', 'probability_fit': 'not_requested'}
        all_rows.sort(key=lambda row: row['id'])
        gallery = build_gallery(output, all_rows, meta)
        write_json(output / 'export_completed.json', {'status': COMPLETE, 'export_completed': True, 'utc': utc(), 'images': 2200,
                   'class_counts': {'0': 200, '1': 2000}, 'exact_ID_coverage_no_duplicates_no_drops': True,
                   'coverage': {'exact_no_duplicates_no_drops': True, 'images': 2200,
                                'ordered_validation_ids_sha256': ids_sha(expected_ids)},
                   'ordered_validation_ids_sha256': ids_sha(expected_ids), 'checkpoint_ref': spec['checkpoint_ref'],
                   'binding_ref': spec['binding_ref'], 'source_completion_ref': spec['source_completion_ref'],
                   'validation_metrics': metric, 'gallery_ref': raw_pin(gallery),
                   'source_validation_comparison': comparison, 'manifest_ref': raw_pin(output / 'manifest.json'),
                   'raw_refs': {'gallery': raw_pin(gallery), 'manifest': raw_pin(output / 'manifest.json'),
                                'rank0': raw_pin(output / 'rank_0_completed.json'), 'rank1': raw_pin(output / 'rank_1_completed.json')},
                   'elapsed_seconds': time.monotonic() - started, 'probability_fit': 'not_requested',
                   'native_resolution': [2048, 2048], 'four_independent_factor_masks': True,
                   'RGB_is_display_only_model_input_grayscale': True, 'mask_threshold': .5})
    dist.barrier(); dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True); parser.add_argument('--sha256', required=True)
    parser.add_argument('--bytes', required=True, type=int)
    args = parser.parse_args()
    run_export(args.spec, {'path': args.spec, 'sha256': args.sha256, 'bytes': args.bytes})


if __name__ == '__main__':
    main()
