"""Fresh 10-epoch TaskCNN033 training from the immutable native 22k cache.

The split and every input/code authority are explicit raw-byte bindings. A smoke
run has its own output root and cannot publish a production completion record.
No probability fitting, checkpoint warm-start, synthesis, or cache mutation.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from data_22000 import (FACTORS, WEIGHTS, PREPROCESS_PINS, INPUT_SCALE, INPUT_HW,
                        NativeCacheDataset, parse_json, raw_pin, require)
from data_030 import DisjointGlobalBatchSampler, collate_batched_whole_roi
from gray_roi_030 import restore_native_confidence
from pipeline_runtime_031 import CudaBatchPrefetcher031
from task_cnn_033 import TaskCNNConfig
from train_engine_030 import EngineConfig030, build_engine, canonical_digest

SCHEMA = 'eafd.cnn22k.native2048_training_spec.v1'
INPUT_GEOMETRY = {'scale': INPUT_SCALE, 'shape_hw': list(INPUT_HW),
                  'gray_storage': 'float32', 'whole_roi': True, 'tiles': 0}
SELECTION_RULE = 'maximize_native_macro_iou_then_minimize_balanced_score_mae_exact_tie'
SCORE_NAMES = (*FACTORS, 'normalized_weighted_sum')
NHWC_INT32_MAX_BATCH = (2**31 - 1) // (16 * INPUT_HW[0] * INPUT_HW[1])
REQUIRED_COUNTS = {'train': {'positive': 18000, 'negative': 1800},
                   'validation': {'positive': 2000, 'negative': 200}}


def utc():
    return datetime.now(timezone.utc).isoformat()


def exclusive_json(path, value):
    """Exclusive durable records; existing evidence is never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return raw_pin(path)


def latest_json(path, value):
    """Only the live progress pointer is replaceable; epoch evidence is exclusive."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('xb') as stream:
        stream.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def ordered_ids_sha(ids):
    return hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest()


def validate_split(split):
    result = {}
    for name, expected in REQUIRED_COUNTS.items():
        ids = split[name + '_ids']
        require(isinstance(ids, list) and all(isinstance(sid, str) for sid in ids)
                and len(ids) == len(set(ids)), 'EXPLICIT_UNIQUE_SPLIT_IDS_REQUIRED:' + name)
        require(all(sid.startswith(('positive_', 'negative_')) and len(sid.rsplit('_', 1)[1]) == 6
                    and sid.rsplit('_', 1)[1].isdigit() for sid in ids), 'SPLIT_SAMPLE_ID_INVALID')
        counts = {'positive': sum(sid.startswith('positive_') for sid in ids),
                  'negative': sum(sid.startswith('negative_') for sid in ids)}
        require(counts == expected, 'EXACT_STRATIFIED_90_10_COUNTS_REQUIRED:' + name)
        result[name] = ids
    require(not (set(result['train']) & set(result['validation'])), 'TRAIN_VALIDATION_LEAKAGE')
    expected_ids = {f'positive_{i:06d}' for i in range(20000)} | {f'negative_{i:06d}' for i in range(2000)}
    require(set(result['train']) | set(result['validation']) == expected_ids,
            'SPLIT_MUST_COVER_EXACT_ALL_22000_IDS')
    return result


def load_bound_spec(path):
    spec_ref, raw = raw_pin(path, return_raw=True)
    spec = parse_json(raw)
    require(spec['schema'] == SCHEMA and spec['max_epochs'] == 10, 'EXACT_TEN_EPOCH_SPEC_REQUIRED')
    require(spec.get('input_geometry') == INPUT_GEOMETRY,
            'EXACT_NATIVE2048_INPUT_GEOMETRY_REQUIRED')
    require(spec.get('initialization', 'fresh_random') == 'fresh_random'
            and not any(k in spec for k in ('resume', 'checkpoint', 'warmstart')), 'FRESH_RANDOM_INIT_ONLY')
    weights = spec['factor_weights']
    if isinstance(weights, dict):
        require(set(weights) == set(FACTORS), 'CANONICAL_FOUR_WEIGHTS_REQUIRED')
        weights = [weights[f] for f in FACTORS]
    require(list(weights) == list(WEIGHTS), 'CANONICAL_WEIGHTS_CHANGED')
    required_keys = ('batch_size_per_gpu', 'validation_batch_size_per_gpu', 'num_workers_per_rank',
                     'main_threads', 'worker_threads', 'seed')
    for key in required_keys:
        require(type(spec[key]) is int and spec[key] > 0, 'POSITIVE_INTEGER_REQUIRED:' + key)
    require(1 <= spec['batch_size_per_gpu'] <= NHWC_INT32_MAX_BATCH
            and 1 <= spec['validation_batch_size_per_gpu'] <= NHWC_INT32_MAX_BATCH
            and spec['num_workers_per_rank'] <= 16 and spec['main_threads'] <= 64
            and spec['worker_threads'] <= 16, 'BOUNDED_RESOURCE_SETTINGS_REQUIRED')
    package = Path(__file__).resolve().parent
    required_code = {'run_training_22000.py', 'task_cnn_033.py', 'train_engine_030.py',
                     'pipeline_runtime_031.py', 'gray_roi_030.py', 'whole_roi_float_023.py',
                     'data_030.py', 'data_22000.py'}
    require(isinstance(spec['code_refs'], dict) and required_code <= set(spec['code_refs']),
            'FULL_EXPLICIT_CODE_BINDING_REQUIRED')
    for name, ref in spec['code_refs'].items():
        require(Path(name).name == name and name.endswith('.py'), 'FLAT_PYTHON_CODE_REF_REQUIRED')
        raw_pin(package / name, ref)
    split_ref, split_raw = raw_pin(spec['split_ref']['path'], spec['split_ref'], return_raw=True)
    split = validate_split(parse_json(split_raw))
    require(asdict(TaskCNNConfig(**spec['model_config'])) == asdict(TaskCNNConfig()),
            'APPROVED_MODEL_CONFIGURATION_CHANGED')
    engine = EngineConfig030(**spec['engine_config'])
    updates = math.ceil(19800 / (2 * spec['batch_size_per_gpu'])) * 10
    approved = EngineConfig030(total_updates=updates, warmup_updates=math.ceil(updates * 1000 / 56250),
                               channels_last=True, model_grouping='padded32')
    require(asdict(engine) == asdict(approved), 'APPROVED_ENGINE_CONFIGURATION_CHANGED')
    return spec, spec_ref, split, split_ref


def model_digest(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode() + b'\0')
        digest.update(str(value.dtype).encode() + str(tuple(value.shape)).encode())
        digest.update(memoryview(value.numpy()).cast('B'))
    return digest.hexdigest()


def gather(value):
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, value)
    return rows


def configure_threads(threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        require(torch.get_num_interop_threads() == 1, 'INTEROP_THREADS_ALREADY_INCOMPATIBLE')
    require(torch.get_num_threads() == threads, 'EFFECTIVE_THREAD_LIMIT_DIFFERS')


def worker_init(worker_id, *, threads, seed):
    configure_threads(threads)
    worker_seed = (torch.initial_seed() + seed + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def collate_validation(items):
    result = collate_batched_whole_roi(items)
    result['geometries'] = [item['geometry'] for item in items]
    # RGB and duplicated native validity are not needed by validation metrics.
    result['native_roi'] = np.asarray(items[0]['native']['roi'])
    result['native_targets'] = np.stack([item['native']['mask_target'] for item in items])
    result['latest_numeric_score_targets'] = np.asarray([
        [*[item['latest_numeric_scores']['factor_scores'][factor] for factor in FACTORS],
         item['latest_numeric_scores']['normalized_weighted_sum']] for item in items], dtype=np.float64)
    return result


def make_loader(dataset, sampler, spec, rank, *, native=False):
    return DataLoader(dataset, batch_sampler=sampler,
                      num_workers=spec['num_workers_per_rank'], pin_memory=True,
                      persistent_workers=True, prefetch_factor=1, multiprocessing_context='spawn',
                      worker_init_fn=partial(worker_init, threads=spec['worker_threads'], seed=spec['seed'] + rank),
                      collate_fn=collate_validation if native else collate_batched_whole_roi,
                      generator=torch.Generator().manual_seed(spec['seed'] + rank))


def pooled_metrics(counts, score_errors, class_counts):
    """counts[class,factor]=(intersection,predicted,truth,valid unique pixels)."""
    factor_metrics = {}
    pooled = counts.sum(axis=0)
    ious, dices = [], []
    for channel, name in enumerate(FACTORS):
        tp, predicted, truth, valid = [int(x) for x in pooled[channel]]
        union = predicted + truth - tp
        iou = tp / union if union else None
        dice = 2 * tp / (predicted + truth) if predicted + truth else None
        if iou is not None:
            ious.append(iou)
        if dice is not None:
            dices.append(dice)
        factor_metrics[name] = {'intersection': tp, 'predicted_pixels': predicted, 'truth_pixels': truth,
                                'valid_unique_native_ROI_pixels': valid, 'IoU': iou, 'Dice': dice,
                                'precision': tp / predicted if predicted else None,
                                'recall': tp / truth if truth else None}
    images = int(class_counts.sum())
    score_mae = {name: float(score_errors[:, i].sum() / images) for i, name in enumerate(SCORE_NAMES)}
    class_rows = {}
    for cls in (0, 1):
        n = int(class_counts[cls])
        class_rows[str(cls)] = {'images': n, 'score_MAE': {
            name: (float(score_errors[cls, i] / n) if n else None) for i, name in enumerate(SCORE_NAMES)}}
    class_means = [float(np.mean(score_errors[cls] / class_counts[cls]))
                   for cls in (0, 1) if class_counts[cls] > 0]
    return {'images': images, 'class_counts': {str(c): int(class_counts[c]) for c in (0, 1)},
            'factors': factor_metrics, 'macro_IoU': float(np.mean(ious)) if ious else None,
            'macro_Dice': float(np.mean(dices)) if dices else None,
            'macro_definition': 'unweighted_mean_defined_per_factor_pooled_ratios_no_undefined_imputation',
            'score_MAE': score_mae, 'mean_five_score_MAE': float(np.mean(list(score_mae.values()))),
            'balanced_score_MAE': float(np.mean(class_means)) if class_means else None,
            'per_class': class_rows, 'outside_ROI_selection_pixels': 0,
            'pixel_scope': 'native2048_original_unique_ROI_complete_CFGD_all_classes',
            'negative_C': 'observed_zero', 'complete_weighted_sum': 'observed_all_classes',
            'threshold': 0.5, 'confidence_resize_before_threshold': True}


def validate_epoch(engine, loader, expected_ids, *, smoke=False):
    counts = np.zeros((2, 4, 4), dtype=np.int64)
    errors = np.zeros((2, 5), dtype=np.float64)
    class_counts = np.zeros(2, dtype=np.int64)
    seen = []
    engine.module.eval()
    prefetch = CudaBatchPrefetcher031(loader, engine.device, enabled=True, channels_last=True)
    try:
        with torch.no_grad():
            for batch in prefetch:
                b = engine._prepare([batch])[0]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    prediction = engine.module(b['image'], b['feature_valid'], return_masks=True,
                                               spatial_shapes=b['spatial_shapes'],
                                               _validation_token=b['_validation_token'])
                scores = prediction['scores'].float()
                score_sum = prediction['score_sum'].float()
                require(bool(torch.isfinite(scores).all()) and bool(torch.isfinite(score_sum).all()),
                        'NONFINITE_VALIDATION_SCORES')
                require(torch.allclose(score_sum, (scores * engine.module.factor_weights).sum(1),
                                       atol=1e-6, rtol=1e-6), 'VALIDATION_CANONICAL_WEIGHTED_SUM_DIFFERS')
                native_scores = scores.cpu().numpy().astype(np.float64)
                canonical_sums = np.asarray([math.fsum(float(row[j]) * WEIGHTS[j] for j in range(4))
                                             for row in native_scores], dtype=np.float64)
                values = np.column_stack((native_scores, canonical_sums / math.fsum(WEIGHTS)))
                target_scores = batch['latest_numeric_score_targets']
                require(np.array_equal(target_scores.astype(np.float32), b['scores_target'].cpu().numpy()),
                        'LATEST_NATIVE_SCORE_TARGETS_AND_TRAINING_TENSORS_DIFFER')
                error = np.abs(values - target_scores)
                classes = b['image_class'].cpu().tolist()
                roi = batch['native_roi']
                native_targets = batch['native_targets']
                for i, sid in enumerate(batch['sample_ids']):
                    cls = int(classes[i])
                    confidence = restore_native_confidence(prediction['mask_logits'][i:i+1],
                                                           batch['geometries'][i], roi)
                    predicted = (confidence >= .5) & roi[None]
                    truth = native_targets[i] & roi[None]
                    for channel in range(4):
                        counts[cls, channel] += [np.count_nonzero(predicted[channel] & truth[channel]),
                                                 np.count_nonzero(predicted[channel]),
                                                 np.count_nonzero(truth[channel]), np.count_nonzero(roi)]
                    errors[cls] += error[i]
                    class_counts[cls] += 1
                    seen.append(sid)
                    del confidence, predicted, truth
                del prediction, scores, b, batch
    finally:
        prefetch.close()
    local_seen = gather({'rank': engine.rank, 'ids': seen, 'ordered_sha256': ordered_ids_sha(seen)})
    flattened = [sid for row in local_seen for sid in row['ids']]
    require(len(flattened) == len(set(flattened)) == len(expected_ids)
            and set(flattened) == set(expected_ids), 'VALIDATION_IDS_NOT_EXACT_DISJOINT_FULL_COVERAGE')
    tensor_counts = torch.tensor(counts, dtype=torch.int64, device=engine.device)
    tensor_errors = torch.tensor(errors, dtype=torch.float64, device=engine.device)
    tensor_classes = torch.tensor(class_counts, dtype=torch.int64, device=engine.device)
    for tensor in (tensor_counts, tensor_errors, tensor_classes):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    metric = pooled_metrics(tensor_counts.cpu().numpy(), tensor_errors.cpu().numpy(), tensor_classes.cpu().numpy())
    metric['coverage'] = {'exact_no_duplicates_no_drops': True, 'selected_ids_sha256': ordered_ids_sha(expected_ids),
                          'rank_ordered_ID_SHA256': [row['ordered_sha256'] for row in local_seen],
                          'rank_images': [len(row['ids']) for row in local_seen]}
    metric['status'] = 'PASS_SMOKE_NATIVE_EVALUATION' if smoke else 'PASS_COMPLETE_NATIVE22K_HELDOUT_EVALUATION'
    if not smoke:
        require(metric['images'] == 2200 and metric['class_counts'] == {'0': 200, '1': 2000},
                'HELDOUT_STRATIFIED_COUNTS_DIFFER')
    return metric


def run(spec_path, *, smoke=False, smoke_updates=2, smoke_validation=4):
    spec, spec_ref, split, split_ref = load_bound_spec(spec_path)
    rank = int(os.environ.get('RANK', '-1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '-1'))
    require(int(os.environ.get('WORLD_SIZE', '0')) == 2 and rank in (0, 1) and local_rank in (0, 1),
            'EXPLICIT_TWO_GPU_TORCHRUN_REQUIRED')
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=60))
    output = Path(spec['output_root'])
    configure_threads(spec['main_threads'])
    torch.manual_seed(spec['seed'])
    torch.cuda.manual_seed_all(spec['seed'])
    np.random.seed(spec['seed'] % 2**32)
    random.seed(spec['seed'])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        exclusive_json(output / 'started.json', {'status': 'SMOKE_STARTED' if smoke else 'TRAINING_STARTED',
                                                 'utc': utc(), 'spec_ref': spec_ref, 'fresh_random_init': True})
    dist.barrier()
    all_train_ids = split['train']
    if smoke:
        require(smoke_updates in (1, 2, 3) and smoke_validation >= 2 and smoke_validation % 2 == 0,
                'BOUNDED_SMOKE_REQUEST_REQUIRED')
        # Smoke uses training IDs only; no held-out data is consumed for configuration.
        half = spec['batch_size_per_gpu'] * smoke_updates
        positives = [sid for sid in all_train_ids if sid.startswith('positive_')]
        negatives = [sid for sid in all_train_ids if sid.startswith('negative_')]
        train_ids = positives[:half] + negatives[:half]
        validation_ids = positives[:smoke_validation // 2] + negatives[:smoke_validation // 2]
    else:
        train_ids, validation_ids = all_train_ids, split['validation']
    train_data = NativeCacheDataset(spec['cache_root'], train_ids,
                                   completion_ref=spec['cache_completion_ref'], include_native=False)
    validation_data = NativeCacheDataset(spec['cache_root'], validation_ids,
                                        completion_ref=spec['cache_completion_ref'], include_native=True)
    require(train_data.completion['status'] == 'CACHE22K_COMPLETE', 'ONLY_COMPLETED_FULL_22K_CACHE_AUTHORIZED')
    train_sampler = DisjointGlobalBatchSampler(train_data, 2, rank,
                                              spec['batch_size_per_gpu'], shuffle=True, seed=spec['seed'])
    validation_sampler = DisjointGlobalBatchSampler(validation_data, 2, rank,
                                                   spec['validation_batch_size_per_gpu'], shuffle=False,
                                                   seed=spec['seed'])
    model_config = TaskCNNConfig(**spec['model_config'])
    engine = build_engine(model_config, list(WEIGHTS), f'cuda:{local_rank}',
                          EngineConfig030(**spec['engine_config']))
    initial_digest = model_digest(engine.module)
    initial_rows = gather({'rank': rank, 'model_sha256': initial_digest})
    require(len({row['model_sha256'] for row in initial_rows}) == 1, 'INITIAL_MODEL_RANKS_DIFFER')
    binding = {'schema': 'eafd.cnn22k.native2048_training_checkpoint_binding.v1', 'spec_ref': spec_ref,
               'cache_root': spec['cache_root'], 'cache_completion_ref': train_data.completion_ref,
               'cache_index_ref': train_data.completion['index_ref'], 'split_ref': split_ref,
               'split_counts': REQUIRED_COUNTS, 'train_ids_sha256': ordered_ids_sha(all_train_ids),
               'validation_ids_sha256': ordered_ids_sha(split['validation']),
               'code_refs': spec['code_refs'], 'model': engine.module.architecture_metadata(),
               'engine': asdict(engine.config), 'seed': spec['seed'], 'max_epochs': 10,
               'batch_size_per_gpu': spec['batch_size_per_gpu'], 'world_size': 2,
               'preprocess': {**INPUT_GEOMETRY,
                              'transform_pins': {name: {'sha256': pin[0], 'bytes': pin[1]}
                                                 for name, pin in PREPROCESS_PINS.items()}},
               'label_policy': 'latest22k_complete_ROI_CFGD_negative_C_observed_zero_all_five_scores',
               'initial_model_sha256': initial_digest, 'selection_rule': SELECTION_RULE, 'smoke': smoke,
               'split_unit': 'stratified_image', 'physical_original_donor_disjoint': False}
    if rank == 0:
        exclusive_json(output / 'training_binding.json', binding)
        exclusive_json(output / 'initial_model.json', {'status': 'PASS_FRESH_RANDOM_SAME_MODEL_ALL_RANKS',
                                                      'utc': utc(), 'ranks': initial_rows,
                                                      'schema': engine.module.schema, 'warmstart': False})
    train_loader = make_loader(train_data, train_sampler, spec, rank)
    validation_loader = make_loader(validation_data, validation_sampler, spec, rank, native=True)
    history = []
    selected = None
    first_update_proved = False
    smoke_performance = None
    started = time.monotonic()
    try:
        for epoch in range(1, (1 if smoke else 10) + 1):
            train_sampler.set_epoch(epoch - 1)
            seen = []
            loss_sums = np.zeros(3, dtype=np.float64)
            update_start = engine.attempted_updates
            training_loop_started = time.monotonic()
            update_timings = []
            prefetch = CudaBatchPrefetcher031(train_loader, engine.device, enabled=True, channels_last=True)
            try:
                for step, batch in enumerate(prefetch, 1):
                    ids = batch['sample_ids']
                    if smoke:
                        torch.cuda.synchronize(engine.device)
                    update_started = time.monotonic()
                    result = engine.run_update([batch])
                    if smoke:
                        torch.cuda.synchronize(engine.device)
                        update_timings.append({'step': step, 'local_images': len(ids),
                                               'actual_update_seconds': time.monotonic() - update_started,
                                               'cuda_peak_allocated_bytes': result.get('cuda_peak_allocated_bytes'),
                                               'cuda_peak_reserved_bytes': result.get('cuda_peak_reserved_bytes')})
                    seen.extend(ids)
                    if result['updated']:
                        loss_sums += [result['loss_components'][name] for name in ('score', 'mask', 'c_aux')]
                    else:
                        raw_components = result['loss_components']
                        result['loss_components'] = dict(zip(('score', 'mask', 'c_aux'),
                            [float(value) if math.isfinite(value) else None for value in raw_components]))
                        if rank == 0:
                            exclusive_json(output / 'skipped_updates' / f'update_{engine.attempted_updates:07d}.json',
                                           {'utc': utc(), 'epoch': epoch, 'result': result,
                                            'update_was_not_applied': True})
                    if result['updated'] and not first_update_proved:
                        after = model_digest(engine.module)
                        rows = gather({'rank': rank, 'before_model_sha256': initial_digest, 'after_model_sha256': after,
                                       'finite': result.get('finite_parameter_consensus') is True,
                                       'changed': after != initial_digest, 'actual_update': result})
                        require(all(row['finite'] and row['changed'] and row['actual_update']['updated'] for row in rows)
                                and len({row['after_model_sha256'] for row in rows}) == 1,
                                'FIRST_OPTIMIZER_UPDATE_NOT_FINITE_CHANGED_AND_EQUAL')
                        if rank == 0:
                            exclusive_json(output / 'first_optimizer_update.json',
                                           {'status': 'PASS_ACTUAL_FIRST_UPDATE_FINITE_CHANGED_EQUAL_RANKS',
                                            'utc': utc(), 'ranks': rows, 'binding_digest': canonical_digest(binding)})
                        first_update_proved = True
                    if step == 1 or step % 20 == 0 or step == len(train_sampler):
                        progress = {'status': 'SMOKE_RUNNING' if smoke else 'TRAINING_RUNNING', 'utc': utc(),
                                    'rank': rank, 'epoch': epoch, 'completed_epochs': len(history),
                                    'epoch_batches_completed': step, 'epoch_batches_total': len(train_sampler),
                                    'epoch_images_rank': len(seen), 'successful_updates': engine.successful_updates,
                                    'attempted_updates': engine.attempted_updates, 'skipped_updates': engine.skipped_updates,
                                    'elapsed_seconds': time.monotonic() - started, 'last_update': result}
                        latest_json(output / f'progress_rank_{rank}.json', progress)
                    del batch
            finally:
                prefetch.close()
            coverage = gather({'rank': rank, 'ids': seen, 'ordered_sha256': ordered_ids_sha(seen)})
            flat = [sid for row in coverage for sid in row['ids']]
            require(len(flat) == len(set(flat)) == len(train_ids) and set(flat) == set(train_ids),
                    'TRAINING_EPOCH_IDS_NOT_EXACT_DISJOINT_FULL_COVERAGE')
            require(engine.attempted_updates - update_start == len(train_sampler), 'EPOCH_UPDATE_ATTEMPTS_DIFFER')
            if smoke:
                timing_rows = gather({'rank': rank, 'updates': update_timings,
                                      'training_loop_seconds': time.monotonic() - training_loop_started})
                conservative_execution_seconds = sum(max(row['updates'][step]['actual_update_seconds']
                                                        for row in timing_rows)
                                                     for step in range(len(train_sampler)))
                smoke_performance = {'ranks': timing_rows, 'train_images': len(flat),
                                     'measured_update_execution_images_per_second': len(flat) / conservative_execution_seconds,
                                     'train_loop_including_cold_loader_images_per_second': len(flat) /
                                         max(row['training_loop_seconds'] for row in timing_rows),
                                     'timing_scope': 'two_actual_updates_synchronized_for_smoke_only_no_heldout_configuration',
                                     'cold_loader_and_first_step_effects_present': True}
            metric = validate_epoch(engine, validation_loader, validation_ids, smoke=smoke)
            key = (metric['macro_IoU'] if metric['macro_IoU'] is not None else -1.0,
                   -metric['balanced_score_MAE'])
            checkpoint = output / 'checkpoints' / f'epoch_{epoch:04d}.pt'
            row = {'epoch': epoch, 'train_images': len(flat), 'validation_images': metric['images'],
                   'train_class_counts': {'0': sum(sid.startswith('negative_') for sid in flat),
                                          '1': sum(sid.startswith('positive_') for sid in flat)},
                   'train_rank_images': [len(r['ids']) for r in coverage],
                   'train_rank_ordered_ID_SHA256': [r['ordered_sha256'] for r in coverage],
                   'epoch_attempted_updates': engine.attempted_updates - update_start,
                   'epoch_loss_component_sums': dict(zip(('score', 'mask', 'c_aux'), loss_sums.tolist())),
                   'successful_updates': engine.successful_updates, 'attempted_updates': engine.attempted_updates,
                   'skipped_updates': engine.skipped_updates, 'validation': metric,
                   'selection_key': list(key), 'checkpoint_path': str(checkpoint),
                   'epoch_sample_pass_completed': True}
            history.append(row)
            if selected is None or key > tuple(selected['selection_key']):
                selected = {'epoch': epoch, 'selection_key': list(key), 'checkpoint_path': str(checkpoint)}
            cursor = {'phase': 'epoch_completed', 'completed_epochs': epoch, 'next_epoch': epoch + 1,
                      'history': history, 'selected': selected, 'smoke': smoke,
                      'epoch_sample_pass_completed': True}
            engine.save_checkpoint(checkpoint, cursor, binding)
            checkpoint_refs = [raw_pin(checkpoint) if rank == 0 else None]
            dist.broadcast_object_list(checkpoint_refs, src=0)
            checkpoint_ref = checkpoint_refs[0]
            row['checkpoint_ref'] = checkpoint_ref
            if rank == 0:
                exclusive_json(output / f'validation_epoch_{epoch:04d}.json',
                               {'status': 'PASS_SMOKE_EPOCH' if smoke else 'PASS_COMPLETE_CNN22K_EPOCH_VALIDATION',
                                'utc': utc(), **row, 'binding_digest': canonical_digest(binding)})
                latest_json(output / 'latest_checkpoint.json', checkpoint_ref)
            dist.barrier()
        if rank == 0:
            terminal = {'status': 'PASS_CNN22K_SMOKE_ONLY' if smoke else 'PASS_CNN22K_ALL_TEN_EPOCHS_TRAINING_COMPLETED',
                        'utc': utc(), 'training_completed': not smoke, 'smoke': smoke,
                        'requested_epochs': 10, 'completed_epochs': len(history), 'history': history,
                        'training_final_checkpoint_ref': raw_pin(history[-1]['checkpoint_path']),
                        'selected_checkpoint_ref': raw_pin(selected['checkpoint_path']),
                        'selected_epoch': selected['epoch'], 'selection_rule': SELECTION_RULE,
                        'successful_updates': engine.successful_updates, 'attempted_updates': engine.attempted_updates,
                        'skipped_updates': engine.skipped_updates, 'binding_digest': canonical_digest(binding),
                        'elapsed_seconds': time.monotonic() - started,
                        'smoke_performance': smoke_performance,
                        'probability_fit': 'not_requested', 'native_PNG_export': 'not_requested'}
            if not smoke:
                require(len(history) == 10 and [r['epoch'] for r in history] == list(range(1, 11))
                        and all(r['train_images'] == 19800 and r['validation_images'] == 2200
                                for r in history), 'COMPLETE_TEN_FULL_EPOCHS_REQUIRED')
            exclusive_json(output / ('smoke_completed.json' if smoke else 'training_completed.json'), terminal)
        dist.barrier()
    finally:
        for loader in (train_loader, validation_loader):
            iterator = getattr(loader, '_iterator', None)
            if iterator is not None:
                iterator._shutdown_workers()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-updates', type=int, default=2)
    parser.add_argument('--smoke-validation', type=int, default=4)
    args = parser.parse_args()
    run(args.spec, smoke=args.smoke, smoke_updates=args.smoke_updates, smoke_validation=args.smoke_validation)


if __name__ == '__main__':
    main()
