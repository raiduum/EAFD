"""Detached native2048 CNN score readout on the fixed 19,800/2,200 split.

Inference only. The frozen model, score formula, source split, and package are
unchanged. This stage emits CPU numeric scores; probability fitting is separate.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from functools import partial
import argparse
import hashlib
import json
import math
import os
import sys
import time

FACTORS = ('C', 'F', 'G', 'D')
WEIGHTS = (5.3907350237794, 2.3103150101911716, 2.3103150101911716, .7701050033970571)
SCHEMA = 'eafd.native22k.detached_probability_readout_spec.v1'
READOUT_SCHEMA = 'eafd.native22k.detached_probability_readout.v1'
COMPLETE = 'PASS_NATIVE22K_DETACHED_PROBABILITY_READOUT'
INPUT_GEOMETRY = {'scale': 1.0, 'shape_hw': [2048, 2048], 'gray_storage': 'float32', 'whole_roi': True, 'tiles': 0}
INFERENCE_PRECISION = 'bf16'
INFERENCE_EXECUTION = {'input': 'FP32', 'autocast': 'BF16', 'score_heads': 'FP32',
                       'memory_format': 'channels_last', 'model_grouping': 'padded32',
                       'batch_size_per_gpu': 14, 'return_masks': False,
                       'detached_CPU_numeric_JSON': True}
INFERENCE_MODULES = ('task_cnn_033.py', 'train_engine_030.py', 'data_22000.py', 'data_030.py',
                     'pipeline_runtime_031.py', 'gray_roi_030.py', 'whole_roi_float_023.py')


def require(value, message):
    if not value:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def raw_pin(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'REGULAR_FILE_REQUIRED:' + str(path))
    before = path.stat(); digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    after = path.stat(); fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    require(all(getattr(before, key) == getattr(after, key) for key in fields), 'FILE_CHANGED_DURING_READ')
    ref = {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': after.st_size}
    if expected is not None:
        require(same_raw(ref, expected), 'RAW_PIN_MISMATCH:' + str(path))
    return ref


def same_raw(a, b):
    return all(a.get(key) == b.get(key) for key in ('sha256', 'bytes'))


def read_bound(ref):
    before = raw_pin(ref['path'], ref)
    value = json.loads(Path(ref['path']).read_bytes())
    require(raw_pin(ref['path']) == before, 'JSON_CHANGED_DURING_READ')
    return value


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return raw_pin(path)


def ids_sha(ids):
    return hashlib.sha256(('\n'.join(ids) + '\n').encode()).hexdigest()


def split_ids(split):
    result = {'train': split['train_ids'], 'validation': split['validation_ids']}
    train, val = result.values()
    expected = {f'positive_{i:06d}' for i in range(20000)} | {f'negative_{i:06d}' for i in range(2000)}
    require(len(train) == len(set(train)) == 19800 and len(val) == len(set(val)) == 2200
            and not set(train) & set(val) and set(train) | set(val) == expected, 'EXACT_FIXED_90_10_SPLIT_REQUIRED')
    for name, ids in result.items():
        counts = {'positive': 18000 if name == 'train' else 2000, 'negative': 1800 if name == 'train' else 200}
        require(all(sum(sid.startswith(cls + '_') for sid in ids) == number for cls, number in counts.items()),
                'EXACT_STRATIFIED_CLASS_COUNTS_REQUIRED')
    return result


def ancestor_groups_from_metadata(metadata, sample_id, image_class):
    """Use actual source keys; factor roles never change donor identity."""
    require(metadata['id'] == sample_id and metadata['image_class'] == image_class, 'SOURCE_METADATA_ID_CLASS_DIFFERS')
    source = metadata['source']; descriptors = []
    if image_class == 1:
        require(isinstance(source.get('background'), dict) and isinstance(source.get('donors'), dict)
                and source['donors'], 'POSITIVE_BACKGROUND_AND_DONOR_PROVENANCE_REQUIRED')
        descriptors = [source['background'], *source['donors'].values()]
    else:
        require(image_class == 0 and isinstance(source.get('negative'), dict), 'NEGATIVE_ORIGINAL_PROVENANCE_REQUIRED')
        descriptors = [source['negative']]
    keys = []; physical = []; originals = {}
    for item in descriptors:
        key = item.get('key'); original = item.get('original_ref')
        require(isinstance(key, str) and bool(key) and isinstance(original, dict)
                and isinstance(original.get('sha256'), str) and len(original['sha256']) == 64,
                'ACTUAL_ORIGINAL_SOURCE_KEY_AND_RAW_REF_REQUIRED')
        if key in originals:
            require(same_raw(originals[key], original), 'SAME_ANCESTOR_KEY_DIFFERENT_ORIGINAL')
        originals[key] = original
        if key not in keys:
            keys.append(key)
        known = item.get('physical_specimen_group')
        require(known is None or isinstance(known, str), 'PHYSICAL_GROUP_MUST_BE_KNOWN_STRING_OR_NULL')
        if known is not None and known not in physical:
            physical.append(known)
    return {'ancestor_groups': sorted(keys), 'ancestor_physical_specimen_groups': sorted(physical),
            'ancestry_basis': 'unchanged_original_source_keys_in_pinned_metadata_including_background',
            'physical_group_inferred': False}


def _number(value, label, *, normalized=True):
    require(type(value) in (int, float) and math.isfinite(value)
            and (not normalized or 0 <= value <= 1), 'FINITE_SCORE_REQUIRED:' + label)
    return float(value)


def score_row(sample_id, image_class, scores, model_sum, targets, ancestry, metadata_ref):
    require(type(image_class) is int and image_class in (0, 1) and len(scores) == 4
            and sample_id.startswith('positive_' if image_class else 'negative_'), 'SCORE_ROW_ID_CLASS_DIFFERS')
    predicted = {name: _number(float(scores[j]), name) for j, name in enumerate(FACTORS)}
    weighted = math.fsum(WEIGHTS[j] * predicted[name] for j, name in enumerate(FACTORS))
    require(math.isclose(_number(float(model_sum), 'model_sum', normalized=False), weighted,
                         abs_tol=1e-6, rel_tol=1e-6), 'FIXED_MODEL_WEIGHTED_SUM_DIFFERS')
    truth = {name: _number(targets['factor_scores'][name], 'target_' + name) for name in FACTORS}
    truth_sum = targets['weighted_sum']; truth_norm = targets['normalized_weighted_sum']
    require(math.isclose(_number(truth_sum, 'target_sum', normalized=False),
                         math.fsum(WEIGHTS[j] * truth[name] for j, name in enumerate(FACTORS)), abs_tol=1e-12, rel_tol=1e-12)
            and math.isclose(_number(truth_norm, 'target_normalized_sum'), truth_sum / math.fsum(WEIGHTS),
                             abs_tol=1e-12, rel_tol=1e-12), 'LATEST_TARGET_WEIGHTED_SUM_DIFFERS')
    require(image_class != 0 or truth['C'] == 0, 'NEGATIVE_C_GT_IS_OBSERVED_ZERO')
    require(isinstance(ancestry['ancestor_groups'], list) and ancestry['ancestor_groups'], 'ACTUAL_ANCESTRY_REQUIRED')
    return {'sample_id': sample_id, 'image_class': image_class, 'factor_scores': predicted,
            'weighted_sum': weighted, 'normalized_weighted_sum': weighted / math.fsum(WEIGHTS),
            'factor_targets': dict(targets['factor_scores']), 'weighted_sum_target': truth_sum,
            'normalized_weighted_sum_target': truth_norm, 'all_five_targets_observed': True,
            'negative_C': 'GT_observed_zero_prediction_retained', 'source_metadata_ref': metadata_ref,
            **ancestry}


def collect_split_rows(parts, expected_ids, split):
    rows = [row for part in parts for row in part]
    require(len(rows) == len({row['sample_id'] for row in rows}) == len(expected_ids)
            and {row['sample_id'] for row in rows} == set(expected_ids), 'EXACT_READOUT_ID_COVERAGE_REQUIRED')
    by_id = {row['sample_id']: row for row in rows}; rows = [by_id[sid] for sid in expected_ids]
    expected_counts = {'0': 1800, '1': 18000} if split == 'train' else {'0': 200, '1': 2000}
    actual = {str(cls): sum(row['image_class'] == cls for row in rows) for cls in (0, 1)}
    require(actual == expected_counts, 'READOUT_CLASS_COUNTS_DIFFER')
    return rows, actual


def load_contract(spec_path, expected_ref=None):
    spec_ref = raw_pin(spec_path, expected_ref); spec = read_bound(spec_ref)
    require(spec['schema'] == SCHEMA, 'DETACHED_READOUT_SPEC_REQUIRED')
    shared = Path(spec['shared_package_root']).resolve()
    require(shared.is_dir() and shared != Path(__file__).resolve().parent, 'SEPARATE_FROZEN_SHARED_PACKAGE_REQUIRED')
    sys.path.insert(0, str(shared))
    from train_engine_030 import canonical_digest
    terminal = read_bound(spec['source_completion_ref']); binding = read_bound(spec['binding_ref'])
    require(terminal['status'] in ('PASS_CNN22K_ALL_TEN_EPOCHS_TRAINING_COMPLETED',
                                  'PASS_CNN22K_CONTINUATION_EARLY_STOPPED', 'PASS_CNN22K_CONTINUATION_MAX_EPOCHS_COMPLETED')
            and terminal['training_completed'] is True and not terminal.get('smoke', False)
            and same_raw(terminal['selected_checkpoint_ref'], spec['checkpoint_ref']), 'COMPLETED_SELECTED_CHECKPOINT_REQUIRED')
    if spec.get('source_expected_status'):
        require(terminal['status'] == spec['source_expected_status'], 'SOURCE_TERMINAL_STATUS_DIFFERS')
    require(not binding.get('smoke', False) and binding['preprocess']['scale'] == 1.0
            and binding['preprocess']['shape_hw'] == [2048, 2048] and binding['world_size'] == 2
            and binding['engine']['model_grouping'] == 'padded32', 'NATIVE2048_SELECTED_BINDING_REQUIRED')
    require(terminal.get('binding_digest') == canonical_digest(binding)
            or same_raw(terminal.get('selected_binding_ref', {}), spec['binding_ref']), 'SELECTED_BINDING_NOT_ESTABLISHED')
    source_spec = read_bound(binding['spec_ref'])
    require(all(binding[key] == source_spec[key] for key in ('code_refs', 'cache_root', 'cache_completion_ref', 'split_ref')),
            'SOURCE_SPEC_AND_SELECTED_BINDING_DIFFER')
    source_package = Path(source_spec['package_root'])
    for name, ref in binding['code_refs'].items():
        require(Path(name).name == name and name.endswith('.py'), 'FLAT_SOURCE_CODE_REFS_REQUIRED')
        raw_pin(source_package / name, ref)
    for name in INFERENCE_MODULES:
        raw_pin(shared / name, binding['code_refs'][name])
    for name, ref in spec['code_refs'].items():
        require(Path(name).name == name and name.endswith('.py'), 'FLAT_PROBABILITY_CODE_REFS_REQUIRED')
        raw_pin(Path(__file__).resolve().parent / name, ref)
    require('readout_probability_22000.py' in spec['code_refs'], 'OWN_READOUT_CODE_MUST_BE_PINNED')
    split = split_ids(read_bound(binding['split_ref']))
    require(ids_sha(split['train']) == binding['train_ids_sha256']
            and ids_sha(split['validation']) == binding['validation_ids_sha256'], 'ORDERED_SPLIT_BINDING_DIFFERS')
    raw_pin(spec['checkpoint_ref']['path'], spec['checkpoint_ref'])
    cache = read_bound(binding['cache_completion_ref'])
    require(cache['status'] == 'CACHE22K_COMPLETE' and cache['total_rows'] == 22000
            and cache['counts'] == {'positive': 20000, 'negative': 2000}, 'COMPLETE_NATIVE22K_CACHE_REQUIRED')
    require(spec.get('batch_size_per_gpu', 14) == 14 and type(spec.get('batch_size_per_gpu', 14)) is int,
            'BOUND_B14_NATIVE_SCORE_READOUT_REQUIRED')
    for name, default, lower, upper in (('num_workers_per_rank', 8, 0, 16), ('main_threads', 16, 1, 64), ('worker_threads', 8, 1, 16)):
        require(type(spec.get(name, default)) is int and lower <= spec.get(name, default) <= upper, 'BOUNDED_READOUT_RESOURCES_REQUIRED')
    output = Path(spec['output_root']); protected = [shared, source_package, Path(binding['cache_root']),
                Path(spec['source_completion_ref']['path']).parent, Path(__file__).resolve().parent]
    require(output.is_absolute() and not any(output == path or output.is_relative_to(path) or path.is_relative_to(output)
                                             for path in protected), 'READOUT_OUTPUT_MUST_BE_SEPARATE_FROM_SOURCES')
    return spec, spec_ref, binding, split


def collate_readout(items):
    from data_030 import collate_batched_whole_roi
    batch = collate_batched_whole_roi(items)
    batch['latest_scores'] = [item['latest_numeric_scores'] for item in items]
    batch['readout_ancestry'] = []
    for item in items:
        metadata_ref = item['source_refs']['metadata']
        metadata = read_bound(metadata_ref)
        ancestry = ancestor_groups_from_metadata(metadata, item['sample_id'], item['image_class'])
        batch['readout_ancestry'].append((ancestry, metadata_ref))
    return batch


def worker_init(worker_id, *, threads):
    import torch
    torch.set_num_threads(threads)


def ancestry_overlap(train_rows, validation_rows):
    train = {group for row in train_rows for group in row['ancestor_groups']}
    val = {group for row in validation_rows for group in row['ancestor_groups']}
    physical_train = {group for row in train_rows for group in row['ancestor_physical_specimen_groups']}
    physical_val = {group for row in validation_rows for group in row['ancestor_physical_specimen_groups']}
    return {'split_scope': 'fixed_stratified_image_level_not_ancestor_disjoint',
            'train_ancestor_keys': len(train), 'validation_ancestor_keys': len(val),
            'shared_ancestor_keys': sorted(train & val), 'shared_ancestor_key_count': len(train & val),
            'known_shared_physical_specimen_groups': sorted(physical_train & physical_val),
            'unknown_physical_groups_not_inferred': True, 'physical_damage_generalization_claimed': False}


def run_readout(spec_path, expected_ref=None):
    spec, spec_ref, binding, split = load_contract(spec_path, expected_ref)
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from data_22000 import NativeCacheDataset
    from train_engine_030 import load_inference_model_030, canonical_digest
    rank, local_rank, world = (int(os.environ.get(key, '-1')) for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    require(world == 2 and rank in (0, 1) and local_rank in (0, 1), 'EXPLICIT_TWO_GPU_READOUT_REQUIRED')
    torch.cuda.set_device(local_rank); torch.set_num_threads(spec.get('main_threads', 16))
    dist.init_process_group('gloo', timeout=timedelta(hours=2))
    output = Path(spec['output_root']); started = time.monotonic()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'readout_started.json', {'status': 'NATIVE22K_DETACHED_SCORE_READOUT_STARTED', 'utc': utc(),
                   'spec_ref': spec_ref, 'selected_checkpoint_ref': spec['checkpoint_ref'],
                   'selected_binding_ref': spec['binding_ref'], 'inference_precision': INFERENCE_PRECISION, 'inference_execution': INFERENCE_EXECUTION,
                   'model_training': False, 'optimizer_created': False, 'probability_fit': False})
    dist.barrier()
    device = f'cuda:{local_rank}'
    model, loaded = load_inference_model_030(spec['checkpoint_ref']['path'], spec['checkpoint_ref'], binding, device)
    model = model.to(memory_format=torch.channels_last).eval()
    model.configure_execution_031(grouping=binding['engine']['model_grouping'])
    weights = model.factor_weights.detach().cpu().tolist()
    # Compare using the checkpoint's actual FP32 storage, preserving the canonical formula.
    import struct
    require(weights == [struct.unpack('f', struct.pack('f', w))[0] for w in WEIGHTS], 'CANONICAL_FACTOR_WEIGHTS_CHANGED')
    common = {'schema': READOUT_SCHEMA, 'selected_checkpoint_ref': spec['checkpoint_ref'],
              'selected_binding_ref': spec['binding_ref'], 'source_completion_ref': spec['source_completion_ref'],
              'split_ref': binding['split_ref'], 'transform_config': binding['preprocess'],
              'input_geometry': INPUT_GEOMETRY, 'inference_precision': INFERENCE_PRECISION, 'inference_execution': INFERENCE_EXECUTION,
              'fixed_factor_weights': dict(zip(FACTORS, WEIGHTS)), 'model_training': False,
              'optimizer_created': False, 'probability_fit': False, 'all_five_targets_observed': True,
              'score_scope': 'synthetic_candidate_membership_score_not_physical_damage_probability'}
    rank_refs = {}
    for name, ids in split.items():
        assigned = ids[rank::2]
        dataset = NativeCacheDataset(binding['cache_root'], assigned, completion_ref=binding['cache_completion_ref'])
        require(dataset.completion['status'] == 'CACHE22K_COMPLETE', 'COMPLETE_NATIVE22K_CACHE_REQUIRED')
        workers = spec.get('num_workers_per_rank', 8)
        options = {'num_workers': workers, 'pin_memory': True, 'batch_size': 14, 'shuffle': False,
                   'drop_last': False, 'collate_fn': collate_readout}
        if workers:
            options.update(persistent_workers=True, prefetch_factor=1, multiprocessing_context='spawn',
                           worker_init_fn=partial(worker_init, threads=spec.get('worker_threads', 8)))
        loader = DataLoader(dataset, **options); rows = []
        try:
            with torch.no_grad():
                for batch in loader:
                    image = batch['image'].to(device, memory_format=torch.channels_last, non_blocking=True)
                    valid = batch['feature_valid'].to(device, non_blocking=True)
                    require(tuple(image.shape[1:]) == (1, 2048, 2048), 'NATIVE2048_GRAYSCALE_INPUT_REQUIRED')
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        prediction = model(image, valid, return_masks=False, spatial_shapes=batch['spatial_shapes'])
                    require(set(prediction) == {'scores', 'score_sum'}, 'SCORE_ONLY_NO_MASK_OUTPUT_REQUIRED')
                    scores = prediction['scores'].detach().float().cpu().tolist()
                    sums = prediction['score_sum'].detach().float().cpu().reshape(-1).tolist()
                    require(len(scores) == len(sums) == len(batch['sample_ids']), 'BATCH_SCORE_COUNT_DIFFERS')
                    for i, sid in enumerate(batch['sample_ids']):
                        ancestry, metadata_ref = batch['readout_ancestry'][i]
                        rows.append(score_row(sid, int(batch['image_class'][i]), scores[i], sums[i],
                                              batch['latest_scores'][i], ancestry, metadata_ref))
                    del prediction, image, valid, batch
                    if len(rows) % 100 < 14:
                        print(json.dumps({'rank': rank, 'split': name, 'images': len(rows), 'assigned': len(assigned),
                                          'elapsed_seconds': time.monotonic() - started}), flush=True)
        finally:
            iterator = getattr(loader, '_iterator', None)
            if iterator is not None:
                iterator._shutdown_workers()
        require([row['sample_id'] for row in rows] == assigned, 'EXACT_ORDERED_RANK_READOUT_REQUIRED')
        path = output / f'{name}_rank_{rank}.json'
        rank_refs[name] = write_json(path, {**common, 'split': name, 'rank': rank,
            'ordered_ids_sha256': ids_sha(assigned), 'images': len(rows), 'rows': rows,
            'binding_digest': canonical_digest(binding)})
        dist.barrier()
    for ref in (spec_ref, spec['source_completion_ref'], spec['binding_ref'], spec['checkpoint_ref'],
                binding['split_ref'], binding['cache_completion_ref']):
        raw_pin(ref['path'], ref)
    dist.barrier()
    if rank == 0:
        documents = {}; all_rows = {}; all_rank_refs = {}
        for name, ids in split.items():
            parts = []
            for part in range(2):
                ref = raw_pin(output / f'{name}_rank_{part}.json'); doc = read_bound(ref)
                require(doc['split'] == name and doc['rank'] == part and doc['binding_digest'] == canonical_digest(binding)
                        and doc['selected_checkpoint_ref'] == spec['checkpoint_ref']
                        and doc['selected_binding_ref'] == spec['binding_ref']
                        and [row['sample_id'] for row in doc['rows']] == ids[part::2], 'RANK_READOUT_BINDING_DIFFERS')
                all_rank_refs[f'{name}_rank_{part}'] = ref; parts.append(doc['rows'])
            rows, counts = collect_split_rows(parts, ids, name); all_rows[name] = rows
            documents[name] = {**common, 'split': name, 'images': len(rows), 'class_counts': counts,
                               'ordered_ids_sha256': ids_sha(ids), 'coverage': {'exact_no_duplicates_no_drops': True}, 'rows': rows}
        overlap = ancestry_overlap(all_rows['train'], all_rows['validation'])
        refs = {}
        for name, doc in documents.items():
            doc['ancestry_overlap'] = overlap
            refs[name] = write_json(output / f'{name}_readout.json', doc)
        write_json(output / 'readout_completed.json', {'status': COMPLETE, 'readout_completed': True, 'utc': utc(),
            'train_images': 19800, 'validation_images': 2200,
            'class_counts': {'train': {'0': 1800, '1': 18000}, 'validation': {'0': 200, '1': 2000}},
            'coverage': {'exact_no_duplicates_no_drops': True, 'train_ordered_ids_sha256': ids_sha(split['train']),
                         'validation_ordered_ids_sha256': ids_sha(split['validation'])},
            'train_readout_ref': refs['train'], 'validation_readout_ref': refs['validation'], 'rank_refs': all_rank_refs,
            'selected_checkpoint_ref': spec['checkpoint_ref'], 'selected_binding_ref': spec['binding_ref'],
            'source_completion_ref': spec['source_completion_ref'], 'split_ref': binding['split_ref'],
            'transform_config': binding['preprocess'], 'input_geometry': INPUT_GEOMETRY,
            'inference_precision': INFERENCE_PRECISION, 'inference_execution': INFERENCE_EXECUTION, 'ancestry_overlap': overlap, 'model_training': False,
            'optimizer_created': False, 'probability_fit': False, 'elapsed_seconds': time.monotonic() - started})
    dist.barrier(); dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True); parser.add_argument('--sha256', required=True)
    parser.add_argument('--bytes', required=True, type=int)
    args = parser.parse_args()
    run_readout(args.spec, {'path': args.spec, 'sha256': args.sha256, 'bytes': args.bytes})


if __name__ == '__main__':
    main()
