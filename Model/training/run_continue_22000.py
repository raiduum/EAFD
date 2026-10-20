"""Strict epoch10 -> global epochs11..30 continuation with five-epoch patience.

The completed parent checkpoint restores model, AdamW, scheduler, scaler,
global counters, and both rank RNG streams using its exact original binding.
The original exhausted scheduler remains at its 2e-5 floor. New checkpoints
use a distinct provenance binding; no source artifact or cache is modified.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import timedelta
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist

import run_training_22000 as base
from data_22000 import (FACTORS, WEIGHTS, INPUT_SCALE, INPUT_HW, PREPROCESS_PINS,
                        NativeCacheDataset, parse_json, raw_pin, require)
from data_030 import DisjointGlobalBatchSampler
from pipeline_runtime_031 import CudaBatchPrefetcher031
from task_cnn_033 import TaskCNNConfig
from train_engine_030 import EngineConfig030, build_engine, canonical_digest

SCHEMA = 'eafd.cnn22k.native2048_continuation_spec.v1'
EARLY_SCHEMA = 'eafd.cnn22k.global_epoch_patience.v1'
POLICY = {'start_epoch': 11, 'max_epoch': 30, 'additional_epochs': 20,
          'patience': 5, 'lr_policy': 'preserve_parent_scheduler_floor_no_restart'}
FLOOR_LR = 2e-5
PARENT_UPDATES = 7080
PARENT_EPOCHS = 10
SAME_KEYS = ('cache_root', 'cache_completion_ref', 'split_ref', 'batch_size_per_gpu',
             'validation_batch_size_per_gpu', 'num_workers_per_rank', 'main_threads',
             'worker_threads', 'seed', 'model_config', 'engine_config', 'factor_weights',
             'input_geometry', 'split_scope', 'physical_original_donor_disjoint')


def bound_json(ref):
    actual, raw = raw_pin(ref['path'], ref, return_raw=True)
    return parse_json(raw), actual


def selection_key(metric):
    """Preserve parent exact lexicographic rule; equality never improves."""
    iou, mae = metric['macro_IoU'], metric['balanced_score_MAE']
    require(iou is None or type(iou) in (int,float) and math.isfinite(iou) and 0 <= iou <= 1,
            'FINITE_MACRO_IOU_OR_NULL_REQUIRED')
    require(type(mae) in (int,float) and math.isfinite(mae) and 0 <= mae <= 1,
            'FINITE_BALANCED_SCORE_MAE_REQUIRED')
    return (float(iou) if iou is not None else -1., -float(mae))


def validate_parent_terminal(terminal, checkpoint_ref):
    require(terminal.get('status') == 'PASS_CNN22K_ALL_TEN_EPOCHS_TRAINING_COMPLETED'
            and terminal.get('training_completed') is True and terminal.get('smoke') is False
            and terminal.get('requested_epochs') == terminal.get('completed_epochs') == 10,
            'COMPLETE_TEN_EPOCH_PARENT_REQUIRED')
    history = terminal['history']
    require(len(history) == 10 and [r['epoch'] for r in history] == list(range(1,11)),
            'EXACT_PARENT_HISTORY_REQUIRED')
    for row in history:
        metric = row['validation']
        require(row['train_images'] == 19800 and row['validation_images'] == 2200
                and row['epoch_sample_pass_completed'] is True
                and metric['status'] == 'PASS_COMPLETE_NATIVE22K_HELDOUT_EVALUATION'
                and metric['images'] == 2200 and metric['class_counts'] == {'0':200,'1':2000}
                and metric['outside_ROI_selection_pixels'] == 0
                and row['selection_key'] == list(selection_key(metric)),
                'PARENT_HISTORY_METRIC_OR_COVERAGE_DIFFERS')
        require(row['checkpoint_path'] == row['checkpoint_ref']['path'], 'PARENT_CHECKPOINT_ROW_PATH_DIFFERS')
    best = history[0]
    for row in history[1:]:
        if tuple(row['selection_key']) > tuple(best['selection_key']): best = row
    # The approved completed run selected epoch10. Never silently resume some
    # earlier "best" instead of the requested last optimizer/RNG boundary.
    require(terminal['selected_epoch'] == best['epoch'] == 10
            and terminal['selection_rule'] == base.SELECTION_RULE
            and terminal['selected_checkpoint_ref'] == terminal['training_final_checkpoint_ref']
            == history[-1]['checkpoint_ref'] == checkpoint_ref,
            'PARENT_FINAL_AND_SELECTED_EPOCH10_BINDING_REQUIRED')
    require(terminal['successful_updates'] == terminal['attempted_updates'] == PARENT_UPDATES
            and terminal['skipped_updates'] == 0
            and history[-1]['successful_updates'] == history[-1]['attempted_updates'] == PARENT_UPDATES
            and history[-1]['skipped_updates'] == 0, 'EXACT_PARENT_COUNTERS_REQUIRED')
    return copy.deepcopy(history)


def reconcile_parent_cursor(cursor, terminal, checkpoint_ref):
    """Only the last row's post-save checkpoint_ref may be absent in cursor.

    The parent publishes that raw reference after serializing its checkpoint;
    external completed history therefore has one intentional additional field.
    All remaining values, including earlier checkpoint refs, must be exact.
    """
    history = validate_parent_terminal(terminal, checkpoint_ref)
    require(cursor.get('phase') == 'epoch_completed' and cursor.get('completed_epochs') == 10
            and cursor.get('next_epoch') == 11 and cursor.get('smoke') is False
            and cursor.get('epoch_sample_pass_completed') is True,
            'EXACT_PARENT_BOUNDARY_CURSOR_REQUIRED')
    saved = copy.deepcopy(cursor['history'])
    require(len(saved) == len(history), 'PARENT_CURSOR_HISTORY_LENGTH_DIFFERS')
    if 'checkpoint_ref' not in saved[-1]: saved[-1]['checkpoint_ref'] = dict(checkpoint_ref)
    require(saved == history, 'PARENT_CURSOR_AND_DURABLE_HISTORY_DIFFER')
    expected_selected = {'epoch':10,'selection_key':history[-1]['selection_key'],
                         'checkpoint_path':checkpoint_ref['path']}
    require(cursor.get('selected') == expected_selected, 'PARENT_CURSOR_SELECTED_DIFFERS')
    return history


def initial_early_state(terminal):
    row = terminal['history'][-1]
    return {'schema': EARLY_SCHEMA, 'patience': 5, 'last_completed_epoch':10,
            'best': {'epoch':10,'selection_key':list(selection_key(row['validation'])),
                     'checkpoint_path':terminal['selected_checkpoint_ref']['path'],
                     'binding_origin':'parent'},
            'consecutive_no_improvement':0, 'improved_this_epoch':False,
            'should_stop':False, 'stop_reason':None}


def advance_early_state(state, epoch, metric, checkpoint_path):
    require(state['schema'] == EARLY_SCHEMA and state['patience'] == 5
            and state['should_stop'] is False
            and type(epoch) is int and epoch == state['last_completed_epoch'] + 1
            and 11 <= epoch <= 30, 'CONTIGUOUS_CONTINUATION_EPOCH_REQUIRED')
    new = copy.deepcopy(state)
    key = selection_key(metric)
    improved = key > tuple(state['best']['selection_key'])
    if improved:
        new['best'] = {'epoch':epoch,'selection_key':list(key),
                       'checkpoint_path':str(checkpoint_path),'binding_origin':'continuation'}
    new['consecutive_no_improvement'] = 0 if improved else state['consecutive_no_improvement'] + 1
    new['last_completed_epoch'] = epoch
    new['improved_this_epoch'] = improved
    new['should_stop'] = new['consecutive_no_improvement'] >= 5
    new['stop_reason'] = 'five_consecutive_completed_epochs_without_improvement' if new['should_stop'] else None
    return new


def load_bound_spec(path):
    spec_ref, raw = raw_pin(path, return_raw=True)
    spec = parse_json(raw)
    require(spec.get('schema') == SCHEMA and spec.get('max_epochs') == 30
            and spec.get('continuation_policy') == POLICY,
            'EXACT_ADDITIONAL20_PATIENCE5_CONTINUATION_REQUIRED')
    require(not any(key in spec for key in ('resume','checkpoint','warmstart')),
            'ONLY_EXACT_SOURCE_CHECKPOINT_REF_ALLOWED')
    package = Path(__file__).resolve().parent
    require(set(spec['code_refs']) == {p.name for p in package.glob('*.py')},
            'FULL_EXACT_CONTINUATION_CODE_BINDING_REQUIRED')
    for name, ref in spec['code_refs'].items():
        require(Path(name).name == name and name.endswith('.py'), 'FLAT_CODE_REF_REQUIRED')
        raw_pin(package/name, ref)
    source_spec, source_spec_ref = bound_json(spec['source_spec_ref'])
    source_binding, source_binding_ref = bound_json(spec['source_binding_ref'])
    terminal, source_completed_ref = bound_json(spec['source_completed_ref'])
    checkpoint_ref = raw_pin(spec['source_checkpoint_ref']['path'], spec['source_checkpoint_ref'])
    require(source_spec['schema'] == base.SCHEMA and source_spec['max_epochs'] == 10
            and all(spec[key] == source_spec[key] for key in SAME_KEYS),
            'PARENT_DATA_MODEL_LOSS_SCHEDULE_OR_SPLIT_CHANGED')
    require(spec['input_geometry'] == base.INPUT_GEOMETRY and INPUT_SCALE == 1.0
            and INPUT_HW == (2048,2048), 'NATIVE2048_INPUT_REQUIRED')
    require(spec['batch_size_per_gpu'] == spec['validation_batch_size_per_gpu'] == 14,
            'UNCHANGED_B14_BOTH_RANKS_REQUIRED')
    require(asdict(TaskCNNConfig(**spec['model_config'])) == asdict(TaskCNNConfig()),
            'APPROVED_MODEL_CONFIGURATION_CHANGED')
    require(asdict(EngineConfig030(**spec['engine_config'])) ==
            asdict(EngineConfig030(total_updates=7080,warmup_updates=126,
                                  channels_last=True,model_grouping='padded32')),
            'EXACT_EXHAUSTED_PARENT_SCHEDULER_AND_LOSS_REQUIRED')
    require(source_binding['schema'] == 'eafd.cnn22k.native2048_training_checkpoint_binding.v1'
            and source_binding['spec_ref'] == source_spec_ref
            and source_binding['cache_root'] == spec['cache_root']
            and source_binding['cache_completion_ref'] == spec['cache_completion_ref']
            and source_binding['split_ref'] == spec['split_ref']
            and source_binding['code_refs'] == source_spec['code_refs']
            and source_binding['engine'] == asdict(EngineConfig030(**spec['engine_config']))
            and source_binding['preprocess'] == {**base.INPUT_GEOMETRY,
                'transform_pins':{name:{'sha256':pin[0],'bytes':pin[1]} for name,pin in PREPROCESS_PINS.items()}}
            and source_binding['seed'] == spec['seed']
            and source_binding['world_size'] == 2 and source_binding['batch_size_per_gpu'] == 14
            and source_binding['selection_rule'] == base.SELECTION_RULE
            and source_binding['smoke'] is False, 'SOURCE_ORIGINAL_BINDING_DIFFERS')
    require(terminal['binding_digest'] == canonical_digest(source_binding), 'SOURCE_TERMINAL_BINDING_DIGEST_DIFFERS')
    history = validate_parent_terminal(terminal, checkpoint_ref)
    split_doc, split_ref = bound_json(spec['split_ref'])
    split = base.validate_split(split_doc)
    require(source_binding['split_counts'] == base.REQUIRED_COUNTS
            and source_binding['train_ids_sha256'] == base.ordered_ids_sha(split['train'])
            and source_binding['validation_ids_sha256'] == base.ordered_ids_sha(split['validation']),
            'SOURCE_EXACT_SPLIT_ORDER_CHANGED')
    for name, ref in source_spec['code_refs'].items():
        require(name in spec['code_refs'] and spec['code_refs'][name] == ref,
                'PARENT_PACKAGE_MODULE_CHANGED:'+name)
    require(set(spec['factor_weights']) == set(FACTORS)
            and [spec['factor_weights'][f] for f in FACTORS] == list(WEIGHTS), 'CANONICAL_WEIGHTS_CHANGED')
    parent = {'spec_ref':source_spec_ref,'binding':source_binding,'binding_ref':source_binding_ref,
              'completed':terminal,'completed_ref':source_completed_ref,'checkpoint_ref':checkpoint_ref,
              'history':history}
    return spec, spec_ref, split, split_ref, parent


def assert_restored_engine(engine):
    require(engine.successful_updates == engine.attempted_updates == 7080
            and engine.skipped_updates == 0 and engine.scheduler.last_epoch == 7080,
            'RESTORED_PARENT_COUNTERS_OR_SCHEDULER_CLOCK_DIFFER')
    require(all(math.isclose(group['lr'],FLOOR_LR,rel_tol=1e-12,abs_tol=1e-15)
                for group in engine.optimizer.param_groups), 'RESTORED_LR_MUST_BE_PARENT_FLOOR')


def run(spec_path):
    spec, spec_ref, split, split_ref, parent = load_bound_spec(spec_path)
    rank, local_rank = int(os.environ.get('RANK','-1')), int(os.environ.get('LOCAL_RANK','-1'))
    require(int(os.environ.get('WORLD_SIZE','0')) == 2 and rank in (0,1) and local_rank in (0,1),
            'EXPLICIT_TWO_GPU_TORCHRUN_REQUIRED')
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=60))
    output, loaders = Path(spec['output_root']), []
    try:
        base.configure_threads(spec['main_threads'])
        torch.manual_seed(spec['seed']);torch.cuda.manual_seed_all(spec['seed'])
        np.random.seed(spec['seed'] % 2**32);random.seed(spec['seed'])
        if rank == 0:
            require(not output.exists(), 'NEW_EXCLUSIVE_CONTINUATION_OUTPUT_REQUIRED')
            output.mkdir(parents=True)
            base.exclusive_json(output/'started.json',{'status':'CONTINUATION_STARTED','utc':base.utc(),
                'spec_ref':spec_ref,'source_checkpoint_ref':parent['checkpoint_ref'],'fresh_random_init':False})
        dist.barrier()
        train_data = NativeCacheDataset(spec['cache_root'],split['train'],completion_ref=spec['cache_completion_ref'])
        validation_data = NativeCacheDataset(spec['cache_root'],split['validation'],
            completion_ref=spec['cache_completion_ref'],include_native=True)
        require(train_data.completion['status'] == 'CACHE22K_COMPLETE'
                and train_data.completion_ref == parent['binding']['cache_completion_ref']
                and train_data.completion['index_ref'] == parent['binding']['cache_index_ref'],
                'EXACT_PARENT_CACHE_AUTHORITY_REQUIRED')
        train_sampler = DisjointGlobalBatchSampler(train_data,2,rank,14,shuffle=True,seed=spec['seed'])
        validation_sampler = DisjointGlobalBatchSampler(validation_data,2,rank,14,shuffle=False,seed=spec['seed'])
        engine = build_engine(TaskCNNConfig(**spec['model_config']),list(WEIGHTS),f'cuda:{local_rank}',
                              EngineConfig030(**spec['engine_config']))
        cursor = engine.load_checkpoint(parent['checkpoint_ref']['path'],parent['binding'],
                                        expected_ref=parent['checkpoint_ref'])
        history = reconcile_parent_cursor(cursor,parent['completed'],parent['checkpoint_ref'])
        assert_restored_engine(engine)
        restored_digest = base.model_digest(engine.module)
        restored_rows = base.gather({'rank':rank,'model_sha256':restored_digest,
            'successful_updates':engine.successful_updates,'attempted_updates':engine.attempted_updates,
            'skipped_updates':engine.skipped_updates,'scheduler_last_epoch':engine.scheduler.last_epoch,
            'learning_rates':[group['lr'] for group in engine.optimizer.param_groups]})
        require(len({r['model_sha256'] for r in restored_rows}) == 1, 'RESTORED_MODEL_RANKS_DIFFER')
        binding = {'schema':'eafd.cnn22k.native2048_continuation_checkpoint_binding.v1',
            'spec_ref':spec_ref,'parent_binding_ref':parent['binding_ref'],
            'parent_completed_ref':parent['completed_ref'],'parent_checkpoint_ref':parent['checkpoint_ref'],
            'parent_spec_ref':parent['spec_ref'],'parent_binding_digest':canonical_digest(parent['binding']),
            'continuation_policy':POLICY,'cache_root':spec['cache_root'],
            'cache_completion_ref':train_data.completion_ref,'cache_index_ref':train_data.completion['index_ref'],
            'split_ref':split_ref,'split_counts':base.REQUIRED_COUNTS,
            'train_ids_sha256':base.ordered_ids_sha(split['train']),
            'validation_ids_sha256':base.ordered_ids_sha(split['validation']),
            'code_refs':spec['code_refs'],'model':engine.module.architecture_metadata(),
            'engine':asdict(engine.config),'seed':spec['seed'],'max_epochs':30,'world_size':2,
            'batch_size_per_gpu':14,'preprocess':parent['binding']['preprocess'],
            'label_policy':parent['binding']['label_policy'],'selection_rule':base.SELECTION_RULE,
            'restored_model_sha256':restored_digest,'optimizer_scheduler_scaler_and_rank_RNG_restored':True,
            'scheduler_total_updates_remain':7080,'continuation_learning_rate':FLOOR_LR,
            'split_unit':'stratified_image','physical_original_donor_disjoint':False}
        early = initial_early_state(parent['completed'])
        if rank == 0:
            base.exclusive_json(output/'training_binding.json',binding)
            base.exclusive_json(output/'resume_restored.json',{'status':'PASS_STRICT_PARENT_STATE_RESTORED',
                'utc':base.utc(),'ranks':restored_rows,'source_checkpoint_ref':parent['checkpoint_ref'],
                'original_binding_ref':parent['binding_ref'],'cursor_latest_checkpoint_ref_reconciled':True,
                'early_stopping':early})
        train_loader = base.make_loader(train_data,train_sampler,spec,rank)
        validation_loader = base.make_loader(validation_data,validation_sampler,spec,rank,native=True)
        loaders.extend((train_loader,validation_loader))
        first_update_proved, started = False, time.monotonic()
        for epoch in range(11,31):
            train_sampler.set_epoch(epoch-1)
            seen, loss_sums = [], np.zeros(3,dtype=np.float64)
            update_start = engine.attempted_updates
            prefetch = CudaBatchPrefetcher031(train_loader,engine.device,enabled=True,channels_last=True)
            try:
                for step,batch in enumerate(prefetch,1):
                    ids = batch['sample_ids'];result = engine.run_update([batch]);seen.extend(ids)
                    require(all(math.isclose(group['lr'],FLOOR_LR,rel_tol=1e-12,abs_tol=1e-15)
                                for group in engine.optimizer.param_groups), 'CONTINUATION_LR_LEFT_PARENT_FLOOR')
                    if result['updated']:
                        loss_sums += [result['loss_components'][name] for name in ('score','mask','c_aux')]
                    else:
                        raw_components = result['loss_components']
                        result['loss_components'] = dict(zip(('score','mask','c_aux'),
                            [float(v) if math.isfinite(v) else None for v in raw_components]))
                        if rank == 0:
                            base.exclusive_json(output/'skipped_updates'/f'update_{engine.attempted_updates:07d}.json',
                                {'utc':base.utc(),'epoch':epoch,'result':result,'update_was_not_applied':True})
                    if result['updated'] and not first_update_proved:
                        after = base.model_digest(engine.module)
                        rows = base.gather({'rank':rank,'before_model_sha256':restored_digest,
                            'after_model_sha256':after,'finite':result.get('finite_parameter_consensus') is True,
                            'changed':after != restored_digest,'actual_update':result})
                        require(all(r['finite'] and r['changed'] and r['actual_update']['updated']
                                    and r['actual_update']['successful_updates'] > 7080 for r in rows)
                                and len({r['after_model_sha256'] for r in rows}) == 1,
                                'FIRST_CONTINUATION_UPDATE_NOT_FINITE_CHANGED_EQUAL')
                        if rank == 0:
                            base.exclusive_json(output/'first_optimizer_update.json',
                                {'status':'PASS_ACTUAL_CONTINUATION_UPDATE_FINITE_CHANGED_EQUAL_RANKS',
                                 'utc':base.utc(),'ranks':rows,'binding_digest':canonical_digest(binding)})
                        first_update_proved = True
                    if step == 1 or step % 20 == 0 or step == len(train_sampler):
                        base.latest_json(output/f'progress_rank_{rank}.json',{'status':'CONTINUATION_RUNNING',
                            'utc':base.utc(),'rank':rank,'epoch':epoch,'completed_epochs':len(history),
                            'additional_completed_epochs':len(history)-10,'epoch_batches_completed':step,
                            'epoch_batches_total':len(train_sampler),'epoch_images_rank':len(seen),
                            'successful_updates':engine.successful_updates,'attempted_updates':engine.attempted_updates,
                            'skipped_updates':engine.skipped_updates,'early_stopping':early,
                            'elapsed_seconds':time.monotonic()-started,'last_update':result})
                    del batch
            finally:
                prefetch.close()
            coverage = base.gather({'rank':rank,'ids':seen,'ordered_sha256':base.ordered_ids_sha(seen)})
            flat = [sid for r in coverage for sid in r['ids']]
            require(len(flat) == len(set(flat)) == 19800 and set(flat) == set(split['train']),
                    'CONTINUATION_TRAINING_EPOCH_IDS_NOT_EXACT_FULL_COVERAGE')
            require(engine.attempted_updates-update_start == len(train_sampler) == 708,
                    'CONTINUATION_EPOCH_ATTEMPTS_DIFFER')
            metric = base.validate_epoch(engine,validation_loader,split['validation'])
            checkpoint = output/'checkpoints'/f'epoch_{epoch:04d}.pt'
            early = advance_early_state(early,epoch,metric,checkpoint)
            row = {'epoch':epoch,'train_images':19800,'validation_images':metric['images'],
                'train_class_counts':{'0':sum(sid.startswith('negative_') for sid in flat),
                                      '1':sum(sid.startswith('positive_') for sid in flat)},
                'train_rank_images':[len(r['ids']) for r in coverage],
                'train_rank_ordered_ID_SHA256':[r['ordered_sha256'] for r in coverage],
                'epoch_attempted_updates':engine.attempted_updates-update_start,
                'epoch_loss_component_sums':dict(zip(('score','mask','c_aux'),loss_sums.tolist())),
                'successful_updates':engine.successful_updates,'attempted_updates':engine.attempted_updates,
                'skipped_updates':engine.skipped_updates,'validation':metric,'selection_key':list(selection_key(metric)),
                'checkpoint_path':str(checkpoint),'epoch_sample_pass_completed':True,
                'early_stopping':copy.deepcopy(early),'learning_rate':FLOOR_LR}
            history.append(row)
            cursor = {'phase':'epoch_completed','completed_epochs':epoch,'next_epoch':epoch+1,
                'history':history,'selected':early['best'],'smoke':False,'epoch_sample_pass_completed':True,
                'early_stopping':early,'source_checkpoint_ref':parent['checkpoint_ref']}
            # Always persist the completed epoch, including the fifth failure,
            # before taking the authorized early-stop branch.
            engine.save_checkpoint(checkpoint,cursor,binding)
            refs = [raw_pin(checkpoint) if rank == 0 else None]
            dist.broadcast_object_list(refs,src=0);row['checkpoint_ref'] = refs[0]
            if rank == 0:
                base.exclusive_json(output/f'validation_epoch_{epoch:04d}.json',
                    {'status':'PASS_COMPLETE_CNN22K_CONTINUATION_EPOCH_VALIDATION','utc':base.utc(),
                     **row,'binding_digest':canonical_digest(binding)})
                base.exclusive_json(output/f'early_stopping_epoch_{epoch:04d}.json',
                    {'utc':base.utc(),**early,'completed_checkpoint_ref':refs[0]})
                base.latest_json(output/'latest_checkpoint.json',refs[0])
            dist.barrier()
            if early['should_stop']: break
        require(first_update_proved, 'NO_SUCCESSFUL_CONTINUATION_UPDATE_PROVED')
        if rank == 0:
            completed = early['last_completed_epoch']
            require([r['epoch'] for r in history] == list(range(1,completed+1))
                    and all(r['train_images'] == 19800 and r['validation_images'] == 2200 for r in history),
                    'EXACT_GLOBAL_CONTINUATION_HISTORY_REQUIRED')
            require(completed == 30 or early['should_stop'] is True, 'EARLY_EXIT_WITHOUT_PATIENCE_REQUIRED')
            best_ref = raw_pin(early['best']['checkpoint_path'])
            selected_binding_ref = parent['binding_ref'] if early['best']['binding_origin'] == 'parent' else raw_pin(output/'training_binding.json')
            terminal = {'status':'PASS_CNN22K_CONTINUATION_EARLY_STOPPED' if early['should_stop']
                        else 'PASS_CNN22K_CONTINUATION_MAX_EPOCHS_COMPLETED',
                'utc':base.utc(),'training_completed':True,'smoke':False,'requested_additional_epochs':20,
                'max_global_epochs':30,'completed_epochs':completed,'additional_completed_epochs':completed-10,
                'history':history,'early_stopping':early,'stopped_early':early['should_stop'],
                'training_final_checkpoint_ref':raw_pin(history[-1]['checkpoint_path']),
                'selected_checkpoint_ref':best_ref,'selected_checkpoint_binding_ref':selected_binding_ref,
                'selected_binding_ref':selected_binding_ref,
                'selected_epoch':early['best']['epoch'],'selection_rule':base.SELECTION_RULE,
                'successful_updates':engine.successful_updates,'attempted_updates':engine.attempted_updates,
                'skipped_updates':engine.skipped_updates,'binding_digest':canonical_digest(binding),
                'source_checkpoint_ref':parent['checkpoint_ref'],'source_binding_ref':parent['binding_ref'],
                'learning_rate_policy':POLICY['lr_policy'],'learning_rate':FLOOR_LR,
                'elapsed_seconds':time.monotonic()-started,'probability_fit':'not_requested',
                'native_PNG_export':'separate_selected_checkpoint_export_phase'}
            for ref in (parent['spec_ref'],parent['binding_ref'],parent['completed_ref'],parent['checkpoint_ref']):
                raw_pin(ref['path'],ref)
            base.exclusive_json(output/'training_completed.json',terminal)
        dist.barrier()
    finally:
        for loader in loaders:
            iterator = getattr(loader,'_iterator',None)
            if iterator is not None: iterator._shutdown_workers()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec',required=True)
    args = parser.parse_args()
    run(args.spec)


if __name__ == '__main__':
    main()
