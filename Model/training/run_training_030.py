"""Fresh grayscale CNN030 training; finalize is an explicitly separate stage.

No transformer warmstart, implicit early stopping, probability fit or PNG export
inside train. Production CLI requires actual two-GPU CUDA DDP, full bound90k/10k,
raw-bound code/spec/data and the dedicated aggregate CPU90%/RAM450GB cgroup.
CPU tests call pure/core functions; they cannot bypass these production gates.
"""
import argparse
from dataclasses import asdict
from datetime import timedelta
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

# This stdlib-only boundary runs before NumPy, torch, or package imports. The
# launcher owns environment setup; setting this key after torch import is forbidden.
EXECUTION_ENVIRONMENT_KEY031 = 'TORCH_CUDNN_V8_API_DISABLED'
EXECUTION_ENVIRONMENT_PROOF_SCHEMA031 = 'pre_torch_import_execution_environment_031_v1'
_PRETORCH_ENVIRONMENT031 = {EXECUTION_ENVIRONMENT_KEY031: os.environ[EXECUTION_ENVIRONMENT_KEY031]
    for _ in (0,) if EXECUTION_ENVIRONMENT_KEY031 in os.environ}
_PRETORCH_TORCH_PRESENT031 = 'torch' in sys.modules


def canonical_execution_environment031(value):
    if type(value) is not dict or value not in ({}, {EXECUTION_ENVIRONMENT_KEY031: '1'}):
        raise ValueError('EXACT_EXECUTION_ENVIRONMENT_WHITELIST_REQUIRED')
    return dict(value)


def _verify_pre_torch_environment031(requested):
    requested = canonical_execution_environment031(requested)
    current = {EXECUTION_ENVIRONMENT_KEY031: os.environ[EXECUTION_ENVIRONMENT_KEY031]
        for _ in (0,) if EXECUTION_ENVIRONMENT_KEY031 in os.environ}
    if _PRETORCH_TORCH_PRESENT031:
        raise ValueError('TORCH_ALREADY_IMPORTED_BEFORE_RUNNER_ENVIRONMENT_BOUNDARY')
    if requested != _PRETORCH_ENVIRONMENT031 or requested != current:
        raise ValueError('EXECUTION_ENVIRONMENT_MUST_MATCH_BEFORE_TORCH_IMPORT_AND_NOW')
    return dict(schema=EXECUTION_ENVIRONMENT_PROOF_SCHEMA031, requested=requested,
        before_torch_import=dict(_PRETORCH_ENVIRONMENT031), effective=current,
        torch_already_imported=False, verified_before_torch_import=True)


def _preimport_cli_environment031():
    if __name__ != '__main__' or any(a in ('--help', '-h') for a in sys.argv[1:]):
        return None, None
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--spec', required=True)
    args, _ = parser.parse_known_args()
    path = Path(args.spec).resolve()
    blob = path.read_bytes()
    spec = json.loads(blob)
    if 'execution_environment' not in spec:
        raise ValueError('EXPLICIT_EXECUTION_ENVIRONMENT_REQUIRED')
    requested = canonical_execution_environment031(spec['execution_environment'])
    _verify_pre_torch_environment031(requested)
    return requested, dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))


_PRETORCH_REQUESTED031, _PRETORCH_SPEC_REF031 = _preimport_cli_environment031()


def verify_execution_environment031(spec, expected_spec_ref=None):
    if 'execution_environment' not in spec:
        raise ValueError('EXPLICIT_EXECUTION_ENVIRONMENT_REQUIRED')
    proof = _verify_pre_torch_environment031(spec['execution_environment'])
    if _PRETORCH_SPEC_REF031 is None or _PRETORCH_REQUESTED031 != proof['requested']:
        raise ValueError('PRODUCTION_REQUIRES_SPEC_VERIFIED_AT_CLI_PRE_TORCH_BOUNDARY')
    if expected_spec_ref is not None and expected_spec_ref != _PRETORCH_SPEC_REF031:
        raise ValueError('SPEC_CHANGED_SINCE_PRE_TORCH_ENVIRONMENT_VERIFICATION')
    proof['preimport_spec_ref'] = dict(_PRETORCH_SPEC_REF031)
    return proof


import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

from runtime_024 import publish, utc, canonical_sha
from data_030 import (raw_pin, read_pinned_json, load_bound_data, WholeROIDataset,
    CANONICAL_WEIGHTS, collate_batched_whole_roi, require)
from train_engine_030 import EngineConfig030, build_engine, validate_counters
from shape_plan_031 import PlannedBatchSampler031
from exact_geometry_plan_034 import load_exact_geometry_table, build_epoch_plan, assert_plan_cursor, PLAN_SCHEMA
from pipeline_runtime_031 import CudaBatchPrefetcher031, ReusableDataLoader031
from cpu_runtime_027 import (CPURuntimeConfig027, configure_main_runtime,
    cpu_runtime_snapshot, dataloader_kwargs, bootstrap_spawn_import_paths, make_worker_init_fn)

SPEC_SCHEMA='task_cnn_exact_geometry_training_spec_034_v1'
CURSOR_SCHEMA='task_cnn_exact_foreground_plan_cursor_034_v1'
SELECTION_RULE='maximize_native_macro_iou_then_minimize_balanced_score_mae_exact_tie'
TRANSFORM_VERSION='whole_gray_roi_float_LANCZOS_positive_coverage_guard_032_v1'


def read_bound(ref):
    return read_pinned_json(ref)[0]


def rank0_work(fn):
    distributed=dist.is_initialized();rank=dist.get_rank() if distributed else 0
    envelope=[None]
    if rank==0:
        try: envelope[0]=dict(ok=True,value=fn())
        except Exception as exc: envelope[0]=dict(ok=False,error=type(exc).__name__+': '+str(exc))
    if distributed: dist.broadcast_object_list(envelope,src=0)
    if not envelope[0]['ok']: raise RuntimeError('RANK0_STAGE_FAILED:'+envelope[0]['error'])
    return envelope[0]['value']


def gather(value):
    if not dist.is_initialized():return [value]
    result=[None]*dist.get_world_size();dist.all_gather_object(result,value);return result


def parameter_digest(module):
    h=hashlib.sha256()
    for key,value in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ExactEpochBatchSampler030(Sampler):
    """Immutable deterministic global order, disjoint strided shards, real tail.

    next_batch skips the already-consumed prefix, including skipped optimizer
    attempts; it never replays samples because the scheduler did not advance.
    Full production N=90000, world2, B4 has no tail/padding/dropped samples.
    """
    def __init__(self,size,world,rank,batch_size,seed,epoch,*,next_batch=0):
        for value in (size,world,batch_size,epoch):require(type(value) is int and value>0,'POSITIVE_SAMPLER_INTEGERS_REQUIRED')
        require(type(seed) is int and type(rank) is int and 0<=rank<world,'VALID_SEED_RANK_REQUIRED')
        require(size%world==0,'EXACT_EQUAL_DISJOINT_SHARDS_REQUIRED')
        self.size,self.world,self.rank,self.batch_size,self.seed,self.epoch=size,world,rank,batch_size,seed,epoch
        require(type(next_batch) is int and 0<=next_batch<=self.total_batches,'EXACT_BATCH_CURSOR_REQUIRED')
        self.next_batch=next_batch
        order=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        self._indices=tuple(order[self.rank::self.world])
        self._batches=tuple(tuple(self._indices[i:i+self.batch_size]) for i in range(0,len(self._indices),self.batch_size))
    @property
    def total_batches(self):return math.ceil((self.size//self.world)/self.batch_size)
    def indices(self):
        return list(self._indices)
    def all_batches(self):
        return self._batches
    def __iter__(self):return (list(batch) for batch in self._batches[self.next_batch:])
    def __len__(self):return self.total_batches-self.next_batch
    def order_digest(self):return canonical_sha(dict(size=self.size,world=self.world,batch=self.batch_size,seed=self.seed,epoch=self.epoch,indices=self.indices()))


def new_cursor():
    return dict(schema=CURSOR_SCHEMA,epoch=1,completed_epochs=0,next_batch=0,phase='train',
        consumed_images_per_rank_in_epoch=0,history=[],best_epoch=None,best_key=None,best_checkpoint_path=None,
        last_completed_checkpoint_path=None,epoch_loss_sums=[0.,0.,0.],epoch_successful_updates=0,
        epoch_attempted_updates=0,epoch_skipped_updates=0,epoch_plan_ref=None,epoch_plan_sha256=None)


def validate_cursor(cursor,engine,size,world,batch_size,max_epochs):
    require(cursor.get('schema')==CURSOR_SCHEMA,'CNN030_CURSOR_SCHEMA_REQUIRED')
    require(type(cursor['completed_epochs']) is int and 0<=cursor['completed_epochs']<=max_epochs
        and cursor['epoch']==cursor['completed_epochs']+1,'CONTIGUOUS_EPOCH_CURSOR_REQUIRED')
    require(cursor['phase'] in ('train','validation_pending') and isinstance(cursor['history'],list)
        and [r['epoch'] for r in cursor['history']]==list(range(1,cursor['completed_epochs']+1)),'CONTIGUOUS_HISTORY_REQUIRED')
    total=math.ceil((size//world)/batch_size)
    require(world==2,'EXACT_TWO_RANK_SHAPE_PLAN_REQUIRED')
    require((cursor.get('epoch_plan_ref') is None)==(cursor.get('epoch_plan_sha256') is None),'PLAN_REF_DIGEST_PAIR_REQUIRED')
    require(cursor['next_batch']==0 or cursor.get('epoch_plan_ref') is not None,'NONZERO_CURSOR_REQUIRES_FROZEN_PLAN')
    require(type(cursor['next_batch']) is int and 0<=cursor['next_batch']<=total,'VALID_NEXT_BATCH_REQUIRED')
    require(cursor['consumed_images_per_rank_in_epoch']==min(cursor['next_batch']*batch_size,size//world),'SAMPLE_CURSOR_DRIFT')
    require(cursor['phase']!='validation_pending' or cursor['next_batch']==total,'VALIDATION_REQUIRES_FULL_SAMPLE_PASS')
    require(cursor['epoch_attempted_updates']==cursor['next_batch']
        and cursor['epoch_attempted_updates']==cursor['epoch_successful_updates']+cursor['epoch_skipped_updates'],'EPOCH_UPDATE_ARITHMETIC_DRIFT')
    require(len(cursor['epoch_loss_sums'])==3 and all(math.isfinite(v) and v>=0 for v in cursor['epoch_loss_sums']),'FINITE_STORED_LOSS_SUMS_REQUIRED')
    validate_counters(engine)
    require(engine.attempted_updates==cursor['completed_epochs']*total+cursor['next_batch'],'GLOBAL_CURSOR_ATTEMPT_COUNTER_DRIFT')
    require(engine.scheduler.last_epoch==engine.successful_updates,'SUCCESSFUL_UPDATE_SCHEDULER_CLOCK_REQUIRED')
    if cursor['completed_epochs']==max_epochs:
        require(cursor['next_batch']==0 and cursor['best_checkpoint_path'] and cursor['last_completed_checkpoint_path'],'TERMINAL_CHECKPOINT_LINEAGE_REQUIRED')
    return cursor


def selection_key(metric):
    values=(metric['macro_iou'],metric['balanced_score_mae'])
    require(all(type(v) in (int,float) and math.isfinite(v) for v in values)
        and 0<=values[0]<=1 and values[1]>=0,'FINITE_SELECTION_METRICS_REQUIRED')
    return [float(values[0]),-float(values[1])]


def is_better(metric,best_key):
    return best_key is None or tuple(selection_key(metric))>tuple(best_key)


def advance_cursor(cursor,status,local_count):
    require(status['attempted_updates']==status['successful_updates']+status['skipped_updates'],'UPDATE_COUNTER_ARITHMETIC_DRIFT')
    require(type(status['updated']) is bool and type(local_count) is int and local_count>0,'ACTUAL_UPDATE_AND_IMAGE_COUNT_REQUIRED')
    cursor['next_batch']+=1;cursor['consumed_images_per_rank_in_epoch']+=local_count
    cursor['epoch_attempted_updates']+=1
    if status['updated']:
        cursor['epoch_successful_updates']+=1
        for i,key in enumerate(('score','mask','c_aux')):cursor['epoch_loss_sums'][i]+=status['loss_components'][key]
    else:cursor['epoch_skipped_updates']+=1


def worker_config(spec):
    return CPURuntimeConfig027(workers_per_rank=spec['workers'],worker_intraop_threads=spec['worker_cpu_threads'],
        main_intraop_threads=spec['cpu_threads'],batch_size_per_rank=spec['batch_size_per_gpu'],
        accumulation_steps=spec['accumulation_steps'],prefetch_factor=spec['prefetch_factor'])


def evaluation_kwargs(spec,output,rank,name):
    folder=output/'cpu_runtime'/('rank_%d'%rank)/name;folder.mkdir(parents=True,exist_ok=False)
    return dict(workers=spec['workers'],worker_init_fn=make_worker_init_fn(worker_config(spec),report_directory=folder),
        loader_multiprocessing_context=spec['loader_multiprocessing_context'])


def dataset_for(bundle,spec,split,*,native=False):
    cfg=spec['transform_config']
    require(getattr(bundle,'exact_geometry_table_034',None) is not None,'FULL_BOUND_EXACT_GEOMETRY_TABLE_REQUIRED')
    return WholeROIDataset(bundle,split,scale=cfg['scale'],storage_dtype=cfg['storage_dtype'],include_native=native,
        maximum_side=cfg['maximum_side'],maximum_pixels=cfg['maximum_pixels'],exact_geometry_table=bundle.exact_geometry_table_034)


def check_full_population(bundle):
    require(bundle.selection is None and bundle.identity_contract['split_counts']=={'train':90000,'validation':10000},'EXACT_FULL90K10K_WITHOUT_SELECTION_REQUIRED')
    for split,expected in [('train',{0:4500,1:85500}),('validation',{0:500,1:9500})]:
        actual={c:sum(r['split']==split and r['image_class']==c for r in bundle.records) for c in (0,1)}
        require(actual==expected,'FULL_POPULATION_CLASS_COUNTS_DIFFER:'+split)


def binding_for(spec,bundle,engine):
    resources={k:v for k,v in spec['resource_policy'].items() if k!='required_unit_name'}
    return dict(schema='task_cnn034_exact_geometry_data_model_training_binding_v1',model=engine.module.architecture_metadata(),
        engine=asdict(engine.config),data=bundle.contract,record_identity=bundle.identity_contract,
        transform_config=spec['transform_config'],transform_ref=spec['transform_ref'],code_refs=spec['code_refs'],
        seed=spec['seed'],max_epochs=spec['max_epochs'],selection_rule=SELECTION_RULE,
        execution_environment=canonical_execution_environment031(spec['execution_environment']),
        batch_size_per_gpu=spec['batch_size_per_gpu'],accumulation_steps=1,workers=spec['workers'],
        worker_cpu_threads=spec['worker_cpu_threads'],cpu_threads=spec['cpu_threads'],prefetch_factor=spec['prefetch_factor'],
        pin_memory=spec['pin_memory'],loader_multiprocessing_context='spawn',resource_policy=resources,
        pipeline_config=pipeline_config031(spec),model_execution=engine.module.execution_metadata_031() if hasattr(engine.module,'execution_metadata_031') else None,
        exact_geometry_binding=spec['exact_geometry_binding'],exact_geometry_plan_schema=PLAN_SCHEMA,
        fresh_initialization='random_only_no_transformer_or_CNN_warmstart',tiles=0)



def pipeline_config031(spec):
    defaults=dict(cuda_prefetch=True,persistent_workers=True,shape_window_batches=16,shared_worker_metadata=True)
    value=dict(defaults,**spec.get('pipeline',{}))
    require(set(value)==set(defaults),'EXACT_PIPELINE031_KEYS_REQUIRED')
    require(all(type(value[k]) is bool for k in ('cuda_prefetch','persistent_workers','shared_worker_metadata')),'EXPLICIT_PIPELINE031_BOOL_FLAGS')
    require(value['persistent_workers'] is True and value['shared_worker_metadata'] is True,'031_PERSISTENT_SHARED_METADATA_REQUIRED')
    require(type(value['shape_window_batches']) is int and 1<=value['shape_window_batches']<=64,'BOUNDED_SHAPE_WINDOW_REQUIRED')
    return value


def epoch_plan031(dataset,spec,cursor,output):
    """Publish a new plan or verify the exact old plan; never reinterpret a cursor."""
    cfg=pipeline_config031(spec)
    def work():
        expected=build_epoch_plan(dataset.records,2,spec['batch_size_per_gpu'],spec['seed'],cursor['epoch'],
            window_batches=cfg['shape_window_batches'],scale=spec['transform_config']['scale'],geometry_table=dataset.exact_geometry_table_034)
        if cursor.get('epoch_plan_ref') is not None:
            actual=read_bound(cursor['epoch_plan_ref'])
            require(actual==expected and actual['plan_sha256']==cursor['epoch_plan_sha256'],'RESUME_PLAN_OR_SOURCE_ORDER_DRIFT')
            return cursor['epoch_plan_ref']
        require(cursor['next_batch']==0,'NEW_PLAN_CANNOT_REINTERPRET_NONZERO_CURSOR')
        return publish(output/('epoch_%04d_exact_shape_plan_034.json'%cursor['epoch']),expected)
    reference=rank0_work(work);plan=read_bound(reference)
    PlannedBatchSampler031(plan,0,expected_plan_sha256=plan['plan_sha256'])
    require(plan['record_count']==len(dataset) and plan['epoch']==cursor['epoch'],'BOUND_PLAN_EPOCH_RECORD_COUNT_DRIFT')
    cursor['epoch_plan_ref']=reference;cursor['epoch_plan_sha256']=plan['plan_sha256']
    return plan

def verify_spec(spec,stage):
    require(spec.get('schema')==SPEC_SCHEMA and stage in ('train','finalize'),'EXPLICIT_CNN030_SPEC_AND_STAGE_REQUIRED')
    require(spec.get('training_authorization_ref') is not None,'TEMPLATE_ONLY_UNTIL_EXPLICIT_TRAINING_AUTHORIZATION')
    require(type(spec['max_epochs']) is int and spec['max_epochs']>0 and type(spec['seed']) is int and 0<=spec['seed']<2**32,'EXPLICIT_POSITIVE_EPOCHS_AND_INTEGER_SEED_REQUIRED')
    require(type(spec['batch_size_per_gpu']) is int and spec['batch_size_per_gpu'] in (4,8) and spec['accumulation_steps']==1,'REAL_BOUND_B4_OR_B8_ACCUMULATION1_REQUIRED')
    verify_execution_environment031(spec)
    worker_config(spec)
    require(pipeline_config031(spec)['shape_window_batches']==16,'EXACT_GEOMETRY_PLAN_REQUIRES_WINDOW16')
    require(isinstance(spec.get('exact_geometry_binding'),dict) and set(spec['exact_geometry_binding'])=={'completion_ref','geometry_rows_ref'},'ACTUAL_FULL_GEOMETRY_RAW_BINDING_REQUIRED')
    require(any(Path(ref['path']).name=='exact_geometry_plan_034.py' for ref in spec['code_refs']),'EXACT_GEOMETRY_MODULE_MUST_BE_RAW_BOUND')
    require(spec['loader_multiprocessing_context']=='spawn' and spec['pin_memory'] is True and spec['prefetch_factor'] in (1,2),'BOUND_SPAWN_PINNED_PREFETCH_REQUIRED')
    cfg=spec['transform_config'];require(cfg['transform_version']==TRANSFORM_VERSION and cfg['storage_dtype']=='float32'
        and cfg.get('inference_precision')==spec['engine']['precision'],'EXACT_GRAY_TRANSFORM_AND_INFERENCE_PRECISION_REQUIRED')
    require(type(cfg['scale']) in (int,float) and math.isfinite(cfg['scale']) and cfg['scale']>=1,'EXPLICIT_WHOLE_ROI_SCALE_REQUIRED')
    require(spec['engine']['total_updates']==spec['max_epochs']*math.ceil(45000/spec['batch_size_per_gpu']),'SCHEDULE_MUST_COVER_ALL_REQUESTED_BATCH4_OR8_UPDATES')
    output=Path(spec['output_root']);require(output.is_absolute() and output.resolve()==output and not output.is_symlink(),'CANONICAL_NEW_OUTPUT_ROOT_REQUIRED')
    forbidden=('migration_source','prepared_resume_ref','source_checkpoint_ref')
    require(not any(k in spec for k in forbidden),'NO_028_TRANSFORMER_OR_MIGRATION_INITIALIZATION_ALLOWED')
    paths=set()
    for ref in spec['code_refs']+spec['frozen_code_refs']:
        raw_pin(ref['path'],ref)
    for ref in spec['code_refs']:
        require(ref['path'] not in paths,'UNIQUE_CODE_RAW_REFS_REQUIRED');paths.add(ref['path'])
    require({str(p.resolve()) for p in Path(__file__).resolve().parent.glob('*.py')}<=paths,'ALL_OWN_PACKAGE_MODULES_MUST_BE_RAW_BOUND')
    raw_pin(spec['transform_ref']['path'],spec['transform_ref'])
    require(spec['transform_ref'] in spec['code_refs'] and Path(spec['transform_ref']['path']).name=='gray_roi_030.py','BOUND_GRAY030_TRANSFORM_CODE_REQUIRED')
    auth=spec.get('training_authorization_ref');require(auth is not None,'TEMPLATE_ONLY_UNTIL_EXPLICIT_TRAINING_AUTHORIZATION')
    authority=read_bound(auth)
    require(authority.get('training_authorized') is True and authority.get('architecture_schema')=='task_cnn_033_v1'
        and type(authority.get('max_epochs')) is int and authority.get('max_epochs')==spec['max_epochs'],'ACTUAL_CNN030_EPOCH_AUTHORIZATION_REQUIRED')
    return spec


def verify_resources(spec):
    ref=spec['resource_verifier_ref'];require(ref in spec['code_refs'] and Path(ref['path']).name=='own_cgroup_resource_030.py','PINNED_OWN_RESOURCE_VERIFIER_REQUIRED')
    raw_pin(ref['path'],ref)
    m=importlib.util.spec_from_file_location('bound_own_resource030',ref['path']);module=importlib.util.module_from_spec(m);m.loader.exec_module(module)
    return module.OwnCgroup030(spec['resource_policy'])


def stop_at_boundary(engine,spec,cursor,binding,output,phase):
    flag=torch.tensor(int((Path(spec['output_root'])/'USER_STOP').exists()),device=engine.device)
    if engine.distributed:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
    if not bool(flag.item()):return False
    path=output/('stopped_epoch_%04d_batch_%06d_attempt_%09d_%s.pt'%(cursor['epoch'],cursor['next_batch'],engine.attempted_updates,phase))
    engine.save_checkpoint(path,cursor,binding)
    rank0_work(lambda:publish(output/'stopped.json',dict(status='USER_STOPPED_AT_SAFE_UPDATE_BOUNDARY',utc=utc(),cursor=cursor,
        checkpoint_ref=raw_pin(path),successful_updates=engine.successful_updates,attempted_updates=engine.attempted_updates,
        skipped_updates=engine.skipped_updates,marker_preserved=True,probability_fit_performed=False,PNG_export_performed=False)))
    return True


def train(engine,spec,bundle,binding,output,*,cursor=None,evaluator=None,
          _dataset_factory=dataset_for,_loader_factory=None,_evaluation_kwargs=evaluation_kwargs):
    """Core loop also used by isolated CPU fixtures; no production gate bypass CLI."""
    if evaluator is None:
        from evaluate_030 import evaluate as evaluator
    rank,world=engine.rank,engine.world_size;size=sum(r['split']=='train' for r in bundle.records)
    cursor=new_cursor() if cursor is None else cursor
    validate_cursor(cursor,engine,size,world,spec['batch_size_per_gpu'],spec['max_epochs'])
    first_recorded=False
    initial_state=parameter_digest(engine.module)
    initial_digests=gather(initial_state)
    require(len(set(initial_digests))==1,'INITIAL_TWO_RANK_PARAMETERS_DISAGREE')
    rank0_work(lambda:publish(output/'initial_model_state_030.json',dict(status='PASS_BOUND_FRESH_OR_EXACT_CNN030_STATE',
        parameter_digests=initial_digests,successful_updates=engine.successful_updates,
        attempted_updates=engine.attempted_updates,skipped_updates=engine.skipped_updates,cursor=cursor)))
    dataset=_dataset_factory(bundle,spec,'train');val=None;pool=None
    pipeline=pipeline_config031(spec)
    folder=output/'cpu_runtime'/('rank_%d'%rank)/'persistent_train';folder.mkdir(parents=True,exist_ok=False)
    if _loader_factory is None:
        require(hasattr(dataset,'prepare_worker_metadata'),'SHARED_METADATA_DATASET_API_REQUIRED')
        metadata=dataset.prepare_worker_metadata(folder/'train_worker_metadata.sqlite')
        publish(folder/'worker_metadata_receipt.json',metadata)
    try:
        while cursor['completed_epochs']<spec['max_epochs']:
            epoch=cursor['epoch'];plan=epoch_plan031(dataset,spec,cursor,output)
            sampler=assert_plan_cursor(plan,rank,cursor['next_batch'],cursor['consumed_images_per_rank_in_epoch'],cursor['epoch_plan_sha256'])
            full_batches=plan['indices_by_rank'][rank]
            if cursor['phase']=='train':
                if _loader_factory is None:
                    if pool is None:
                        kwargs=dataloader_kwargs(worker_config(spec),report_directory=folder,multiprocessing_context='spawn')
                        kwargs['pin_memory']=spec['pin_memory'];kwargs['generator']=torch.Generator().manual_seed(spec['seed']+10000+rank)
                        pool=ReusableDataLoader031(dataset,sampler,collate_fn=collate_batched_whole_roi,loader_kwargs=kwargs)
                    else:pool.reset(sampler)
                    loader=pool
                else:loader=_loader_factory(dataset,sampler)
                iterator=CudaBatchPrefetcher031(loader,engine.device,enabled=engine.device.type=='cuda' and pipeline['cuda_prefetch'],
                    timing_enabled=engine.config.timing_enabled,channels_last=engine.config.channels_last)
                try:
                    for slot,batch in enumerate(iterator,start=cursor['next_batch']):
                        if stop_at_boundary(engine,spec,cursor,binding,output,'before_update'):return None
                        expected=[dataset.records[i]['sample_id'] for i in full_batches[slot]]
                        require(batch['sample_ids']==expected,'ACTUAL_BATCH_IDS_DIFFER_FROM_EXACT_RESUME_ORDER')
                        require(batch.get('exact_geometry_checked_034') is True,'ACTUAL_BATCH_EXACT_FOREGROUND_GEOMETRY_NOT_VERIFIED')
                        require(batch['spatial_shapes'].tolist()==[dataset.exact_geometry_table_034.expected(sid)['geometry']['padded_hw'] for sid in expected],
                            'ACTUAL_BATCH_SHAPES_DIFFER_FROM_BOUND_EXACT_GEOMETRY')
                        n=len(batch['sample_ids']);lengths=gather(n);require(len(set(lengths))==1,'EQUAL_RANK_BATCH_LENGTHS_REQUIRED')
                        before=parameter_digest(engine.module) if not first_recorded else None
                        status=engine.run_update([batch]);advance_cursor(cursor,status,n)
                        validate_cursor(cursor,engine,size,world,spec['batch_size_per_gpu'],spec['max_epochs'])
                        status.update(exact_geometry_checked_034=True,epoch=epoch,batch=slot,next_batch=cursor['next_batch'],sample_ids=batch['sample_ids'],
                            consumed_images_per_rank_in_epoch=cursor['consumed_images_per_rank_in_epoch'],
                            input_shape=list(batch['image'].shape),spatial_shapes=batch['spatial_shapes'].tolist(),
                            actual_input_batch=n,actual_accumulation_steps=1,spatial_group_count=len(set(map(tuple,batch['spatial_shapes'].tolist()))))
                        if not first_recorded and status['updated']:
                            after=parameter_digest(engine.module);digests=gather(after)
                            require(before!=after and len(set(digests))==1,'FIRST_UPDATE_MUST_CHANGE_IDENTICAL_TWO_RANK_PARAMETERS')
                            witness=dict(rank=rank,**status,before_parameter_digest=before,after_parameter_digest=after,
                                sampler_order_sha256=plan['rank_ordered_sample_ID_sha256'][rank],epoch_plan_ref=cursor['epoch_plan_ref'],epoch_plan_sha256=cursor['epoch_plan_sha256'],cpu_runtime_main=cpu_runtime_snapshot(role='main'),
                                actual_worker_reports=[json.loads(p.read_text()) for p in sorted(folder.glob('worker_*.json'))])
                            proofs=gather(witness)
                            require(len(set(sid for p in proofs for sid in p['sample_ids']))==sum(len(p['sample_ids']) for p in proofs),'FIRST_RANK_SAMPLE_IDS_OVERLAP')
                            rank0_work(lambda:publish(output/'first_optimizer_update_030.json',dict(status='PASS_ACTUAL_FRESH_OR_EXACT_RESUMED_CNN030_UPDATE',utc=utc(),ranks=proofs)))
                            first_recorded=True
                        if slot%25==0:print(json.dumps(dict(event='train_update',rank=rank,**status)),flush=True)
                        if stop_at_boundary(engine,spec,cursor,binding,output,'after_update'):return None
                finally:
                    iterator.close()
                require(cursor['consumed_images_per_rank_in_epoch']==size//world,'EXACT_FULL_EPOCH_SAMPLE_PASS_REQUIRED')
                cursor['phase']='validation_pending'
                pending=output/('epoch_%04d_validation_pending.pt'%epoch);engine.save_checkpoint(pending,cursor,binding)
            else:
                pending_ref=cursor.get('validation_checkpoint_ref')
                require(pending_ref is not None,'RESUMED_PENDING_VALIDATION_CHECKPOINT_REF_REQUIRED')
                pending=Path(pending_ref['path']);raw_pin(pending,pending_ref)
            if stop_at_boundary(engine,spec,cursor,binding,output,'before_validation'):return None
            if val is None:
                val=_dataset_factory(bundle,spec,'validation',native=True)
                if _loader_factory is None:
                    valmeta=val.prepare_worker_metadata(folder/'validation_worker_metadata.sqlite')
                    publish(folder/'validation_worker_metadata_receipt.json',valmeta)
            _,metric=evaluator(engine.module,val,device=engine.device,precision=engine.config.precision,
                checkpoint_ref=raw_pin(pending),transform_ref=spec['transform_ref'],export_native=False,
                **_evaluation_kwargs(spec,output,rank,'epoch_%04d_validation'%epoch))
            require(metric['images']==len(val) and metric.get('outside_ROI_selection_pixels')==0,'FULL_VALIDATION_AND_ROI_OUTPUT_REQUIRED')
            improved=is_better(metric,cursor['best_key']);path=output/('epoch_%04d.pt'%epoch)
            if improved:cursor.update(best_epoch=epoch,best_key=selection_key(metric),best_checkpoint_path=str(path))
            means=[v/cursor['epoch_successful_updates'] if cursor['epoch_successful_updates'] else None for v in cursor['epoch_loss_sums']]
            row=dict(epoch=epoch,macro_iou=metric['macro_iou'],balanced_score_mae=metric['balanced_score_mae'],
                improved=improved,selection_key=selection_key(metric),selection_rule=SELECTION_RULE,
                successful_updates=engine.successful_updates,attempted_updates=engine.attempted_updates,skipped_updates=engine.skipped_updates,
                epoch_successful_updates=cursor['epoch_successful_updates'],epoch_attempted_updates=cursor['epoch_attempted_updates'],
                epoch_skipped_updates=cursor['epoch_skipped_updates'],mean_training_loss_components=dict(zip(('score','mask','c_aux'),means)))
            cursor['history'].append(row);cursor.update(epoch=epoch+1,completed_epochs=epoch,next_batch=0,phase='train',
                consumed_images_per_rank_in_epoch=0,last_completed_checkpoint_path=str(path),epoch_loss_sums=[0.,0.,0.],
                epoch_successful_updates=0,epoch_attempted_updates=0,epoch_skipped_updates=0,epoch_plan_ref=None,epoch_plan_sha256=None)
            cursor.pop('validation_checkpoint_ref',None)
            engine.save_checkpoint(path,cursor,binding)
            rank0_work(lambda:publish(output/('validation_epoch_%04d.json'%epoch),dict(status='PASS_COMPLETE_CNN030_EPOCH_VALIDATION',
                utc=utc(),**row,checkpoint_ref=raw_pin(path),validation=metric,epoch_sample_pass_completed=True,
                probability_fit_performed=False,PNG_export_performed=False)))
            if stop_at_boundary(engine,spec,cursor,binding,output,'after_validation'):return None
    finally:
        if pool is not None:pool.close()
    validate_cursor(cursor,engine,size,world,spec['batch_size_per_gpu'],spec['max_epochs'])
    require(engine.successful_updates>0,'TRAINING_COMPLETION_REQUIRES_ACTUAL_POSITIVE_OPTIMIZER_UPDATES')
    receipt=dict(status='PASS_CNN030_ALL_REQUESTED_EPOCHS_TRAINING_COMPLETED',schema='cnn030.training_completed.v1',utc=utc(),
        requested_epochs=spec['max_epochs'],completed_epochs=cursor['completed_epochs'],binding_sha256=canonical_sha(binding),binding=binding,
        training_final_checkpoint_ref=raw_pin(cursor['last_completed_checkpoint_path']),
        selected_checkpoint_ref=raw_pin(cursor['best_checkpoint_path']),selected_epoch=cursor['best_epoch'],selection_rule=SELECTION_RULE,
        successful_updates=engine.successful_updates,attempted_updates=engine.attempted_updates,skipped_updates=engine.skipped_updates,
        history=cursor['history'],training_completed=True,final_export_completed=False,probability_fit_performed=False,PNG_export_performed=False)
    rank0_work(lambda:publish(output/'training_completed.json',receipt));return receipt


def finalize(engine,spec,bundle,binding,output,completion_ref):
    from evaluate_030 import evaluate
    from scores_probability_030 import fit_scores_probability
    completed=read_bound(completion_ref)
    require(completed.get('status')=='PASS_CNN030_ALL_REQUESTED_EPOCHS_TRAINING_COMPLETED' and completed.get('schema')=='cnn030.training_completed.v1' and completed.get('training_completed') is True
        and completed['completed_epochs']==completed['requested_epochs']==spec['max_epochs']
        and completed['binding_sha256']==canonical_sha(binding) and completed['binding']==binding,'DURABLE_ALL_EPOCH_COMPLETION_REQUIRED_BEFORE_FINALIZE')
    final_ref=completed['training_final_checkpoint_ref'];selected=completed['selected_checkpoint_ref']
    raw_pin(final_ref['path'],final_ref);raw_pin(selected['path'],selected)
    # Verify final cursor by restoring final, then selected; selected need not be last.
    terminal=engine.load_checkpoint(final_ref['path'],binding,expected_ref=final_ref)
    require(terminal['completed_epochs']==spec['max_epochs'] and terminal['last_completed_checkpoint_path']==final_ref['path'],
        'ACTUAL_TERMINAL_CHECKPOINT_CURSOR_REQUIRED')
    require(terminal['best_checkpoint_path']==selected['path'] and terminal['best_epoch']==completed['selected_epoch']
        and terminal['history']==completed['history'] and engine.successful_updates==completed['successful_updates']
        and engine.attempted_updates==completed['attempted_updates'] and engine.skipped_updates==completed['skipped_updates'],
        'DURABLE_FINAL_AND_SELECTED_LINEAGE_OR_COUNTER_DRIFT')
    best=max(completed['history'],key=lambda row:tuple(row['selection_key']))
    require(best['epoch']==completed['selected_epoch'],'SELECTED_CHECKPOINT_IS_NOT_DURABLE_BEST_EPOCH')
    selected_cursor=engine.load_checkpoint(selected['path'],binding,expected_ref=selected)
    require(selected_cursor['completed_epochs']==completed['selected_epoch']
        and selected_cursor['last_completed_checkpoint_path']==selected['path'],'SELECTED_CHECKPOINT_EPOCH_CURSOR_DRIFT')
    # Probability fitting consumes detached scores only; no90k native masks or
    # decoder outputs. Validation and final selected-model native export remain
    # complete and unchanged.
    from readout_scores_031 import readout_scores
    sets={s:dataset_for(bundle,spec,s,native=s=='validation') for s in ('train','validation')};readouts={};metrics={} 
    for split in sets:
        folder=output/'cpu_runtime'/('rank_%d'%engine.rank)/('finalize_'+split);folder.mkdir(parents=True,exist_ok=False)
        metadata=sets[split].prepare_worker_metadata(folder/'worker_metadata.sqlite')
        publish(folder/'worker_metadata_receipt.json',metadata)
        kwargs=evaluation_kwargs(spec,output,engine.rank,'detached_'+split)
        if split=='train':
            readouts[split],metrics[split]=readout_scores(engine.module,sets[split],device=engine.device,precision=engine.config.precision,
                checkpoint_ref=selected,transform_ref=spec['transform_ref'],batch_size=spec['batch_size_per_gpu'],
                pin_memory=spec['pin_memory'],prefetch_factor=spec['prefetch_factor'],channels_last=engine.config.channels_last,**kwargs)
        else:
            readouts[split],metrics[split]=evaluate(engine.module,sets[split],device=engine.device,precision=engine.config.precision,
                checkpoint_ref=selected,transform_ref=spec['transform_ref'],export_native=False,**kwargs)
        rank0_work(lambda:publish(output/(split+'_detached_score_readout_030.json'),readouts[split]))
        name='train_score_readout_receipt_031.json' if split=='train' else 'validation_native_metrics_030.json'
        rank0_work(lambda:publish(output/name,metrics[split]))
    def fit():
        probability,validation=fit_scores_probability(readouts['train'],readouts['validation'],checkpoint_ref=selected,
            transform_ref=spec['transform_ref'],dataset_label_ref=bundle.contract['source_label_contract']['labels_ref'],
            factor_weights=bundle.weights,transform_config=spec['transform_config'],seed=spec['seed'])
        ref=publish(output/'score_probability_model_030.json',probability)
        validation_ref=publish(output/'score_probability_validation_030.json',validation)
        return probability,ref,validation_ref
    probability,probability_ref,validation_ref=rank0_work(fit)
    _,mapping=evaluate(engine.module,sets['validation'],device=engine.device,precision=engine.config.precision,
        checkpoint_ref=selected,transform_ref=spec['transform_ref'],output=output,export_native=True,
        probability_bundle=probability,probability_model_ref=probability_ref,export_limit=None,
        **evaluation_kwargs(spec,output,engine.rank,'final_native_export'))
    require(mapping['exported_images']==mapping['images']==10000 and mapping['exported_PNG_count']==10000
        and mapping['exported_membership_NPZ_count']==10000,'ALL10K_ONE_PNG_AND_ONE_MEMBERSHIP_OUTPUT_REQUIRED')
    mapping_ref=rank0_work(lambda:publish(output/'validation_masks_scores_probabilities_030.json',mapping))
    rank0_work(lambda:publish(output/'final_export_completed.json',dict(status='PASS_CNN030_TRAIN_ONLY_PROBABILITY_AND_NATIVE_EXPORT',utc=utc(),
        training_completion_ref=completion_ref,training_completed=True,final_export_completed=True,
        selected_checkpoint_ref=selected,selected_epoch=completed['selected_epoch'],training_final_checkpoint_ref=final_ref,
        train_images=len(sets['train']),validation_images=len(sets['validation']),probability_model_ref=probability_ref,
        probability_validation_ref=validation_ref,native_metrics_ref=raw_pin(output/'validation_native_metrics_030.json'),mapping_ref=mapping_ref,
        fitted_only_detached_training_scores=True,training_readout_return_masks=False,training_native_metrics_computed=False,
        training_score_readout_receipt_ref=raw_pin(output/'train_score_readout_receipt_031.json'),heldout_refit=False,physical_ground_truth_claimed=False)))


def execute(spec,stage,spec_ref,*,resume_ref=None,training_completion_ref=None):
    environment_proof=verify_execution_environment031(spec,expected_spec_ref=spec_ref)
    verify_spec(spec,stage)
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    require(world==2 and rank==local and local in (0,1),'EXACT_OWN_TWO_RANK_SINGLE_NODE_CUDA_DDP_REQUIRED')
    require(torch.cuda.is_available(),'PRODUCTION_REQUIRES_CUDA_NO_CPU_FAKE_READINESS')
    resource=verify_resources(spec)
    bootstrap=bootstrap_spawn_import_paths(Path(__file__).resolve().parent,spec['frozen_package'])
    runtime=configure_main_runtime(worker_config(spec))
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    dist.init_process_group('nccl',timeout=timedelta(minutes=15))
    output=Path(spec['output_root'])/stage
    try:
        def claim():
            output.mkdir(parents=True,exist_ok=False)
            return publish(output/'claim.json',dict(utc=utc(),stage=stage,spec_ref=spec_ref,resume_ref=resume_ref,
                training_completion_ref=training_completion_ref,no_automatic_restart=True))
        rank0_work(claim)
        contract=read_bound(spec['source_run_contract_ref']);ready=read_bound(spec['source_readiness_ref'])
        require(contract['readiness_ref']==spec['source_readiness_ref'] and ready['runtime_code_refs']==spec['frozen_code_refs'],
            'ORIGINAL_DATA_READINESS_CODE_RAW_BINDING_REQUIRED')
        bundle=load_bound_data(contract['training_args'],spec['frozen_package'],spec['frozen_code_refs'],
            expected_foreground_domain_contract=spec['expected_foreground_domain_contract'])
        check_full_population(bundle)
        bundle.exact_geometry_table_034=load_exact_geometry_table(spec['exact_geometry_binding'],bundle.records,
            spec['expected_foreground_domain_contract'],spec['transform_config'])
        require(bundle.weights==CANONICAL_WEIGHTS,'UNCHANGED_FIXED_WEIGHT_SEMANTICS_REQUIRED')
        random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed']);torch.cuda.manual_seed(spec['seed'])
        engine=build_engine(spec['model'],[bundle.weights[f] for f in 'CFGD'],device,EngineConfig030(**spec['engine']))
        binding=binding_for(spec,bundle,engine);cursor=None
        if resume_ref is not None:
            require(stage=='train','RESUME_REF_ONLY_FOR_TRAIN_STAGE')
            cursor=engine.load_checkpoint(resume_ref['path'],binding,expected_ref=resume_ref)
            # The checkpoint being loaded itself is the durable validation state;
            # inserting its ref AFTER restore avoids a circular self-hash in bytes.
            if cursor['phase']=='validation_pending':cursor['validation_checkpoint_ref']=resume_ref
        else:
            random.seed(spec['seed']+rank);np.random.seed(spec['seed']+rank)
            torch.manual_seed(spec['seed']+rank);torch.cuda.manual_seed(spec['seed']+rank)
        environment_proofs=gather(dict(rank=rank,proof=environment_proof))
        rank0_work(lambda:publish(output/'actual_contract.json',dict(utc=utc(),spec_ref=spec_ref,binding=binding,
            execution_environment=binding['execution_environment'],execution_environment_proofs_by_rank=environment_proofs,
            binding_sha256=canonical_sha(binding),world_size=world,stage=stage,resume_ref=resume_ref,
            fresh_random_initialization=resume_ref is None and stage=='train',transformer_weight_reuse=False,
            resource_initial=resource.initial,spawn_import_bootstrap=bootstrap)))
        publish(output/('cpu_runtime_rank_%d.json'%rank),dict(utc=utc(),rank=rank,runtime=runtime,
            execution_environment_proof=environment_proof))
        if stage=='train':train(engine,spec,bundle,binding,output,cursor=cursor)
        else:
            require(training_completion_ref is not None,'FINALIZE_REQUIRES_RAW_BOUND_TRAINING_COMPLETION_REF')
            finalize(engine,spec,bundle,binding,output,training_completion_ref)
        report=resource.finish();rank0_work(lambda:publish(output/'resource_report.json',report))
    finally:dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',required=True);parser.add_argument('--stage',choices=('train','finalize'),required=True)
    parser.add_argument('--resume-ref');parser.add_argument('--training-completion-ref')
    args=parser.parse_args();spec_ref=raw_pin(Path(args.spec).resolve());spec=read_bound(spec_ref)
    resume=None if args.resume_ref is None else read_bound(raw_pin(Path(args.resume_ref).resolve()))
    completion=spec.get('training_completion_ref') if args.training_completion_ref is None else read_bound(raw_pin(Path(args.training_completion_ref).resolve()))
    execute(spec,args.stage,spec_ref,resume_ref=resume,training_completion_ref=completion)


if __name__=='__main__':main()
