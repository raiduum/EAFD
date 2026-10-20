"""Exact whole-gray-ROI shape metadata and same-rank bounded epoch plans.

This candidate module is not installed into an existing or running package.
Call load_exact_geometry_table once on the parent full bound100k records, then
persist each expected row in the existing selected-row worker SQLite metadata.
Workers should receive only their row through that reader, never pickle the
entire100k table. assert_item_geometry verifies the real transformed sample.
"""
import hashlib
import json
import math
from pathlib import Path

SCHEMA='eafd.exact_gray_roi_geometry_034.v1'
PLAN_SCHEMA='task_cnn_exact_foreground_epoch_shape_plan_034_v1'
TRANSFORM='whole_gray_roi_float_LANCZOS_positive_coverage_guard_032_v1'


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(value):
    # Same serialization as frozen PlannedBatchSampler031 validation.
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'DUPLICATE_GEOMETRY_JSON_KEY');result[key]=value
    return result


def _identity(path):
    s=Path(path).stat();return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def read_raw(ref,limit=128*1024*1024):
    path=Path(ref['path']);require(path.resolve()==path and path.is_absolute(),'EXACT_NON_SYMLINK_RAW_PATH_REQUIRED')
    before=_identity(path);require(0<=before[2]==ref['bytes']<=limit,'RAW_SIZE_DIFFERS')
    raw=path.read_bytes()
    require(_identity(path)==before and hashlib.sha256(raw).hexdigest()==ref['sha256'],'RAW_CHANGED_OR_SHA_DIFFERS')
    return raw


def _sha(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),'SHA256_HEX_REQUIRED')
    return value


def _ref(ref):
    require(isinstance(ref,dict) and set(ref)=={'path','sha256','bytes'},'EXACT_RAW_REF_KEYS_REQUIRED')
    require(isinstance(ref['path'],str) and Path(ref['path']).is_absolute() and '..' not in Path(ref['path']).parts,'ABSOLUTE_RAW_REF_REQUIRED')
    require(type(ref['bytes']) is int and ref['bytes']>0,'POSITIVE_RAW_REF_BYTES_REQUIRED');_sha(ref['sha256'])
    return ref


def validate_geometry(geometry,config):
    g=geometry
    for key in ('native_shape_hw','native_crop_hw','resized_hw','padded_hw','grouped_canvas_hw'):
        require(isinstance(g[key],list) and len(g[key])==2 and all(type(n)is int and n>0 for n in g[key]),'POSITIVE_SHAPE_REQUIRED:'+key)
    box=g['box_xyxy'];require(isinstance(box,list) and len(box)==4 and all(type(n)is int for n in box),'INTEGER_BBOX_REQUIRED')
    x0,y0,x1,y1=box;nh,nw=g['native_shape_hw']
    require(0<=x0<x1<=nw and 0<=y0<y1<=nh,'BBOX_OUTSIDE_NATIVE_DOMAIN')
    h,w=y1-y0,x1-x0;sh,sw=math.ceil(h*config['scale']),math.ceil(w*config['scale'])
    ph,pw=4*math.ceil(sh/4),4*math.ceil(sw/4)
    require(g['native_crop_hw']==[h,w] and g['resized_hw']==[sh,sw] and g['padded_hw']==[ph,pw],'EXACT_GRAY_CROP_RESIZE_PAD4_DIFFERS')
    require(g['grouped_canvas_hw']==[32*math.ceil(ph/32),32*math.ceil(pw/32)] and g['padding_bottom_right']==[ph-sh,pw-sw],'EXACT_GROUP_CEIL32_OR_PADDING_DIFFERS')
    require(g['requested_scale']==config['scale'] and max(ph,pw)<=config['maximum_side'] and ph*pw<=config['maximum_pixels'],'FROZEN_SCALE_OR_CAP_DIFFERS')
    require(type(g['native_roi_pixels'])is int and 0<g['native_roi_pixels']<=h*w,'FOREGROUND_PIXEL_COUNT_INVALID')
    _sha(g['native_roi_pixel_sha256'])
    return g


class ExactGeometryTable034:
    """Small parent metadata map. Production code obtains this via bound loader."""
    def __init__(self,rows,binding,config,membership):
        self.rows=rows;self.binding=dict(binding);self.config=dict(config);self.membership=dict(membership)
    def expected(self,sample_id):
        require(sample_id in self.rows,'SAMPLE_MISSING_FROM_FULL_GEOMETRY_TABLE')
        return self.rows[sample_id]
    def assert_record(self,record):
        row=self.expected(record['sample_id'])
        require(row['split']==record['split'] and row['image_class']==record['image_class'] and
                row['geometry']['native_shape_hw']==list(record['native_shape_hw']),'GEOMETRY_SOURCE_RECORD_MEMBERSHIP_DIFFERS')
        return row


def load_exact_geometry_table(binding,records,expected_foreground_domain_contract,transform_config):
    """Validate stable full100k raw table, metadata and current dataset membership.

    This reads no RGB/cache/foreground pixel array. The precompute completion is
    raw bound; real sample foreground ref/pixel SHA is checked again at load.
    """
    require(set(binding)=={'completion_ref','geometry_rows_ref'},'EXACT_GEOMETRY_BINDING_KEYS_REQUIRED')
    for ref in binding.values():_ref(ref)
    completion=json.loads(read_raw(binding['completion_ref']),object_pairs_hook=unique_object)
    require(completion['schema']==SCHEMA and completion['status']=='PASS_FULL100K_EXACT_FOREGROUND_GEOMETRY','SUCCESSFUL_EXACT_GEOMETRY_COMPLETION_REQUIRED')
    require(completion['geometry_rows_ref']==binding['geometry_rows_ref'] and completion['rows']==100000,'EXACT_FULL_TABLE_REFERENCE_REQUIRED')
    domain=expected_foreground_domain_contract
    require(domain['input_foreground_policy']=='rgb_specimen_boundary_roi_015' and domain['reference_authority_policy']=='candidate_membership_complete_foreground','UNCHANGED_RGB_CANDIDATE_AUTHORITY_REQUIRED')
    require(completion['source_foreground_manifest_ref']==domain['foreground_manifest_ref'] and
            completion['source_foreground_index_ref']==domain['foreground_index_raw_ref'],'FOREGROUND_MANIFEST_OR_INDEX_PIN_DIFFERS')
    config={key:transform_config[key] for key in ('transform_version','scale','maximum_side','maximum_pixels')}
    require(config==dict(transform_version=TRANSFORM,scale=1.5,maximum_side=4096,maximum_pixels=16777216) and completion['transform_config']==config,'EXACT_TRANSFORM_BINDING_REQUIRED')
    require(completion['source_writes'] is False and completion['labels_modified'] is False and completion['ROI_modified'] is False and
            completion['model_run'] is False and completion['GPU_used'] is False and completion['foreground_planes_full_stable_raw_read_count']==100000,'GEOMETRY_PRECOMPUTE_SCOPE_DIFFERS')
    require(completion['exact_occupancy_bbox'] is True and completion['group_canvas']=='ceil32_of_gray_padded4','EXACT_OCCUPANCY_SHAPE_SOURCE_REQUIRED')
    expected=dict(count=100000,unique_sample_ids=100000,class_counts={'0':5000,'1':95000},split_counts={'train':90000,'validation':10000},
        split_class_counts={'train':{'0':4500,'1':85500},'validation':{'0':500,'1':9500}},ordered_sample_ids_sha256=domain['ordered_sample_ids_sha256'])
    require(completion['membership']==expected,'EXACT_FULL_MEMBERSHIP_SUMMARY_REQUIRED')
    by_id={record['sample_id']:record for record in records}
    require(len(records)==len(by_id)==100000,'FULL100K_UNIQUE_BOUND_RECORDS_REQUIRED')
    source_order=hashlib.sha256()
    for record in records:source_order.update((record['sample_id']+'\n').encode())
    require(source_order.hexdigest()==expected['ordered_sample_ids_sha256'],'FULL_BOUND_RECORD_ORDER_DIFFERS_FROM_GEOMETRY_INDEX')
    rows={};counts={'0':0,'1':0};splits={'train':0,'validation':0};split_classes={s:{'0':0,'1':0} for s in splits}
    order=hashlib.sha256();tablehash=hashlib.sha256()
    ref=binding['geometry_rows_ref'];path=Path(ref['path']);require(path.resolve()==path,'EXACT_NON_SYMLINK_TABLE_REQUIRED')
    before=_identity(path);require(before[2]==ref['bytes']<=256*1024*1024,'GEOMETRY_TABLE_SIZE_DIFFERS')
    foreground_root=Path(domain['foreground_index_raw_ref']['path']).parent/'planes'
    with path.open('rb') as stream:
        for ordinal,line in enumerate(stream):
            tablehash.update(line);require(line.endswith(b'\n') and line.strip(),'NEWLINE_GEOMETRY_ROWS_REQUIRED')
            row=json.loads(line,object_pairs_hook=unique_object);sid=row['sample_id']
            require(row['ordinal']==ordinal and sid not in rows and sid in by_id,'ORDINAL_DUPLICATE_OR_FOREIGN_SAMPLE')
            record=by_id[sid];g=validate_geometry(row['geometry'],config)
            require(row['split']==record['split'] and row['image_class']==record['image_class'] and g['native_shape_hw']==list(record['native_shape_hw']),'BOUND_RECORD_NATIVE_SPLIT_CLASS_DIFFERS')
            _ref(row['foreground_ref']);_sha(row['source_index_line_sha256'])
            require(Path(row['foreground_ref']['path'])==foreground_root/(sid+'.npz'),'EXACT_FOREGROUND_PATH_DIFFERS')
            rows[sid]=row;order.update((sid+'\n').encode());counts[str(row['image_class'])]+=1;splits[row['split']]+=1;split_classes[row['split']][str(row['image_class'])]+=1
    require(_identity(path)==before and tablehash.hexdigest()==ref['sha256'],'GEOMETRY_TABLE_CHANGED_OR_RAW_SHA_DIFFERS')
    require(len(rows)==100000 and set(rows)==set(by_id) and counts==expected['class_counts'] and splits==expected['split_counts'] and
            split_classes==expected['split_class_counts'] and order.hexdigest()==expected['ordered_sample_ids_sha256'],'FULL_GEOMETRY_ROWS_MEMBERSHIP_CLOSURE_FAILED')
    return ExactGeometryTable034(rows,binding,config,expected)


def assert_item_geometry(item,expected_row):
    """Fail on any actual foreground/source/transform shape drift before batching."""
    require(item['sample_id']==expected_row['sample_id'] and item['split']==expected_row['split'] and
            int(item['image_class'])==expected_row['image_class'],'RUNTIME_SAMPLE_MEMBERSHIP_DIFFERS')
    require(item['source_refs']['foreground_ref']==expected_row['foreground_ref'],'RUNTIME_FOREGROUND_RAW_REF_DIFFERS')
    actual=item['geometry'];expected=expected_row['geometry']
    require(actual['transform_version']==TRANSFORM,'RUNTIME_GRAY_TRANSFORM_DIFFERS')
    for key in ('box_xyxy','native_shape_hw','native_crop_hw','resized_hw','padded_hw','padding_bottom_right','requested_scale','native_roi_pixels','native_roi_pixel_sha256'):
        require(actual[key]==expected[key],'RUNTIME_EXACT_GEOMETRY_DIFFERS:'+key)
    h,w=expected['padded_hw']
    require(tuple(item['image'].shape)==(1,h,w) and tuple(item['feature_valid'].shape)==(1,h,w),'RUNTIME_TENSOR_GEOMETRY_DIFFERS')
    return True


def build_epoch_plan(records,world_size,batch_size,seed,epoch,window_batches=16,scale=1.5,*,geometry_table):
    """Same seeded rank assignment/windows/tails; replace only proxy with exact shapes."""
    import torch
    from shape_plan_031 import build_paired_bucket_plans
    require(type(world_size)is int and world_size==2 and type(seed)is int and type(epoch)is int and epoch>=1,'EXACT_DDP_SEED_EPOCH_REQUIRED')
    require(type(window_batches)is int and window_batches==16 and batch_size in (4,8),'FIXED_WINDOW16_AND_B4_B8_REQUIRED')
    require(scale==geometry_table.config['scale']==1.5,'EXACT_BOUND_SCALE_REQUIRED')
    require(len(records)>0 and len(records)%world_size==0,'EVEN_NONEMPTY_EPOCH_RECORDS_REQUIRED')
    ids=[];shapes={};metadata=[]
    for index,record in enumerate(records):
        row=geometry_table.assert_record(record);sid=row['sample_id'];ids.append(sid)
        shapes[index]=tuple(row['geometry']['grouped_canvas_hw'])
        metadata.append([sid,record['native_shape_hw'],record['split'],record['image_class'],row['geometry']['padded_hw'],row['geometry']['grouped_canvas_hw'],row['foreground_ref']])
    require(len(ids)==len(set(ids)),'UNIQUE_EPOCH_SAMPLE_IDS_REQUIRED')
    order=torch.randperm(len(records),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    shards=[order[rank::2] for rank in range(2)]
    plan=build_paired_bucket_plans(shards,[shapes,shapes],batch_size,window_batches);plan.pop('plan_sha256')
    plan.update(schema=PLAN_SCHEMA,epoch=epoch,seed=seed,world_size=2,record_count=len(records),
        record_ID_shape_order_sha256=digest(metadata),scale=1.5,shape_source='actual_RGB_foreground_occupancy_bbox_gray_padded4_ceil32',
        actual_ROI_array_read=False,exact_foreground_geometry_binding=geometry_table.binding,
        exact_foreground_geometry_precompute_read_arrays=True,
        original_global_permutation_sha256=digest(order),rank_sample_ID_set_sha256=[digest(sorted(ids[i] for i in shard)) for shard in shards],
        rank_ordered_sample_ID_sha256=[digest([ids[i] for batch in shard for i in batch]) for shard in plan['indices_by_rank']],
        exact_epoch_coverage=True,no_sample_duplicate_or_omission=True,cross_rank_membership_changed=False,
        requested_next_cursor='next_batch into this exact034 plan only; never a cursor from another ordering')
    plan['plan_sha256']=digest(plan)
    return plan


def assert_plan_cursor(plan,rank,next_batch,consumed_images_per_rank,expected_plan_sha256):
    from shape_plan_031 import PlannedBatchSampler031
    require(plan['schema']==PLAN_SCHEMA,'EXACT034_PLAN_SCHEMA_REQUIRED')
    sampler=PlannedBatchSampler031(plan,rank,next_batch=next_batch,expected_plan_sha256=expected_plan_sha256)
    consumed=sum(len(batch) for batch in plan['indices_by_rank'][rank][:next_batch])
    require(type(consumed_images_per_rank)is int and consumed==consumed_images_per_rank,'CONSUMED_IMAGES_NOT_EXACT_PLAN_PREFIX')
    return sampler
