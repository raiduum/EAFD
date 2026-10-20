"""Read-only bound native data -> one whole float grayscale ROI, plus lossless DDP samplers.

No cache generation, JPEG fallback, source writes, tiles, target-selected boxes,
or checkpoint loading. Existing015 loaders retain their full raw binding checks.
Candidate membership covers the approved RGB ROI; source physical HOLD is kept
as provenance and is not interpreted as reviewed physical-negative ground truth.
"""
from __future__ import annotations
from collections import Counter
from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import sqlite3
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

FACTORS = ('C', 'F', 'G', 'D')
CANONICAL_WEIGHTS = {'C': 5.3907350237794, 'F': 2.3103150101911716,
                     'G': 2.3103150101911716, 'D': 0.7701050033970571}
WEIGHT_SUM = math.fsum(CANONICAL_WEIGHTS.values())
POLICY = 'candidate_membership_complete_foreground'
REQUIRED_FROZEN = ('score_rgb_uint8_cache_004', 'score_data_001', 'data_rebind_010',
                  'joint_mask_data_011', 'foreground_roi_store_015',
                  'specimen_boundary_roi_015', 'foreground_roi_revision_015')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw_pin(path, expected=None, *, return_raw=False):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink(),
            'CANONICAL_REGULAR_FILE_REQUIRED')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    digest, total, chunks = hashlib.sha256(), 0, []
    def identity(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), 'REGULAR_FILE_REQUIRED')
        while True:
            block = os.read(fd, 8*1024*1024)
            if not block:
                break
            total += len(block); digest.update(block)
            if return_raw:
                chunks.append(block)
        require(identity(before) == identity(os.fstat(fd)) == identity(path.lstat()),
                'FILE_CHANGED_DURING_STABLE_READ')
    finally:
        os.close(fd)
    ref = dict(path=str(path), sha256=digest.hexdigest(), bytes=total)
    if expected is not None:
        require(ref['sha256'] == expected['sha256'] and ref['bytes'] == expected['bytes'],
                'RAW_SHA_OR_BYTES_DIFFER')
    return (ref, b''.join(chunks)) if return_raw else ref


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'DUPLICATE_JSON_KEY')
        result[key] = value
    return result


def read_pinned_json(ref):
    actual, raw = raw_pin(ref['path'], ref, return_raw=True)
    value = json.loads(raw, object_pairs_hook=_unique,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))
    return value, actual


def _finite(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def score_tensors(record, weights=CANONICAL_WEIGHTS):
    require(dict(weights) == CANONICAL_WEIGHTS, 'CANONICAL_FACTOR_WEIGHTS_REQUIRED')
    cls = record['image_class']
    require(isinstance(cls, (int, np.integer)) and not isinstance(cls, (bool, np.bool_)) and cls in (0, 1), 'BINARY_INTEGER_CLASS_REQUIRED')
    expected = [bool(cls), True, True, True]
    require(record['target_valid'] == expected and type(record['sum_valid']) is bool and record['sum_valid'] == bool(cls), 'SOURCE_SCORE_ELIGIBILITY_DIFFERS')
    values = record['factor_target']
    require(len(values) == 4, 'FOUR_FACTOR_TARGETS_REQUIRED')
    for value, observed in zip(values, expected):
        require((_finite(value) and 0 <= value <= 1) if observed else value is None,
                'SOURCE_FACTOR_TARGET_OR_NULL_DIFFERS')
    total = record['sum_target']
    if cls:
        require(_finite(total) and total == math.fsum(weights[f]*values[i] for i, f in enumerate(FACTORS)),
                'SOURCE_CANONICAL_WEIGHTED_SUM_DIFFERS')
    else:
        require(total is None, 'NEGATIVE_COMPLETE_SUM_MUST_REMAIN_NULL')
    target = [float(v) if ok else float('nan') for v, ok in zip(values, expected)]
    target.append(float(total/WEIGHT_SUM) if cls else float('nan'))
    return torch.tensor(target, dtype=torch.float32), torch.tensor(expected+[bool(cls)], dtype=torch.bool)


def validate_records(records, weights=CANONICAL_WEIGHTS):
    require(dict(weights) == CANONICAL_WEIGHTS, 'CANONICAL_FACTOR_WEIGHTS_REQUIRED')
    seen, groups, splits = set(), {}, Counter()
    digest = hashlib.sha256()
    for row in records:
        sid = row['sample_id']; split = row['split']
        require(isinstance(sid, str) and sid and sid not in seen, 'DUPLICATE_OR_INVALID_SAMPLE_ID')
        require(split in ('train', 'validation'), 'IMMUTABLE_TRAIN_VALIDATION_SPLIT_REQUIRED')
        ancestors = row['ancestor_groups']
        require(isinstance(ancestors, list) and ancestors and len(set(ancestors)) == len(ancestors)
                and all(isinstance(a, str) and a for a in ancestors), 'ANCESTRY_IDS_REQUIRED')
        for group in ancestors:
            require(group not in groups or groups[group] == split, 'ANCESTRY_CROSSES_SPLITS')
            groups[group] = split
        shape = row['native_shape_hw']
        require(len(shape) == 2 and all(type(v) is int and v > 0 for v in shape), 'NATIVE_SHAPE_REQUIRED')
        score_tensors(row, weights)
        seen.add(sid); splits[split] += 1
        semantics = {k: row[k] for k in ('sample_id','split','image_class','ancestor_groups','native_shape_hw',
                                        'factor_target','target_valid','sum_target','sum_valid')}
        digest.update(json.dumps(semantics, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n')
    require(seen, 'NONEMPTY_RECORDS_REQUIRED')
    return dict(records=len(seen), split_counts=dict(splits), ancestry_cross_split_count=0,
                ordered_semantic_sha256=digest.hexdigest(), factor_order=list(FACTORS),
                canonical_weights=dict(weights), complete_sum_denominator=WEIGHT_SUM)


@dataclass
class DataBundle:
    records: list
    weights: dict
    cache: Any
    support_store: Any
    contract: dict
    selection: dict | None = None

    def __post_init__(self):
        self.identity_contract = validate_records(self.records, self.weights)
        self.by_id = {row['sample_id']: row for row in self.records}
        require(getattr(self.support_store, 'reference_authority_policy', None) == POLICY,
                'COMPLETE_FOREGROUND_CANDIDATE_STORE_REQUIRED')
        self.selected_rows = {}
        if self.selection is not None:
            rows = self.selection['samples']
            self.selected_rows = {r['sample_id']: r for r in rows}
            train = self.selection['train_sample_ids']; val = self.selection['validation_sample_ids']
            require(len(self.selected_rows) == len(rows) == len(train)+len(val)
                    and len(set(train+val)) == len(train)+len(val)
                    and set(self.selected_rows) == set(train+val), 'UNIQUE_DISJOINT_SELECTION_REQUIRED')
            for split, ids in [('train', train), ('validation', val)]:
                for sid in ids:
                    require(sid in self.by_id, 'SELECTED_ID_NOT_IN_BOUND_INDEX')
                    record, selected = self.by_id[sid], self.selected_rows[sid]
                    require(record['split'] == selected['split'] == split
                            and record['image_class'] == selected['image_class']
                            and record['native_shape_hw'] == selected['native_shape_hw'], 'SELECTION_SOURCE_SPLIT_CLASS_SHAPE_DIFFERS')
                    require(record['factor_target'] == [selected['source_numeric_targets'][f] for f in FACTORS],
                            'SELECTION_NUMERIC_TARGETS_DIFFER')
                    require(all(record['image_ref'][k] == selected['local_RGB_ref'][k] for k in ('sha256','bytes')),
                            'SELECTION_RGB_IDENTITY_DIFFERS')


def _load_frozen(frozen_package, expected_code_refs):
    folder = Path(frozen_package)
    require(folder.is_absolute() and folder.resolve() == folder, 'CANONICAL_FROZEN_PACKAGE_REQUIRED')
    by_name = {Path(ref['path']).name: ref for ref in expected_code_refs}
    require(len(by_name) == len(expected_code_refs), 'DUPLICATE_FROZEN_CODE_NAMES')
    verified = []
    for name in REQUIRED_FROZEN:
        require(name+'.py' in by_name, 'MISSING_FROZEN_DATA_DEPENDENCY_PIN:'+name)
    for filename, ref in by_name.items():
        require(filename.endswith('.py'), 'PYTHON_FROZEN_CODE_REQUIRED')
        verified.append(raw_pin(folder/filename, ref))
        name = filename[:-3]
        if name in sys.modules:
            require(Path(sys.modules[name].__file__).resolve() == folder/filename,
                    'PREIMPORTED_FROZEN_MODULE_FROM_DIFFERENT_PATH:'+name)
    # No model module is imported: only data loaders and their pinned data dependencies.
    sys.path.insert(0, str(folder))
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modules = {name: importlib.import_module(name) for name in REQUIRED_FROZEN}
    finally:
        sys.path.remove(str(folder))
        sys.dont_write_bytecode = previous_bytecode
    for name, module in modules.items():
        require(Path(module.__file__).resolve() == folder/(name+'.py'), 'WRONG_FROZEN_IMPORT_ORIGIN')
    return modules, verified


def load_bound_data(training_args, frozen_package, expected_code_refs, *,
                    expected_foreground_domain_contract=None, selection_manifest_ref=None):
    """Load actual full100k index/cache/support/ROI bindings, then optional bounded selection.

    Existing load_ax_rgb_uint8_cache intentionally requires the approved AX paths.
    Local CPU tests use synthetic stores, not a relocation bypass of those guards.
    """
    modules, code_refs = _load_frozen(frozen_package, expected_code_refs)
    a = vars(training_args) if not isinstance(training_args, dict) else training_args
    records, weights, labels = modules['score_data_001'].load_labels(a['labels'], a['final_receipt'], data_root=a['data_root'])
    cache = modules['data_rebind_010'].load_ax_rgb_uint8_cache(a['rgb_cache_manifest'], a['rgb_cache_manifest_sha256'], a['rgb_cache_manifest_bytes'], records, a['data_root'])
    original, masks = modules['joint_mask_data_011'].load_joint_mask_manifest(a['mask_manifest'], a['mask_manifest_sha256'], a['mask_manifest_bytes'], records, a['data_root'])
    store = modules['foreground_roi_store_015'].load_foreground_bound_support_store(original,
        a['foreground_manifest'], a['foreground_manifest_sha256'], a['foreground_manifest_bytes'], reference_authority_policy=POLICY)
    if expected_foreground_domain_contract is not None:
        require(store.foreground_domain_contract == expected_foreground_domain_contract, 'FOREGROUND_DOMAIN_CONTRACT_DIFFERS')
    require(store.foreground_domain_contract['original_rgb_cache_manifest_ref'] == cache.manifest_ref,
            'FOREGROUND_RGB_CACHE_BINDING_DIFFERS')
    selection, selection_ref = (None, None) if selection_manifest_ref is None else read_pinned_json(selection_manifest_ref)
    contract = dict(schema='eafd.cnn030.bound_whole_ROI_data.v1', source_label_contract=labels,
        source_mask_contract=masks, cache_manifest_ref=cache.manifest_ref, cache_completion_ref=cache.completion_ref,
        foreground_domain_contract=store.foreground_domain_contract, frozen_data_code_refs=code_refs,
        selection_manifest_ref=selection_ref, supervision_scope='candidate_reference_membership',
        reference_authority_policy=POLICY, negative_C_and_sum_unobserved=True,
        source_HOLD_preserved=True, source_HOLD_excluded_from_candidate_metrics=False,
        physical_ground_truth_claimed=False, cache_regenerated=False, source_writes=False,
        probability_is_training_target=False, training_input_views_per_image=1, tiles=0)
    return DataBundle(records, weights, cache, store, contract, selection)


def _metadata_identity_031(path):
    path=Path(path)
    require(path.is_absolute() and path.resolve()==path and not path.is_symlink(),'CANONICAL_WORKER_METADATA_FILE_REQUIRED')
    st=path.stat()
    require(stat.S_ISREG(st.st_mode),'REGULAR_WORKER_METADATA_REQUIRED')
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


def _metadata_json_031(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


class _WorkerMetadata031:
    """One immutable SQLite artifact shared by spawned workers, 8 MiB page cache.

    Parent hashes the entire derived file once. Each process checks its exact
    file/stat identity and every accessed JSON row SHA, without materializing
    the full record/cache/mask/foreground dictionaries. No source array is in it.
    """
    def __init__(self,reference,identity,header):
        self.reference=dict(reference);self.identity=tuple(identity);self.header=header
        self.connection=None;self.pid=None;self.last_sid=None;self.last_row=None
    def __getstate__(self):
        result=dict(self.__dict__);result.update(connection=None,pid=None,last_sid=None,last_row=None)
        return result
    def check(self):
        require(_metadata_identity_031(self.reference['path'])==self.identity,'WORKER_METADATA_CHANGED')
    def connect(self):
        self.check()
        if self.connection is None or self.pid!=os.getpid():
            self.connection=sqlite3.connect(Path(self.reference['path']).as_uri()+'?mode=ro&immutable=1',uri=True)
            self.connection.execute('PRAGMA query_only=ON');self.connection.execute('PRAGMA cache_size=-8192')
            self.connection.execute('PRAGMA mmap_size=0')
            stored=self.connection.execute('SELECT value FROM metadata WHERE key=?',('header',)).fetchone()
            require(stored is not None and json.loads(stored[0])==self.header,'WORKER_METADATA_HEADER_DRIFT')
            self.pid=os.getpid();self.last_sid=None;self.last_row=None
        return self.connection
    def row(self,sid):
        connection=self.connect()
        if self.last_sid!=sid:
            result=connection.execute('SELECT payload,sha256 FROM samples WHERE sample_id=?',(sid,)).fetchone()
            if result is None:raise KeyError(sid)
            payload=result[0]
            require(hashlib.sha256(payload).hexdigest()==result[1],'WORKER_METADATA_ROW_SHA_DRIFT')
            row=json.loads(payload)
            require(row['record']['sample_id']==sid,'WORKER_METADATA_ROW_ID_DRIFT')
            self.last_sid=sid;self.last_row=row
        self.check()
        return self.last_row


class _MetadataMap031(Mapping):
    def __init__(self,reader,field,sample_ids):self.reader,self.field,self.sample_ids=reader,field,sample_ids
    def __getitem__(self,sid):
        value=self.reader.row(sid).get(self.field)
        if value is None:raise KeyError(sid)
        return value
    def __iter__(self):return iter(self.sample_ids)
    def __len__(self):return len(self.sample_ids)


class _MetadataRecords031(Sequence):
    def __init__(self,reader,sample_ids):self.reader,self.sample_ids=reader,sample_ids
    def __len__(self):return len(self.sample_ids)
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        return self.reader.row(self.sample_ids[index])['record']


def _small_manifest_031(value):
    return {k:v for k,v in value.items() if k not in ('sample_support_by_id',)}


class WholeROIDataset(Dataset):
    def __init__(self, bundle, split, *, scale=1.5, include_native=False, ids=None,
                 maximum_side=3232, maximum_pixels=10445824, verify_cache_hash=True, prepare_fn=None, storage_dtype='float32', exact_geometry_table=None):
        require(split in ('train','validation'), 'TRAIN_OR_VALIDATION_REQUIRED')
        require(storage_dtype == 'float32', 'TRAINING_WHOLE_ROI_FP32_REQUIRED')
        require(type(verify_cache_hash) is bool, 'EXPLICIT_CACHE_HASH_POLICY_REQUIRED')
        self.bundle, self.split, self.scale = bundle, split, scale
        self.include_native = include_native
        self.maximum_side, self.maximum_pixels = maximum_side, maximum_pixels
        self.verify_cache_hash = verify_cache_hash
        if prepare_fn is None:
            from gray_roi_030 import prepare_whole_roi
            prepare_fn = prepare_whole_roi
        self.prepare = prepare_fn
        permitted = (bundle.selection[split+'_sample_ids'] if bundle.selection is not None
                     else [r['sample_id'] for r in bundle.records if r['split'] == split])
        self.sample_ids = list(permitted if ids is None else ids)
        require(self.sample_ids and len(set(self.sample_ids)) == len(self.sample_ids)
                and set(self.sample_ids).issubset(permitted), 'UNIQUE_IDS_MUST_BE_IN_BOUND_SPLIT_SELECTION')
        self.records = [bundle.by_id[sid] for sid in self.sample_ids]
        self.worker_metadata_031=None
        self.exact_geometry_table_034=exact_geometry_table
        self.exact_geometry_rows_034=None
        self.exact_geometry_binding_034=None if exact_geometry_table is None else dict(exact_geometry_table.binding)
        if exact_geometry_table is not None:
            for record in self.records:exact_geometry_table.assert_record(record)

    def prepare_worker_metadata(self,path):
        """Explicitly publish selected-row-only derived metadata before spawn.

        Call once for a persistent train or validation dataset. Worker payloads
        then contain no full100k bundle/index dictionaries. The parent retains
        its original validated bundle for contracts, plans and evaluations.
        This writes a NEW metadata file only; source caches/NPZ are not opened.
        """
        require(self.worker_metadata_031 is None,'WORKER_METADATA_ALREADY_PREPARED')
        path=Path(path).resolve()
        require(not path.exists(),'NEW_EXCLUSIVE_WORKER_METADATA_PATH_REQUIRED')
        cache=self.bundle.cache;store=self.bundle.support_store
        require(hasattr(store,'original_store') and hasattr(store,'foreground_entries')
                and hasattr(cache,'entries'),'FROZEN_FOREGROUND_AND_CACHE_STORE_REQUIRED')
        header=dict(schema='eafd.cnn031.readonly_worker_metadata.v1',records=len(self.records),split=self.split,
            exact_geometry_binding_034=self.exact_geometry_binding_034,
            ordered_sample_ID_sha256=hashlib.sha256(_metadata_json_031(self.sample_ids)).hexdigest(),
            source_contract_sha256=hashlib.sha256(_metadata_json_031(self.bundle.contract)).hexdigest(),
            source_arrays_read=False,source_modified=False,SQLite_page_cache_bytes_per_worker=8*1024*1024,
            worker_full_raw_rehash=False,worker_row_SHA_and_stat_identity_checks=True)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb'):pass
        connection=sqlite3.connect(str(path))
        try:
            connection.execute('PRAGMA journal_mode=DELETE');connection.execute('PRAGMA synchronous=FULL')
            connection.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value BLOB NOT NULL)')
            connection.execute('CREATE TABLE samples(sample_id TEXT PRIMARY KEY,ordinal INTEGER UNIQUE NOT NULL,payload BLOB NOT NULL,sha256 TEXT NOT NULL)')
            connection.execute('INSERT INTO metadata VALUES(?,?)',('header',_metadata_json_031(header)))
            for index,record in enumerate(self.records):
                sid=record['sample_id']
                payload=_metadata_json_031(dict(record=record,cache_entry=cache.entries[sid],
                    support_entry=store.original_store.entries[sid],foreground_entry=store.foreground_entries[sid],
                    selected_row=self.bundle.selected_rows.get(sid),
                    exact_geometry_row_034=None if self.exact_geometry_table_034 is None else self.exact_geometry_table_034.assert_record(record)))
                connection.execute('INSERT INTO samples VALUES(?,?,?,?)',(sid,index,payload,hashlib.sha256(payload).hexdigest()))
            connection.commit()
            require(connection.execute('SELECT count(*) FROM samples').fetchone()[0]==len(self.records),'WORKER_METADATA_COUNT_DRIFT')
        finally:connection.close()
        reference=raw_pin(path);identity=_metadata_identity_031(path)
        require(identity[2]==reference['bytes'],'WORKER_METADATA_SIZE_DRIFT')
        self.worker_metadata_031=dict(reference=reference,identity=identity,header=header)
        return dict(**self.worker_metadata_031,parent_bundle_preserved=True,source_arrays_read=False)

    def __getstate__(self):
        state=dict(self.__dict__)
        metadata=self.worker_metadata_031
        if metadata is None:
            require(self.exact_geometry_table_034 is None,'EXACT_GEOMETRY_REQUIRES_SHARED_WORKER_METADATA_BEFORE_SPAWN')
            return state
        reader=_WorkerMetadata031(metadata['reference'],metadata['identity'],metadata['header'])
        reader.check();ids=tuple(self.sample_ids)
        source=self.bundle;cache=copy.copy(source.cache);store=copy.copy(source.support_store)
        original=copy.copy(store.original_store)
        cache.entries=_MetadataMap031(reader,'cache_entry',ids)
        original.entries=_MetadataMap031(reader,'support_entry',ids)
        original.manifest=_small_manifest_031(original.manifest)
        store.original_store=original;store.entries=original.entries
        store.manifest=_small_manifest_031(store.manifest)
        # The parent has already raw-verified the complete foreground release
        # manifest and materialized its domain contract. Worker get() needs only
        # this small visibility reference, never its full100k audit dictionaries.
        store.foreground_manifest={'numeric_target_visibility_review_ref':
            copy.deepcopy(source.support_store.foreground_manifest['numeric_target_visibility_review_ref'])}
        store.foreground_entries=_MetadataMap031(reader,'foreground_entry',ids)
        state['records']=_MetadataRecords031(reader,ids);state['sample_ids']=ids
        state['exact_geometry_table_034']=None
        state['exact_geometry_rows_034']=(_MetadataMap031(reader,'exact_geometry_row_034',ids)
            if self.exact_geometry_binding_034 is not None else None)
        state['bundle']=SimpleNamespace(weights=copy.deepcopy(source.weights),cache=cache,support_store=store,
            selected_rows=_MetadataMap031(reader,'selected_row',ids))
        return state

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]; sid = record['sample_id']
        native = self.bundle.support_store.get(record)
        rgb = self.bundle.cache.get(record, verify_hash=self.verify_cache_hash)
        roi, target, valid = native['foreground_roi'], native['target'], native['derived_reference_valid']
        shape = tuple(record['native_shape_hw'])
        require(isinstance(rgb,np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == (*shape,3), 'BOUND_NATIVE_RGB_DIFFERS')
        require(roi.dtype == target.dtype == valid.dtype == np.bool_ and roi.shape == shape
                and target.shape == valid.shape == (4,*shape), 'BOUND_NATIVE_MASK_SHAPES_DIFFER')
        require(native['reference_authority_policy'] == POLICY, 'BOUND_NATIVE_AUTHORITY_DIFFERS')
        observed_start=1 if record['image_class']==0 else 0
        require((observed_start==0 or not valid[0].any())
                and np.array_equal(valid[observed_start:],np.broadcast_to(roi,valid[observed_start:].shape)),
                'COMPLETE_CANDIDATE_VALID_DOMAIN_DIFFERS')
        selected = self.bundle.selected_rows.get(sid)
        if selected is not None:
            counts = {f: None if i==0 and record['image_class']==0 else int(target[i].sum()) for i,f in enumerate(FACTORS)}
            require(counts == selected['source_factor_core_counts'], 'SELECTED_SOURCE_CORES_DIFFER')
            require(all(native['support_ref'][k] == selected['remote_support_ref'][k] for k in ('sha256','bytes')), 'SELECTED_SUPPORT_IDENTITY_DIFFERS')
        view = self.prepare(rgb, roi, scale=self.scale, storage_dtype='float32', target=target, valid=valid,
                            image_class=record['image_class'], maximum_side=self.maximum_side, maximum_pixels=self.maximum_pixels)
        scores, score_valid = score_tensors(record, self.bundle.weights)
        entry = self.bundle.cache.entries[sid]
        source_refs = dict(original_RGB_ref=dict(record['image_ref']), mapped_RGB_ref=dict(entry['source_image_ref']),
                           native_cache_ref=dict(entry['cache_ref']), support_ref=dict(native['support_ref']),
                           foreground_ref=dict(native['foreground_ref']), source_record_ref=record.get('record_ref'))
        result = dict(image=torch.from_numpy(view['image']), feature_valid=torch.from_numpy(view['feature_valid']),
            mask_target=torch.from_numpy(view['mask_target']), mask_valid=torch.from_numpy(view['mask_valid']),
            scores_target=scores, scores_valid=score_valid, sample_id=sid, image_class=record['image_class'],
            split=self.split, ancestor_groups=list(record['ancestor_groups']), geometry=view['geometry'],
            source_refs=source_refs, source_rgb_path=record['image_path'],
            native_positive_pixels=[0 if j<observed_start else int(np.count_nonzero(target[j]&roi)) for j in range(4)],
            native_valid_pixels=[0 if j<observed_start else view['geometry']['native_roi_pixels'] for j in range(4)])
        if self.include_native:
            result['native'] = dict(rgb=np.array(rgb,copy=True), roi=roi.copy(), mask_target=target.copy(),
                                    mask_valid=valid.copy(), source_hold=native['hold'].copy())
        if self.exact_geometry_binding_034 is not None:
            from exact_geometry_plan_034 import assert_item_geometry
            expected=(self.exact_geometry_table_034.assert_record(record) if self.exact_geometry_table_034 is not None
                else self.exact_geometry_rows_034[sid])
            assert_item_geometry(result,expected)
            result['exact_geometry_checked_034']=True
        self.bundle.cache.verify_unchanged(record)
        return result


def collate_whole_roi(items):
    """Keep variable spatial sizes; no hidden resize/pad to another sample's shape."""
    require(isinstance(items, list), 'LIST_COLLATION_REQUIRED')
    return items


def microbatch(item, device='cpu'):
    """One image per forward; only model/loss tensors move, native payload stays CPU."""
    keys = ('image','feature_valid','scores_target','scores_valid','mask_target','mask_valid')
    result = {k:item[k].unsqueeze(0).to(device) for k in keys}
    result['sample_id'] = item['sample_id']
    result['image_class'] = torch.tensor([item['image_class']],dtype=torch.int64,device=device)
    return result


def batch_whole_roi(items, device='cpu'):
    """Make ONE real B-image tensor, padding only bottom/right batch space.

    The model sees B images in one forward. These images are never spatial
    tiles. Each original geometry is carried in spatial_shapes, so context
    pooling cannot move its bins when a larger unrelated image joins the batch.
    Batch padding is zero RGB, false ROI, false factor validity, and therefore
    has no authority in model pooling, attention, supervision or metrics.
    """
    require(isinstance(items, (list, tuple)) and len(items)>0, 'NONEMPTY_WHOLE_ROI_BATCH_REQUIRED')
    shapes=[]
    for item in items:
        image=item['image'];h,w=image.shape[-2:]
        require(image.ndim==3 and image.shape[0]==1 and image.is_floating_point(), 'FLOAT_CHW_GRAYSCALE_REQUIRED')
        require(item['feature_valid'].shape==(1,h,w) and item['feature_valid'].dtype==torch.bool, 'MATCHED_BOOLEAN_ROI_REQUIRED')
        require(item['mask_target'].shape==item['mask_valid'].shape==(4,h,w) and item['mask_valid'].dtype==torch.bool, 'MATCHED_FACTOR_MASK_VALIDITY_REQUIRED')
        require(item['scores_target'].shape==item['scores_valid'].shape==(5,) and item['scores_valid'].dtype==torch.bool, 'FIVE_SCORE_FIELDS_REQUIRED')
        require(image.device.type=='cpu' and item['feature_valid'].device.type=='cpu', 'COLLATE_CPU_ITEMS_BEFORE_DEVICE_TRANSFER')
        require(image.dtype==items[0]['image'].dtype and item['mask_target'].dtype==items[0]['mask_target'].dtype, 'CONSISTENT_BATCH_STORAGE_DTYPES_REQUIRED')
        shapes.append((h,w))
    height=max(h for h,w in shapes);width=max(w for h,w in shapes);size=len(items)
    result=dict(image=torch.zeros((size,1,height,width),dtype=items[0]['image'].dtype),
        feature_valid=torch.zeros((size,1,height,width),dtype=torch.bool),
        mask_target=torch.zeros((size,4,height,width),dtype=items[0]['mask_target'].dtype),
        mask_valid=torch.zeros((size,4,height,width),dtype=torch.bool),
        scores_target=torch.stack([item['scores_target'] for item in items]),
        scores_valid=torch.stack([item['scores_valid'] for item in items]),
        image_class=torch.tensor([int(item['image_class']) for item in items],dtype=torch.int64),
        spatial_shapes=torch.tensor(shapes,dtype=torch.int64),
        sample_ids=[item['sample_id'] for item in items],
        batch_padding_contract='whole_gray_roi_grouped_original_shapes_030_v1')
    for i,(item,(height_i,width_i)) in enumerate(zip(items,shapes)):
        for key in ('image','feature_valid','mask_target','mask_valid'):
            result[key][i,:,:height_i,:width_i].copy_(item[key])
    for key in ('image','feature_valid','mask_target','mask_valid','scores_target','scores_valid','image_class'):
        result[key]=result[key].to(device,non_blocking=True)
    if any('exact_geometry_checked_034' in item for item in items):
        require(all(item.get('exact_geometry_checked_034') is True for item in items),'MIXED_OR_UNVERIFIED_EXACT_GEOMETRY_BATCH')
        result['exact_geometry_checked_034']=True
    # Keep tiny shape metadata on CPU; the model uses it to select context bins.
    return result


def collate_batched_whole_roi(items):
    """DataLoader worker-compatible true-batch collation (CPU tensors only)."""
    return batch_whole_roi(items, device='cpu')


class EqualDisjointDistributedSampler(Sampler):
    """Exact disjoint shards, equal lengths, no duplicates/drops. N%world must be0.

    Pair with drop_last=False. If N is not divisible, equality+no repeats+no loss
    is impossible; fail before training rather than using DistributedSampler padding.
    """
    def __init__(self, dataset, num_replicas, rank, *, shuffle=True, seed=20261009):
        self.n = len(dataset)
        require(type(num_replicas) is int and num_replicas > 0 and type(rank) is int and 0 <= rank < num_replicas, 'VALID_DISTRIBUTED_RANK_REQUIRED')
        require(self.n > 0 and self.n % num_replicas == 0, 'EXACT_EQUAL_SHARDS_REQUIRE_DIVISIBLE_DATASET_NO_PAD_OR_DROP')
        self.num_replicas, self.rank, self.shuffle, self.seed, self.epoch = num_replicas, rank, shuffle, seed, 0
    def set_epoch(self, epoch):
        require(type(epoch) is int and epoch >= 0, 'NONNEGATIVE_EPOCH_REQUIRED')
        self.epoch = epoch
    def _order(self):
        return torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist() if self.shuffle else list(range(self.n))
    def __iter__(self):
        return iter(self._order()[self.rank::self.num_replicas])
    def __len__(self):
        return self.n//self.num_replicas


class DisjointGlobalBatchSampler(Sampler):
    """Equal number of rank step slots, all real IDs exactly once, explicit tail.

    Last local batch lengths may differ. Empty rank slots are rejected by default.
    allow_empty_rank_slots=True requires trainer support for synchronized zero-weight
    work, matching collectives/backward and global valid-count normalization. Merely
    skipping an empty rank or averaging rank-local means is not supported/safe.
    """
    def __init__(self, dataset, num_replicas, rank, local_batch_size, *, shuffle=True,
                 seed=20261009, allow_empty_rank_slots=False):
        self.n=len(dataset)
        require(type(num_replicas) is int and num_replicas>0 and type(rank) is int and 0<=rank<num_replicas,
                'VALID_DISTRIBUTED_RANK_REQUIRED')
        require(type(local_batch_size) is int and local_batch_size>0 and self.n>0,'POSITIVE_GLOBAL_BATCH_REQUIRED')
        self.num_replicas,self.rank,self.local_batch_size=num_replicas,rank,local_batch_size
        self.shuffle,self.seed,self.epoch=shuffle,seed,0
        self.global_batch_size=num_replicas*local_batch_size
        self.allow_empty_rank_slots=allow_empty_rank_slots
        tail=self.n%self.global_batch_size
        require(allow_empty_rank_slots or not(0<tail<num_replicas), 'EMPTY_RANK_TAIL_REQUIRES_EXPLICIT_TRAINER_SUPPORT')
    def set_epoch(self, epoch):
        require(type(epoch) is int and epoch>=0,'NONNEGATIVE_EPOCH_REQUIRED');self.epoch=epoch
    def __len__(self):
        return math.ceil(self.n/self.global_batch_size)
    def __iter__(self):
        order=torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist() if self.shuffle else list(range(self.n))
        for start in range(0,self.n,self.global_batch_size):
            yield order[start:start+self.global_batch_size][self.rank::self.num_replicas]
    def batch_metadata(self, step):
        require(type(step) is int and 0<=step<len(self),'VALID_GLOBAL_STEP_REQUIRED')
        count=min(self.global_batch_size,self.n-step*self.global_batch_size)
        local=len(range(self.rank,count,self.num_replicas))
        return dict(global_sample_count=count,local_sample_count=local,empty_rank_slot=local==0,
                    normalize_losses_by_global_observed_target_counts=True,
                    requires_synchronized_empty_rank_work=0<count<self.num_replicas)
