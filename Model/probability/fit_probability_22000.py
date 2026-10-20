"""CPU-only detached seven-head probability fit for the current native22k split.

The exact legacy numerical feature/logistic/metric functions are byte-bound
from the frozen sibling package. This version changes the dataset interface
and reports the actual image-ID split, observed negative C0, and donor overlap.
No CNN, optimizer, image, mask, original artifact, or running pipeline is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re

import numpy as np

SPEC_SCHEMA = 'eafd.native22k.probability_fit_spec.v1'
READOUT_SCHEMA = 'eafd.native22k.detached_probability_readout.v1'
BUNDLE_SCHEMA = 'eafd.native22k.detached_seven_head_probability.v1'
HEAD_NAMES = ('C_score_conditional','F_score_conditional','G_score_conditional',
              'D_score_conditional','weighted_sum','joint_linear','joint_quadratic')
FACTORS = ('C','F','G','D')
PRIMARY = 'weighted_sum'
WEIGHTS = {'C':5.3907350237794,'F':2.3103150101911716,
           'G':2.3103150101911716,'D':.7701050033970571}
MAX_SUM = math.fsum(WEIGHTS.values())
COUNTS = {'train':{'total':19800,'class0':1800,'class1':18000},
          'validation':{'total':2200,'class0':200,'class1':2000}}
FIT_CONFIG = {'l2':.001,'max_steps':500,'tolerance':1e-8}
MATH_SHA = '864509fa45dfa9642127c07bf82f01a04abd857ac9780fd423c1ae6179c17622'
MATH_BYTES = 24825
INPUT_GEOMETRY = {'scale':1.0,'shape_hw':[2048,2048],
                  'gray_storage':'float32','whole_roi':True,'tiles':0}
_API = None


def require(value, message):
    if not value: raise ValueError(message)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def reference(ref):
    require(isinstance(ref,dict) and isinstance(ref.get('path'),str) and ref['path'], 'RAW_REF_PATH_REQUIRED')
    require(isinstance(ref.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',ref['sha256'])
            and type(ref.get('bytes')) is int and ref['bytes'] > 0, 'RAW_REF_SHA_BYTES_REQUIRED')
    return {k:ref[k] for k in ('path','sha256','bytes')}


def raw_pin(path, expected=None, *, return_raw=False):
    path=Path(path)
    require(path.is_file() and not path.is_symlink(), 'REGULAR_NON_SYMLINK_FILE_REQUIRED')
    before=path.stat(); h=hashlib.sha256();parts=[];size=0
    ident=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    with path.open('rb') as stream:
        require(ident(os.fstat(stream.fileno())) == ident(before), 'FILE_CHANGED_BEFORE_READ')
        for part in iter(lambda:stream.read(4*1024**2),b''):
            h.update(part);size+=len(part)
            if return_raw: parts.append(part)
        require(ident(os.fstat(stream.fileno())) == ident(before), 'FILE_CHANGED_DURING_READ')
    require(ident(path.stat()) == ident(before), 'FILE_CHANGED_AFTER_READ')
    ref={'path':str(path.resolve()),'sha256':h.hexdigest(),'bytes':size}
    if expected is not None:
        require(ref == reference(expected), 'RAW_REFERENCE_DRIFT')
    return (ref,b''.join(parts)) if return_raw else ref


def parse_json(raw):
    def pairs(items):
        out={}
        for key,value in items:
            require(key not in out,'DUPLICATE_JSON_KEY');out[key]=value
        return out
    return json.loads(raw,object_pairs_hook=pairs,
                      parse_constant=lambda _:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def bound_json(ref):
    actual,raw=raw_pin(ref['path'],ref,return_raw=True)
    return parse_json(raw),actual


def math_ref():
    path=Path(__file__).resolve().parent.parent/'package/probability_scores_003.py'
    return raw_pin(path,{'path':str(path),'sha256':MATH_SHA,'bytes':MATH_BYTES})


def math_api():
    global _API
    ref=math_ref()
    if _API is None:
        spec=importlib.util.spec_from_file_location('_native22k_exact_legacy_probability003',ref['path'])
        _API=importlib.util.module_from_spec(spec);spec.loader.exec_module(_API)
    return _API


def check_split(split_doc):
    all_ids={f'positive_{i:06d}' for i in range(20000)} | {f'negative_{i:06d}' for i in range(2000)}
    ids={}
    for name,count in COUNTS.items():
        values=split_doc[name+'_ids']
        require(isinstance(values,list) and len(values)==count['total'] and len(set(values))==len(values)
                and all(isinstance(v,str) and re.fullmatch('(positive|negative)_[0-9]{6}',v) for v in values),
                'EXACT_UNIQUE_SPLIT_IDS_REQUIRED:'+name)
        require(sum(v.startswith('positive_') for v in values)==count['class1']
                and sum(v.startswith('negative_') for v in values)==count['class0'], 'STRATIFIED_SPLIT_COUNTS_DIFFER')
        ids[name]=set(values)
    require(not(ids['train'] & ids['validation']) and ids['train']|ids['validation']==all_ids,
            'EXACT_DISJOINT_IMAGE_ID_SPLIT_REQUIRED')
    return ids


def _finite_number(value, low, high):
    return type(value) in (int,float) and math.isfinite(value) and low<=value<=high


def _parse_readout(doc, name, wanted_ids, expected):
    require(doc.get('schema')==READOUT_SCHEMA and doc.get('split')==name, 'DECLARED_READOUT_SPLIT_REQUIRED')
    for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref','source_completion_ref'):
        require(reference(doc[key])==reference(expected[key]), 'READOUT_BINDING_DRIFT:'+key)
    for key in ('input_geometry','transform_config','inference_precision'):
        require(doc[key]==expected[key], 'READOUT_TRANSFORM_OR_PRECISION_DRIFT:'+key)
    require(doc['input_geometry']==INPUT_GEOMETRY, 'NATIVE2048_INPUT_REQUIRED')
    rows=doc['rows'];require(isinstance(rows,list) and len(rows)==COUNTS[name]['total'], 'EXACT_READOUT_COUNT_REQUIRED')
    seen=set();scores=[];labels=[];targets=[];groups=[];source_refs=[]
    for row in rows:
        sid=row['sample_id'];cls=row['image_class']
        require(sid in wanted_ids and sid not in seen, 'READOUT_DUPLICATE_OR_WRONG_SPLIT_ID')
        require(type(cls) is int and cls in (0,1) and sid.startswith('positive_')==bool(cls), 'READOUT_ID_CLASS_DIFFERS')
        seen.add(sid)
        score=row['factor_scores'];target=row['factor_targets']
        require(isinstance(score,dict) and set(score)==set(FACTORS)
                and isinstance(target,dict) and set(target)==set(FACTORS), 'FOUR_FACTOR_SCORES_AND_TARGETS_REQUIRED')
        values=[score[f] for f in FACTORS];truth=[target[f] for f in FACTORS]
        require(all(_finite_number(x,0,1) for x in values+truth), 'FINITE_ALL_OBSERVED_NORMALIZED_SCORES_REQUIRED')
        require(cls!=0 or truth[0]==0, 'NEGATIVE_C_TARGET_MUST_BE_OBSERVED_ZERO')
        weighted=math.fsum(WEIGHTS[f]*score[f] for f in FACTORS)
        gtweighted=math.fsum(WEIGHTS[f]*target[f] for f in FACTORS)
        for field,value in (('weighted_sum',weighted),('normalized_weighted_sum',weighted/MAX_SUM),
                            ('weighted_sum_target',gtweighted),('normalized_weighted_sum_target',gtweighted/MAX_SUM)):
            require(_finite_number(row[field],0,MAX_SUM if 'normalized' not in field else 1)
                    and math.isclose(row[field],value,rel_tol=0,abs_tol=2e-6 if 'target' not in field else 1e-12),
                    'CANONICAL_SUM_OR_TARGET_MISMATCH:'+field)
        gs=row['ancestor_groups']
        require(isinstance(gs,list) and gs and all(isinstance(g,str) and g for g in gs)
                and len(gs)==len(set(gs)), 'ACTUAL_NONEMPTY_UNIQUE_SOURCE_ANCESTRY_REQUIRED')
        source_refs.append(reference(row['source_metadata_ref']))
        scores.append(values);targets.append(truth);labels.append(cls);groups.append(list(gs))
    require(seen==wanted_ids, 'COMPLETE_READOUT_SPLIT_COVERAGE_REQUIRED')
    y=np.asarray(labels,dtype=np.int64)
    require(int((y==0).sum())==COUNTS[name]['class0'] and int((y==1).sum())==COUNTS[name]['class1'],
            'EXACT_READOUT_CLASS_COUNTS_REQUIRED')
    return {'rows':rows,'scores':np.asarray(scores,dtype=np.float64),'labels':y,
            'targets':np.asarray(targets,dtype=np.float64),'groups':groups,'source_refs':source_refs,
            'sample_ids':[row['sample_id'] for row in rows]}


def validate_readouts(train_doc,val_doc,split_doc,expected_refs):
    ids=check_split(split_doc)
    train=_parse_readout(train_doc,'train',ids['train'],expected_refs)
    val=_parse_readout(val_doc,'validation',ids['validation'],expected_refs)
    require(not(set(train['sample_ids']) & set(val['sample_ids'])), 'TRAIN_VALIDATION_ID_LEAKAGE')
    return train,val


def fit_heads(scores,labels,*,l2=.001,max_steps=500,tolerance=1e-8):
    """Exact immutable legacy numerical math; no validation input is accepted."""
    api=math_api();a=api._scores(scores);y=api._labels(labels,len(a))
    require(bool((y==0).any()) and bool((y==1).any()), 'BOTH_TRAIN_CLASSES_REQUIRED')
    require(type(l2) in (int,float) and math.isfinite(l2) and l2>0
            and type(max_steps) is int and 1<=max_steps<=500
            and type(tolerance) in (int,float) and math.isfinite(tolerance) and tolerance>0,
            'FINITE_POSITIVE_FIT_CONFIG_REQUIRED')
    heads={name:api._fit_logistic(api._raw_features(name,a,WEIGHTS),y,float(l2),max_steps,float(tolerance))
           for name in HEAD_NAMES}
    require(set(heads)==set(HEAD_NAMES) and all(h['converged'] is True for h in heads.values()),
            'ALL_SEVEN_ACTUAL_HEADS_MUST_CONVERGE')
    return heads


def predict_heads(bundle,scores):
    require(bundle['schema']==BUNDLE_SCHEMA and bundle['public_primary']==PRIMARY
            and bundle['factor_weights']==WEIGHTS and bundle['head_names']==list(HEAD_NAMES)
            and set(bundle['heads'])==set(HEAD_NAMES), 'EXACT_SEVEN_HEAD_PUBLIC_PROBABILITY_BUNDLE_REQUIRED')
    if 'inference_contract_sha256' in bundle:
        require(bundle['inference_contract_sha256']==inference_contract_digest(bundle),
                'PROBABILITY_COEFFICIENT_OR_BINDING_DRIFT')
    api=math_api()
    # Only the untouched legacy numerical predictor needs its historical alias.
    # No old source-heldout/null-C metadata or public alias is exposed/reused.
    numeric={'schema':api.SCHEMA,'factor_order':list(FACTORS),'primary_head':'joint_quadratic',
             'factor_weights':WEIGHTS,'heads':bundle['heads']}
    result=api.predict_probability_bundle(numeric,scores)
    return {name:result[name] for name in HEAD_NAMES}


def inference_contract_digest(bundle):
    return digest({k:bundle[k] for k in (
        'schema','public_primary','head_names','factor_weights','heads','selected_checkpoint_ref',
        'selected_binding_ref','split_ref','source_completion_ref','transform_config','input_geometry',
        'inference_precision','train_prediction_label_membership_sha256','numeric_math_ref')})


def _score_metrics(parsed):
    score=parsed['scores'];truth=parsed['targets']
    weights=np.asarray([WEIGHTS[f] for f in FACTORS])
    matrix=np.column_stack((score,np.sum(score*weights,axis=1)/MAX_SUM))
    target=np.column_stack((truth,np.sum(truth*weights,axis=1)/MAX_SUM))
    errors=np.abs(matrix-target);classes={}
    for c in (0,1):
        selected=parsed['labels']==c;mae=errors[selected].mean(0)
        classes[str(c)]={'images':int(selected.sum()),'observed_target_counts':[int(selected.sum())]*5,
                         'MAE':dict(zip((*FACTORS,'normalized_weighted_sum'),map(float,mae))),
                         'mean_five_score_MAE':float(mae.mean())}
    return {'negative_C':'observed_zero','complete_sum':'observed_all_classes','per_class':classes,
            'balanced_score_MAE':float(np.mean([classes[str(c)]['mean_five_score_MAE'] for c in (0,1)]))}


def _prediction_rows(parsed, probabilities):
    result=[]
    for i,row in enumerate(parsed['rows']):
        heads={name:float(probabilities[name][i]) for name in HEAD_NAMES}
        require(all(math.isfinite(v) and 0<=v<=1 for v in heads.values()), 'FINITE_SEVEN_PROBABILITIES_REQUIRED')
        weighted=math.fsum(WEIGHTS[f]*row['factor_scores'][f] for f in FACTORS)
        result.append({'sample_id':row['sample_id'],'class_label':row['image_class'],
            'probabilities':heads,'primary_probability':heads[PRIMARY],
            'initial_frost_probability':heads[PRIMARY],'factor_scores':dict(row['factor_scores']),
            'weighted_sum':weighted,'normalized_weighted_sum':weighted/MAX_SUM,
            'source_metadata_ref':dict(row['source_metadata_ref']),'ancestor_groups':list(row['ancestor_groups'])})
    return result


def fit_probability_bundle(train_doc,val_doc,split_doc,*,checkpoint_ref,binding_ref,split_ref,
                           source_completion_ref,transform_config,input_geometry,inference_precision):
    expected={'selected_checkpoint_ref':reference(checkpoint_ref),'selected_binding_ref':reference(binding_ref),
              'split_ref':reference(split_ref),'source_completion_ref':reference(source_completion_ref),
              'transform_config':transform_config,'input_geometry':input_geometry,'inference_precision':inference_precision}
    train,val=validate_readouts(train_doc,val_doc,split_doc,expected)
    heads=fit_heads(train['scores'],train['labels'],**FIT_CONFIG)
    train_groups={g for row in train['groups'] for g in row};val_groups={g for row in val['groups'] for g in row}
    overlap=sorted(train_groups & val_groups)
    bundle={'schema':BUNDLE_SCHEMA,'created_utc':datetime.now(timezone.utc).isoformat(),
            'public_primary':PRIMARY,'head_names':list(HEAD_NAMES),'factor_order':list(FACTORS),
            'factor_weights':dict(WEIGHTS),'heads':heads,'fit_config':dict(FIT_CONFIG),
            **expected,'train_counts':dict(COUNTS['train']),'reference_prior':float(train['labels'].mean()),
            'train_only_fit':True,'heldout_refit':False,'CNN_weights_updated':False,'factor_weights_refit':False,
            'negative_C_target':'observed_zero','all_five_score_targets_observed':True,
            'evaluation_split_unit':'unique_synthetic_image_id','physical_original_donor_disjoint':False,
            'actual_ancestor_overlap_count':len(overlap),'actual_ancestor_overlap_groups':overlap,
            'probability_semantics':'P(dataset image_class=1 | model-predicted score features) under actual synthetic training mixture',
            'real_world_probability_calibrated':False,'factor_probability_is_causal':False,
            'validation_used_for_CNN_checkpoint_selection':True,'independent_test_claimed':False,
            'numeric_math_ref':math_ref(),
            'train_prediction_label_membership_sha256':digest(sorted([
                [train['sample_ids'][i],train['scores'][i].tolist(),int(train['labels'][i]),sorted(train['groups'][i])]
                for i in range(len(train['scores']))],key=lambda row:row[0]))}
    bundle['inference_contract_sha256']=inference_contract_digest(bundle)
    before=digest(heads)
    train_probs=predict_heads(bundle,train['scores']);val_probs=predict_heads(bundle,val['scores'])
    api=math_api();ones=np.ones(len(val['labels']));y=val['labels'].astype(np.float64)
    metrics={name:api._binary_metrics(val_probs[name],y,ones,.5) for name in HEAD_NAMES}
    prior=api._binary_metrics(np.full(len(y),bundle['reference_prior']),y,ones,.5)
    require(digest(heads)==before, 'VALIDATION_MUTATED_PROBABILITY_COEFFICIENTS')
    report={'schema':'eafd.native22k.image_id_heldout_probability_validation.v1',
        'status':'PASS_NATIVE22K_TRAIN_ONLY_FIT_AND_IMAGE_ID_HELDOUT_EVALUATION',
        'counts':dict(COUNTS['validation']),'public_primary':PRIMARY,'head_names':list(HEAD_NAMES),
        'head_metrics':metrics,'primary_metrics':metrics[PRIMARY],'constant_train_prior_baseline':prior,
        'reference_prior':bundle['reference_prior'],'train_only_fit':True,'heldout_refit':False,
        'threshold':.5,'threshold_selected_on_validation':False,
        'image_id_overlap_count':0,'actual_ancestor_overlap_count':len(overlap),'actual_ancestor_overlap_groups':overlap,
        'train_unique_ancestor_groups':len(train_groups),'validation_unique_ancestor_groups':len(val_groups),
        'evaluation_split_unit':'unique_synthetic_image_id','physical_original_donor_disjoint':False,
        'validation_used_for_CNN_checkpoint_selection':True,'independent_test_claimed':False,
        'real_world_probability_calibrated':False,'factor_probability_is_causal':False,
        'training_score_metrics':_score_metrics(train),'validation_score_metrics':_score_metrics(val),
        'inference_contract_sha256':bundle['inference_contract_sha256'],**expected}
    return bundle,report,_prediction_rows(train,train_probs),_prediction_rows(val,val_probs)


def write_json(path,value):
    raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode()+b'\n'
    with Path(path).open('xb') as stream:
        stream.write(raw);stream.flush();os.fsync(stream.fileno())
    return raw_pin(path)


def run(spec_path,sha256,size):
    spec_ref,raw=raw_pin(spec_path,{'path':str(Path(spec_path).resolve()),'sha256':sha256,'bytes':size},return_raw=True)
    spec=parse_json(raw)
    require(spec['schema']==SPEC_SCHEMA and spec['factor_weights']==WEIGHTS
            and spec['fit_config']==FIT_CONFIG and spec['input_geometry']==INPUT_GEOMETRY
            and spec['inference_precision']=='bf16','EXACT_NATIVE22K_FIT_SPEC_REQUIRED')
    package=Path(__file__).resolve().parent
    require(set(spec['code_refs'])=={p.name for p in package.glob('*.py')},'EXACT_POSTPROCESS_CODE_BINDING_REQUIRED')
    for name,ref in spec['code_refs'].items():
        require(Path(name).name==name and name.endswith('.py'),'FLAT_PROBABILITY_CODE_REF_REQUIRED')
        raw_pin(package/name,{'path':str(package/name),**ref})
    require(reference(spec['math_code_ref'])==math_ref(),'EXACT_FROZEN_PROBABILITY_MATH_REQUIRED')
    source,_=bound_json(spec['source_completion_ref']);binding,_=bound_json(spec['selected_binding_ref'])
    raw_pin(spec['selected_checkpoint_ref']['path'],spec['selected_checkpoint_ref'])
    require(source['training_completed'] is True and source['status'] in (
        'PASS_CNN22K_CONTINUATION_EARLY_STOPPED','PASS_CNN22K_CONTINUATION_MAX_EPOCHS_COMPLETED')
        and source['selected_checkpoint_ref']==spec['selected_checkpoint_ref']
        and source['selected_binding_ref']==spec['selected_binding_ref'], 'EXACT_FINAL_SELECTED_CHECKPOINT_REQUIRED')
    require(binding['split_ref']==spec['split_ref'] and binding['preprocess']==spec['transform_config'],
            'SELECTED_BINDING_SPLIT_OR_TRANSFORM_DRIFT')
    receipt,_=bound_json(spec['readout_completed_ref'])
    require(receipt['status']=='PASS_NATIVE22K_DETACHED_PROBABILITY_READOUT'
            and receipt['readout_completed'] is True and receipt['train_images']==19800
            and receipt['validation_images']==2200,'COMPLETE_NATIVE22K_READOUT_REQUIRED')
    for key in ('source_completion_ref','selected_checkpoint_ref','selected_binding_ref','split_ref',
                'train_readout_ref','validation_readout_ref'):
        require(receipt[key]==spec[key],'READOUT_COMPLETION_BINDING_DRIFT:'+key)
    train,_=bound_json(spec['train_readout_ref']);val,_=bound_json(spec['validation_readout_ref'])
    split,_=bound_json(spec['split_ref'])
    mask_export,_=bound_json(spec['mask_export_completion_ref'])
    require(mask_export['status']=='PASS_NATIVE2048_HELDOUT_VALIDATION_MASK_EXPORT'
            and mask_export['export_completed'] is True and mask_export['images']==2200
            and mask_export['checkpoint_ref']==spec['selected_checkpoint_ref']
            and mask_export['binding_ref']==spec['selected_binding_ref'],
            'MASK_GALLERY_MUST_MATCH_EXACT_SELECTED_CHECKPOINT')
    require(Path(spec['mask_gallery_root']).resolve()==Path(spec['mask_export_completion_ref']['path']).resolve().parent,
            'MASK_GALLERY_ROOT_MUST_BE_BOUND_EXPORT_ROOT')
    require(mask_export['ordered_validation_ids_sha256']==hashlib.sha256(
        ('\n'.join(split['validation_ids'])+'\n').encode()).hexdigest(), 'MASK_GALLERY_SPLIT_COVERAGE_DRIFT')
    manifest,_=bound_json(mask_export['manifest_ref'])
    entries=manifest['entries']
    require(len(entries)==len({row['id'] for row in entries})==2200
            and {row['id'] for row in entries}==set(split['validation_ids'])
            and all(type(row['image_class']) is int and row['image_class'] in (0,1)
                    and row['id'].startswith('positive_')==bool(row['image_class']) for row in entries),
            'EXACT_MASK_GALLERY_HELDOUT_MEMBERSHIP_REQUIRED')
    raw_pin(mask_export['gallery_ref']['path'],mask_export['gallery_ref'])
    bundle,report,train_rows,val_rows=fit_probability_bundle(train,val,split,
        checkpoint_ref=spec['selected_checkpoint_ref'],binding_ref=spec['selected_binding_ref'],
        split_ref=spec['split_ref'],source_completion_ref=spec['source_completion_ref'],
        transform_config=spec['transform_config'],input_geometry=spec['input_geometry'],
        inference_precision=spec['inference_precision'])
    bundle['fit_spec_ref']=spec_ref;bundle['readout_completed_ref']=spec['readout_completed_ref']
    bundle['train_readout_ref']=spec['train_readout_ref'];bundle['validation_readout_ref']=spec['validation_readout_ref']
    out=Path(spec['output_root']);out.mkdir(parents=True,exist_ok=False)
    model_ref=write_json(out/'probability_model.json',bundle)
    validation_ref=write_json(out/'probability_validation.json',report)
    prediction_refs={};validation_predictions=None
    for name,rows in (('train',train_rows),('validation',val_rows)):
        predictions={
            'schema':'eafd.native22k.probability_predictions.v1','split':name,'public_primary':PRIMARY,
            'head_names':list(HEAD_NAMES),'images':len(rows),'class_counts':dict(COUNTS[name]),
            'selected_checkpoint_ref':spec['selected_checkpoint_ref'],'selected_binding_ref':spec['selected_binding_ref'],
            'split_ref':spec['split_ref'],'probability_model_ref':model_ref,
            'inference_contract_sha256':bundle['inference_contract_sha256'],'samples':rows}
        prediction_refs[name]=write_json(out/(name+'_probabilities.json'),predictions)
        if name=='validation':validation_predictions=predictions
    from probability_gallery_22000 import build_probability_gallery
    gallery_metadata={key:spec[key] for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref',
                                             'mask_export_completion_ref')}
    gallery_metadata.update({'probability_model_ref':model_ref,'probability_validation_ref':validation_ref,
        'validation_probabilities_ref':prediction_refs['validation'],'public_primary':PRIMARY,
        'decision_threshold':.5,'ground_truth_label':'class_label',
        'decision_rule':'primary_probability >= 0.5','evaluation_split_unit':'unique_synthetic_image_id',
        'physical_original_donor_disjoint':False})
    gallery=build_probability_gallery(out,validation_predictions,gallery_metadata,spec['mask_gallery_root'])
    gallery_ref=raw_pin(gallery)
    for key in ('source_completion_ref','selected_checkpoint_ref','selected_binding_ref','split_ref',
                'readout_completed_ref','train_readout_ref','validation_readout_ref','math_code_ref','mask_export_completion_ref'):
        raw_pin(spec[key]['path'],spec[key])
    for name,ref in spec['code_refs'].items():raw_pin(package/name,{'path':str(package/name),**ref})
    completion={'status':'PASS_NATIVE22K_TRAIN_ONLY_SEVEN_HEAD_PROBABILITY_COMPLETE',
        'probability_completed':True,'utc':datetime.now(timezone.utc).isoformat(),'fit_spec_ref':spec_ref,
        'train_images':19800,'validation_images':2200,'class_counts':{
            'train':{'0':1800,'1':18000},'validation':{'0':200,'1':2000}},
        'public_primary':PRIMARY,'head_names':list(HEAD_NAMES),'train_only_fit':True,'heldout_refit':False,
        'all_heads_converged':True,'selected_checkpoint_ref':spec['selected_checkpoint_ref'],
        'selected_binding_ref':spec['selected_binding_ref'],'split_ref':spec['split_ref'],
        'source_completion_ref':spec['source_completion_ref'],'readout_completed_ref':spec['readout_completed_ref'],
        'probability_model_ref':model_ref,'probability_validation_ref':validation_ref,
        'train_probabilities_ref':prediction_refs['train'],'validation_probabilities_ref':prediction_refs['validation'],
        'probability_gallery_ref':gallery_ref,'mask_export_completion_ref':spec['mask_export_completion_ref'],
        'actual_ancestor_overlap_count':bundle['actual_ancestor_overlap_count'],
        'evaluation_split_unit':'unique_synthetic_image_id','physical_original_donor_disjoint':False,
        'real_world_probability_calibrated':False,'CNN_weights_or_training_loss_modified':False,
        'numeric_math_ref':math_ref()}
    result=write_json(out/'probability_completed.json',completion)
    print(json.dumps({'status':completion['status'],'completion_ref':result},allow_nan=False))
    return completion


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True)
    parser.add_argument('--sha256',required=True);parser.add_argument('--bytes',required=True,type=int)
    args=parser.parse_args();run(args.spec,args.sha256,args.bytes)


if __name__=='__main__':main()
