"""Fixed Frozen-original minimum -> 50% probability, without another fit.

Only a strictly increasing original weighted-sum cubic-logit curve is accepted.
Exact rational derivative extrema prove monotonicity over the full score range.
The original six diagnostic heads, CNN scores/masks, and source files are kept.
"""
from __future__ import annotations
import argparse
import copy
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
FIT_CODE_SHA='0d8a3b3f03779ebf4414c98516179a9210698dad8164ac3e6451593a0f89f217'
FIT_CODE_BYTES=25418
SPEC_SCHEMA='eafd.native22k.frozen_original_minimum_anchor_spec.v1'
MODEL_SCHEMA='eafd.native22k.frozen_original_minimum_anchored_probability.v1'
_FIT=None


def fit_api():
    global _FIT
    path=ROOT/'probability_package/fit_probability_22000.py'
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=FIT_CODE_SHA or len(raw)!=FIT_CODE_BYTES:
        raise ValueError('FROZEN_SOURCE_PROBABILITY_CODE_DRIFT')
    if _FIT is None:
        spec=importlib.util.spec_from_file_location('_frozen_native22k_fit_code',path)
        _FIT=importlib.util.module_from_spec(spec);spec.loader.exec_module(_FIT)
    return _FIT


def require(value,message):
    if not value:raise ValueError(message)


def rational(value):
    require(type(value) in (int,float) and math.isfinite(value),'FINITE_REAL_COEFFICIENT_REQUIRED')
    return Fraction(value)


def rational_record(value):
    return {'numerator':str(value.numerator),'denominator':str(value.denominator),'float':float(value)}


def head_polynomial(head):
    beta=head['coefficients_intercept_first'];mean=head['feature_mean'];scale=head['feature_scale']
    require(len(beta)==4 and len(mean)==len(scale)==3,'WEIGHTED_SUM_CUBIC_LOGIT_HEAD_REQUIRED')
    b=list(map(rational,beta));m=list(map(rational,mean));s=list(map(rational,scale))
    require(all(v>0 for v in s),'POSITIVE_TRAIN_FEATURE_SCALES_REQUIRED')
    return b,m,s,[b[i+1]/s[i] for i in range(3)]


def prove_monotone_head(head):
    _,_,_,g=head_polynomial(head)
    c,b,a=g[0],2*g[1],3*g[2]
    value=lambda u:a*u*u+b*u+c
    candidates=[('left_endpoint',Fraction(0)),('right_endpoint',Fraction(1))]
    if a:
        vertex=-b/(2*a)
        if 0<vertex<1:candidates.append(('interior_vertex',vertex))
    evaluated=[(name,x,value(x)) for name,x in candidates]
    minimum=min(v for _,_,v in evaluated)
    require(minimum>0,'WEIGHTED_SUM_CURVE_NOT_STRICTLY_MONOTONE_PENDING_USER_DECISION')
    return {'status':'PASS_EXACT_RATIONAL_POSITIVE_DERIVATIVE_FULL_DOMAIN',
        'normalized_score_domain':[0,1],'raw_score_domain':[0,fit_api().MAX_SUM],
        'method':'Exact Fraction arithmetic on serialized binary floats; quadratic derivative extrema are endpoints plus any interior vertex.',
        'derivative_coefficients_A_B_C':[rational_record(v) for v in (a,b,c)],
        'candidates':[{'kind':name,'x':rational_record(x),'derivative':rational_record(v)} for name,x,v in evaluated],
        'minimum_derivative':rational_record(minimum),'strictly_positive':True}


def anchor_probabilities(raw_scores,head,anchor_raw):
    f=fit_api();a=np.asarray(raw_scores,dtype=np.float64)
    require(a.ndim==1 and np.isfinite(a).all() and ((a>=0)&(a<=f.MAX_SUM)).all(),
            'FINITE_RAW_SCORES_IN_FIXED_RANGE_REQUIRED')
    require(type(anchor_raw) in (int,float) and math.isfinite(anchor_raw) and 0<anchor_raw<f.MAX_SUM,
            'INTERIOR_FIXED_FROZEN_ANCHOR_REQUIRED')
    prove_monotone_head(head)
    _,_,_,g=head_polynomial(head);g1,g2,g3=map(float,g)
    u=a/f.MAX_SUM;v=anchor_raw/f.MAX_SUM
    # Factored z(u)-z(v) avoids cancellation at neighboring raw-score floats.
    bracket=g1+g2*(u+v)+g3*(u*u+u*v+v*v)
    delta=(a-anchor_raw)/f.MAX_SUM*bracket
    negative=a<anchor_raw;positive=a>anchor_raw;equal=a==anchor_raw
    # If an ill-conditioned floating evaluation loses the analytically proven
    # sign, evaluate that rare scalar delta using the same exact rational curve.
    bad=(negative & ~(delta<0)) | (positive & ~(delta>0)) | ~np.isfinite(delta)
    for i in np.flatnonzero(bad):
        x=Fraction(float(a[i]))/Fraction(f.MAX_SUM);y=Fraction(anchor_raw)/Fraction(f.MAX_SUM)
        exact=(x-y)*(g[0]+g[1]*(x+y)+g[2]*(x*x+x*y+y*y))
        delta[i]=float(exact)
    probs=f.math_api()._sigmoid(delta)
    probs[equal]=.5
    guards=(negative & ~(probs<.5)) | (positive & ~(probs>.5))
    probs[negative & guards]=np.nextafter(.5,0.)
    probs[positive & guards]=np.nextafter(.5,1.)
    require(np.all(probs[negative]<.5) and np.all(probs[positive]>.5)
            and np.all(probs[equal]==.5),'EXACT_ANCHOR_SIDE_EQUIVALENCE_FAILED')
    require(np.array_equal(probs>=.5,a>=anchor_raw),'PROBABILITY_AND_RAW_SCORE_DECISIONS_DIFFER')
    return probs,{'probability_rounding_side_guards':int(guards.sum()),
                  'exact_rational_logit_fallbacks':int(bad.sum()),
                  'guard_policy':'Only probability values losing the proven side at binary64 rounding are moved to the adjacent float below/above 0.5.'}


def validate_anchor_report(report):
    f=fit_api()
    require(report['schema']=='eafd.frozen_original_minimum_probability_anchor.v1'
            and report['status']=='PASS_AUTHORITATIVE_FROZEN_ORIGINAL_MINIMUM'
            and report['factor_weights']==f.WEIGHTS and report['anchor_probability']==.5
            and report['validation_not_used_to_choose_anchor'] is True
            and report['CNN_scores_or_masks_modified'] is False,'AUTHORITATIVE_FROZEN_ORIGINAL_REPORT_REQUIRED')
    for ref in report['source_refs']:f.raw_pin(ref['path'],ref)
    index,index_ref=f.bound_json(report['metadata_index_ref']);bundle_root=Path(index_ref['path']).parent
    frozen=[row for row in index['rows'] if row['collection']=='Frozen']
    expected={row['id']:row for row in frozen}
    require(len(expected)==len(frozen)==report['original_count'] and len(frozen)>0,
            'ALL_CURRENT_ADMISSIBLE_FROZEN_ORIGINALS_REQUIRED')
    rows={row['sample_id']:row for row in report['rows']}
    require(len(rows)==len(report['rows']) and set(rows)==set(expected),'FROZEN_REPORT_ID_SET_DIFFERS')
    scores={}
    for sid,index_row in expected.items():
        ref=index_row['metadata_ref'];rel=Path(ref['path'])
        require(not rel.is_absolute() and '..' not in rel.parts,'SAFE_PORTABLE_METADATA_REF_REQUIRED')
        path=bundle_root/rel;actual=f.raw_pin(path,{'path':str(path),'sha256':ref['sha256'],'bytes':ref['bytes']})
        require(rows[sid]['source_metadata_ref']==actual,'FROZEN_REPORT_METADATA_BINDING_DIFFERS')
        doc,_=f.bound_json(actual)
        require(doc['collection']=='Frozen' and doc['id']==sid
                and doc['original_image_label']['initial_frost_damage_label']==1
                and doc['combined_score']['complete_vector_available'] is True,
                'COMPLETE_USER_POSITIVE_FROZEN_ORIGINAL_REQUIRED')
        factors=doc['primary_scores']['factor_scores']
        require(set(factors)==set(f.FACTORS) and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1
                                                  for v in factors.values()),'COMPLETE_FINITE_FROZEN_FACTOR_SCORES_REQUIRED')
        raw=doc['combined_score']['weighted_sum'];norm=doc['combined_score']['weighted_sum_normalized_by_fixed_maximum']
        summed=math.fsum(f.WEIGHTS[key]*factors[key] for key in f.FACTORS)
        require(math.isclose(raw,summed,rel_tol=1e-12,abs_tol=1e-12) and norm==raw/f.MAX_SUM,
                'FROZEN_SOURCE_FIXED_WEIGHTED_SUM_DIFFERS')
        require(rows[sid]['factor_scores']==factors and rows[sid]['weighted_sum']==raw
                and rows[sid]['normalized_weighted_sum']==norm,'FROZEN_REPORT_SCORE_DIFFERS_FROM_RAW_METADATA')
        scores[sid]=raw
    anchor=min(scores.values());minimum_ids=sorted(sid for sid,v in scores.items() if v==anchor)
    require(report['anchor_weighted_sum']==anchor and report['anchor_normalized_weighted_sum']==anchor/f.MAX_SUM
            and sorted(report['minimum_sample_ids'])==minimum_ids,'ANCHOR_MUST_EQUAL_ORIGINAL_FROZEN_MINIMUM')
    return {'raw':anchor,'normalized':anchor/f.MAX_SUM,'minimum_sample_ids':minimum_ids,
            'min_ids':minimum_ids,'p_at_anchor':.5,'analytic_monotone':None,
            'original_count':len(frozen),'metadata_index_ref':index_ref,'basis':'minimum of all current admissible Frozen original GT composite scores',
            'historical_expected_count':report.get('historical_expected_count'),
            'unreadable_originals_excluded_per_user_instruction':report.get('unreadable_originals_excluded_per_user_instruction')}


def verify_runtime_report_alias(canonical_report,runtime_report,canonical_ref):
    """Only raw-reference paths may relocate; numerical/source authority stays exact."""
    original=copy.deepcopy(canonical_report);runtime=copy.deepcopy(runtime_report)
    require(runtime.pop('canonical_report_ref',canonical_ref)==canonical_ref,
            'CANONICAL_ANCHOR_REPORT_REFERENCE_DIFFERS')
    def same_except_path(a,b):
        require(set(a)==set(b) and all(a[k]==b[k] for k in a if k!='path'),
                'RUNTIME_REPORT_RAW_IDENTITY_OR_FIELDS_CHANGED')
        b['path']=a['path']
    same_except_path(original['metadata_index_ref'],runtime['metadata_index_ref'])
    require(len(original['source_refs'])==len(runtime['source_refs']), 'RUNTIME_SOURCE_REF_COUNT_CHANGED')
    for a,b in zip(original['source_refs'],runtime['source_refs']):same_except_path(a,b)
    require(len(original['rows'])==len(runtime['rows']), 'RUNTIME_ANCHOR_ROW_COUNT_CHANGED')
    for a,b in zip(original['rows'],runtime['rows']):
        same_except_path(a['source_metadata_ref'],b['source_metadata_ref'])
    require(original==runtime,'RUNTIME_ANCHOR_REPORT_AUTHORITY_CHANGED')
    return True


def make_anchored_model(source_model,anchor,anchor_report_ref,source_model_ref):
    f=fit_api()
    require(source_model['schema']==f.BUNDLE_SCHEMA and source_model['public_primary']=='weighted_sum'
            and source_model['factor_weights']==f.WEIGHTS and source_model['head_names']==list(f.HEAD_NAMES)
            and source_model['inference_contract_sha256']==f.inference_contract_digest(source_model),
            'EXACT_ORIGINAL_FITTED_PROBABILITY_MODEL_REQUIRED')
    original=source_model['heads']['weighted_sum'];proof=prove_monotone_head(original)
    anchor=copy.deepcopy(anchor);anchor['analytic_monotone']=True
    beta,mean,scale,g=head_polynomial(original)
    a=Fraction(anchor['raw'])/Fraction(f.MAX_SUM)
    z_anchor=beta[0]+sum(beta[i+1]*((a**(i+1)-mean[i])/scale[i]) for i in range(3))
    model=copy.deepcopy(source_model);model['schema']=MODEL_SCHEMA
    model['source_probability_model_ref']=source_model_ref
    model['source_weighted_sum_head']=copy.deepcopy(original)
    model['heads']['weighted_sum']['coefficients_intercept_first'][0]=float(beta[0]-z_anchor)
    for key in ('converged','stop_reason','gradient_infinity_norm','final_mean_objective','steps'):
        model['heads']['weighted_sum'].pop(key,None)
    model['heads']['weighted_sum']['source_fit_converged_before_fixed_anchor']=original.get('converged') is True
    model['heads']['weighted_sum']['optimization_after_fixed_anchor_performed']=False
    model['anchor_report_ref']=anchor_report_ref;model['anchor']=copy.deepcopy(anchor)
    model['anchor_probability']=.5;model['monotonicity_proof']=proof
    model['primary_evaluation']='sigmoid(stable factored original_logit(S)-original_logit(Frozen_original_minimum)); exact anchor=.5; binary64 adjacent-side guard'
    model['coefficient_change']='weighted_sum intercept only; other six diagnostic heads unchanged'
    model['post_anchor_fit_performed']=False;model['validation_threshold_optimization']=False
    model['source_inference_contract_sha256']=model.pop('inference_contract_sha256')
    model['inference_contract_sha256']=f.digest({key:model[key] for key in (
        'schema','heads','anchor','anchor_report_ref','source_probability_model_ref',
        'selected_checkpoint_ref','selected_binding_ref','split_ref','source_inference_contract_sha256','primary_evaluation')})
    return model,proof


def recompute_prediction_document(model,source_doc):
    f=fit_api();rows=source_doc['samples'];name=source_doc['split']
    require(source_doc['schema']=='eafd.native22k.probability_predictions.v1' and name in f.COUNTS
            and len(rows)==source_doc['images']==f.COUNTS[name]['total'], 'COMPLETE_SOURCE_PREDICTIONS_REQUIRED')
    for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref'):
        require(source_doc[key]==model[key],'SOURCE_PREDICTION_CHECKPOINT_OR_SPLIT_DRIFT')
    require(source_doc['probability_model_ref']==model['source_probability_model_ref']
            and source_doc['inference_contract_sha256']==model['source_inference_contract_sha256'],
            'SOURCE_PREDICTION_PROBABILITY_MODEL_BINDING_DIFFERS')
    scores=[];seen=set();counts={0:0,1:0}
    for row in rows:
        sid=row['sample_id'];c=row['class_label']
        require(type(c) is int and c in (0,1) and sid.startswith('positive_')==bool(c)
                and sid not in seen,'UNIQUE_SOURCE_ID_AND_CLASS_REQUIRED')
        seen.add(sid);counts[c]+=1
        require(set(row['probabilities'])==set(f.HEAD_NAMES) and all(type(v) in (int,float)
                and math.isfinite(v) and 0<=v<=1 for v in row['probabilities'].values()),'ALL_SEVEN_SOURCE_PROBABILITIES_REQUIRED')
        require(set(row['factor_scores'])==set(f.FACTORS) and all(type(v) in (int,float)
                and math.isfinite(v) and 0<=v<=1 for v in row['factor_scores'].values()),'FOUR_FINITE_SOURCE_FACTOR_SCORES_REQUIRED')
        raw=math.fsum(f.WEIGHTS[k]*row['factor_scores'][k] for k in f.FACTORS)
        require(row['weighted_sum']==raw and row['normalized_weighted_sum']==raw/f.MAX_SUM,
                'PREDICTED_COMPOSITE_SCORE_MUST_STAY_UNCHANGED')
        scores.append(raw)
    require(counts=={0:f.COUNTS[name]['class0'],1:f.COUNTS[name]['class1']},'EXACT_SOURCE_CLASS_COUNTS_REQUIRED')
    probs,guards=anchor_probabilities(scores,model['source_weighted_sum_head'],model['anchor']['raw'])
    output=copy.deepcopy(source_doc)
    output['source_probability_model_ref']=model['source_probability_model_ref']
    output['anchor']=model['anchor'];output['anchor_report_ref']=model['anchor_report_ref']
    output['inference_contract_sha256']=model['inference_contract_sha256']
    output['decision_rule']='weighted_sum >= Frozen original minimum; anchored primary_probability >= 0.5'
    output['source_probabilities_preserved_as_provenance']=True
    for row,p in zip(output['samples'],probs):
        row['source_unanchored_weighted_sum_probability']=row['probabilities']['weighted_sum']
        row['probabilities']['weighted_sum']=float(p)
        row['primary_probability']=row['initial_frost_probability']=float(p)
        row['predicted_label']=int(p>=.5);row['correct']=row['predicted_label']==row['class_label']
    return output,guards


def write_csv(path,document):
    f=fit_api();fields=['sample_id','GT_label','predicted_label','weighted_sum','normalized_weighted_sum',
        'Frozen_minimum_anchor','primary_probability',*('probability_'+name for name in f.HEAD_NAMES)]
    with Path(path).open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in document['samples']:
            writer.writerow({'sample_id':row['sample_id'],'GT_label':row['class_label'],
                'predicted_label':row['predicted_label'],'weighted_sum':row['weighted_sum'],
                'normalized_weighted_sum':row['normalized_weighted_sum'],
                'Frozen_minimum_anchor':document['anchor']['raw'],'primary_probability':row['primary_probability'],
                **{'probability_'+key:value for key,value in row['probabilities'].items()}})
    return f.raw_pin(path)


def run(spec_path,sha256,size):
    f=fit_api();spec_ref,raw=f.raw_pin(spec_path,{'path':str(Path(spec_path).resolve()),'sha256':sha256,'bytes':size},return_raw=True)
    spec=f.parse_json(raw);require(spec['schema']==SPEC_SCHEMA,'EXACT_FROZEN_ANCHOR_SPEC_REQUIRED')
    package=Path(__file__).resolve().parent
    require(set(spec['code_refs'])=={p.name for p in package.glob('*.py')},'EXACT_ISOLATED_ANCHOR_CODE_BINDING_REQUIRED')
    for name,ref in spec['code_refs'].items():f.raw_pin(package/name,{'path':str(package/name),**ref})
    require(spec['source_fit_code_ref']==f.raw_pin(ROOT/'probability_package/fit_probability_22000.py'),
            'FROZEN_PROBABILITY_ADAPTER_BINDING_REQUIRED')
    source,_=f.bound_json(spec['source_probability_completion_ref'])
    require(source['status']=='PASS_NATIVE22K_TRAIN_ONLY_SEVEN_HEAD_PROBABILITY_COMPLETE'
            and source['probability_completed'] is True,'COMPLETED_ORIGINAL_PROBABILITY_REQUIRED')
    mappings={'probability_model_ref':'source_probability_model_ref',
              'train_probabilities_ref':'source_train_probabilities_ref','validation_probabilities_ref':'source_validation_probabilities_ref'}
    for old,new in mappings.items():require(source[old]==spec[new],'SOURCE_PROBABILITY_OUTPUT_BINDING_DRIFT')
    for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref'):
        require(source[key]==spec[key],'EXACT_FINAL_CHECKPOINT_BINDING_REQUIRED');f.raw_pin(spec[key]['path'],spec[key])
    old_model,_=f.bound_json(spec['source_probability_model_ref'])
    completed,_=f.bound_json(old_model['source_completion_ref'])
    require(completed['selected_epoch']==spec['expected_selected_epoch']==28
            and completed['selected_checkpoint_ref']==spec['selected_checkpoint_ref']
            and completed['selected_binding_ref']==spec['selected_binding_ref'],'EXACT_SELECTED_EPOCH28_REQUIRED')
    anchor_doc,_=f.bound_json(spec['anchor_report_ref'])
    canonical_doc,_=f.bound_json(spec['canonical_anchor_report_ref'])
    verify_runtime_report_alias(canonical_doc,anchor_doc,spec['canonical_anchor_report_ref'])
    anchor=validate_anchor_report(anchor_doc)
    out=Path(spec['output_root']);out.mkdir(parents=True,exist_ok=False)
    try:model,proof=make_anchored_model(old_model,anchor,spec['anchor_report_ref'],spec['source_probability_model_ref'])
    except ValueError as exc:
        f.write_json(out/'anchor_rejected.json',{'status':'REJECTED_ANCHOR_PENDING_USER_DECISION',
            'error':str(exc),'anchor':anchor,'anchor_report_ref':spec['anchor_report_ref'],
            'source_probability_model_ref':spec['source_probability_model_ref'],'additional_fit_performed':False})
        raise
    anchor=model['anchor']
    train_source,_=f.bound_json(spec['source_train_probabilities_ref']);val_source,_=f.bound_json(spec['source_validation_probabilities_ref'])
    split,_=f.bound_json(spec['split_ref']);ids=f.check_split(split)
    for doc in (train_source,val_source):
        require({r['sample_id'] for r in doc['samples']}==ids[doc['split']], 'SOURCE_PREDICTION_SPLIT_IDS_DIFFER')
    train,train_guard=recompute_prediction_document(model,train_source)
    val,val_guard=recompute_prediction_document(model,val_source)
    y=np.asarray([r['class_label'] for r in val['samples']],dtype=np.float64)
    metrics={name:f.math_api()._binary_metrics(np.asarray([r['probabilities'][name] for r in val['samples']]),y,np.ones(len(y)),.5)
             for name in f.HEAD_NAMES}
    report={'schema':'eafd.native22k.frozen_anchor_probability_validation.v1',
        'status':'PASS_FIXED_FROZEN_MINIMUM_ANCHOR_EVALUATION','images':2200,'class_counts':{'0':200,'1':2000},
        'public_primary':'weighted_sum','head_metrics':metrics,'primary_metrics':metrics['weighted_sum'],
        'anchor':anchor,'anchor_report_ref':spec['anchor_report_ref'],'monotonicity_proof':proof,
        'probability_rounding':{'train':train_guard,'validation':val_guard},'post_anchor_fit_performed':False,
        'validation_threshold_optimization':False,'threshold':.5,'decision_equivalence':'raw weighted_sum >= Frozen original minimum',
        'evaluation_split_unit':'unique_synthetic_image_id','physical_original_donor_disjoint':False,
        'real_world_probability_calibrated':False,'CNN_scores_masks_or_loss_changed':False,
        **{key:spec[key] for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref')}}
    model_ref=f.write_json(out/'probability_model.json',model)
    report_ref=f.write_json(out/'probability_validation.json',report)
    refs={}
    for name,doc in (('train',train),('validation',val)):
        doc['probability_model_ref']=model_ref
        refs[name]=f.write_json(out/(name+'_probabilities.json'),doc)
        refs[name+'_csv']=write_csv(out/(name+'_probabilities.csv'),doc)
    mask,_=f.bound_json(spec['mask_export_completion_ref'])
    require(mask['status']=='PASS_NATIVE2048_HELDOUT_VALIDATION_MASK_EXPORT' and mask['export_completed'] is True
            and mask['images']==2200 and mask['checkpoint_ref']==spec['selected_checkpoint_ref']
            and mask['binding_ref']==spec['selected_binding_ref'],'SAME_SELECTED_MASK_EXPORT_REQUIRED')
    gallery_path=ROOT/'probability_package/probability_gallery_22000.py'
    require(f.raw_pin(gallery_path)==spec['source_gallery_code_ref'],'FROZEN_GALLERY_CODE_BINDING_REQUIRED')
    sys.path.insert(0,str(gallery_path.parent))
    from probability_gallery_22000 import build_probability_gallery
    metadata={key:spec[key] for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref','mask_export_completion_ref')}
    metadata.update({'public_primary':'weighted_sum','decision_threshold':.5,'anchor':anchor,
        'anchor_report_ref':spec['anchor_report_ref'],'post_anchor_fit_performed':False,
        'probability_model_ref':model_ref,'probability_validation_ref':report_ref,'validation_probabilities_ref':refs['validation']})
    gallery=build_probability_gallery(out,val,metadata,spec['mask_gallery_root'])
    text=Path(gallery).read_text()
    old_sentence='확률 변환은 학습 이미지 19,800장으로만 학습하고, 아래 검증 2,200장은 다시 적합하지 않습니다.'
    require(text.count(old_sentence)==1,'KNOWN_GALLERY_ANCHOR_TEXT_REQUIRED')
    text=text.replace(old_sentence,
        f"곡선의 모양은 학습 이미지 예측으로 정했으며, Frozen 원본 {anchor['original_count']}장의 최소 종합점수 "
        f"{anchor['raw']:.16g}에서 확률이 정확히 50%가 되도록 기준을 고정했습니다. 검증 자료로 기준을 최적화하거나 재학습하지 않았습니다.")
    Path(gallery).write_text(text)
    for key in ('source_probability_completion_ref','source_probability_model_ref','source_train_probabilities_ref',
                'source_validation_probabilities_ref','anchor_report_ref','canonical_anchor_report_ref',
                'selected_checkpoint_ref','selected_binding_ref','split_ref','mask_export_completion_ref',
                'source_fit_code_ref','source_gallery_code_ref'):
        f.raw_pin(spec[key]['path'],spec[key])
    for ref in (*anchor_doc['source_refs'],*(row['source_metadata_ref'] for row in anchor_doc['rows'])):
        f.raw_pin(ref['path'],ref)
    for name,ref in spec['code_refs'].items():f.raw_pin(package/name,{'path':str(package/name),**ref})
    completion={**copy.deepcopy(source),'status':'PASS_FROZEN_MINIMUM_ANCHORED_PROBABILITY_RESULTS','anchor_completed':True,
        'probability_completed':True,'anchored_probability_completed':True,
        'utc':datetime.now(timezone.utc).isoformat(),'spec_ref':spec_ref,'anchor':anchor,
        'anchor_report_ref':spec['anchor_report_ref'],'train_images':19800,'validation_images':2200,
        'canonical_anchor_report_ref':spec['canonical_anchor_report_ref'],
        'class_counts':{'train':{'0':1800,'1':18000},'validation':{'0':200,'1':2000}},
        'head_names':list(f.HEAD_NAMES),'public_primary':'weighted_sum','post_anchor_fit_performed':False,
        'train_only_fit':True,'heldout_refit':False,'calibration_action':'fixed_intercept_shift_only_no_refit',
        'convergence_semantics':'Original train-only seven-head fit converged; anchored intercept is the user-specified fixed score rule, not a new NLL optimum.',
        'other_six_heads_unchanged':True,'strictly_monotone_full_domain':True,'exact_anchor_probability':.5,
        'primary_metrics':metrics['weighted_sum'],'probability_model_ref':model_ref,'probability_validation_ref':report_ref,
        'train_probabilities_ref':refs['train'],'validation_probabilities_ref':refs['validation'],
        'train_CSV_ref':refs['train_csv'],'validation_CSV_ref':refs['validation_csv'],'probability_gallery_ref':f.raw_pin(gallery),
        'source_probability_completion_ref':spec['source_probability_completion_ref'],
        'source_unanchored_probability_completion_ref':spec['source_probability_completion_ref'],
        **{key:spec[key] for key in ('selected_checkpoint_ref','selected_binding_ref','split_ref','mask_export_completion_ref')}}
    ref=f.write_json(out/'probability_completed.json',completion)
    print(json.dumps({'status':completion['status'],'completion_ref':ref},allow_nan=False))
    return completion


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True)
    parser.add_argument('--sha256',required=True);parser.add_argument('--bytes',required=True,type=int)
    a=parser.parse_args();run(a.spec,a.sha256,a.bytes)


if __name__=='__main__':main()
