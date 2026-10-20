"""Approved native2048 mask policy for the actual CNN inference path.

Call apply_policy after native mask restoration and before exporting masks,
scores or probabilities. This module does not load a CNN or prior prediction
rows. It takes only the new native prediction and ROI, removes whole C
components below2322 pixels, computes final-mask scores, then applies the
unchanged normalized cubic with the manual Frozen<=3h minimum at50%.

The policy and relative scorer asset are byte pinned. Provenance paths in the
JSON are records only; runtime dependencies are relative portable assets.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
from scipy import ndimage

FACTORS = ('C', 'F', 'G', 'D')
SHAPE = (2048, 2048)
STRUCTURE = np.ones((3, 3), np.uint8)
POLICY_SHA256 = 'd2a3ab4f0359b08657cf332637c27008411038dc196ba450e04ce7e90afc1c9b'
POLICY_BYTES = 4649
POLICY_CANONICAL_SHA256 = 'c84a2205309a83bc35aeaf32ad018eaf22bd0dca38613b450b2131d5ffaf716d'
SCORER_SHA256 = 'aaa77e657e733e8b6889f4d4c32c6ebd35de25a48c33c3b40007bc2240ba5b9a'
SCORER_BYTES = 13441
WEIGHTS = {'C': 3.6, 'F': .2772378012229406, 'G': 2.3103150101911716, 'D': 1.5402100067941142}
FIXED_MAXIMUM = 7.727762818208227
ANCHOR_RAW = .20712872909028318


def require(value, message):
    if not value:
        raise ValueError(message)


def _pin(path, sha256, size):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'REGULAR_ASSET_REQUIRED:' + str(path))
    before = path.stat(); raw = path.read_bytes(); after = path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) ==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
            'ASSET_CHANGED_DURING_READ:' + str(path))
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == sha256,
            'PINNED_ASSET_DRIFT:' + str(path))
    return raw, {'path':str(path.resolve()),'sha256':sha256,'bytes':size}


def _validate_policy(policy):
    require(isinstance(policy,dict), 'LOAD_POLICY_RESULT_REQUIRED')
    public = {k:v for k,v in policy.items() if k not in ('_runtime_policy_ref','_runtime_root')}
    canonical = json.dumps(public,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    require(hashlib.sha256(canonical).hexdigest() == POLICY_CANONICAL_SHA256,
            'LOADED_POLICY_MODIFIED_OR_UNAPPROVED')
    require(policy['schema'] == 'eafd.current_native_inference_policy.v1' and
            policy['native_resolution_hw'] == list(SHAPE) and policy['factor_order'] == list(FACTORS),
            'APPROVED_NATIVE2048_CFGD_POLICY_REQUIRED')
    require(policy['revised_weights'] == WEIGHTS and
            math.fsum(policy['revised_weights'].values()) == policy['fixed_weight_maximum'] == FIXED_MAXIMUM,
            'EXPLICIT_CURRENT_WEIGHTS_AND_MAXIMUM_REQUIRED')
    require(policy['revised_anchor']['raw'] == ANCHOR_RAW and
            policy['revised_anchor']['minimum_source_ids'] == ['-5_0_4'] and
            policy['revised_anchor']['source_originals'] == 327 and
            policy['revised_anchor']['source_manual_scores_filtered'] is False,
            'UNCHANGED_MANUAL_FROZEN_LE3_MINIMUM_REQUIRED')
    require(policy['c_filter']['minimum_component_area_pixels'] == 2322 and
            policy['c_filter']['connectivity'] == 8 and policy['c_filter']['inclusive_minimum'] is True and
            policy['c_filter']['extent_or_skeleton_exception'] is False and
            policy['category_independent'] is True,
            'UNIFORM_PURE_C_COMPONENT_AREA_GE2322_REQUIRED')
    require(policy.get('_runtime_policy_ref',{}).get('sha256') == POLICY_SHA256 and
            policy['_runtime_policy_ref']['bytes'] == POLICY_BYTES and
            isinstance(policy.get('_runtime_root'),str), 'BOUND_RUNTIME_POLICY_REQUIRED')
    require(policy['scoring_asset'] == {'relative_path':'package/mask_connected_scores_001.py',
        'sha256':SCORER_SHA256,'bytes':SCORER_BYTES}, 'APPROVED_RELATIVE_SCORER_REQUIRED')
    return policy


def load_policy(policy_path=None):
    """Load the exact approved JSON; defaults to the adjacent portable policy."""
    path = Path(policy_path) if policy_path is not None else Path(__file__).resolve().parent.parent/'policy/runtime_policy001.json'
    raw, reference = _pin(path,POLICY_SHA256,POLICY_BYTES)
    policy = json.loads(raw)
    policy['_runtime_policy_ref'] = reference
    policy['_runtime_root'] = str(path.resolve().parent.parent)
    _validate_policy(policy)
    scorer_path = Path(policy['_runtime_root'])/policy['scoring_asset']['relative_path']
    _pin(scorer_path,SCORER_SHA256,SCORER_BYTES)
    return policy


@lru_cache(maxsize=4)
def _load_scoring_asset(path_string):
    path = Path(path_string)
    raw,_ = _pin(path,SCORER_SHA256,SCORER_BYTES)
    name = '_approved_native_inference_mask_geometry_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    # Execute exactly the verified bytes, avoiding a second source read or a
    # cached .pyc whose contents were not covered by the raw-source digest.
    module=types.ModuleType(name);module.__file__=str(path);sys.modules[name]=module
    exec(compile(raw,str(path),'exec'),module.__dict__)
    require(tuple(module.FACTORS) == FACTORS and callable(module.score_from_masks), 'PINNED_SCORER_API_REQUIRED')
    return module


def _roi(value):
    roi = np.asarray(value)
    require(roi.dtype == np.bool_ and roi.shape == SHAPE, 'NONEMPTY_BOOLEAN_NATIVE2048_ROI_REQUIRED')
    require(roi.any(), 'NONEMPTY_BOOLEAN_NATIVE2048_ROI_REQUIRED')
    return np.array(roi,dtype=np.bool_,copy=True)


def _four_planes(value, name, probability=False):
    a = np.asarray(value)
    require(a.shape == (4,*SHAPE) and a.dtype.kind == 'f' and np.isfinite(a).all(),
            'FINITE_FLOAT_4HW_NATIVE2048_' + name + '_REQUIRED')
    if probability:
        require(not (a<0).any() and not (a>1).any(), 'PROBABILITIES_MUST_BE_IN_0_1')
    return a


def probability_from_weighted_score(raw_score, policy=None):
    """Fixed cubic transfer with current maximum and manual minimum at50%."""
    policy = load_policy() if policy is None else _validate_policy(policy)
    require(not isinstance(raw_score,(bool,np.bool_)) and isinstance(raw_score,(int,float,np.integer,np.floating)),
            'NUMERIC_WEIGHTED_SCORE_REQUIRED')
    raw_score = float(raw_score)
    require(math.isfinite(raw_score) and 0 <= raw_score <= FIXED_MAXIMUM, 'FINITE_WEIGHTED_SCORE_IN_FIXED_RANGE_REQUIRED')
    source = policy['probability_conversion'];coefficients=source['coefficients_intercept_first']
    scales=source['feature_scale'];means=source['feature_mean']
    require(len(coefficients)==4 and len(scales)==len(means)==3 and not source['constant_feature_columns'],
            'FIXED_THREE_TERM_CUBIC_REQUIRED')
    x=raw_score/FIXED_MAXIMUM;a=ANCHOR_RAW/FIXED_MAXIMUM
    if raw_score==ANCHOR_RAW:
        return .5,{'logit':0.,'probability_rounding_guard':False}
    derivative=math.fsum((coefficients[k]/scales[k-1]) *
        math.fsum(x**(k-1-j)*a**j for j in range(k)) for k in range(1,4))
    logit=((raw_score-ANCHOR_RAW)/FIXED_MAXIMUM)*derivative
    p=1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))
    guarded=p==.5 or (p>=.5)!=(raw_score>=ANCHOR_RAW)
    if guarded:p=math.nextafter(.5,1. if raw_score>=ANCHOR_RAW else 0.)
    require((p>=.5)==(raw_score>=ANCHOR_RAW), 'FIXED_ANCHOR_DECISION_SIDE_DRIFT')
    return p,{'logit':logit,'probability_rounding_guard':guarded}


def _filter_c(cmask,policy):
    labels,count=ndimage.label(cmask,structure=STRUCTURE)
    sizes=np.bincount(labels.ravel(),minlength=count+1)
    keep=sizes>=2322;keep[0]=False;filtered=keep[labels];decisions=[]
    retained_ids=[]
    for cid,bounds in enumerate(ndimage.find_objects(labels),1):
        y,x=bounds;retained=bool(keep[cid])
        if retained:retained_ids.append(cid)
        decisions.append({'original_component_id':cid,'input_component_id':cid,'raw_prediction_component_id':cid,
            'visible_pixels':int(sizes[cid]),'bbox_xyxy':[x.start,y.start,x.stop,y.stop],
            'extent_pixels':max(x.stop-x.start,y.stop-y.start),'retained':retained,'area_threshold_passed':retained,
            'reason':'area_at_or_above_2322_pixels' if retained else 'area_below_2322_pixels'})
    diagnostics={'enabled':True,'connectivity':8,'criterion':copy.deepcopy(policy['c_filter']),
        'category_independent':True,'folder_or_source_name_used':False,
        'input_scope':'New original unfiltered native2048 CNN prediction, ROI gated before C filtering',
        'component_decision_list_scope':'Every original raw C component',
        'input_component_count':int(count),'raw_component_count':int(count),
        'retained_component_count':int(keep.sum()),'removed_component_count':int(count-keep.sum()),
        'raw_pixels':int(cmask.sum()),'input_pixels':int(cmask.sum()),
        'retained_pixels':int(filtered.sum()),'removed_pixels':int(cmask.sum()-filtered.sum()),
        'removal_counts_scope':'One-pass raw native CNN prediction to final approved C2322 output',
        'only_entire_components_removed':True,'long_thin_extent_or_skeleton_exceptions':False,
        'manual_pixels_inserted_into_prediction':False,'components':decisions}
    return filtered,diagnostics,retained_ids


def apply_policy(raw_membership,roi,policy=None,*,segmentation_probabilities=None):
    """Apply the approved policy to a fresh uint8 native membership and ROI.

    Returned arrays raw_membership/prediction_membership/filtered_membership/roi
    are for native export. All remaining fields are JSON serializable. This
    function does not export files or read existing prediction results.
    """
    policy=load_policy() if policy is None else _validate_policy(policy)
    # Recheck exact assets on every call so drift during a long run fails closed.
    _pin(policy['_runtime_policy_ref']['path'],POLICY_SHA256,POLICY_BYTES)
    scoring_path=Path(policy['_runtime_root'])/policy['scoring_asset']['relative_path']
    _,scoring_ref=_pin(scoring_path,SCORER_SHA256,SCORER_BYTES)
    scorer=_load_scoring_asset(str(scoring_path))
    roi=_roi(roi);a=np.asarray(raw_membership)
    require(a.dtype==np.uint8 and a.shape==SHAPE and not (a>15).any(),
            'UINT8_NATIVE2048_CFGD_BITS_0_TO_15_REQUIRED')
    raw=np.array(a,dtype=np.uint8,copy=True)
    outside_pixels=int(np.count_nonzero(raw[~roi]));raw[~roi]=0
    probabilities=None if segmentation_probabilities is None else _four_planes(
        segmentation_probabilities,'PROBABILITIES',probability=True)
    filtered,diagnostics,retained_ids=_filter_c((raw&1)!=0,policy)
    codes=raw&np.uint8(254);codes[filtered]|=np.uint8(1)
    require(np.array_equal(codes&14,raw&14) and not ((codes&1)>(raw&1)).any() and not codes[~roi].any(),
            'ONLY_WHOLE_C_COMPONENT_REMOVAL_WITH_ROI_GATE_ALLOWED')
    masks=np.stack([(codes&(1<<i))!=0 for i in range(4)])
    detail=scorer.score_from_masks(masks,roi,segmentation_probabilities=probabilities)
    factors=detail['factor_scores'];contributions={f:WEIGHTS[f]*factors[f] for f in FACTORS}
    total=math.fsum(contributions.values())
    detail.update(weighted_sum=total,weighted_sum_normalized_by_fixed_maximum=total/FIXED_MAXIMUM,
        normalized_weighted_sum=total/FIXED_MAXIMUM,weighted_factor_contributions=contributions,
        fixed_weights=copy.deepcopy(WEIGHTS),fixed_weight_maximum=FIXED_MAXIMUM,
        score_policy='approved_native_C_area_ge2322_current_explicit_CFGD_weights_v1',
        score_method='final_native_mask_geometry_after_C2322_filter_v1',
        factor_weights_fitted=False,factor_geometry_formula_unchanged=True,
        factor_weight_change='Explicit approved C3.6 F0.2772378012229406 G2.3103150101911716 D1.5402100067941142',
        raw_geometry_reused_without_recomputation=False)
    detail['mask_statistics']['C']['component_size_filter']=copy.deepcopy(policy['c_filter'])
    require(len(detail['mask_statistics']['C']['components'])==len(retained_ids),'RETAINED_C_COMPONENT_MAPPING_REQUIRED')
    for component,raw_id in zip(detail['mask_statistics']['C']['components'],retained_ids):
        component['raw_prediction_component_id']=raw_id
    absent_zero=all(factors[f]==0 for i,f in enumerate(FACTORS) if not masks[i].any())
    require(absent_zero,'ABSENT_FACTOR_MUST_HAVE_EXACT_ZERO_SCORE')
    p,pdiag=probability_from_weighted_score(total,policy)
    support={}
    for f in FACTORS:
        stats=detail['mask_statistics'][f]
        supported=[(c['visible_pixels'],c['segmentation_probability_diagnostic']) for c in stats['components']
                   if c.get('segmentation_probability_diagnostic') is not None]
        n=sum(n for n,_ in supported)
        support[f]={'visible_mask_pixels':stats['visible_pixels'],'component_count':stats['component_count'],
            'masked_pixel_probability_mean':math.fsum(n*d['mean'] for n,d in supported)/n if n else None,
            'masked_pixel_probability_min':min((d['min'] for _,d in supported),default=None),
            'masked_pixel_probability_max':max((d['max'] for _,d in supported),default=None),
            'diagnostic_coverage_pixels':n,'used_as_public_score_multiplier':False,
            'calibrated_physical_confidence':False}
    return {'schema':'eafd.current_native_inference_policy_result.v1',
        'status':'PASS_CURRENT_NATIVE_C2322_POLICY',
        'raw_membership':raw,'prediction_membership':codes,'filtered_membership':codes,'roi':roi,
        'factor_scores':factors,'weighted_sum':total,'normalized_weighted_sum':total/FIXED_MAXIMUM,
        'probabilities':{'weighted_sum':p},'primary_probability':p,'initial_frost_probability':p,
        'predicted_label':int(p>=.5),'mask_score_details':detail,'c_filter_diagnostics':diagnostics,
        'segmentation_support_diagnostics':support,'predicted_factor_pixels':{f:int(masks[i].sum()) for i,f in enumerate(FACTORS)},
        'anchor_raw':ANCHOR_RAW,'revised_anchor':copy.deepcopy(policy['revised_anchor']),
        'revised_weights':copy.deepcopy(WEIGHTS),'revised_weight_maximum':FIXED_MAXIMUM,
        'policy_ref':copy.deepcopy(policy['_runtime_policy_ref']),'scorer_ref':scoring_ref,
        'probability_conversion_diagnostics':pdiag,'C_filter_enabled':True,
        'ROI_gate_removed_outside_pixels':outside_pixels,'F_G_D_membership_unchanged_after_ROI_gate':True,
        'all_absent_factor_scores_exact_zero':absent_zero,'public_probability_uses_direct_head':False,
        'probability_calibration_validated_for_mask_scores':False,'probability_fit':False,
        'probability_scope':'Fixed transferred operational curve with approved manual Frozen minimum at50%; not recalibrated physical confidence',
        'score_source':'Final visible native C2322-filtered CFGD masks and final ROI',
        'source_category_or_filename_used':False,'CNN_inference_executed_by_adapter':False,
        'source_annotation_masks_modified':False,'source_annotation_scores_modified':False}


def postprocess_membership(membership,roi,*,policy_path=None,segmentation_probabilities=None):
    return apply_policy(membership,roi,load_policy(policy_path),segmentation_probabilities=segmentation_probabilities)


def postprocess_logits(native_logits,roi,*,policy_path=None):
    """Threshold native logits directly at0, preserving the exact sign rule."""
    logits=_four_planes(native_logits,'LOGITS')
    selected=logits>=0
    membership=np.zeros(SHAPE,np.uint8)
    for i in range(4):membership[selected[i]]|=np.uint8(1<<i)
    result=apply_policy(membership,roi,load_policy(policy_path))
    result['native_input_kind']='logits';result['native_logit_threshold']=0.
    result['native_comparison']='>=';result['sigmoid_rounding_used_in_mask_threshold']=False
    return result


def postprocess_probabilities(native_probabilities,roi,*,policy_path=None):
    """Use this when an existing runner restores native probabilities first."""
    probabilities=_four_planes(native_probabilities,'PROBABILITIES',probability=True)
    membership=np.zeros(SHAPE,np.uint8)
    for i in range(4):membership[probabilities[i]>=.5]|=np.uint8(1<<i)
    result=apply_policy(membership,roi,load_policy(policy_path),segmentation_probabilities=probabilities)
    result['native_input_kind']='probabilities';result['native_probability_threshold']=.5
    result['native_comparison']='>='
    return result


def postprocess(*,roi,membership=None,native_logits=None,native_probabilities=None,policy_path=None):
    require(sum(value is not None for value in (membership,native_logits,native_probabilities))==1,
            'EXACTLY_ONE_NATIVE_PREDICTION_INPUT_REQUIRED')
    if membership is not None:return postprocess_membership(membership,roi,policy_path=policy_path)
    if native_logits is not None:return postprocess_logits(native_logits,roi,policy_path=policy_path)
    return postprocess_probabilities(native_probabilities,roi,policy_path=policy_path)
