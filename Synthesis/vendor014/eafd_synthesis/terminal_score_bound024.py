"""Proposal only: conservative post-gap total-score rejection before seam012.

Caller must first perform the unchanged publish_sample/read_saved_sample gate.
This module never accepts a sample and never treats an upper bound as a score.
"""
from __future__ import annotations
import copy
import hashlib
import math

WEIGHTS = {'C':5.3907350237794,'F':2.3103150101911716,
           'G':2.3103150101911716,'D':.7701050033970571}
SCHEMA = 'eafd.terminal_total_upper_bound024.v1'
ROUNDING_MARGIN = 1e-10
D_CAP_TOLERANCE_PIXELS = 1e-9
PRESERVATION = {
    'position':'after_baseline_publish_and_read_saved_sample_before_seam012',
    'CFG_masks_and_source_confidences':'unchanged_by_seam012_terminal013_and_015_018',
    'D_membership':'baseline_D_union_terminal_extension',
    'terminal_extension_limit':'global_added_pixels <= cap*baseline_D_pixels +1e-9',
    'new_D_confidence_upper_bound':1.0,
    'later_appearance':'does_not_change_masks_or_scores',
    'caller_must_retain_frozen_module_pins':True,
}


class TerminalScoreUpperBoundRejected(RuntimeError):
    def __init__(self, evidence):
        super().__init__('Final total cannot reach the threshold under the terminal D area cap')
        self.evidence = copy.deepcopy(evidence)
        self.partial_rejection = None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(v, label, low=0., high=None):
    require(type(v) in (int,float) and math.isfinite(v) and v>=low
            and (high is None or v<=high), 'Invalid '+label)
    return float(v)


def validate_raw_ref(ref):
    require(isinstance(ref,dict) and isinstance(ref.get('path'),str) and bool(ref['path'])
            and type(ref.get('bytes')) is int and ref['bytes']>0
            and isinstance(ref.get('sha256'),str) and len(ref['sha256'])==64
            and all(c in '0123456789abcdef' for c in ref['sha256']), 'Missing baseline metadata raw pin')


def bound_from_baseline(scores, factor_pixels, roi_pixels, threshold, max_extension_fraction,
                        baseline_metadata_ref):
    require(type(roi_pixels) is int and roi_pixels>0, 'Invalid ROI count')
    require(isinstance(factor_pixels,dict) and set(factor_pixels)==set('CFGD')
            and all(type(v) is int and 0<v<=roi_pixels for v in factor_pixels.values()),
            'This gate requires a C-present positive with explicit CFGD counts')
    require(isinstance(scores,dict) and isinstance(scores.get('factor_scores'),dict)
            and set(scores['factor_scores'])==set('CFGD'), 'Missing real baseline scores')
    values={f:number(scores['factor_scores'][f], f+' score', high=1.) for f in 'CFGD'}
    threshold=number(threshold,'threshold');cap=number(max_extension_fraction,'terminal cap')
    validate_raw_ref(baseline_metadata_ref)
    areas={f:factor_pixels[f]/roi_pixels for f in 'CFGD'}
    require(values['F']<=2*areas['F']-areas['F']**2+ROUNDING_MARGIN
            and values['G']<=areas['G']+ROUNDING_MARGIN
            and values['D']<=areas['D']+ROUNDING_MARGIN,
            'Baseline score contradicts its measured support/confidence bound')
    weighted=math.fsum(WEIGHTS[f]*values[f] for f in 'CFGD')
    require(abs(number(scores.get('weighted_sum'),'weighted baseline')-weighted)<=ROUNDING_MARGIN,
            'Baseline fixed-weight aggregate differs')
    # ceil is deliberately one pixel loose at integer products, avoiding any
    # float-to-integer underbound. Final D cannot exceed the remaining ROI.
    product=cap*factor_pixels['D']+D_CAP_TOLERANCE_PIXELS
    require(math.isfinite(product),'Terminal cap product overflow')
    added=min(roi_pixels-factor_pixels['D'],math.ceil(product))
    d_upper=min(1.,values['D']+added/roi_pixels)
    cfg=math.fsum(WEIGHTS[f]*values[f] for f in 'CFG')
    total=math.fsum((cfg,WEIGHTS['D']*d_upper))
    return {'schema':SCHEMA,'upper_bound_not_final_score':True,'C_present':True,
            'baseline_scores':copy.deepcopy(scores),'baseline_factor_pixels':dict(factor_pixels),
            'ROI_pixels':roi_pixels,'baseline_metadata_ref':copy.deepcopy(baseline_metadata_ref),
            'threshold_raw':threshold,'max_terminal_D_extension_fraction':cap,
            'terminal_D_cap_pixel_tolerance':D_CAP_TOLERANCE_PIXELS,
            'added_D_pixels_upper_bound':added,'D_score_upper_bound':d_upper,
            'CFG_exact_weighted_sum':cfg,'final_total_upper_bound_raw':total,
            'rounding_margin':ROUNDING_MARGIN,
            'strictly_below_with_margin':total+ROUNDING_MARGIN<threshold,
            'weights':dict(WEIGHTS),'preservation_contract':dict(PRESERVATION),
            'formula':'sum(wCFG*baseline_CFG) + wD*min(1,baseline_D+ceil(cap*nD+1e-9)/ROI)',
            'rejection_only':True,'final_admission_unchanged':True}


def validate_rejection_evidence(evidence, threshold):
    require(isinstance(evidence,dict) and evidence.get('schema')==SCHEMA,'Unknown terminal bound schema')
    expected=bound_from_baseline(evidence['baseline_scores'],evidence['baseline_factor_pixels'],
        evidence['ROI_pixels'],threshold,evidence['max_terminal_D_extension_fraction'],
        evidence['baseline_metadata_ref'])
    require(expected==evidence and expected['strictly_below_with_margin'],
            'Invalid/non-rejecting terminal total bound')
    return expected


def require_terminal_total_possible(metadata, masks, roi, threshold, terminal_policy, metadata_ref):
    import numpy as np
    require(isinstance(roi,np.ndarray) and roi.dtype==bool and roi.ndim==2 and roi.any(),
            'Invalid baseline ROI')
    require(isinstance(masks,dict) and set(masks)==set('CFGD'),'Invalid baseline mask set')
    for mask in masks.values():
        require(isinstance(mask,np.ndarray) and mask.dtype==bool and mask.shape==roi.shape
                and not (mask&~roi).any(), 'Invalid baseline mask geometry')
    require(metadata.get('image_class')==1 and metadata.get('C_requested') is True
            and masks['C'].any(),'Terminal score preflight is only for C-present positives')
    require(terminal_policy.get('version')=='terminal_positive_D_arc_completion_v1',
            'Terminal D policy changed; re-prove invariants first')
    pixels={f:int(masks[f].sum()) for f in 'CFGD'};r=int(roi.sum())
    evidence=metadata.get('final_score_evidence')
    require(isinstance(evidence,dict) and evidence.get('schema')=='eafd.final_mask_scores.v1'
            and evidence.get('ROI_pixels')==r and evidence.get('fixed_weights')==WEIGHTS,
            'Verified baseline score evidence missing or policy changed')
    for f in 'CFGD':
        row=evidence['factor_measurements'][f]
        require(row['visible_pixels']==pixels[f] and row['ROI_pixels']==r
                and row['score']==metadata['scores']['factor_scores'][f],
                'Baseline mask and score evidence differ: '+f)
    bound=bound_from_baseline(metadata['scores'],pixels,r,threshold,
        terminal_policy['max_extension_fraction'],metadata_ref)
    if bound['strictly_below_with_margin']:
        raise TerminalScoreUpperBoundRejected(bound)
    return bound


def rejection_policy(evidence,index,policy):
    validate_rejection_evidence(evidence,policy['threshold_raw'])
    optional=(int.from_bytes(hashlib.sha256(
        f"{policy['seed']}:{index}:optional-C".encode()).digest()[:8],'big')%3==0)
    # All factor scores are nonnegative: FGD <= final total <= this bound.
    # A rejected total therefore also proves mandatory C for the next trial.
    return {'accepted':False,'FGD_weighted_sum':None,'final_weighted_sum':None,
            'threshold_raw':policy['threshold_raw'],'FGD_below_threshold':True,
            'optional_C_slot':optional,'C_required':True,'C_present':True,
            'next_force_C':True,'reason':'TOTAL_FLOOR_IMPOSSIBLE_UNDER_TERMINAL_D_CAP',
            'total_floor_met':False,'upper_bound_not_final_score':True,
            'final_total_upper_bound_raw':evidence['final_total_upper_bound_raw']}
