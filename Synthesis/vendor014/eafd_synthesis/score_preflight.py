"""Conservative admission upper bound; never a final score or acceptance gate.

Only a C-absent plan is rejected here. Gap copying can add at most u pixels to
each F/G mask. F=A+A(1-A)(1-1/N)<=2A-A², G<=area, and D<=1. Later stages preserve
F/G membership. A lower bound on actual-valid pixels therefore suffices.
Early rejection can change discarded donor searches, not final admission rules.
"""
import copy
import math
import re
import numpy as np

FG_WEIGHT = 2.3103150101911716
D_WEIGHT = 0.7701050033970571
ROUNDING_MARGIN = 1e-10
VALIDITY_SCOPE = 'initial_actual_valid_OR_planned_cores_OR_preflight_D_extension; feather_context_excluded'
CATALOG_SCHEMA = 'eafd.C_required_catalog_upper_bound022.v1'


class EarlyCRequired(RuntimeError):
    def __init__(self, evidence):
        super().__init__('C required: conservative final FGD upper bound is below admission threshold')
        self.evidence = copy.deepcopy(evidence)
        self.partial_rejection = None


def bound_from_counts(planned_pixels, roi_pixels, valid_lower_pixels, threshold):
    if (type(roi_pixels) is not int or roi_pixels <= 0 or type(valid_lower_pixels) is not int
            or not 0 <= valid_lower_pixels <= roi_pixels or set(planned_pixels) != set('CFGD')
            or any(type(v) is not int or not 0 <= v <= valid_lower_pixels for v in planned_pixels.values())):
        raise ValueError('Invalid score-preflight geometry counts')
    if (isinstance(threshold, bool) or not isinstance(threshold, (int,float))
            or not math.isfinite(threshold) or threshold < 0):
        raise ValueError('Score preflight requires a validated finite nonnegative threshold')
    if planned_pixels['C']:
        return None
    u = roi_pixels - valid_lower_pixels
    a_f = min(1., (planned_pixels['F'] + u) / roi_pixels)
    a_g = min(1., (planned_pixels['G'] + u) / roi_pixels)
    f_upper = 2*a_f - a_f*a_f
    upper = FG_WEIGHT * (f_upper + a_g) + D_WEIGHT
    return {'schema':'eafd.C_required_upper_bound021.v1', 'upper_bound_not_final_score':True,
            'C_absent':True, 'ROI_pixels':roi_pixels, 'planned_factor_pixels':dict(planned_pixels),
            'actual_valid_lower_bound_pixels':valid_lower_pixels,
            'gap_pixels_upper_bound':u, 'actual_valid_lower_bound_scope':VALIDITY_SCOPE,
            'F_area_upper_bound':a_f, 'G_area_upper_bound':a_g,
            'F_score_upper_bound':f_upper, 'G_score_upper_bound':a_g, 'D_score_upper_bound':1.,
            'FGD_upper_bound_raw':upper, 'threshold_raw':float(threshold),
            'rounding_margin':ROUNDING_MARGIN, 'strictly_below_with_margin':upper+ROUNDING_MARGIN < threshold,
            'formula':'wFG*(2*aF-aF*aF+aG)+wD; aF/G=min(1,(planned_area+gap_upper)/ROI)',
            'weights':{'F':FG_WEIGHT,'G':FG_WEIGHT,'D':D_WEIGHT},
            'final_admission_unchanged':True, 'discarded_donor_search_may_differ':True}


def require_C_if_impossible(masks, roi, valid_lower, threshold):
    if (not isinstance(roi,np.ndarray) or roi.dtype != bool or roi.ndim != 2
            or not isinstance(valid_lower,np.ndarray) or valid_lower.dtype != bool
            or valid_lower.shape != roi.shape or np.any(valid_lower & ~roi)
            or set(masks) != set('CFGD')):
        raise ValueError('Invalid score-preflight ROI/validity geometry')
    for mask in masks.values():
        if (not isinstance(mask,np.ndarray) or mask.dtype != bool or mask.shape != roi.shape
                or np.any(mask & ~valid_lower)):
            raise ValueError('Score-preflight validity must contain every planned core')
    evidence=bound_from_counts({f:int(masks[f].sum()) for f in 'CFGD'}, int(roi.sum()),
                               int(valid_lower.sum()), threshold)
    if evidence is not None and evidence['strictly_below_with_margin']:
        raise EarlyCRequired(evidence)
    return evidence


def validate_rejection_evidence(evidence, threshold):
    if not isinstance(evidence,dict):
        raise ValueError('Missing early-C bound evidence')
    if evidence.get('schema') == CATALOG_SCHEMA:
        expected=_catalog_bound_from_records(evidence['selected_catalog_records'],evidence['ROI_pixels'],
            evidence['actual_valid_lower_bound_pixels'],threshold,evidence['catalog_bundle_manifest_sha256'])
    else:
        expected=bound_from_counts(evidence['planned_factor_pixels'],evidence['ROI_pixels'],
                                   evidence['actual_valid_lower_bound_pixels'],threshold)
    if expected is None or expected != evidence or not expected['strictly_below_with_margin']:
        raise ValueError('Early-C bound is not a conservative rejection under this policy')
    return expected


def _catalog_bound_from_records(records, roi_pixels, initial_valid_pixels, threshold, manifest_sha):
    """F/G counts are upper bounds, not measured masks or planned geometry."""
    # Reuse only scalar/threshold validation. The new count bounds may exceed
    # initial-valid pixels and even the output ROI; clipping below is required.
    bound_from_counts(dict.fromkeys('CFGD',0),roi_pixels,initial_valid_pixels,threshold)
    if (not isinstance(manifest_sha,str) or re.fullmatch('[0-9a-f]{64}',manifest_sha) is None
            or not isinstance(records,list) or len(records)!=3
            or [r.get('primary_factor') for r in records]!=list('DFG')):
        raise ValueError('Invalid catalog upper-bound authority')
    donors=set();counts={'F':0,'G':0}
    for row in records:
        included=row['included_factors'];primary=row['primary_factor']
        if (not isinstance(included,list) or len(set(included))!=len(included)
                or not set(included)<=set('CFGD') or primary not in included
                or type(row['patch_native_pixels']) is not int or row['patch_native_pixels']<=0
                or type(row['primary_native_pixels']) is not int
                or not 0<row['primary_native_pixels']<=row['patch_native_pixels']
                or not isinstance(row['key'],str) or not isinstance(row['donor_id'],str)
                or not isinstance(row['catalog_row_sha256'],str)
                or re.fullmatch('[0-9a-f]{64}',row['catalog_row_sha256']) is None
                or set(row['factor_native_pixels'])!=(set(included)&set('FG'))
                or set(row['factor_catalog_row_sha256'])!=set(row['factor_native_pixels'])):
            raise ValueError('Invalid selected catalog count record')
        donors.add(row['donor_id'])
        for factor,n in row['factor_native_pixels'].items():
            if (type(n) is not int or n<=0 or (factor==primary and n!=row['primary_native_pixels'])
                    or not isinstance(row['factor_catalog_row_sha256'][factor],str)
                    or re.fullmatch('[0-9a-f]{64}',row['factor_catalog_row_sha256'][factor]) is None):
                raise ValueError('Invalid full-native factor count')
            counts[factor]+=min(n,row['patch_native_pixels'])
    if len(donors)!=3:
        raise ValueError('Catalog bound requires three distinct D/F/G donor originals')
    if any('C' in row['included_factors'] for row in records):
        return None
    u=roi_pixels-initial_valid_pixels
    af=min(1.,(counts['F']+u)/roi_pixels);ag=min(1.,(counts['G']+u)/roi_pixels)
    fu=2*af-af*af;upper=FG_WEIGHT*(fu+ag)+D_WEIGHT
    return {'schema':CATALOG_SCHEMA,'upper_bound_not_final_score':True,'C_absent':True,
            'ROI_pixels':roi_pixels,'catalog_factor_pixel_upper_bounds':counts,
            'actual_valid_lower_bound_pixels':initial_valid_pixels,
            'actual_valid_lower_bound_scope':'initial_background_actual_valid_only; no proposed donor placement counted',
            'gap_pixels_upper_bound':u,'selected_catalog_records':copy.deepcopy(records),
            'catalog_bundle_manifest_sha256':manifest_sha,
            'F_area_upper_bound':af,'G_area_upper_bound':ag,'F_score_upper_bound':fu,
            'G_score_upper_bound':ag,'D_score_upper_bound':1.,'FGD_upper_bound_raw':upper,
            'threshold_raw':float(threshold),'rounding_margin':ROUNDING_MARGIN,
            'strictly_below_with_margin':upper+ROUNDING_MARGIN<threshold,
            'formula':'wFG*(2*aF-aF*aF+aG)+wD; aF/G=min(1,(sum(min(full_native_factor,selected_patch_union))+initial_gap)/ROI)',
            'weights':{'F':FG_WEIGHT,'G':FG_WEIGHT,'D':D_WEIGHT},
            'native_FG_pixel_count_invariant':'Any bundle containing F/G forbids scaling and arbitrary-angle rasterization; only 90-degree rotations, flips, integer translations',
            'D_only_scale_bound_needed':False,'donor_asset_RGB_decoding_or_placement_performed':False,
            'final_admission_unchanged':True,'discarded_donor_search_may_differ':True}


def require_C_before_asset_load(catalog, info, picked, roi_pixels, initial_valid_pixels, threshold):
    """Reject only impossible C-absent selected donors, before any `_find`.

    The driver pins/verifies the source bundle and catalog. Selected row values
    are checked here and pinned into the rejection. Companion F/G is bounded
    by both its full native mask and this selected bundle's union. F/G-bearing
    bundles are exact pixel bijections under placement; only pure D may scale.
    """
    from .catalog import canonical_sha
    if (catalog.get('schema')!='eafd.whole_factor_catalog.v2' or catalog.get('size')!=2048
            or catalog.get('component_subselection') is not False
            or catalog.get('max_source_cross_factor_overlap') is not None
            or catalog.get('source_companion_policy')!='whole_component_overlap_closure'
            or set(picked)!=set('DFG')):
        raise ValueError('Catalog preflight whole-native-component contract differs')
    records=[]
    for primary in 'DFG':
        key=picked[primary];row=info[key,primary]
        if (row['key']!=key or row['factor']!=primary or row['eligibility_issues']
                or key not in catalog['eligible'][primary]):
            raise ValueError('Selected donor is not a checked eligible catalog row')
        counts={};refs={}
        for factor in ('F','G'):
            if factor not in row['included_factors']:
                continue
            full=info[key,factor]
            if full['key']!=key or full['factor']!=factor or full['donor_id']!=row['donor_id']:
                raise ValueError('Companion full-native catalog identity differs')
            counts[factor]=full['native_pixels'];refs[factor]=canonical_sha(full)
        records.append({'primary_factor':primary,'key':key,'donor_id':row['donor_id'],
            'included_factors':list(row['included_factors']),'patch_native_pixels':row['patch_native_pixels'],
            'primary_native_pixels':row['native_pixels'],'factor_native_pixels':counts,
            'catalog_row_sha256':canonical_sha(row),'factor_catalog_row_sha256':refs})
    evidence=_catalog_bound_from_records(records,roi_pixels,initial_valid_pixels,threshold,
                                        catalog['bundle_manifest_sha256'])
    if evidence is not None and evidence['strictly_below_with_margin']:
        signal=EarlyCRequired(evidence)
        signal.planned_sources=[{'primary_factor':r['primary_factor'],'donor_id':r['donor_id'],
                                'donor_key':r['key'],'placement_not_performed':True} for r in records]
        raise signal
    return evidence
