"""Read-only019 saved-production audit; writes one exclusive QA receipt.

Positive arithmetic is independently measured from final masks. Frozen source
confidence lineage and raster transforms use the pinned, previously verified
source decoder. Appearance quality and physical diagnostic truth are separate.
"""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor014'))
FACTORS='CFGD'
WEIGHTS={'C':5.3907350237794,'F':2.3103150101911716,
         'G':2.3103150101911716,'D':0.7701050033970571}
MAXIMUM=math.fsum(WEIGHTS.values())
BUNDLE_SHA='59f8c7b91c9b39b65fb92e3cb7a0519bef0cadef24d847a7a284a7cd0dc765ac'
STRUCTURE=np.ones((3,3),np.uint8)


def require(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def pin(path):
    p=Path(path);h=hashlib.sha256();size=0
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block);size+=len(block)
    return {'path':str(p.resolve()),'sha256':h.hexdigest(),'bytes':size}


def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def match(path,ref):
    actual=pin(path)
    require(all(actual[k]==ref.get(k) for k in ('sha256','bytes')),'Raw pin mismatch: '+str(path))
    return actual


def close(actual,expected,name):
    require(isinstance(actual,(int,float)) and not isinstance(actual,bool)
            and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=0,abs_tol=1e-11),name+' differs')


def same(actual,expected,name):require(np.array_equal(actual,expected),name+' differs')


def boolean(a,shape,name):
    require(isinstance(a,np.ndarray) and a.dtype==bool and a.shape==shape,name+' must be boolHW')
    return a


def circle():
    y,x=np.ogrid[:2048,:2048]
    return (y-1023.5)**2+(x-1023.5)**2<=1024**2


def load_image(path,mode):
    with Image.open(path) as im:
        require(im.mode==mode,'Unexpected image mode: '+str(path))
        return np.asarray(im).copy()


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def raw_scores(values):
    require(set(values)==set(FACTORS),'Factor score keys differ')
    for f,v in values.items():
        require(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and 0<=v<=1,
                'Invalid factor score: '+f)
    total=math.fsum(WEIGHTS[f]*values[f] for f in FACTORS)
    return total,total/MAXIMUM


def optional_C_slot(seed,index):
    require(type(seed)==int and type(index)==int and seed>=0 and index>=0,'Invalid C selection seed/index')
    digest=hashlib.sha256(f'{seed}:{index}:optional-C'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8],'big')%3==0


def check_C_policy(scores,C_pixels,index,policy,declared=None):
    threshold=policy.get('threshold_raw')
    require(isinstance(threshold,(int,float)) and not isinstance(threshold,bool)
            and math.isfinite(threshold) and 0<=threshold<=MAXIMUM,'A finite approved threshold_raw is required')
    require(policy.get('comparator')=='FGD_raw < threshold_raw' and policy.get('require_final_total_floor') is True,
            'Unknown C comparison/total-floor policy')
    require(policy.get('optional_C_method')=='sha256-first8bytes-big-endian-mod3-zero','Unknown optional C hash policy')
    subtotal=math.fsum(WEIGHTS[f]*scores[f] for f in 'FGD')
    total,_=raw_scores(scores);mandatory=subtotal<threshold
    slot=optional_C_slot(policy['seed'],index);expected=mandatory or slot
    present=C_pixels>0
    require(present==expected,'C membership violates final-FGD threshold/optional-slot policy')
    require(total>=threshold,'Positive final total is below the approved early-level threshold')
    require((scores['C']>0)==present,'C score/support mismatch')
    result={'FGD_raw':subtotal,'threshold_raw':threshold,'C_mandatory':mandatory,
            'optional_C_slot':slot,'C_present':present,'final_total_raw':total}
    if declared is not None:
        expected={'FGD_weighted_sum':subtotal,'final_weighted_sum':total,'threshold_raw':threshold,
                  'FGD_below_threshold':mandatory,'optional_C_slot':slot,'C_required':expected,
                  'C_present':present,'total_floor_met':True,'accepted':True}
        for key,value in expected.items():
            require(key in declared,'C decision evidence missing '+key)
            if type(value)==float:close(declared[key],value,'C decision '+key)
            else:require(declared[key]==value,'C decision '+key+' differs')
    return result


def independent_scores(masks,roi,C_confidences,FGD_confidences,contract):
    """Measure geometry and formula without importing the producer scorer."""
    from skimage.morphology import skeletonize
    require(set(masks)==set(FACTORS) and roi.dtype==bool and roi.any(),'Invalid score inputs')
    area=int(roi.sum());records={};values={}
    for f in FACTORS:
        m=boolean(masks[f],roi.shape,f)
        require(not (m&~roi).any(),f+' outside ROI')
        labels,count=ndi.label(m,STRUCTURE);sizes=np.bincount(labels.ravel())[1:]
        record={'visible_pixels':int(m.sum()),'ROI_pixels':area,'area_ratio':int(m.sum())/area,
                'component_count':int(count),'component_sizes':sizes.astype(int).tolist()}
        records[f]=record
        if f=='C':
            require(set(C_confidences)==set(range(1,count+1)),'Final C confidence IDs do not match actual components')
            conf=[]
            for i in range(1,count+1):
                value=C_confidences[i]['confidence']
                require(isinstance(value,(int,float)) and math.isfinite(value) and 0<=value<=1,
                        'Invalid C component confidence')
                require(C_confidences[i].get('source_refs'),'C component lacks source authority')
                conf.append(value)
            total=largest=branch_count=0
            yy,xx=np.nonzero(m)
            if len(xx):
                small=np.pad(m[yy.min():yy.max()+1,xx.min():xx.max()+1],1)
                skeleton=skeletonize(small,method='zhang')
                sklabels,skcount=ndi.label(skeleton,STRUCTURE)
                sksizes=np.bincount(sklabels.ravel())[1:]
                total=int(skeleton.sum());largest=int(sksizes.max()) if skcount else 0
                neighbors=ndi.convolve(skeleton.astype(np.uint8),STRUCTURE,mode='constant',cval=0)-skeleton
                branch_count=ndi.label(skeleton&(neighbors>=3),STRUCTURE)[1]
            raw={'area_ratio':record['area_ratio'],'skeleton_length_over_sqrt_roi':total/math.sqrt(area),
                 'largest_connected_length_over_sqrt_roi':largest/math.sqrt(area),
                 'branch_clusters_per_roi':int(branch_count)/area}
            scales=contract['C']['reference_scales']
            require(set(raw)==set(scales),'C fixed normalization keys differ')
            for k in raw:require(math.isfinite(scales[k]['q95']) and scales[k]['q95']>0,'Invalid C q95')
            g=math.fsum(min(raw[k]/scales[k]['q95'],1.) for k in raw)/4
            mean=math.fsum(conf)/count if count else 0.
            bonus=g*(1-g)*(1-1/count) if count else 0.
            values[f]=(g+bonus)*mean
            record.update(raw_features=raw,geometry_score=g,count_bonus=bonus,mean_component_confidence=mean)
        else:
            entry=FGD_confidences[f];field=entry['values']
            require(field.shape==roi.shape and np.issubdtype(field.dtype,np.floating)
                    and np.isfinite(field).all() and ((field>=0)&(field<=1)).all(),'Invalid '+f+' confidence field')
            require(not field[~m].any(),'Confidence leaks outside '+f)
            occupied=np.zeros_like(roi);weighted=[]
            for region in entry['regions']:
                select=boolean(region['mask'],roi.shape,'Source confidence region')
                require(select.any() and not (select&(~m|occupied)).any(),'Confidence region coverage/overlap')
                confidence=region['confidence'];require(0<=confidence<=1,'Confidence outside [0,1]')
                require(np.all(field[select]==confidence),'Confidence map and source region differ')
                require(region.get('source_ref'),'Confidence source reference missing')
                occupied|=select;weighted.append(int(select.sum())*confidence)
            same(occupied,m,f+' confidence partition')
            weighted_pixels=math.fsum(weighted)
            if f=='F':
                require((field[m]==1).all(),'Current F contract requires source confidence1')
                a=record['area_ratio'];values[f]=a+a*(1-a)*(1-1/count) if count else 0.
            else:values[f]=weighted_pixels/area
            record['confidence_weighted_pixels']=weighted_pixels
        record['score']=values[f]
    total,normalized=raw_scores(values)
    return {'factor_scores':values,'weighted_sum':total,'weighted_sum_normalized_by_fixed_maximum':normalized},records


def verify_score_evidence(metadata,computed,records,C_confidences,FGD_confidences):
    saved=metadata['scores']
    require(saved.get('label_policy')=='final_visible_mask_score_recalculation'
            and saved.get('aggregation_policy')=='final_visible_mask_source_confidence_v1','Wrong positive score policy')
    for f in FACTORS:close(saved['factor_scores'][f],computed['factor_scores'][f],f+' final score')
    for key in ('weighted_sum','weighted_sum_normalized_by_fixed_maximum'):close(saved[key],computed[key],key)
    e=metadata['final_score_evidence']
    require(e['fixed_weights']==WEIGHTS and e['fixed_weight_maximum']==MAXIMUM
            and e['final_geometry_remeasured'] is True and e['confidence_is_calibrated_probability'] is False,
            'Final score authority/scope differs')
    require(e['ROI_pixels']==records['C']['ROI_pixels'],'Score evidence ROI denominator differs')
    for f,r in records.items():
        actual=e['factor_measurements'][f]
        for key in ('visible_pixels','ROI_pixels','component_count'):require(actual[key]==r[key],f+' '+key+' differs')
        for key in ('area_ratio','score'):close(actual[key],r[key],f+' '+key)
        require([c['visible_pixels'] for c in actual['components']]==r['component_sizes'],'Final '+f+' component sizes differ')
        if f=='C':
            for k,v in r['raw_features'].items():close(actual['raw_features'][k],v,'C raw '+k)
            for key in ('geometry_score','count_bonus','mean_component_confidence'):close(actual[key],r[key],'C '+key)
            require(len(actual['component_confidences'])==len(C_confidences),'C confidence evidence count')
            for c in actual['component_confidences']:
                source=C_confidences[c['component_id']]
                close(c['confidence'],source['confidence'],'C source confidence')
                require(c['source_refs']==source['source_refs'],'C source provenance differs')
        else:
            close(actual['confidence_weighted_pixels'],r['confidence_weighted_pixels'],f+' weighted pixels')
            declared=actual['source_confidence_regions'];regions=FGD_confidences[f]['regions']
            require(len(declared)==len(regions),f+' source region count differs')
            for a,b in zip(declared,regions):
                require(a['id']==b['id'] and a['source_ref']==b['source_ref'] and a['visible_pixels']==int(b['mask'].sum()),
                        f+' source region evidence differs')
                close(a['confidence'],b['confidence'],f+' source confidence')


def check_negative_scores(metadata,row):
    expected=row['primary_scores']['factor_scores'];scores=metadata['scores']
    require(scores['factor_scores']==expected,'Negative factor scores must inherit the exact source values')
    require(expected['C']==0,'Negative source C must be explicit0')
    for k in ('weighted_sum','weighted_sum_normalized_by_fixed_maximum'):
        require(scores[k]==row['combined_score'][k],'Negative combined score must inherit exact source values')
    require(scores.get('label_policy')=='negative_original_score_inheritance','Negative score policy differs')
    require(metadata.get('scores_recomputed_from_final_masks') is False,'Negative scores must not be rescored')
    total,normalized=raw_scores(expected)
    close(scores['weighted_sum'],total,'Negative fixed weighted sum')
    close(scores['weighted_sum_normalized_by_fixed_maximum'],normalized,'Negative normalized sum')


def closure_from_native(native_masks,primary):
    labels={f:ndi.label(native_masks[f],STRUCTURE)[0] for f in FACTORS}
    selected={f:set(range(1,int(labels[f].max())+1)) if f==primary else set() for f in FACTORS}
    core=native_masks[primary].copy()
    while True:
        previous=int(core.sum())
        for f in FACTORS:
            touched=set(np.unique(labels[f][core]).tolist())-{0}
            selected[f]|=touched
            if touched:core|=np.isin(labels[f],list(touched))
        if int(core.sum())==previous:break
    return {f:sorted(ids) for f,ids in selected.items() if ids}


def verify_source_components(bundle,baseline,contributions):
    """Independent whole-component closure and pinned source authority checks."""
    groups=collections.defaultdict(list)
    for cp in baseline['contributions']:groups[cp['patch_id']].append(cp)
    require({'F','G','D'}<=set(groups),'Primary FGD patches missing')
    donors={};occupied=np.zeros((2048,2048),bool)
    for patch,items in groups.items():
        require(patch in FACTORS and all(c['primary_factor']==patch for c in items),'Patch primary factor mismatch')
        keys={c['donor_key'] for c in items};require(len(keys)==1,'Patch combines different native donors')
        key=next(iter(keys));row=bundle.rows[key];donors[patch]=key
        require(row['collection']=='Frozen','Positive donor is not accepted Frozen')
        _,_,native=bundle.load(key);expected=closure_from_native(native,patch)
        require({c['factor']:c['selected_factor_component_ids'] for c in items}==expected,
                'Companion membership is not complete overlap-component closure')
        require(sum(c['role']=='primary' for c in items)==1,'Each patch requires exactly one primary')
        core=np.zeros_like(occupied)
        for c in items:
            f=c['factor'];require((c['role']=='primary')==(f==patch),'Primary/companion role mismatch')
            require(c['donor_id']==row['id'] and c['source_score']==row['primary_scores']['factor_scores'][f],
                    'Contribution source identity/score differs')
            expected_refs={'metadata_ref':row['portable_metadata_ref'],'original_ref':row['original_ref'],
                           'ROI_ref':row['ROI_ref'],'score_evidence_mask_ref':row['factor_score_evidence'][f]['mask_ref']}
            require(c['source_refs']==expected_refs,'Contribution raw source references differ')
            require(c['source_score_contract_ref']==bundle.source_score_contract_ref,'Source scoring contract differs')
            require(c['score_evidence_layer']==row['factor_score_evidence'][f]['layer_type'],'Wrong hard/evidence mask layer')
            original=row['source_metadata']
            require(c['uncertainty']==original.get('uncertainty_resolution',{}).get('resolved_factors',{}).get(f)
                    and c['source_factor_authority']==original.get('factor_authority',{}).get(f),
                    'Source uncertainty/authority changed')
            core|=contributions[c['contribution_id']]
        require(not (core&occupied).any(),'Different primary patch cores overlap')
        occupied|=core
    require(len({bundle.rows[donors[f]]['id'] for f in 'FGD'})==3,'FGD primary donors must be distinct originals')
    return donors


def positive_inputs(bundle,baseline,payload,masks,roi,metadata,baseline_rgb=None):
    from eafd_synthesis.confidence_inputs import build_final_score_inputs,transform_native_component
    z=payload['contributions.npz'];contributions={c['contribution_id']:z['contribution_'+c['contribution_id']] for c in baseline['contributions']}
    donors=verify_source_components(bundle,baseline,contributions)
    gap=payload['gap_completion.npz'];t=payload['terminal_D_completion.npz'];shape=roi.shape
    old={f:masks[f].copy() for f in FACTORS};old['D']=boolean(t['pre_extension_D'],shape,'PreterminalD')
    added=boolean(t['extension_mask'],shape,'Terminal D additions')
    require(not (added&(~roi|np.logical_or.reduce(list(old.values())))).any(),'Terminal D addition outside available normal ROI')
    same(masks['D'],old['D']|added,'Terminal D union')
    records=baseline['synthetic_extensions'];ez=payload['d_extensions.npz']
    # This pre-existing independent decoder checks source component closure,
    # transforms, fitted-D anchors, native score authority, nearest-quilt maps
    # and actual-valid source coverage. RGB is scoped to baseline when saved.
    from eafd_synthesis.validation import validate_source_binding
    source_masks={};source_rois={}
    for key in {c['donor_key'] for c in baseline['contributions']}|{baseline['source']['background']['key']}:
        _,source_rois[key],native=bundle.load(key)
        for f,m in native.items():source_masks[key,f]=m
    source_check=validate_source_binding(baseline,bundle.rows,source_masks=source_masks,source_rois=source_rois,
        scoring_contract=bundle.source_score_contract,scoring_contract_ref=bundle.source_score_contract_ref,
        contribution_masks=contributions,output_image=baseline_rgb,synthetic_extensions=records,
        extension_masks={r['extension_id']:ez['extension_'+r['extension_id']] for r in records},
        extension_source_flat_indices={r['extension_id']:ez['source_flat_indices_'+r['extension_id']] for r in records},
        gap_completion=baseline['gap_completion'],gap_pre_fill_valid=gap['pre_fill_valid'],
        gap_source_flat_indices=gap['source_flat_indices'],gap_pre_fill_masks={f:gap['pre_fill_mask_'+f] for f in FACTORS})
    excluded=set() if baseline_rgb is not None else {'D_EXTENSION_RGB_REQUIRED','GAP_RGB_REQUIRED','FINAL_SCORE_SOURCE_PREREQUISITE'}
    blocking=[x for x in source_check['issues'] if x['code'] not in excluded]
    require(not blocking,'Baseline source binding failed: '+str(blocking[:3]))
    require(source_check['component_score_status']=='PASS','Source component score evidence failed')
    C,FGD=build_final_score_inputs(bundle,baseline['contributions'],contributions,old,roi,
        synthetic_extensions=records,
        extension_masks={r['extension_id']:ez['extension_'+r['extension_id']] for r in records},
        extension_source_flat_indices={r['extension_id']:ez['source_flat_indices_'+r['extension_id']] for r in records},
        gap_completion=baseline['gap_completion'],gap_pre_fill_valid=gap['pre_fill_valid'],
        gap_source_flat_indices=gap['source_flat_indices'],gap_pre_fill_masks={f:gap['pre_fill_mask_'+f] for f in FACTORS})
    # Ensure fine resize cannot silently delete a selected source component.
    for cp in baseline['contributions']:
        if cp['factor']!='D':continue
        _,_,native=bundle.load(cp['donor_key']);labels,_=ndi.label(native['D'],STRUCTURE)
        for cid in cp['selected_factor_component_ids']:
            require(transform_native_component(labels==cid,cp['placement'],shape).any(),'Selected D component disappeared')
    targets=np.flatnonzero(added);indices=t['source_flat_indices']
    require(indices.dtype==np.int32 and indices.shape==(len(targets),) and ((indices>=0)&(indices<roi.size)).all(),
            'Invalid terminal D source map')
    parents=sorted((c for c in baseline['contributions'] if c['factor']=='D'),key=lambda c:c['contribution_id'])
    owners=np.full(shape,-1,np.int32)
    for n,cp in enumerate(parents):owners[contributions[cp['contribution_id']]]=n
    cfg=old['C']|old['F']|old['G']
    require(((owners.ravel()[indices]>=0)&~cfg.ravel()[indices]).all(),'Terminal D texture/confidence source is not pure original D')
    if 'source_owner_ids' in t:same(t['source_owner_ids'],owners.ravel()[indices],'Terminal D source parent IDs')
    update=metadata['score_update_proof'];details=update['regions']
    parent_map={r['id']:r for r in FGD['D']['regions']}
    remaining=added.copy();final_regions=metadata['final_score_evidence']['factor_measurements']['D']['source_confidence_regions']
    final_by_id={r['id']:r for r in final_regions}
    for entry in details:
        parent=parent_map[entry['parent_confidence_region_id']]
        take=parent['mask'].ravel()[indices];select=np.zeros(shape,bool);select.ravel()[targets[take]]=True
        require(select.any() and not (select&~remaining).any(),'Terminal confidence region overlap or empty')
        remaining&=~select;close(entry['confidence'],parent['confidence'],'Terminal D copied confidence')
        require(entry['pixels']==int(select.sum()),'Terminal D region pixel count')
        record=final_by_id[entry['id']];source_ref=record['source_ref']
        for k,v in parent['source_ref'].items():require(source_ref.get(k)==v,'Terminal D original source provenance changed')
        require(source_ref.get('parent_confidence_region_id')==parent['id'],'Terminal D lineage mismatch')
        FGD['D']['regions'].append({'id':entry['id'],'mask':select,'confidence':parent['confidence'],'source_ref':source_ref})
        FGD['D']['values'][select]=parent['confidence']
    require(not remaining.any(),'Terminal D confidence coverage missing')
    close(update['confidence_weighted_pixels_added'],float(FGD['D']['values'][added].sum()),'Terminal D weighted area')
    require(update['new_D_pixels']==len(targets),'Terminal D update count')
    from eafd_synthesis.validation import _D_dense_radial_gap_mask
    missing,status=_D_dense_radial_gap_mask(masks['D'],reference_mask=old['D'])
    require(not missing.any() and status['gap_pixels']==0,'Final D has digital or dense outer gaps')
    status['baseline_RGB_copy_replayed']=baseline_rgb is not None
    status['baseline_source_geometry_checked']=True
    return C,FGD,donors,status


def _payload_file(sample,metadata,name):
    refs=metadata.get('payload_refs',metadata.get('artifact_refs',{}))
    require(name in refs,'Active payload reference missing: '+name)
    ref=refs[name];path=sample/name
    require(path.resolve().parent==sample.resolve() and Path(ref['path']).name==name,'Invalid payload path')
    match(path,ref);return path


def audit_saved_sample(sample_dir,bundle_root,policy,entry=None,*,bundle=None):
    start=time.monotonic();sample=Path(sample_dir).resolve();sid=sample.name
    try:
        from eafd_synthesis.catalog import Bundle
        bundle=Bundle(bundle_root) if bundle is None else bundle
        require(bundle.manifest_ref['sha256']==BUNDLE_SHA,'Unapproved source bundle')
        mp=sample/'metadata.json';initial=pin(mp);meta=read(mp)
        if entry is not None:match(mp,entry['metadata_ref'])
        require(meta['id']==sid and meta['input_manifest_sha256']==BUNDLE_SHA,'Sample/source binding mismatch')
        require(meta['split']=='unassigned' and meta['score_is_calibrated_probability'] is False
                and meta['physical_ground_truth_claimed'] is False,'Unapproved split or diagnostic claim')
        cls=meta['image_class'];require(cls in (0,1),'Unknown class')
        prefix='positive_' if cls else 'negative_';require(sid.startswith(prefix) and sid[len(prefix):].isdigit(),'Class/ID mismatch')
        index=int(sid[len(prefix):]);rgb=load_image(_payload_file(sample,meta,'image.png'),'RGB')
        rgba=load_image(_payload_file(sample,meta,'masks_rgba.png'),'RGBA')
        require(rgb.shape==(2048,2048,3) and rgba.shape==(2048,2048,4),'Final frame must be2048')
        require(set(np.unique(rgba))<={0,255} and meta['mask_channel_order']==list(FACTORS),'Invalid independent binaryCFGD channels')
        roi=circle();roi_path=sample.parent.parent/'ROI.png'
        saved_roi=load_image(roi_path,'L');require(set(np.unique(saved_roi))<={0,255},'ROI not binary')
        same(saved_roi>0,roi,'Saved canonical circle')
        require(not rgb[~roi].any(),'Nonblack outside ROI')
        masks={f:rgba[...,i]>0 for i,f in enumerate(FACTORS)}
        require(all(not (m&~roi).any() for m in masks.values()),'Mask outside ROI')
        counts={f:int(m.sum()) for f,m in masks.items()}
        gap=load_npz(_payload_file(sample,meta,'gap_completion.npz'))
        if cls:
            require(all(counts[f]>0 for f in 'FGD'),'Positive FGD absent')
            baseline=read(_payload_file(sample,meta,'baseline_metadata.json'))
            require(baseline['id']==sid and baseline['source']==meta['source'],'Baseline source ancestry changed')
            payload={'gap_completion.npz':gap}
            for name in ('contributions.npz','d_extensions.npz','terminal_D_completion.npz'):
                payload[name]=load_npz(_payload_file(sample,meta,name))
            baseline_rgb=None
            if (sample/'baseline_image.png').exists():
                baseline_rgb=load_image(_payload_file(sample,meta,'baseline_image.png'),'RGB')
            C,FGD,donors,closure=positive_inputs(bundle,baseline,payload,masks,roi,meta,baseline_rgb)
            computed,measurements=independent_scores(masks,roi,C,FGD,bundle.source_score_contract)
            verify_score_evidence(meta,computed,measurements,C,FGD)
            C_policy=check_C_policy(computed['factor_scores'],counts['C'],index,policy,meta.get('C_policy'))
            require(meta['C_requested']==C_policy['C_present'],'C requested flag differs from saved mask')
            used=set(donors.values())|{meta['source']['background']['key']}
            result={'scores_recomputed_independently':True,'C_policy':C_policy,'D_boundary':closure,
                    'primary_donors':donors,'source_keys':sorted(used),'FGD_raw':C_policy['FGD_raw']}
        else:
            key=meta['source']['negative']['key'];row=bundle.rows[key]
            require(row['collection']=='negative' and meta['source']['negative_id']==row['id'],'Negative source identity')
            summary=meta['source']['negative']
            for k in ('original_ref','ROI_ref'):
                require(summary[k]==row[k],'Negative source pin differs: '+k)
            require(summary['metadata_ref']==row['portable_metadata_ref'],'Negative source metadata pin differs')
            check_negative_scores(meta,row);require(counts['C']==0,'Negative C mask nonempty')
            tr=meta['surface_transform'];angle=tr['angle_degrees_counterclockwise'];gain=tr['brightness_gain']
            low,high=policy.get('negative_brightness_gain_range',[.9,1.1]);alo,ahi=policy.get('negative_rotation_degrees_range',[0.,360.])
            require(math.isfinite(gain) and low<=gain<=high and math.isfinite(angle) and alo<=angle<ahi,'Negative augmentation outside bounds')
            from eafd_synthesis.surface import prepare_surface
            original,source_roi,native=bundle.load(key)
            prepared,labels,transform=prepare_surface(original,source_roi,native,size=2048,angle_degrees=angle,brightness_gain=gain,seed=meta['seed'])
            valid=transform.pop('_valid_surface');same(valid,gap['pre_fill_valid'],'Negative actual validity')
            require(transform==tr,'Negative geometric transform differs from accepted whole-surface operation')
            sources=gap['source_flat_indices'];targets=np.flatnonzero(roi&~valid)
            require(sources.dtype==np.int32 and sources.shape==(len(targets),) and ((sources>=0)&(sources<roi.size)).all()
                    and valid.ravel()[sources].all(),'Negative gap source coordinates invalid')
            expected=prepared.copy();expected.reshape(-1,3)[targets]=prepared.reshape(-1,3)[sources]
            same(rgb,expected,'Negative whole-source rotate/gain/gap RGB')
            for f in FACTORS:
                same(labels[f],gap['pre_fill_mask_'+f],'Negative transformed '+f)
                final=labels[f].copy();final.ravel()[targets]=labels[f].ravel()[sources]
                same(masks[f],final,'Negative copied '+f+' labels')
            from eafd_synthesis.validation import _gap_completion_checks
            checked=_gap_completion_checks(meta,rgb,masks,roi,labels,meta['gap_completion'],valid,sources,saved_prefill=labels)
            require(not checked['issues'],'Negative gap method violation: '+str(checked['issues'][:2]))
            result={'negative_exact_source_scores':True,'negative_RGB_transform_and_label_copy_replayed':True,
                    'source_keys':[key],'rotation_degrees':angle,'brightness_gain':gain,
                    'brightness_clipped_actual_valid_fraction':tr['brightness_clipped_actual_valid_fraction']}
        require(pin(mp)==initial,'Sample metadata changed during audit')
        if entry is not None:
            if 'scores' in entry:require(entry['scores']==meta['scores'],'Manifest score differs')
            if 'RGB_pixel_sha256' in entry:require(entry['RGB_pixel_sha256']==array_sha(rgb),'Manifest decoded image SHA differs')
        return {'id':sid,'image_class':cls,'status':'PASS','metadata_ref':initial,'image_ref':pin(sample/'image.png'),
                'RGB_pixel_sha256':array_sha(rgb),'factor_pixels':counts,'scores':meta['scores'],
                **result,'seconds':time.monotonic()-start}
    except Exception as exc:
        return {'id':sid,'status':'FAIL','error':str(exc),'traceback':traceback.format_exc(),'seconds':time.monotonic()-start}


_WORKER={}
def _init_worker(bundle_root,policy):
    from eafd_synthesis.catalog import Bundle
    _WORKER.update(bundle=Bundle(bundle_root),bundle_root=bundle_root,policy=policy)


def _work(job):
    sample,entry=job
    return audit_saved_sample(sample,_WORKER['bundle_root'],_WORKER['policy'],entry,bundle=_WORKER['bundle'])


def audit_dataset(bundle_root,output,policy,workers=1):
    from eafd_synthesis.catalog import verify_bundle
    root=Path(output).resolve();require(1<=workers<=16,'Workers outside1..16')
    require(root!=Path(bundle_root).resolve() and Path(bundle_root).resolve() not in root.parents,'Output overlaps protected bundle')
    bundle_check=verify_bundle(bundle_root)
    binding_path=root/'run_binding.json';binding_pin=pin(binding_path);binding=read(binding_path)
    require(binding['schema']=='eafd.production019.binding.v1' and binding['policy']==policy,'Run policy binding differs')
    require(binding['bundle_manifest_ref']['sha256']==BUNDLE_SHA,'Run source bundle differs')
    match(Path(bundle_root)/'manifest.json',binding['bundle_manifest_ref'])
    require(binding['config']['seed']==policy['seed'] and binding['config']['size']==2048,'Bound config seed/size differs')
    for name,ref in binding['code_pins'].items():
        path=(HERE/name).resolve()
        require(HERE in path.parents,'Code pin escapes candidate directory');match(path,ref)
    manifest_path=root/'manifest.json';before=pin(manifest_path);manifest=read(manifest_path)
    rows=manifest['samples'];ids=[r['id'] for r in rows]
    require(len(ids)==len(set(ids)),'Duplicate sample IDs')
    counts={'positive':sum(x.startswith('positive_') for x in ids),'negative':sum(x.startswith('negative_') for x in ids)}
    require(counts==binding['requested_counts']==manifest['counts'],'Requested counts differ')
    require(counts=={'positive':binding['config']['positive_count'],'negative':binding['config']['negative_count']},
            'Bound count configuration differs')
    if binding['mode']=='production':require(counts=={'positive':20000,'negative':2000},'Production exact counts differ')
    elif binding['mode']=='negative':require(counts=={'positive':0,'negative':2000},'Negative phase exact count differs')
    else:require(binding['mode']=='profile' and 0<sum(counts.values())<=64,'Unknown or unbounded run mode')
    require(set(ids)=={f'positive_{i:06d}' for i in range(counts['positive'])}|{f'negative_{i:06d}' for i in range(counts['negative'])},
            'Output ID coverage incomplete')
    jobs=[(str(root/'samples'/r['id']),r) for r in rows]
    if workers==1:
        _init_worker(str(bundle_root),policy);results=[_work(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                initializer=_init_worker,initargs=(str(bundle_root),policy)) as pool:results=list(pool.map(_work,jobs))
    seen=set()
    for r in results:
        if r['status']=='PASS':
            if r['RGB_pixel_sha256'] in seen:r.update(status='FAIL',error='Duplicate final decoded RGB')
            seen.add(r['RGB_pixel_sha256'])
    require(pin(manifest_path)==before and pin(binding_path)==binding_pin,'Run manifest/binding changed during audit')
    passed=[r for r in results if r['status']=='PASS'];positives=[r for r in passed if r['image_class']==1]
    high=[r for r in positives if not r['C_policy']['C_mandatory']]
    source_coverage=collections.Counter(k for r in passed for k in r['source_keys'])
    return {'schema':'eafd.independent_production019_audit.v1','status':'PASS' if len(passed)==len(rows) else 'FAIL',
            'counts':counts,'checked_samples':len(results),'passed_samples':len(passed),'failed_samples':len(rows)-len(passed),
            'unique_decoded_RGB':len(seen),'C_groups':{'mandatory':sum(r['C_policy']['C_mandatory'] for r in positives),
                'high_FGD':len(high),'high_FGD_with_C':sum(r['C_policy']['C_present'] for r in high),
                'high_FGD_C_fraction':sum(r['C_policy']['C_present'] for r in high)/len(high) if high else None},
            'source_coverage':dict(sorted(source_coverage.items())),'bundle_verification':bundle_check,
            'manifest_ref':before,'run_binding_ref':binding_pin,'auditor_ref':pin(__file__),'policy':policy,'workers':workers,'rows':results,
            'limits':['Positive score arithmetic and final geometry are independently remeasured. Source transform/confidence decoder is pinned reused infrastructure.',
                      'Post-composition appearance naturalness and physical damage correctness are not certified by numeric PASS.',
                      'Positive RGB after appearance is not claimed byte-identical to raw donor texture. Source masks, membership, confidence and score ancestry are checked.',
                      'Source ancestry is retained but unknown physical-specimen groups are not invented; split remains unassigned.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input','--bundle',dest='bundle',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--policy',required=True,type=Path)
    p.add_argument('--workers',type=int,choices=range(1,17),default=1);args=p.parse_args()
    target=args.output/'independent_QA.json';require(not target.exists(),'QA output must be exclusive')
    began=time.monotonic();policy_ref=pin(args.policy)
    try:
        report=audit_dataset(args.bundle,args.output,read(args.policy),args.workers)
        require(pin(args.policy)==policy_ref,'Audit policy changed during run')
    except Exception as exc:report={'schema':'eafd.independent_production019_audit.v1','status':'FAIL','error':str(exc),'traceback':traceback.format_exc()}
    report.update(policy_ref=policy_ref,seconds=time.monotonic()-began)
    with target.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps({'status':report['status'],'report':str(target),'seconds':report['seconds']}))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
