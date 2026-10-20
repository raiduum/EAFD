"""030 grayscale whole-ROI evaluation; native metrics and explicit final overlay export."""
from pathlib import Path
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from data_030 import collate_whole_roi, microbatch
from gray_roi_030 import restore_native_confidence

FACTORS=('C','F','G','D')

def ratios(c):
    tp,fp,fn,tn=map(int,c)
    div=lambda a,b:float(a/b) if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,valid=tp+fp+fn+tn,
        iou=div(tp,tp+fp+fn),dice=div(2*tp,2*tp+fp+fn),
        precision=div(tp,tp+fp),recall=div(tp,tp+fn))

def macro(metrics):
    def mean(key):
        values=[v[key] for v in metrics.values() if v[key] is not None]
        return float(np.mean(values)) if values else None
    return {key:mean(key) for key in ('iou','dice','precision','recall')}

def summarize(rows):
    counts=np.zeros((2,4,4),np.int64);err=np.zeros((2,5));observed=np.zeros((2,5),np.int64)
    for row in rows:
        c=row['image_class'];counts[c]+=np.asarray(row['counts'])
        p=row['scores']+[row['normalized_weighted_sum']]
        for j,t in enumerate(row['targets']):
            if t is not None: err[c,j]+=abs(p[j]-t);observed[c,j]+=1
    factors={f:ratios(counts[:,j].sum(0)) for j,f in enumerate(FACTORS)}
    mae={str(c):[float(err[c,j]/observed[c,j]) if observed[c,j] else None for j in range(5)] for c in (0,1)}
    mean=lambda v:float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None
    return dict(images=len(rows),class_counts={str(c):sum(r['image_class']==c for r in rows) for c in (0,1)},
        factors=factors,macro_iou=mean([v['iou'] for v in factors.values()]),macro_dice=mean([v['dice'] for v in factors.values()]),
        class_factor_counts=counts.tolist(),class_factors={str(c):{f:ratios(counts[c,j]) for j,f in enumerate(FACTORS)} for c in (0,1)},
        macro_precision=mean([v['precision'] for v in factors.values()]),macro_recall=mean([v['recall'] for v in factors.values()]),mae_by_class=mae,observed_target_counts_by_class={str(c):observed[c].tolist() for c in (0,1)},
        balanced_score_mae=mean([mean(mae[str(c)]) for c in (0,1)]),
        pooled_counts={f:[factors[f][key] for key in ('tp','fp','fn','tn')] for f in FACTORS},
        macro_definition='unweighted mean of defined per-factor pooled ratios; no undefined value imputed',
        target_order=list(FACTORS)+['weighted_sum_normalized_by_fixed_maximum'],
        supervision_scope='candidate_reference_membership',reference_authority_policy='candidate_membership_complete_foreground',
        coverage_scope='unique_native_pixels_whole_RGB_ROI',threshold=.5,
        outside_ROI_selection_pixels=sum(r['outside_ROI_selection_pixels'] for r in rows))

@torch.inference_mode()
def evaluate(module,dataset,*,device,precision,checkpoint_ref,transform_ref,workers=0,output=None,
             probability_bundle=None,probability_model_ref=None,export_limit=None,export_native=False,worker_init_fn=None,
             loader_multiprocessing_context=None):
    device=torch.device(device)
    if type(export_native) is not bool: raise ValueError('EXPLICIT_EXPORT_BOOLEAN_REQUIRED')
    if export_native and (output is None or probability_bundle is None or probability_model_ref is None or dataset.split!='validation'):
        raise ValueError('FINAL_VALIDATION_EXPORT_REQUIRES_OUTPUT_AND_BOUND_PROBABILITY')
    if export_limit is not None and (type(export_limit) is not int or export_limit<0):raise ValueError('NONNEGATIVE_EXPORT_LIMIT_REQUIRED')
    if workers and (loader_multiprocessing_context != 'spawn' or worker_init_fn is None):
        raise ValueError('THREADSAFE030_EVALUATION_REQUIRES_SPAWN_AND_WORKER_INIT')
    rank=dist.get_rank() if dist.is_initialized() else 0;world=dist.get_world_size() if dist.is_initialized() else 1
    indices=list(range(rank,len(dataset),world));local=[];module.eval()
    if probability_bundle is not None and precision!=probability_bundle['transform_config'].get('inference_precision','fp32'):
        raise ValueError('PROBABILITY_INFERENCE_PRECISION_MISMATCH')
    probability_context=None
    if probability_bundle is not None:
        from scores_probability_030 import _begin_verified_pass
        probability_context=_begin_verified_pass(probability_bundle,checkpoint_ref=checkpoint_ref,
            transform_ref=transform_ref,probability_model_ref=probability_model_ref)
    if export_native:
        (Path(output)/'native_outputs').mkdir(parents=True,exist_ok=True)
    loader=DataLoader(dataset,batch_size=1,sampler=indices,num_workers=workers,generator=torch.Generator().manual_seed(24000+rank),
        collate_fn=collate_whole_roi,worker_init_fn=worker_init_fn,
        **({'prefetch_factor':1, 'multiprocessing_context':loader_multiprocessing_context} if workers else {}))
    dtype={'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[precision]
    for index,items in zip(indices,loader):
        item=items[0];b=microbatch(item,device)
        with torch.autocast(device.type,dtype=dtype,enabled=precision!='fp32'):
            p=module(b['image'],b['feature_valid'],return_masks=True)
        if b['image'].ndim!=4 or b['image'].shape[1]!=1:raise ValueError('GRAYSCALE_SINGLE_CHANNEL_REQUIRED')
        scores=p['scores'][0].float().cpu().numpy()
        if scores.shape!=(4,) or not np.isfinite(scores).all() or not ((scores>=0)&(scores<=1)).all():raise ValueError('FINITE_FOUR_FACTOR_SCORES_REQUIRED')
        raw_sum=float(p['score_sum'][0]);weights=module.factor_weights.float().cpu().numpy()
        if not math.isclose(raw_sum,float(np.sum(scores*weights)),abs_tol=2e-6,rel_tol=2e-6):raise ValueError('SCORE_SUM_DRIFT')
        canonical_sum=math.fsum(float(scores[j])*dataset.bundle.weights[f] for j,f in enumerate(FACTORS))
        native=item['native'];roi=native['roi'];target=native['mask_target'];valid=native['mask_valid'] & roi[None]
        confidence=restore_native_confidence(p['mask_logits'],item['geometry'],roi)
        if roi.dtype!=np.bool_ or target.dtype!=np.bool_ or valid.dtype!=np.bool_ or target.shape!=(4,*roi.shape) or valid.shape!=(4,*roi.shape):raise ValueError('NATIVE_REFERENCE_SHAPES')
        expected_valid=np.broadcast_to(roi,(4,*roi.shape)).copy()
        if item['image_class']==0:expected_valid[0]=False
        if not np.array_equal(valid,expected_valid):raise ValueError('COMPLETE_CANDIDATE_NATIVE_VALID_DOMAIN_REQUIRED')
        if confidence.shape!=(4,*roi.shape) or not np.isfinite(confidence).all() or not ((confidence>=0)&(confidence<=1)).all():raise ValueError('FINITE_NATIVE_CONFIDENCE_REQUIRED')
        predicted=confidence>=.5
        cc=np.stack(((predicted&target&valid).sum((1,2)),(predicted&~target&valid).sum((1,2)),
                     (~predicted&target&valid).sum((1,2)),(~predicted&~target&valid).sum((1,2))),axis=1)
        source_record=dataset.records[index]
        if source_record['sample_id']!=item['sample_id']:raise ValueError('EVALUATION_SOURCE_ID_MISMATCH')
        if item['image_class']==0 and (source_record['factor_target'][0] is not None or source_record['sum_target'] is not None):raise ValueError('NEGATIVE_C_SUM_TARGETS_MUST_BE_NULL')
        targets=list(source_record['factor_target'])+[None if source_record['sum_target'] is None else source_record['sum_target']/math.fsum(dataset.bundle.weights.values())]
        row=dict(sample_id=item['sample_id'],image_class=int(item['image_class']),ancestor_groups=item['ancestor_groups'],
            scores=scores.tolist(),weighted_sum=canonical_sum,normalized_weighted_sum=canonical_sum/math.fsum(dataset.bundle.weights.values()),
            model_weighted_sum_fp32=raw_sum,targets=targets,reference_weighted_sum=source_record['sum_target'],counts=cc.tolist(),
            metrics={f:ratios(cc[j]) for j,f in enumerate(FACTORS)},geometry=item['geometry'],
            outside_ROI_selection_pixels=int(predicted[:,~roi].sum()),source_refs=item['source_refs'])
        if row['outside_ROI_selection_pixels']!=0:raise ValueError('OUTSIDE_ROI_OUTPUT')
        row['macro_metrics']=macro(row['metrics'])
        if probability_bundle is not None:
            from scores_probability_030 import predict_scores_probability
            from scores_probability_030 import validate_output_row
            row['score_probability_output']=predict_scores_probability(probability_bundle,scores[None],
                checkpoint_ref=checkpoint_ref,transform_ref=transform_ref,probability_model_ref=probability_model_ref,
                reported_raw_sum=[raw_sum],_verified_context=probability_context)[0]
            validate_output_row(probability_bundle,row['score_probability_output'],checkpoint_ref=checkpoint_ref,transform_ref=transform_ref,_verified_context=probability_context)
            if export_native and (export_limit is None or index<export_limit):
                from export_overlay_030 import export_overlay
                row['native_output']=export_overlay(Path(output)/'native_outputs',item['sample_id'],
                    native['rgb'],roi,confidence,geometry=item['geometry'],checkpoint_ref=checkpoint_ref,
                    transform_ref=transform_ref,score_probability_output=row['score_probability_output'],
                    metrics=row['metrics'],source_refs=item['source_refs'],image_class=row['image_class'],
                    reference_scores=row['targets'][:4])
        local.append(row)
        if (index//world+1)%4==0:print({'event':'evaluate','rank':rank,'split':dataset.split,'local_images':len(local)},flush=True)
    shards=[None]*world
    if dist.is_initialized():dist.all_gather_object(shards,local)
    else:shards=[local]
    rows=sorted([r for shard in shards for r in shard],key=lambda r:r['sample_id'])
    if len(rows)!=len(dataset) or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('EVALUATION_MEMBERSHIP')
    readout=dict(scores=[r['scores'] for r in rows],score_sum=[r['weighted_sum'] for r in rows],
        image_class=[r['image_class'] for r in rows],sample_ids=[r['sample_id'] for r in rows],
        ancestor_groups=[r['ancestor_groups'] for r in rows],split=dataset.split,
        checkpoint_ref=checkpoint_ref,transform_ref=transform_ref,inference_precision=precision,
        targets=[r['targets'][:4] for r in rows],target_mask=[[v is not None for v in r['targets'][:4]] for r in rows],
        sum_target=[r['reference_weighted_sum'] for r in rows],
        sum_mask=[r['targets'][4] is not None for r in rows])
    expected_ids={r['sample_id'] for r in dataset.records}
    if {r['sample_id'] for r in rows}!=expected_ids:raise ValueError('EVALUATION_EXACT_BOUND_IDS_DIFFER')
    exported=[r for r in rows if 'native_output' in r]
    if export_native and len(exported)!=(len(dataset) if export_limit is None else min(len(dataset),export_limit)):raise ValueError('EXPORT_MEMBERSHIP_COUNT')
    result=dict(export_requested=export_native,exported_images=len(exported),exported_PNG_count=len(exported),exported_membership_NPZ_count=len(exported),selected_checkpoint_ref=checkpoint_ref,status='PASS_COMPLETE_WHOLE_ROI_EVALUATION',**summarize(rows),rows=rows)
    if probability_context is not None:
        from scores_probability_030 import _finish_verified_pass
        result['probability_pass_validation']=_finish_verified_pass(probability_context)
    return readout,result
