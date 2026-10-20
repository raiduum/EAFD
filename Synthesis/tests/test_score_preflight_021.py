"""Upper-bound math, typed rejection, durable history and narrow cleanup."""
import copy
from contextlib import nullcontext
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import pytest
from scipy import ndimage as ndi
import production_pipeline as pipeline
import run_production as driver
from production_policy import WEIGHTS,optional_c,decision
from eafd_synthesis import placement
from eafd_synthesis.score_preflight import (EarlyCRequired,bound_from_counts,
    require_C_if_impossible,validate_rejection_evidence,ROUNDING_MARGIN)


def policy():
    return {'threshold_raw':3.145329656518916,'seed':101,
        'optional_C_method':'sha256-first8bytes-big-endian-mod3-zero',
        'comparator':'FGD_raw < threshold_raw','require_final_total_floor':True}


def low_bound():
    return bound_from_counts({'C':0,'F':10,'G':20,'D':10},1000,950,policy()['threshold_raw'])


def test_random_final_gap_masks_never_exceed_preflight_bound():
    rng=np.random.default_rng(921)
    for _ in range(200):
        roi=rng.random((31,35))>.05
        valid=roi&(rng.random(roi.shape)>.2)
        masks={f:valid&(rng.random(roi.shape)<rng.uniform(.01,.5)) for f in 'FGD'}
        masks['C']=np.zeros_like(roi)
        bound=bound_from_counts({f:int(masks[f].sum()) for f in 'CFGD'},int(roi.sum()),int(valid.sum()),3.145329656518916)
        gap=roi&~valid
        final={f:masks[f]|(gap&(rng.random(roi.shape)<rng.uniform(0,1))) for f in 'FGD'}
        area=final['F'].sum()/roi.sum();_,count=ndi.label(final['F'],structure=np.ones((3,3),bool))
        f=area+area*(1-area)*(1-1/count) if count else 0.
        g=float((rng.random(roi.shape)*final['G']).sum()/roi.sum())
        d=float((rng.random(roi.shape)*final['D']).sum()/roi.sum())
        total=math.fsum((WEIGHTS['F']*f,WEIGHTS['G']*g,WEIGHTS['D']*d))
        assert total <= bound['FGD_upper_bound_raw']+ROUNDING_MARGIN


def test_margin_no_C_and_evidence_validation():
    b=low_bound();validate_rejection_evidence(b,policy()['threshold_raw'])
    counts=b['planned_factor_pixels']
    equal=bound_from_counts(counts,1000,950,b['FGD_upper_bound_raw'])
    near=bound_from_counts(counts,1000,950,b['FGD_upper_bound_raw']+ROUNDING_MARGIN/2)
    assert not equal['strictly_below_with_margin'] and not near['strictly_below_with_margin']
    assert bound_from_counts(dict(counts,C=1),1000,950,policy()['threshold_raw']) is None
    bad=copy.deepcopy(b);bad['FGD_upper_bound_raw']=0
    with pytest.raises(ValueError):validate_rejection_evidence(bad,policy()['threshold_raw'])
    with pytest.raises(ValueError):validate_rejection_evidence(b,0.)


def test_mask_gate_raises_only_for_proven_low_C_absent_plan():
    roi=np.ones((32,32),bool);valid=roi.copy()
    masks={f:np.zeros_like(roi) for f in 'CFGD'}
    for f in 'FGD':masks[f][5:8,5:8]=True
    with pytest.raises(EarlyCRequired) as caught:
        require_C_if_impossible(masks,roi,valid,policy()['threshold_raw'])
    assert caught.value.evidence['upper_bound_not_final_score']
    masks['C'][6,6]=True
    assert require_C_if_impossible(masks,roi,valid,policy()['threshold_raw']) is None
    valid[6,6]=False
    with pytest.raises(ValueError,match='every planned core'):
        require_C_if_impossible(masks,roi,valid,policy()['threshold_raw'])


def test_actual_placement_bound_precedes_all_RGB_and_C_true_is_bit_exact():
    from test_geometry_first_021 import asset,background,equal
    config={'max_attempts':32,'d_min_scale':1.}
    rgb=background();assets=[asset(f) for f in 'DFG']
    with patch.object(placement,'_blend') as blend:
        with pytest.raises(EarlyCRequired) as caught:
            placement.place_factors(rgb,assets,177,config,
                                    score_preflight_threshold=policy()['threshold_raw'])
    blend.assert_not_called()
    assert len(caught.value.planned_sources)==3
    assert caught.value.evidence['gap_pixels_upper_bound']==0
    assets.append(asset('C'))
    without=placement.place_factors(rgb,assets,177,config)
    enabled=placement.place_factors(rgb,assets,177,config,
                                   score_preflight_threshold=policy()['threshold_raw'])
    equal(without,enabled)


def setup_pipeline(tmp_path):
    root=tmp_path.resolve();(root/'samples').mkdir()
    Image.fromarray(np.ones((4,4),np.uint8)*255).save(root/'ROI.png')
    worker={'root':root,'config':{'seed':101,'positive_count':20,'C_fraction':.5},
            'catalog':{},'roi':np.ones((4,4),bool),
            'bundle':SimpleNamespace(manifest_ref={'sha256':'a'*64})}
    return root,worker


def test_bound_build_is_rejection_not_failure_and_cleanup_is_scoped(tmp_path):
    root,worker=setup_pipeline(tmp_path)
    with patch.dict(pipeline._WORKER,worker,clear=True):
        pipeline.set_admission_policy(policy())
        with patch.object(pipeline,'generate_positive',side_effect=EarlyCRequired(low_bound())) as generate:
            with pytest.raises(EarlyCRequired) as caught:
                pipeline.build_candidate(1,5,1,seed_override=19,force_C=False)
        assert generate.call_args.kwargs['score_preflight_threshold']==policy()['threshold_raw']
        partial=caught.value.partial_rejection;attempt=Path(partial['attempt_root'])
        assert not (attempt/'build_failure.json').exists()
        assert (attempt/'score_preflight_rejection.json').is_file()
        with pytest.raises(FileNotFoundError):pipeline.cleanup_score_preflight(partial)
        reject={k:partial[k] for k in ('id','attempt','seed','scores','upper_bound_not_final_score','bound_evidence')}
        reject.update(status='REJECT_SCORE_POLICY',C_policy=driver.early_C_policy(partial['bound_evidence'],5,policy()))
        driver.write_new(root/'rejections'/partial['id']/'0001.json',reject)
        marker=attempt/'transient'/'unexpected';marker.write_text('preserve')
        with pytest.raises(ValueError,match='not an empty'):pipeline.cleanup_score_preflight(partial)
        assert marker.read_text()=='preserve';marker.unlink()
        pipeline.cleanup_score_preflight(partial)
        assert not (attempt/'transient').exists()
        assert (attempt/'attempt_binding.json').exists() and (attempt/'score_preflight_rejection.json').exists()
        assert (root/'ROI.png').is_file()


def test_no_policy_or_C_true_does_not_forward_threshold(tmp_path):
    root,worker=setup_pipeline(tmp_path)
    with patch.dict(pipeline._WORKER,worker,clear=True):
        for attempt,force in ((1,False),(2,True)):
            if force:pipeline.set_admission_policy(policy())
            with patch.object(pipeline,'generate_positive',side_effect=RuntimeError('stop')) as generate:
                with pytest.raises(RuntimeError,match='stop'):
                    pipeline.build_candidate(1,5,attempt,seed_override=19,force_C=force)
            assert 'score_preflight_threshold' not in generate.call_args.kwargs


def test_negative_never_uses_positive_bound(tmp_path):
    root,worker=setup_pipeline(tmp_path)
    with patch.dict(pipeline._WORKER,worker,clear=True):
        pipeline.set_admission_policy(policy())
        with patch.object(pipeline,'generate_negative',side_effect=RuntimeError('negative stop')) as generate, \
             patch.object(pipeline,'generate_positive') as positive:
            with pytest.raises(RuntimeError,match='negative stop'):
                pipeline.build_candidate(0,5,1,seed_override=19)
        assert not generate.call_args.kwargs;positive.assert_not_called()


def test_driver_early_rejection_advances_C_and_attempt_then_still_audits(tmp_path):
    p=policy();index=next(i for i in range(100) if not optional_c(p['seed'],i));calls=[]
    values={'C':.6,'F':.01,'G':.01,'D':.01}
    scores={'factor_scores':values,'weighted_sum':math.fsum(WEIGHTS[f]*values[f] for f in 'CFGD')}
    def build(cls,idx,attempt,seed_override=None,force_C=None):
        calls.append((attempt,seed_override,force_C))
        if attempt==1:raise EarlyCRequired(low_bound())
        return {'scores':scores,'C_requested':True}
    fake=SimpleNamespace(build_candidate=build,cleanup_score_preflight=Mock(),
        cpu_audit_backend=nullcontext,get_worker_bundle=lambda:None,
        render_candidate=Mock(return_value={'sample_dir':'mock'}))
    with patch.dict(driver.WORK,{'pipeline':fake,'root':tmp_path,'bundle':'mock','policy':p,
                                'config':{'seed':101},'max_attempts':2},clear=True), \
         patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)), \
         patch('audit_production.audit_saved_sample',return_value={'status':'PASS'}) as audit:
        result=driver.run_job((1,index,1))
    assert result['status']=='PASS' and calls[0][2] is False and calls[1][2] is True
    assert calls[1][1]-calls[0][1]==1000000007
    row=json.loads((tmp_path/'rejections'/f'positive_{index:06d}'/'0001.json').read_text())
    assert row['scores'] is None and row['upper_bound_not_final_score'] and row['C_policy']['next_force_C']
    assert not (tmp_path/'failures').exists()
    assert result['admission_details']['C_policy']==decision(scores,True,index,p)
    fake.render_candidate.assert_called_once();audit.assert_called_once();fake.cleanup_score_preflight.assert_called_once()


def test_resume_partial_receipt_before_driver_write_preserves_next_force_C(tmp_path):
    root,worker=setup_pipeline(tmp_path)
    with patch.dict(pipeline._WORKER,worker,clear=True):
        pipeline.set_admission_policy(policy())
        with patch.object(pipeline,'generate_positive',side_effect=EarlyCRequired(low_bound())):
            with pytest.raises(EarlyCRequired):pipeline.build_candidate(1,5,1,seed_override=19,force_C=False)
    state=driver.next_job_state(root,'positive_000005',1,5,policy())
    assert state['next_attempt']==2 and state['force_C_for_next_attempt'] is True


def test_invalid_bound_stays_fatal_not_policy_rejection(tmp_path):
    p=policy();index=next(i for i in range(100) if not optional_c(p['seed'],i))
    bad=low_bound();bad['FGD_upper_bound_raw']=0
    fake=SimpleNamespace(build_candidate=Mock(side_effect=EarlyCRequired(bad)))
    with patch.dict(driver.WORK,{'pipeline':fake,'root':tmp_path,'policy':p,'config':{'seed':101},
                                'max_attempts':2},clear=True), \
         patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)):
        result=driver.run_job((1,index,1))
    assert result['status']=='FAIL' and result['failure']['status']=='FAIL_INTEGRITY'
    assert not (tmp_path/'rejections').exists()
