import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image
import pytest

HERE=Path(__file__).resolve().parent
CODE=HERE.parent
sys.path[:0]=[str(CODE),str(CODE/'vendor014')]
from eafd_synthesis import terminal_score_bound024 as bound
import production_pipeline as pipeline
import run_production as driver
from production_policy import decision,optional_c


def fixture():
    roi=np.ones((100,100),bool)
    masks={f:np.zeros_like(roi) for f in 'CFGD'}
    pixels={'C':25,'F':1000,'G':1000,'D':200}
    for f in 'CFGD':masks[f].ravel()[:pixels[f]]=True
    values={'C':.35,'F':.1,'G':.08,'D':.01}
    scores={'factor_scores':values,'weighted_sum':math.fsum(bound.WEIGHTS[f]*values[f] for f in 'CFGD')}
    meta={'id':'positive_000005','image_class':1,'C_requested':True,'scores':scores,
        'final_score_evidence':{'schema':'eafd.final_mask_scores.v1','ROI_pixels':10000,
            'fixed_weights':dict(bound.WEIGHTS),'factor_measurements':{f:{'visible_pixels':pixels[f],
            'ROI_pixels':10000,'score':values[f]} for f in 'CFGD'}}}
    return meta,masks,roi


def rawref():return {'path':'baseline/metadata.json','sha256':'b'*64,'bytes':2000}
def policy():return {'seed':101,'threshold_raw':3.145329656518916,
    'optional_C_method':'sha256-first8bytes-big-endian-mod3-zero',
    'comparator':'FGD_raw < threshold_raw','require_final_total_floor':True}
def evidence(threshold=None):
    m,ms,r=fixture()
    return bound.bound_from_baseline(m['scores'],{f:int(ms[f].sum()) for f in 'CFGD'},
        int(r.sum()),policy()['threshold_raw'] if threshold is None else threshold,.9,rawref())


def test_conservative_cap_includes_integer_tolerance_and_score_uncertainty():
    e=evidence();assert e['added_D_pixels_upper_bound']==181
    assert e['D_score_upper_bound']==.01+181/10000
    assert e['strictly_below_with_margin']
    p=bound.rejection_policy(e,5,policy())
    assert p['C_present'] and p['next_force_C'] and p['FGD_below_threshold']
    assert p['final_weighted_sum'] is None and p['FGD_weighted_sum'] is None
    assert bound.validate_rejection_evidence(e,policy()['threshold_raw'])==e


def test_random_valid_final_D_and_confidence_scores_do_not_exceed_bound():
    rng=np.random.default_rng(2401)
    for _ in range(500):
        R=int(rng.integers(3,100000));pixels={f:int(rng.integers(1,R+1)) for f in 'CFGD'}
        a={f:pixels[f]/R for f in 'CFGD'};N=int(rng.integers(1,200))
        v={'C':float(rng.random()),'F':a['F']+a['F']*(1-a['F'])*(1-1/N),
           'G':a['G']*float(rng.random()),'D':a['D']*float(rng.random())}
        s={'factor_scores':v,'weighted_sum':math.fsum(bound.WEIGHTS[f]*v[f] for f in 'CFGD')}
        cap=float(rng.uniform(0,2));e=bound.bound_from_baseline(s,pixels,R,3.145,cap,rawref())
        allowed=min(R-pixels['D'],math.floor(cap*pixels['D']+1e-9))
        extra=int(rng.integers(0,allowed+1));d=v['D']+extra/R*float(rng.random())
        actual=math.fsum([bound.WEIGHTS[f]*v[f] for f in 'CFG']+[bound.WEIGHTS['D']*d])
        assert actual<=e['final_total_upper_bound_raw']+1e-12


def test_near_threshold_never_rejects_and_mutated_or_null_evidence_fails():
    upper=evidence(0.)['final_total_upper_bound_raw']
    e=evidence(upper+bound.ROUNDING_MARGIN/2)
    assert not e['strictly_below_with_margin']
    with pytest.raises(ValueError):bound.validate_rejection_evidence(e,e['threshold_raw'])
    for key,value in [('final_total_upper_bound_raw',0.),('added_D_pixels_upper_bound',0),
                      ('D_score_upper_bound',0.),('C_present',False)]:
        e=evidence();e[key]=value
        with pytest.raises(ValueError):bound.validate_rejection_evidence(e,policy()['threshold_raw'])
    m,ms,r=fixture()
    for bad in (None,{'factor_scores':None}):
        with pytest.raises(ValueError):bound.bound_from_baseline(bad,{f:int(ms[f].sum()) for f in 'CFGD'},10000,3.,.9,rawref())


def test_real_geometry_scope_and_verified_score_evidence_required():
    m,ms,r=fixture();before=copy.deepcopy((m,ms,r))
    with pytest.raises(bound.TerminalScoreUpperBoundRejected):
        bound.require_terminal_total_possible(m,ms,r,policy()['threshold_raw'],pipeline.TERMINAL_D_POLICY,rawref())
    assert m==before[0] and all(np.array_equal(ms[f],before[1][f]) for f in 'CFGD') and np.array_equal(r,before[2])
    for mutate in ('C_absent','count','ROI','score'):
        mm=copy.deepcopy(m)
        if mutate=='C_absent':mm['C_requested']=False
        elif mutate=='count':mm['final_score_evidence']['factor_measurements']['F']['visible_pixels']-=1
        elif mutate=='ROI':mm['final_score_evidence']['ROI_pixels']-=1
        else:mm['scores']['factor_scores']['D']=.8
        with pytest.raises(ValueError):bound.require_terminal_total_possible(mm,ms,r,3.145,pipeline.TERMINAL_D_POLICY,rawref())


def pipeline_rejection(tmp_path):
    root=tmp_path.resolve();(root/'samples').mkdir();meta,masks,roi=fixture()
    Image.fromarray(roi.astype(np.uint8)*255).save(root/'ROI.png')
    worker={'root':root,'config':{'seed':101,'positive_count':20,'C_fraction':0.},
        'catalog':{},'roi':roi,'bundle':SimpleNamespace(rows={},manifest_ref={'sha256':'a'*64})}
    def publish(path,rgb,ms,m):
        dest=path/'samples'/m['id'];dest.mkdir()
        (dest/'metadata.json').write_text(json.dumps(m))
        Image.fromarray(rgb).save(dest/'image.png')
        return {'id':m['id']}
    with patch.dict(pipeline._WORKER,worker,clear=True), \
         patch.object(pipeline,'generate_positive',return_value=(np.zeros((100,100,3),np.uint8),masks,meta)), \
         patch.object(pipeline,'publish_sample',side_effect=publish), \
         patch.object(pipeline,'read_saved_sample') as readback, \
         patch.object(pipeline,'repair_one') as seam, patch.object(pipeline,'publish_positive') as terminal:
        pipeline.set_admission_policy(policy())
        with pytest.raises(bound.TerminalScoreUpperBoundRejected) as caught:
            pipeline.build_candidate(1,5,1,seed_override=19,force_C=True)
    readback.assert_called_once();seam.assert_not_called();terminal.assert_not_called()
    return root,worker,caught.value


def test_pipeline_rejects_before_seam_retains_receipts_and_guards_cleanup(tmp_path):
    root,worker,exc=pipeline_rejection(tmp_path);partial=exc.partial_rejection;attempt=Path(partial['attempt_root'])
    assert not (attempt/'build_failure.json').exists() and partial['baseline_readback_passed']
    assert (attempt/'terminal_bound_baseline_metadata.json').is_file()
    state=driver.next_job_state(root,partial['id'],1,5,policy())
    assert state['next_attempt']==2 and state['force_C_for_next_attempt'] is True
    with patch.dict(pipeline._WORKER,worker,clear=True):
        with pytest.raises(FileNotFoundError):pipeline.cleanup_terminal_score_preflight(partial)
        reject={k:partial[k] for k in ('id','attempt','seed','scores','upper_bound_not_final_score','bound_evidence')}
        reject.update(status='REJECT_SCORE_POLICY',C_policy=bound.rejection_policy(exc.evidence,5,policy()))
        driver.write_new(root/'rejections'/partial['id']/'0001.json',reject)
        marker=attempt/'transient'/'unexpected';marker.write_text('retain')
        with pytest.raises(ValueError,match='changed'):pipeline.cleanup_terminal_score_preflight(partial)
        assert marker.read_text()=='retain';marker.unlink()
        pipeline.cleanup_terminal_score_preflight(partial)
    assert not (attempt/'transient').exists() and (attempt/'terminal_bound_baseline_metadata.json').is_file()


def test_driver_terminal_rejection_advances_seed_keeps_C_and_still_audits(tmp_path):
    p=policy();index=next(i for i in range(100) if optional_c(p['seed'],i));sid=f'positive_{index:06d}'
    calls=[];scores={'factor_scores':{'C':.6,'F':.01,'G':.01,'D':.01}}
    scores['weighted_sum']=math.fsum(bound.WEIGHTS[f]*scores['factor_scores'][f] for f in 'CFGD')
    def build(cls,idx,attempt,seed_override,force_C):
        calls.append((attempt,seed_override,force_C))
        if attempt==1:raise bound.TerminalScoreUpperBoundRejected(evidence())
        return {'scores':scores,'C_requested':True}
    fake=SimpleNamespace(build_candidate=build,render_candidate=Mock(return_value={'sample_dir':'mock'}),
        cleanup_terminal_score_preflight=Mock(),cpu_audit_backend=pipeline.cpu_audit_backend,get_worker_bundle=Mock(return_value=None))
    with patch.dict(driver.WORK,{'pipeline':fake,'root':tmp_path,'bundle':'mock','policy':p,
            'config':{'seed':101},'max_attempts':2},clear=True), \
         patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)), \
         patch('audit_production.audit_saved_sample',return_value={'status':'PASS'}) as audit:
        result=driver.run_job((1,index,1))
    assert result['status']=='PASS' and calls[0][2] is True and calls[1][2] is True
    assert calls[1][1]-calls[0][1]==1000000007
    row=json.loads((tmp_path/'rejections'/sid/'0001.json').read_text())
    assert row['scores'] is None and row['upper_bound_not_final_score'] and row['C_policy']['next_force_C']
    fake.render_candidate.assert_called_once();audit.assert_called_once();fake.cleanup_terminal_score_preflight.assert_called_once()
    assert result['admission_details']['C_policy']==decision(scores,True,index,p)


def test_invalid_terminal_bound_remains_fatal(tmp_path):
    p=policy();index=next(i for i in range(100) if optional_c(p['seed'],i));e=evidence();e['D_score_upper_bound']=0.
    fake=SimpleNamespace(build_candidate=Mock(side_effect=bound.TerminalScoreUpperBoundRejected(e)))
    with patch.dict(driver.WORK,{'pipeline':fake,'root':tmp_path,'policy':p,
            'config':{'seed':101},'max_attempts':2},clear=True), \
         patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)):
        result=driver.run_job((1,index,1))
    assert result['status']=='FAIL' and result['failure']['status']=='FAIL_INTEGRITY'
    assert not (tmp_path/'rejections').exists()


def test_CPU_audit_disables_D_lookup_and_restores_even_on_failure():
    events=[]
    cache=SimpleNamespace(is_installed=lambda:True,
        uninstall=lambda:events.append('uninstall'),
        install=lambda config:events.append(('install',config)))
    config={'D_fine_cache024':{'fixture':True}}
    with patch.dict(pipeline._WORKER,{'config':config},clear=True), \
         patch.dict(sys.modules,{'d_fine_cache024':cache}):
        with pytest.raises(RuntimeError,match='audit fixture'):
            with pipeline.cpu_audit_backend():
                assert events==['uninstall']
                raise RuntimeError('audit fixture')
    assert events==['uninstall',('install',config)]
