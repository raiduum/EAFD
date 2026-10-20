"""Catalog upper bounds precede donor assets; old geometry gate remains valid."""
import copy
import math
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
import pytest
from eafd_synthesis import engine,placement
from eafd_synthesis.score_preflight import (EarlyCRequired,require_C_before_asset_load,
    validate_rejection_evidence,FG_WEIGHT,D_WEIGHT,ROUNDING_MARGIN,CATALOG_SCHEMA)


def catalog_fixture():
    rows=[];picked={f:'Frozen/'+f for f in 'DFG'}
    for primary in 'DFGC':
        for factor in 'CFGD':
            included=([primary,'G'] if primary=='F' else [primary]) if factor==primary else [factor]
            n=100 if factor==primary else 70
            rows.append({'key':'Frozen/'+primary,'donor_id':primary,'factor':factor,'native_pixels':n,
                         'patch_native_pixels':150 if factor==primary and primary=='F' else n,
                         'included_factors':included,'eligibility_issues':[]})
    c={'schema':'eafd.whole_factor_catalog.v2','size':2048,'component_subselection':False,
       'max_source_cross_factor_overlap':None,'source_companion_policy':'whole_component_overlap_closure',
       'bundle_manifest_sha256':'a'*64,'rows':rows,'eligible':{f:['Frozen/'+f] for f in 'CFGD'}}
    return c,{(r['key'],r['factor']):r for r in rows},picked


def test_catalog_companion_full_native_upper_and_exact_evidence_validation():
    c,info,picked=catalog_fixture()
    with pytest.raises(EarlyCRequired) as caught:
        require_C_before_asset_load(c,info,picked,10000,9500,3.145329656518916)
    e=caught.value.evidence
    assert e['schema']==CATALOG_SCHEMA and e['catalog_factor_pixel_upper_bounds']=={'F':100,'G':170}
    assert e['actual_valid_lower_bound_pixels']==9500 and e['gap_pixels_upper_bound']==500
    assert 'planned_factor_pixels' not in e and not e['donor_asset_RGB_decoding_or_placement_performed']
    validate_rejection_evidence(e,3.145329656518916)
    bad=copy.deepcopy(e);bad['catalog_factor_pixel_upper_bounds']['G']=0
    with pytest.raises(ValueError):validate_rejection_evidence(bad,3.145329656518916)
    bad=copy.deepcopy(e);bad['selected_catalog_records'][1]['factor_native_pixels']['F']=99
    with pytest.raises(ValueError):validate_rejection_evidence(bad,3.145329656518916)
    assert all(x['placement_not_performed'] for x in caught.value.planned_sources)


def test_catalog_C_presence_disables_rejection_and_threshold_margin_is_strict():
    c,info,picked=catalog_fixture()
    with pytest.raises(EarlyCRequired) as caught:require_C_before_asset_load(c,info,picked,10000,9500,3.)
    upper=caught.value.evidence['FGD_upper_bound_raw']
    result=require_C_before_asset_load(c,info,picked,10000,9500,upper+ROUNDING_MARGIN/2)
    assert not result['strictly_below_with_margin']
    info['Frozen/F','F']['included_factors'].append('C')
    assert require_C_before_asset_load(c,info,picked,10000,9500,3.) is None


@pytest.mark.parametrize('corrupt',['schema','eligibility','full_identity','count','companion','donors'])
def test_catalog_bad_authority_fails_closed(corrupt):
    c,info,picked=catalog_fixture()
    if corrupt=='schema':c['component_subselection']=True
    elif corrupt=='eligibility':info['Frozen/F','F']['eligibility_issues']=['bad']
    elif corrupt=='full_identity':info['Frozen/F','G']['donor_id']='other'
    elif corrupt=='count':info['Frozen/F','G']['native_pixels']=-1
    elif corrupt=='companion':info['Frozen/F','F']['included_factors']=['G']
    else:
        for factor in 'CFGD':info['Frozen/F',factor]['donor_id']='D'
    with pytest.raises(ValueError):require_C_before_asset_load(c,info,picked,10000,9500,3.)


def test_random_native_subset_and_gap_scores_are_bounded():
    rng=np.random.default_rng(220214)
    for _ in range(200):
        c,info,picked=catalog_fixture()
        for primary in 'DFG':
            p=info[picked[primary],primary]
            p['native_pixels']=int(rng.integers(1,700));p['patch_native_pixels']=p['native_pixels']+int(rng.integers(0,700))
            for f in set(p['included_factors'])&set('FG'):
                if f!=primary:info[picked[primary],f]['native_pixels']=int(rng.integers(1,1500))
        R=10000;valid=int(rng.integers(1,R+1))
        e=require_C_before_asset_load(c,info,picked,R,valid,0.)
        af=min(1.,(rng.uniform(0,e['catalog_factor_pixel_upper_bounds']['F'])+rng.uniform(0,R-valid))/R)
        ag=min(1.,(rng.uniform(0,e['catalog_factor_pixel_upper_bounds']['G'])+rng.uniform(0,R-valid))/R)
        N=int(rng.integers(1,1000));F=af+af*(1-af)*(1-1/N)
        total=FG_WEIGHT*(F+ag*rng.random())+D_WEIGHT*rng.random()
        assert total<=e['FGD_upper_bound_raw']+ROUNDING_MARGIN


def test_FG_containing_D_primary_cannot_scale_or_fine_rotate():
    from test_geometry_first_021 import asset
    a=asset('D');a['factor_masks']={'D':a['mask'].copy(),'F':a['mask'].copy()}
    with pytest.raises(placement.PlacementError,match='Bundle scaling'):
        placement._view(a,.9,0,False)
    with pytest.raises(placement.PlacementError):placement._fine_view(a,1.,1.,render_rgb=False)
    for rotation in range(4):
        for flip in (False,True):
            v=placement._view(a,1.,rotation,flip)
            assert int(v.factor_masks['F'].sum())==int(a['factor_masks']['F'].sum())


def fake_engine_input():
    c,info,picked=catalog_fixture()
    bundle=SimpleNamespace(groups={'Background':['Background/a']},rows={r['key']:{'id':r['donor_id']} for r in c['rows']},
                           load=Mock(return_value=(None,None,None)),asset=Mock(side_effect=RuntimeError('asset sentinel')))
    config={'seed':22,'positive_count':20000,'C_fraction':0.,'max_donor_combinations_per_sample':2}
    rgb=np.zeros((2048,2048,3),np.uint8);roi=engine.circle_mask(2048)
    return bundle,c,config,(rgb,{}, {'_valid_surface':roi})


def test_actual_engine_bound_runs_before_any_donor_asset_or_placement():
    bundle,c,config,surface=fake_engine_input()
    with patch.object(engine,'prepare_surface',return_value=surface),patch.object(engine,'place_factors') as place:
        with pytest.raises(EarlyCRequired) as caught:
            engine.generate_positive(bundle,c,0,config,score_preflight_threshold=3.145329656518916)
    bundle.asset.assert_not_called();place.assert_not_called()
    assert caught.value.evidence['schema']==CATALOG_SCHEMA


@pytest.mark.parametrize('with_policy,with_C',[(False,False),(True,True)])
def test_actual_engine_no_policy_and_C_true_keep_asset_path(with_policy,with_C):
    bundle,c,config,surface=fake_engine_input();config['C_fraction']=float(with_C)
    # Isolate the score-preflight contract from the separately pinned 023 D
    # no-fit proof, whose real-bundle authority is covered in its own tests.
    with patch.object(engine,'prepare_surface',return_value=surface), patch.object(engine,'D_NO_FIT_PROOF026_ENABLED',False):
        with pytest.raises(RuntimeError,match='asset sentinel'):
            engine.generate_positive(bundle,c,0,config,score_preflight_threshold=3.145329656518916 if with_policy else None)
    bundle.asset.assert_called_once()


def test_new_catalog_schema_keeps_driver_transition_and_pipeline_cleanup(tmp_path):
    import test_score_preflight_021 as previous
    c,info,picked=catalog_fixture()
    with pytest.raises(EarlyCRequired) as caught:
        require_C_before_asset_load(c,info,picked,10000,9500,previous.policy()['threshold_raw'])
    with patch.object(previous,'low_bound',return_value=caught.value.evidence):
        driver_root=tmp_path/'driver';driver_root.mkdir()
        previous.test_driver_early_rejection_advances_C_and_attempt_then_still_audits(driver_root)
        pipeline_root=tmp_path/'pipeline';pipeline_root.mkdir()
        previous.test_bound_build_is_rejection_not_failure_and_cleanup_is_scoped(pipeline_root)
