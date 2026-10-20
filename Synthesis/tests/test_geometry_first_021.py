"""Accepted-output parity and explicit rejected-combination order for geometry-first."""
import copy
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE/'vendor014'))
from eafd_synthesis import placement as candidate
from eafd_synthesis.cfgd100_policy import retryable_geometry


@pytest.fixture(scope='module')
def reference():
    explicit = os.environ.get('EAFD_REFERENCE020_ROOT')
    if explicit is not None and not explicit.strip():
        pytest.fail('Explicit EAFD_REFERENCE020_ROOT must not be empty')
    root = Path(explicit) if explicit is not None else HERE.parent/'code_production_candidate_020_001'
    path = root/'vendor014/eafd_synthesis/placement.py'
    if not path.is_file():
        pytest.fail(f'Frozen020 placement reference required: {path}')
    spec = importlib.util.spec_from_file_location('eafd_synthesis.placement_reference020',path)
    module = importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def asset(factor, companion=False):
    h,w=61,79
    y,x=np.indices((h,w))
    rgb=np.stack((100+(x*3+y)%61,110+(x+y*2)%55,95+(x*2+y*3)%65),axis=2).astype(np.uint8)
    primary=np.zeros((h,w),bool);primary[11:43,16:51]=True
    mask=primary.copy()
    result={'factor':factor,'donor_id':factor,'rgb':rgb,'mask':mask,
            'context_mask':np.ones((h,w),bool),'original_bbox_xyxy':[0,0,w,h],
            'native_shape_hw':[h,w],'source_roi_bbox_xyxy':[0,0,w,h]}
    if companion:
        g=np.zeros((h,w),bool);g[20:36,40:58]=True
        result.update(factor_masks={'F':primary,'G':g},primary_mask=primary,
            source_full_factor_pixels={'F':int(primary.sum()),'G':int(g.sum())+100},
            source_selected_factor_pixels={'F':int(primary.sum()),'G':int(g.sum())},
            selected_factor_component_ids={'F':[1],'G':[1]},
            source_factor_component_count={'F':1,'G':2})
        result['mask']=primary|g
    if factor=='D':
        a,meta=candidate.source_D_boundary_anchors(result['context_mask'],mask)
        result.update(source_d_boundary_anchors=a,source_d_boundary_anchor_metadata=meta,
                      source_d_roi_contact_mask=np.zeros_like(mask))
    return result


def background():
    y,x=np.indices((2048,2048),dtype=np.int32)
    return np.stack((120+(x+y)%31,125+(x*2+y)%23,115+(x+y*2)%29),axis=2).astype(np.uint8)


def equal(a,b):
    if isinstance(a,np.ndarray):
        assert a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


@pytest.mark.parametrize('with_c,partial,companion,fine',[
    (False,False,False,False),(True,True,False,False),(True,False,True,True)])
def test_accepted_rgb_masks_metadata_rng_and_inputs_exact(reference,with_c,partial,companion,fine):
    assets=[asset('D'),asset('F',companion),asset('G')]+([asset('C')] if with_c else [])
    if fine:
        d=assets[0];d['mask']=np.zeros_like(d['mask']);d['mask'][11:43,-22:]=True
        anchors,meta=candidate.source_D_boundary_anchors(d['context_mask'],d['mask'])
        contact=np.zeros_like(d['mask']);contact[:,-1]=d['mask'][:,-1]
        d.update(source_d_boundary_anchors=anchors,source_d_boundary_anchor_metadata=meta,
                 source_d_roi_contact_mask=contact)
    rgb=background();input_copy=rgb.copy();source_copy=copy.deepcopy(assets)
    roi=candidate._circle()
    valid=roi.copy()
    if partial:valid[:400]=False
    config={'max_attempts':32,'d_min_scale':.9 if fine else 1.,'d_fine_fit_enabled':fine,
            'd_fine_max_candidates':1,'context_feather_px':12}
    outputs=[];traces=[]
    for mod in (reference,candidate):
        trace=[];find=mod._find
        def traced(a,occupied,circle,rng,config):
            view,origin,search=find(a,occupied,circle,rng,config)
            trace.append((a['factor'],origin,copy.deepcopy(search),copy.deepcopy(rng.bit_generator.state),
                          np.packbits(occupied).tobytes()))
            return view,origin,search
        with patch.object(mod,'_find',side_effect=traced):
            outputs.append(mod.place_factors(rgb,assets,177,config,background_valid_mask=valid))
        traces.append(trace)
    equal(outputs[0],outputs[1]);equal(traces[0],traces[1])
    equal(rgb,input_copy);equal(assets,source_copy)
    assert np.array_equal(valid,roi if not partial else roi & (np.arange(2048)[:,None]>=400))


def test_later_geometry_failure_calls_no_blend(reference):
    assets=[asset(f) for f in 'DFG'];rgb=background()
    for mod in (reference,candidate):
        find=mod._find;calls=[]
        def forced(a,*args,**kwargs):
            if a['factor']=='G':
                raise mod.PlacementError('G donor G cannot fit without clipping or overlap; forced')
            return find(a,*args,**kwargs)
        blend=mod._blend
        def recording(*args,**kwargs):
            calls.append(True);return blend(*args,**kwargs)
        with patch.object(mod,'_find',side_effect=forced),patch.object(mod,'_blend',side_effect=recording):
            with pytest.raises(mod.PlacementError,match='G donor G cannot fit'):
                mod.place_factors(rgb,assets,177,{'max_attempts':32,'d_min_scale':1.})
        assert len(calls)==(2 if mod is reference else 0)


def test_rejected_combination_appearance_diagnostic_order_intentionally_changes(reference):
    assets=[asset(f) for f in 'DFG'];rgb=background()
    for mod in (reference,candidate):
        find=mod._find
        def forced(a,*args,**kwargs):
            if a['factor']=='F':
                raise mod.PlacementError('F donor F cannot fit without clipping or overlap; forced')
            return find(a,*args,**kwargs)
        with patch.object(mod,'_find',side_effect=forced),patch.object(mod,'_blend',side_effect=mod.PlacementError('injected appearance numerical failure')):
            with pytest.raises(mod.PlacementError) as caught:
                mod.place_factors(rgb,assets,177,{'max_attempts':32,'d_min_scale':1.})
        assert str(caught.value)==('injected appearance numerical failure' if mod is reference else
                                 'F donor F cannot fit without clipping or overlap; forced')
        if mod is candidate:assert retryable_geometry(caught.value)


def test_all_source_assets_validated_before_any_geometry():
    assets=[asset(f) for f in 'DFG'];assets[-1]['rgb']=assets[-1]['rgb'].astype(np.float32)
    with patch.object(candidate,'_find') as find,patch.object(candidate,'_blend') as blend:
        with pytest.raises(candidate.PlacementError,match='Asset rgb must be uint8'):
            candidate.place_factors(background(),assets,177)
    find.assert_not_called();blend.assert_not_called()


def test_transformed_invalid_source_rejected_before_later_geometry():
    assets=[asset(f) for f in 'DFG'];find=candidate._find;calls=[]
    def corrupt(a,*args,**kwargs):
        calls.append(a['factor']);view,origin,search=find(a,*args,**kwargs)
        view.context=view.context.copy();view.context[view.mask]=False
        return view,origin,search
    with patch.object(candidate,'_find',side_effect=corrupt),patch.object(candidate,'_blend') as blend:
        with pytest.raises(candidate.PlacementError,match='invalid-source blend'):
            candidate.place_factors(background(),assets,177,{'max_attempts':32,'d_min_scale':1.})
    assert calls==['D'];blend.assert_not_called()


def test_successful_geometry_still_raises_strict_blend_failure():
    with patch.object(candidate,'_blend',side_effect=candidate.PlacementError('strict numeric integrity failure')):
        with pytest.raises(candidate.PlacementError,match='strict numeric integrity failure') as caught:
            candidate.place_factors(background(),[asset(f) for f in 'DFG'],177,
                                    {'max_attempts':32,'d_min_scale':1.})
    assert not retryable_geometry(caught.value)


def test_insufficient_clean_context_remains_identical_retryable_error(reference):
    assets=[asset(f) for f in 'DFG']
    assets[0]['context_mask']=assets[0]['mask'].copy()
    a,meta=candidate.source_D_boundary_anchors(assets[0]['context_mask'],assets[0]['mask'])
    assets[0].update(source_d_boundary_anchors=a,source_d_boundary_anchor_metadata=meta)
    messages=[]
    for mod in (reference,candidate):
        with pytest.raises(mod.PlacementError) as caught:
            mod.place_factors(background(),assets,177,{'max_attempts':32,'d_min_scale':1.})
        messages.append(str(caught.value))
        if mod is candidate:assert retryable_geometry(caught.value)
    assert messages==['Insufficient clean surface context; factor pixels are never a statistics fallback']*2


def test_preflight_owner_order_is_sorted_contribution_id_including_companion_D():
    roi=candidate._circle();masks={f:np.zeros_like(roi) for f in 'CFGD'}
    support=np.ones((3,3),bool);planned=[]
    for index,factor in enumerate('DFGC'):
        selected={'D':support}
        if factor!='D':selected[factor]=support
        planned.append((factor,None,SimpleNamespace(factor_masks=selected),(1000+index*10,1000),{}))
    observed={};token=object()
    def preflight(factors,circle,**kwargs):
        observed.update(kwargs)
        assert factors is masks and circle is roi
        return token
    policy={'max_radial_gap_px':72.,'max_extension_fraction':.9}
    with patch('eafd_synthesis.d_boundary_fill.preflight_d_boundary',side_effect=preflight):
        assert candidate._preflight_planned_D(planned,masks,roi,policy) is token
    owner_by_factor={'C':0,'D':1,'F':2,'G':3}
    for factor,_,_,origin,_ in planned:
        assert np.all(observed['d_owner_map'][origin[1]:origin[1]+3,origin[0]:origin[0]+3]==owner_by_factor[factor])
    assert observed['source_pure_d_mask'].sum()==9
    assert observed['max_radial_gap_px']==72. and observed['max_extension_fraction']==.9


def test_boundary_rejection_happens_before_any_RGB_blend():
    from eafd_synthesis.d_boundary_fill import DBoundaryFillError
    with patch('eafd_synthesis.d_boundary_fill.preflight_d_boundary',
               side_effect=DBoundaryFillError('D boundary completion exceeds explicit caps: forced')) as preflight, \
         patch.object(candidate,'_blend') as blend:
        with pytest.raises(DBoundaryFillError,match='exceeds explicit caps') as caught:
            candidate.place_factors(background(),[asset(f) for f in 'DFG'],177,
                                    {'max_attempts':32,'d_min_scale':1.},
                                    d_boundary_policy={'max_radial_gap_px':32.,'max_extension_fraction':.25})
    preflight.assert_called_once();blend.assert_not_called();assert retryable_geometry(caught.value)


def test_optional_boundary_preflight_preserves_outputs_and_returns_private_plan(reference):
    from eafd_synthesis.d_boundary_fill import fill_d_boundary
    assets=[asset(f) for f in 'DFG'];rgb=background()
    config={'max_attempts':32,'d_min_scale':1.}
    old_rgb,old_masks,old_meta=reference.place_factors(rgb,assets,177,config)
    new_rgb,new_masks,new_meta=candidate.place_factors(rgb,assets,177,config,
        d_boundary_policy={'max_radial_gap_px':72.,'max_extension_fraction':.9})
    plan=new_meta.pop('_D_boundary_preflight')
    equal((old_rgb,old_masks,old_meta),(new_rgb,new_masks,new_meta))
    owner=np.where(new_masks['D'],0,-1).astype(np.int32)
    pure=new_masks['D']&~(new_masks['C']|new_masks['F']|new_masks['G'])
    kwargs={'d_owner_map':owner,'source_pure_d_mask':pure,'max_radial_gap_px':72.,
            'max_extension_fraction':.9,'seed':771}
    equal(fill_d_boundary(new_rgb,new_masks,candidate._circle(),**kwargs),
          fill_d_boundary(new_rgb,new_masks,candidate._circle(),preflight=plan,**kwargs))
