"""Exact placement/RNG comparisons against the frozen019 implementation."""
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'vendor014'))
from eafd_synthesis import placement as candidate


@pytest.fixture(scope='module')
def reference():
    explicit_root=os.environ.get('EAFD_REFERENCE019_ROOT')
    if explicit_root is not None and not explicit_root.strip():
        pytest.fail('Explicit EAFD_REFERENCE019_ROOT must not be empty')
    root=Path(explicit_root) if explicit_root is not None else HERE.parent/'code_production_candidate_019'
    path=root/'vendor014/eafd_synthesis/placement.py'
    if not path.exists():
        if explicit_root is not None:
            pytest.fail(f'Explicit EAFD_REFERENCE019_ROOT has no frozen placement reference: {path}')
        pytest.skip('Frozen019 reference required for local cross-version comparison')
    spec=importlib.util.spec_from_file_location('eafd_synthesis.placement_reference019',path)
    result=importlib.util.module_from_spec(spec);sys.modules[spec.name]=result
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize('empty', [False, True])
def test_explicit_missing_reference_fails_not_skips(monkeypatch, tmp_path, empty):
    monkeypatch.setenv('EAFD_REFERENCE019_ROOT', '' if empty else str(tmp_path/'missing019'))
    with pytest.raises(pytest.fail.Exception, match='Explicit EAFD_REFERENCE019_ROOT'):
        reference.__wrapped__()


def asset(factor):
    h,w=71,85
    m=np.zeros((h,w),bool);m[12:54,17:63]=True;m[20:24,25:31]=False
    rgb=np.arange(h*w*3,dtype=np.int64).reshape(h,w,3).astype(np.uint8)
    a={'factor':factor,'donor_id':factor,'rgb':rgb,'mask':m,
       'context_mask':np.ones_like(m),'original_bbox_xyxy':[0,0,w,h],
       'native_shape_hw':[h,w],'source_roi_bbox_xyxy':[0,0,w,h]}
    if factor=='D':
        anchors,metadata=candidate.source_D_boundary_anchors(a['context_mask'],m)
        a.update(source_d_boundary_anchors=anchors,source_d_boundary_anchor_metadata=metadata)
        padded=np.pad(a['context_mask'],1)
        edge=a['context_mask']&~(padded[:-2,1:-1]&padded[2:,1:-1]&padded[1:-1,:-2]&padded[1:-1,2:])
        a['source_d_roi_contact_mask']=edge&m
    return a


def same_view(a,b):
    for name in ('rgb','mask','context','ys','xs','hull','affine','enclosing_center_xy','source_roi_center_xy'):
        assert np.array_equal(getattr(a,name),getattr(b,name)),name
    for name in ('scale','scale_xy','rotation','flip_lr','enclosing_radius','component_preservation','rasterization'):
        assert getattr(a,name)==getattr(b,name),name
    assert set(a.factor_masks)==set(b.factor_masks)
    for key in a.factor_masks:assert np.array_equal(a.factor_masks[key],b.factor_masks[key])


@pytest.mark.parametrize('factor',['C','F','G','D'])
def test_all_orientation_origins_and_rng_match019(reference,factor):
    a=asset(factor)
    for orientation in range(8):
        old=reference._view(a,1.,orientation//2,bool(orientation%2))
        new=candidate._view(a,1.,orientation//2,bool(orientation%2))
        left=np.random.default_rng(199+orientation);right=np.random.default_rng(199+orientation)
        for attempt in range(24):
            assert reference._origin(old,left,attempt,256,factor=='D')==candidate._origin(new,right,attempt,256,factor=='D')
            assert left.bit_generator.state==right.bit_generator.state
        same_view(old,new)


@pytest.mark.parametrize('factor',['F','D'])
@pytest.mark.parametrize('blocked',[False,True])
def test_legacy_result_or_failure_and_rng_match019(reference,factor,blocked):
    a=asset(factor);circle=candidate._circle(256)
    occupied=circle.copy() if blocked else np.zeros_like(circle)
    cfg={'max_attempts':128,'d_min_scale':1.}
    rngs=[np.random.default_rng(173),np.random.default_rng(173)]
    results=[]
    for mod,rng in [(reference,rngs[0]),(candidate,rngs[1])]:
        try:results.append(('PASS',mod._find_legacy(a,occupied,circle,rng,cfg)))
        except mod.PlacementError as e:results.append(('FAIL',str(e)))
    assert results[0][0]==results[1][0]
    if results[0][0]=='PASS':
        same_view(results[0][1][0],results[1][1][0])
        assert results[0][1][1:]==results[1][1][1:]
    else:assert results[0][1]==results[1][1]
    assert rngs[0].bit_generator.state==rngs[1].bit_generator.state


def test_circle_cache_returns_fresh_writable_exact_arrays(reference):
    before=candidate._circle(256);assert np.array_equal(before,reference._circle(256))
    before[:]=False
    assert np.array_equal(candidate._circle(256),reference._circle(256))
    assert candidate._circle(256).flags.writeable
    assert candidate._circle_template.cache_info().maxsize==2


def test_coordinate_caches_are_view_local_and_D_reuses_support_arrays():
    v=candidate._view(asset('D'),1.,0,False)
    y,x=candidate._d_coordinates(v)
    assert y is v.ys and x is v.xs
    ay,ax=candidate._anchor_coordinates(v)
    assert candidate._anchor_coordinates(v)[0] is ay
    expected=np.nonzero(v.d_anchors)
    assert np.array_equal(ay,expected[0]) and np.array_equal(ax,expected[1])
    other=candidate._view(asset('D'),1.,1,False)
    assert other.d_support_yx is None and other.d_anchors_yx is None
