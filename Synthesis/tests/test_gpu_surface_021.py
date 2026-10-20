"""Allocation-failure and audit-dispatch isolation; no local CUDA required."""
from pathlib import Path
import sys
import numpy as np
import pytest
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE));sys.path.insert(0,str(CODE/'vendor014'))
import gpu_gaussian020 as gg
import gpu_surface021 as gs
from eafd_synthesis import surface


def fixture_arrays():
    r=np.random.default_rng(211)
    return r.integers(0,256,(24,31,3),dtype=np.uint8),r.random((24,31))>.35


def test_cpu_audit_uninstall_bypasses_GPU(monkeypatch):
    rgb,support=fixture_arrays();gg.uninstall()
    monkeypatch.setattr(gs,'clean_low_field',lambda *a,**k:pytest.fail('GPU called during CPU audit'))
    expected,em=surface._clean_low_field_cpu(rgb,support,3.)
    actual,am=surface._clean_low_field(rgb,support,3.)
    assert expected.tobytes()==actual.tobytes() and em==am


def test_oom_retries_whole_original_input_once(monkeypatch):
    rgb,support=fixture_arrays();saved=(rgb.copy(),support.copy());calls=[]
    def fail(*a):calls.append('gpu');raise MemoryError('bounded test allocation')
    def fallback():calls.append('cpu');assert np.array_equal(rgb,saved[0]);return 'CPU_RESULT'
    monkeypatch.setattr(gs,'_gpu_low',fail)
    monkeypatch.setattr(gg,'_is_cuda_oom',lambda e:isinstance(e,MemoryError))
    monkeypatch.setattr(gg,'_cp',None)
    assert gs.clean_low_field(rgb,support,3.,cpu_fallback=fallback)=='CPU_RESULT'
    assert calls==['gpu','cpu']
    assert np.array_equal(rgb,saved[0]) and np.array_equal(support,saved[1])


def test_nonallocation_errors_remain_fatal(monkeypatch):
    rgb,support=fixture_arrays()
    monkeypatch.setattr(gs,'_gpu_low',lambda *a:(_ for _ in ()).throw(ValueError('bad kernel proof')))
    with pytest.raises(ValueError,match='bad kernel proof'):
        gs.clean_low_field(rgb,support,3.,cpu_fallback=lambda:pytest.fail('non-OOM hidden'))


def test_unsupported_dtype_uses_supplied_CPU_without_GPU(monkeypatch):
    rgb,support=fixture_arrays()
    monkeypatch.setattr(gs,'_gpu_low',lambda *a:pytest.fail('Unsupported signature offloaded'))
    assert gs.clean_low_field(rgb.astype(np.float32),support,3.,cpu_fallback=lambda:'CPU')=='CPU'


def test_explicit_CPU_helper_does_not_reenter_installed_GPU(monkeypatch):
    rgb,support=fixture_arrays();original_g=gg.CPU_GAUSSIAN
    from gpu_distance020 import CPU_EDT
    expected,em=surface._clean_low_field_cpu(rgb,support,3.,_gaussian=original_g,_edt=CPU_EDT)
    monkeypatch.setattr(surface.ndi,'gaussian_filter',lambda *a,**k:pytest.fail('GPU reentered'))
    monkeypatch.setattr(surface.ndi,'distance_transform_edt',lambda *a,**k:pytest.fail('GPU EDT reentered'))
    actual,am=surface._clean_low_field_cpu(rgb,support,3.,_gaussian=original_g,_edt=CPU_EDT)
    assert actual.tobytes()==expected.tobytes() and am==em
