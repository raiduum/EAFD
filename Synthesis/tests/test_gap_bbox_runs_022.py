"""Frozen021 exact quilt RGB, labels, source indices, owner IDs and metadata."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = load(HERE/'vendor014/eafd_synthesis/gap_fill.py', 'gap_candidate022')


@pytest.fixture(scope='module')
def reference():
    explicit = os.environ.get('EAFD_REFERENCE021_ROOT')
    if explicit is not None and not explicit.strip():
        pytest.fail('Explicit EAFD_REFERENCE021_ROOT must not be empty')
    root = Path(explicit) if explicit is not None else HERE.parent/'code_production_candidate_021_001'
    path = root/'vendor014/eafd_synthesis/gap_fill.py'
    if not path.is_file():
        if explicit is not None:
            pytest.fail('Explicit EAFD_REFERENCE021_ROOT missing gap_fill.py')
        pytest.skip('Frozen021 reference required')
    return load(path, 'gap_reference021')


def same(a, b):
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def fixture(shape, fallback=False):
    rng = np.random.default_rng(221)
    rgb = rng.integers(30, 220, (*shape, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    roi = np.ones(shape, bool)
    if max(shape) == 2048:
        roi = (xx-1023.5)**2+(yy-1023.5)**2 <= 1024**2
        valid = roi & (xx < 1840) & (yy > 80)
    elif fallback:
        valid = np.zeros(shape, bool)
        valid[8:33, 15:40] = True
    else:
        valid = roi & (xx >= 16) & (xx < shape[1]-20) & (yy >= 11) & (yy < shape[0]-9)
    rgb[~roi] = 0
    masks = {factor: valid & ((xx*3+yy*5+i) % (13+i) < 3)
             for i, factor in enumerate('CFGD')}
    return rgb, masks, valid, roi


@pytest.mark.parametrize('shape,fallback', [((91, 103), False), ((49, 57), True), ((2048, 2048), False)])
def test_exact_quilt_and_absolute_surviving_runs(reference, shape, fallback):
    args = fixture(shape, fallback)
    expected = reference._quilt_copy(*args)
    actual = candidate._quilt_copy(*args)
    same(actual, expected)
    rgb, masks, valid, roi = args
    gap = roi & ~valid
    reconstructed_owner = np.full(shape, -1, np.int32)
    for record in actual[4]['patches']:
        count = 0
        for y, x0, x1 in record['target_runs_y_x0_x1']:
            assert 0 <= y < shape[0] and 0 <= x0 < x1 <= shape[1]
            assert np.all(reconstructed_owner[y, x0:x1] == -1)
            reconstructed_owner[y, x0:x1] = record['patch_id']
            count += x1-x0
        assert count == record['final_surviving_pixels']
    assert np.array_equal(reconstructed_owner[gap], actual[3])
    assert np.all(reconstructed_owner[~gap] == -1)


def test_public_saved_proof_exact(reference):
    args = fixture((91, 103))
    same(candidate.fill_nearest_surface(*args), reference.fill_nearest_surface(*args))


@pytest.mark.parametrize('empty', [False, True])
def test_explicit_reference_missing_is_failure(monkeypatch, tmp_path, empty):
    monkeypatch.setenv('EAFD_REFERENCE021_ROOT', '' if empty else str(tmp_path/'missing'))
    with pytest.raises(pytest.fail.Exception, match='Explicit EAFD_REFERENCE021_ROOT'):
        reference.__wrapped__()
