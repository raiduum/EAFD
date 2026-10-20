"""Exact frozen021 replay for bounded surviving-owner provenance scans."""
import copy
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'vendor014'))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = load(HERE / 'vendor014/eafd_synthesis/seam_normal.py',
                 'eafd_synthesis.seam_normal_candidate022')


@pytest.fixture(scope='module')
def reference():
    explicit = os.environ.get('EAFD_REFERENCE021_ROOT')
    if explicit is not None and not explicit.strip():
        pytest.fail('Explicit EAFD_REFERENCE021_ROOT must not be empty')
    root = Path(explicit) if explicit is not None else HERE.parent / 'code_production_candidate_021_001'
    path = root / 'vendor014/eafd_synthesis/seam_normal.py'
    if not path.is_file():
        if explicit is not None:
            pytest.fail('Explicit EAFD_REFERENCE021_ROOT missing seam_normal.py')
        pytest.skip('Frozen021 reference required')
    return load(path, 'eafd_synthesis.seam_normal_reference021')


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


def fixture(shape, fallback):
    rng = np.random.default_rng(220)
    rgb = rng.integers(10, 240, (*shape, 3), dtype=np.uint8)
    yy, xx = np.indices(shape)
    roi = np.ones(shape, bool)
    valid = np.zeros(shape, bool)
    if fallback:
        valid[8:33, 12:37] = True
    else:
        valid[13:shape[0]-11, 15:shape[1]-17] = True
        valid[35:40, 40:45] = False
    masks = {k: valid & ((3*yy+7*xx+i) % (17+i) == 0)
             for i, k in enumerate('CFGD')}
    return rgb, masks, valid, roi, valid.copy()


@pytest.mark.parametrize('shape,fallback', [((99, 113), False), ((49, 57), True)])
def test_frozen_quilt_exact_including_clipped_and_overlapping_patches(reference, shape, fallback):
    args = fixture(shape, fallback)
    pinned = copy.deepcopy(args)
    expected = reference._normal_quilt(*args)
    actual = candidate._normal_quilt(*args)
    same(actual, expected)
    same(args, pinned)
    rgb, masks, valid, roi, source_valid = args
    gap = roi & ~valid
    owners = np.full(shape, -1, np.int32)
    clipped = False
    for record in actual[4]['patches']:
        x0, y0, x1, y1 = record['target_bbox_xyxy']
        clipped |= min(x0, y0) < 0 or x1 > shape[1] or y1 > shape[0]
        n = 0
        for y, x0, x1 in record['target_runs_y_x0_x1']:
            assert 0 <= y < shape[0] and 0 <= x0 < x1 <= shape[1]
            assert np.all(owners[y, x0:x1] == -1)
            owners[y, x0:x1] = record['patch_id']
            n += x1 - x0
        assert n == record['final_surviving_pixels']
    assert clipped
    assert np.array_equal(owners[gap], actual[3])
    assert (owners[~gap] == -1).all()
    assert actual[4]['patch_edge_pixels'] == (17 if fallback else 33)


def test_no_gap_provenance_and_inputs_exact(reference):
    args = list(fixture((70, 80), False))
    args[2] = args[3].copy()
    args[4] = args[3].copy()
    pinned = copy.deepcopy(args)
    actual = candidate._normal_quilt(*args)
    same(actual, reference._normal_quilt(*args))
    same(args, pinned)
    assert actual[2].size == actual[3].size == 0
    assert actual[4]['patches'] == []


@pytest.mark.parametrize('n', [0, 19, 1024, 1025, 30000])
def test_partial_order_exact_at_limit_and_many_distance_ties(n):
    rng = np.random.default_rng(222)
    # Many equal distances, with input order deliberately unrelated to y/x.
    y = rng.integers(-60, 61, n)
    x = rng.integers(-60, 61, n)
    d2 = y*y+x*x
    old = (y.copy(), x.copy(), d2.copy())
    got = candidate._nearest_candidate_order(y, x, d2)
    expected = np.lexsort((x, y, d2))[:1024]
    assert np.array_equal(got, expected)
    same((y, x, d2), old)


def test_partial_order_retains_all_ties_before_coordinate_tiebreak():
    # The threshold covers the entire array: partition must not arbitrarily
    # drop equal-distance points that precede retained points by y/x.
    y = np.arange(4096, dtype=np.int64)[::-1]
    x = np.arange(4096, dtype=np.int64) % 7
    d2 = np.full(4096, 100, np.int64)
    assert np.array_equal(candidate._nearest_candidate_order(y, x, d2),
                          np.lexsort((x, y, d2))[:1024])
