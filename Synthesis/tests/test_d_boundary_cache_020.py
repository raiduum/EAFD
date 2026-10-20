"""Exact geometry/metric comparisons with frozen019, including production size."""
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'vendor014'))
from eafd_synthesis import d_boundary_fill as candidate


@pytest.fixture(scope='module')
def reference():
    explicit_root = os.environ.get('EAFD_REFERENCE019_ROOT')
    if explicit_root is not None and not explicit_root.strip():
        pytest.fail('Explicit EAFD_REFERENCE019_ROOT must not be empty')
    root = Path(explicit_root) if explicit_root is not None else HERE.parent / 'code_production_candidate_019'
    path = root / 'vendor014/eafd_synthesis/d_boundary_fill.py'
    if not path.exists():
        if explicit_root is not None:
            pytest.fail(f'Explicit EAFD_REFERENCE019_ROOT has no frozen boundary reference: {path}')
        pytest.skip('Frozen019 reference required for local cross-version comparison')
    spec = importlib.util.spec_from_file_location('d_boundary_reference019', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('empty', [False, True])
def test_explicit_missing_reference_fails_not_skips(monkeypatch, tmp_path, empty):
    monkeypatch.setenv('EAFD_REFERENCE019_ROOT', '' if empty else str(tmp_path/'missing019'))
    with pytest.raises(pytest.fail.Exception, match='Explicit EAFD_REFERENCE019_ROOT'):
        reference.__wrapped__()


def circle(n):
    y, x = np.ogrid[:n, :n]
    return (x - (n - 1) / 2.) ** 2 + (y - (n - 1) / 2.) ** 2 <= (n / 2.) ** 2


def equal(left, right):
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert np.array_equal(left, right)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            equal(left[k], right[k])
    else:
        assert left == right


@pytest.mark.parametrize('n', [16, 64, 256, 2048])
def test_geometry_and_both_scan_metrics_exact(reference, n):
    roi = circle(n)
    old_geometry, new_geometry = reference._dense_geometry(roi), candidate._dense_geometry(roi)
    equal(old_geometry, new_geometry)
    y, x = np.ogrid[:n, :n]
    c = (n - 1) / 2.
    radius = np.hypot(x - c, y - c)
    d = roi & (radius > .31 * n) & (radius < .46 * n) & (y < .4 * n)
    d |= roi & (x > .75 * n) & (abs(y - c) < .05 * n)
    owners = np.full(roi.shape, -1, np.int32)
    owners[d] = 3
    for mod, geometry in [(reference, old_geometry), (candidate, new_geometry)]:
        radial = mod._ray_scan(d, roi, owners)
        dense = mod._dense_scan(d, roi, owners, geometry=geometry)
        closed = d | radial[1] | dense[1]
        metrics = mod.dense_outer_rim_metrics(d, roi, filled_d=closed)
        if mod is reference:
            expected = radial, dense, metrics
        else:
            equal(expected, (radial, dense, metrics))
    if n <= 256:
        for mask in (np.zeros_like(roi), roi):
            equal(reference.radial_rim_metrics(mask, roi, include_support=True),
                  candidate.radial_rim_metrics(mask, roi, include_support=True))
            equal(reference.dense_outer_rim_metrics(mask, roi),
                  candidate.dense_outer_rim_metrics(mask, roi))


def test_cached_coordinates_exact_and_private_override_fallback(reference):
    roi = circle(2048)
    c, (by, bx) = reference._circle_geometry(roi)
    dense = reference._dense_geometry(roi)
    for yy, xx in ((by, bx), (dense[1], dense[2]), (by[::-1], bx[::-1])):
        for i, ex, ey, ray_x, ray_y in candidate._ray_coordinate_chunks(2048, c, yy, xx):
            t = np.linspace(0., 1., 1025)[None, :]
            equal(ray_x, np.floor(c + (ex[:, None] - c) * t + .5).astype(np.int32))
            equal(ray_y, np.floor(c + (ey[:, None] - c) * t + .5).astype(np.int32))


def test_cache_readonly_bounded_and_bad_circle_still_rejected(reference):
    roi = circle(2048)
    candidate._dense_geometry(roi)
    cached = [candidate._circle_geometry_2048(), candidate._ray_coordinates_2048(),
              candidate._dense_geometry_2048()]
    for group in cached:
        for value in group:
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable
    for n in (16, 32, 128, 256):
        candidate._dense_geometry(circle(n))
    for cache in (candidate._circle_geometry_2048, candidate._ray_coordinates_2048,
                  candidate._dense_geometry_2048):
        assert cache.cache_info().currsize == 1
        assert cache.cache_info().maxsize == 1
    roi[0, 0] = True
    errors = []
    for mod in (reference, candidate):
        with pytest.raises(mod.DBoundaryFillError) as exc:
            mod.radial_rim_metrics(np.zeros_like(roi), roi)
        errors.append(str(exc.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize('mode', ['missing_owner', 'owner_conflict'])
def test_owner_failure_order_and_diagnostics_exact(reference, mode):
    roi = circle(128)
    d = np.zeros_like(roi)
    d[20:35, 40:85] = True
    owners = np.full(roi.shape, -1, np.int32)
    if mode == 'owner_conflict':
        owners[d] = (np.indices(roi.shape)[1][d] % 2)
    errors = []
    for mod in (reference, candidate):
        with pytest.raises(mod.DBoundaryFillError) as exc:
            mod._ray_scan(d, roi, owners)
        errors.append((str(exc.value), exc.value.diagnostics))
    equal(*errors)


def test_full_fill_small_output_and_provenance_exact(reference):
    n = 64
    roi = circle(n)
    y, x = np.ogrid[:n, :n]
    d = roi & (x > 47) & (x < 61) & (abs(y - 31.5) < 8)
    masks = {f: d.copy() if f == 'D' else np.zeros_like(roi) for f in 'CFGD'}
    owners = np.where(d, 0, -1).astype(np.int32)
    rgb = np.arange(n*n*3, dtype=np.int64).reshape(n, n, 3).astype(np.uint8)
    results = []
    for mod in (reference, candidate):
        results.append(mod.fill_d_boundary(rgb, masks, roi, d_owner_map=owners,
                                          max_radial_gap_px=32, max_extension_fraction=1., seed=9))
    equal(*results)
