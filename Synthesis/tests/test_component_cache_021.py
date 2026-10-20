"""Exact component identities, fail-closed validation and bounded cache memory."""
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


candidate = load(HERE/'vendor014/eafd_synthesis/component_scores.py', 'components_candidate021')


@pytest.fixture(scope='module')
def reference():
    explicit = os.environ.get('EAFD_REFERENCE020_ROOT')
    if explicit is not None and not explicit.strip():
        pytest.fail('Explicit EAFD_REFERENCE020_ROOT must not be empty')
    root = Path(explicit) if explicit is not None else HERE.parent/'code_production_candidate_020_001'
    path = root/'vendor014/eafd_synthesis/component_scores.py'
    if not path.is_file():
        if explicit is not None:
            pytest.fail('Explicit EAFD_REFERENCE020_ROOT missing component_scores.py')
        pytest.skip('Frozen020 required')
    return load(path, 'components_reference020')


def masks(n=96):
    full = np.zeros((n, n+7), bool)
    full[2:11, 3:15] = True
    full[11, 15] = True  # diagonal 8-connection
    full[n//2:n//2+9, n//2:n//2+11] = True
    selected = full.copy()
    selected[n//2:n//2+9, n//2:n//2+11] = False
    return full, selected


def same(actual, expected):
    assert actual[0].dtype == expected[0].dtype
    assert np.array_equal(actual[0], expected[0])
    assert actual[1] == expected[1]


def test_repeated_selection_and_return_mutation_exact(reference):
    candidate._clear_component_cache()
    full, selected = masks()
    expected = reference.component_selection(full, selected)
    first = candidate.component_selection(full, selected)
    same(first, expected)
    assert first[0].flags.writeable
    first[0][:] = 999
    first[1]['selected_components'][0]['native_pixels'] = -1
    for _ in range(3):
        same(candidate.component_selection(full.copy(), selected.copy()), expected)
    assert candidate._component_cache_info()['entries'] == 1
    assert candidate._component_cache_info()['selections'] == 1


def test_input_mutation_and_strides_do_not_reuse_stale_partition(reference):
    candidate._clear_component_cache()
    full, selected = masks()
    candidate.component_selection(full, selected)
    full[30:34, 4:9] = selected[30:34, 4:9] = True
    same(candidate.component_selection(full, selected), reference.component_selection(full, selected))
    for f, s in [(full.T, selected.T), (full[::-1, ::-1], selected[::-1, ::-1])]:
        same(candidate.component_selection(f, s), reference.component_selection(f, s))


def test_partial_and_outside_still_rejected_after_cache_hit():
    candidate._clear_component_cache()
    full, selected = masks()
    candidate.component_selection(full, selected)
    partial = selected.copy(); partial[2, 3] = False
    with pytest.raises(ValueError, match='slices'):
        candidate.component_selection(full, partial)
    outside = selected.copy(); outside[0, 0] = True
    with pytest.raises(ValueError, match='outside'):
        candidate.component_selection(full, outside)


def test_forced_hash_collisions_require_actual_equal_arrays(reference, monkeypatch):
    candidate._clear_component_cache()
    monkeypatch.setattr(candidate, '_snapshot_key', lambda mask: (mask.shape, b'forced_collision'))
    full, selected = masks()
    for f, s in [(full, selected), (full, full), (full, selected),
                 (~full, ~full), (full, selected)]:
        same(candidate.component_selection(f, s), reference.component_selection(f, s))


def test_byte_cap_eviction_and_oversized_bypass(reference, monkeypatch):
    candidate._clear_component_cache()
    monkeypatch.setattr(candidate, '_COMPONENT_CACHE_MAX_BYTES', 40000)
    for n in [40, 50, 60, 70, 200, 40]:
        full, selected = masks(n)
        same(candidate.component_selection(full, selected), reference.component_selection(full, selected))
        info = candidate._component_cache_info()
        assert 0 <= info['accounted_bytes'] <= info['limit_bytes']
    candidate._clear_component_cache()
    assert candidate._component_cache_info()['accounted_bytes'] == 0


def test_full_empty_and_different_selections_exact(reference):
    candidate._clear_component_cache()
    full, selected = masks()
    for f, s in [(full, full), (full, np.zeros_like(full)), (full, selected),
                 (np.zeros_like(full), np.zeros_like(full))]:
        same(candidate.component_selection(f, s), reference.component_selection(f, s))


def test_repeated_2048_component_selection_exact(reference):
    candidate._clear_component_cache()
    full, selected = masks(2048)
    full[300:1900, 250:1750] = True
    selected = full.copy(); selected[2:12] = False
    expected = reference.component_selection(full, selected)
    same(candidate.component_selection(full, selected), expected)
    same(candidate.component_selection(full.copy(), selected.copy()), expected)


@pytest.mark.parametrize('empty', [False, True])
def test_explicit_reference_missing_is_failure(monkeypatch, tmp_path, empty):
    monkeypatch.setenv('EAFD_REFERENCE020_ROOT', '' if empty else str(tmp_path/'missing'))
    with pytest.raises(pytest.fail.Exception, match='Explicit EAFD_REFERENCE020_ROOT'):
        reference.__wrapped__()
