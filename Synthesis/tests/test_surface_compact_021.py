"""Exact RGB and metadata parity with frozen020, including spatial statistics."""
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


candidate = load(HERE / 'vendor014/eafd_synthesis/surface.py', 'surface_candidate021')


@pytest.fixture(scope='module')
def reference():
    explicit = os.environ.get('EAFD_REFERENCE020_ROOT')
    if explicit is not None and not explicit.strip():
        pytest.fail('Explicit EAFD_REFERENCE020_ROOT must not be empty')
    root = Path(explicit) if explicit is not None else HERE.parent / 'code_production_candidate_020_001'
    path = root / 'vendor014/eafd_synthesis/surface.py'
    if not path.is_file():
        if explicit is not None:
            pytest.fail(f'Explicit EAFD_REFERENCE020_ROOT has no frozen surface reference: {path}')
        pytest.skip('Frozen020 reference required for exact comparison')
    return load(path, 'surface_reference020')


def equal(left, right):
    if isinstance(left, np.ndarray):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert np.array_equal(left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    else:
        assert left == right


@pytest.mark.parametrize('seed,spatial,explicit', [
    (11, True, True), (12, True, True), (13, True, False),
    (14, False, True), (15, False, False), (16, True, True),
])
def test_match_exact_rgb_and_all_metadata(reference, seed, spatial, explicit):
    rng = np.random.default_rng(seed)
    shape = (101, 119)
    rgb = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    background = rng.integers(0, 256, (*(shape if spatial else (77, 103)), 3), dtype=np.uint8)
    valid = rng.random(shape) > .17
    core = valid & (rng.random(shape) > .70)
    support = valid & ~core & (rng.random(shape) > .12)
    reference_mask = rng.random(background.shape[:2]) > .20
    # Includes existing endpoints and near-white/dark gamut backoff cases.
    rgb[3:9, 4:10] = [255, 254, 255]
    rgb[15:19, 23:27] = [0, 1, 0]
    kwargs = dict(factor_core_mask=core, source_valid_mask=valid) if explicit else {}
    equal(candidate.match_appearance(rgb, support, background, reference_mask, **kwargs),
          reference.match_appearance(rgb, support, background, reference_mask, **kwargs))


@pytest.mark.parametrize('robust,sparse', [(False, False), (True, False), (True, True)])
def test_context_statistics_exact(reference, robust, sparse):
    rng = np.random.default_rng(127)
    rgb = rng.integers(0, 256, (160, 192, 3), dtype=np.uint8)
    support = rng.random(rgb.shape[:2]) > (.997 if sparse else .1)
    equal(candidate._context_stats(rgb, support, robust=robust),
          reference._context_stats(rgb, support, robust=robust))


@pytest.mark.parametrize('selection', ['empty', 'disconnected', 'dense'])
def test_endpoint_stats_original_8_connectivity(reference, selection):
    source = np.full((57, 63, 3), 127, dtype=np.uint8)
    output = source.copy()
    output[5:9, 3:7, 0] = 255
    output[9, 7, 2] = 0  # diagonal connection counts as 8-connected
    output[41:48, 52:58] = 0
    source[20, 20] = 255
    output[20, 20] = 255
    core = np.zeros(source.shape[:2], dtype=bool)
    if selection == 'dense':
        core[:] = True
    elif selection == 'disconnected':
        core[3:12, 1:11] = True
        core[39:53, 49:62] = True
    expected = reference._core_endpoint_stats(source, output, core)
    equal(candidate._core_endpoint_stats(source, output, core), expected)
    equal(candidate._core_endpoint_stats(source, None, core,
                                        _selected_output=output[core]), expected)


@pytest.mark.parametrize('all_selected', [False, True])
def test_compact_helpers_preserve_selected_pixels_and_metadata(reference, all_selected):
    rng = np.random.default_rng(100)
    rgb = rng.integers(0, 256, (71, 89, 3), dtype=np.uint8)
    rgb[1:10, 2:14] = [255, 254, 255]
    rgb[20:27, 22:39] = [0, 1, 0]
    selected = np.ones(rgb.shape[:2], bool) if all_selected else rng.random(rgb.shape[:2]) > .85
    chroma = rng.normal(0, 256, rgb.shape).astype(np.float32)
    proposed_y = rng.normal(127, 200, rgb.shape[:2]).astype(np.float32)
    target_low = rng.normal(127, 200, rgb.shape[:2]).astype(np.float32)
    expected, stats = reference._preserve_core_luminance(rgb, chroma, selected)
    result, compact_stats = candidate._preserve_core_luminance(rgb, chroma, selected, _selected_only=True)
    equal((result, compact_stats), (expected[selected], stats))
    equal(candidate._preserve_core_luminance(rgb, chroma, selected), (expected, stats))
    expected, stats = reference._match_context_pixels(rgb, proposed_y, chroma, target_low, selected)
    result, compact_stats = candidate._match_context_pixels(rgb, proposed_y, chroma, target_low, selected,
                                                           _selected_only=True)
    equal((result, compact_stats), (expected[selected], stats))
    equal(candidate._match_context_pixels(rgb, proposed_y, chroma, target_low, selected), (expected, stats))


def test_production_size_structured_support_exact(reference):
    rng = np.random.default_rng(210021)
    shape = (2048, 2048)
    rgb = rng.integers(32, 225, (*shape, 3), dtype=np.uint8)
    background = rng.integers(42, 218, (*shape, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    valid = ((xx - 990) / 870) ** 2 + ((yy - 1000) / 880) ** 2 <= 1
    core = valid & ((((xx - 650) / 170) ** 2 + ((yy - 1000) / 500) ** 2 <= 1) |
                    (((xx - 1200) / 300) ** 2 + ((yy - 1080) / 240) ** 2 <= 1))
    support = valid & ~core
    reference_mask = (xx > 60) & (yy > 40) & (xx < 1970) & (yy < 1980)
    kwargs = dict(factor_core_mask=core, source_valid_mask=valid)
    expected = reference.match_appearance(rgb, support, background, reference_mask, **kwargs)
    actual = candidate.match_appearance(rgb, support, background, reference_mask, **kwargs)
    equal(actual, expected)


@pytest.mark.parametrize('empty', [False, True])
def test_explicit_missing_reference_fails(monkeypatch, tmp_path, empty):
    monkeypatch.setenv('EAFD_REFERENCE020_ROOT', '' if empty else str(tmp_path/'missing020'))
    with pytest.raises(pytest.fail.Exception, match='Explicit EAFD_REFERENCE020_ROOT'):
        reference.__wrapped__()
