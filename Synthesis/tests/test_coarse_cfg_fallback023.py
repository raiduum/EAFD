"""The optional coarse FFT search proposes origins; native checks decide fit."""
from __future__ import annotations

import sys
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "vendor014"))
from eafd_synthesis import placement
from eafd_synthesis import coarse_fft023
from eafd_synthesis.coarse_fft023 import coarse_zero_origin_proposals, exact_native_nonoverlap


@contextmanager
def _raises(error_type, match: str):
    try:
        yield
    except error_type as exc:
        assert re.search(match, str(exc)), str(exc)
    else:
        raise AssertionError(f"Expected {error_type.__name__}: {match}")


def _asset(factor: str = "C") -> dict:
    mask = np.ones((24, 24), bool)
    return {"factor": factor, "donor_id": "fixture", "rgb": np.zeros((24, 24, 3), np.uint8),
            "mask": mask, "context_mask": mask, "original_bbox_xyxy": [0, 0, 24, 24],
            "native_shape_hw": [24, 24], "source_roi_bbox_xyxy": [0, 0, 24, 24]}


def test_legacy_success_unchanged_with_flag_and_default_off():
    asset, circle = _asset(), placement._circle(256)
    occupied = np.zeros_like(circle)
    cfg = {"max_attempts": 8}
    a = placement._find(asset, occupied, circle, np.random.default_rng(51), cfg)
    b = placement._find(asset, occupied, circle, np.random.default_rng(51),
                        {**cfg, "coarse_cfg_fallback023": True})
    assert a[1] == b[1] and a[2] == b[2]
    for key in ("rgb", "mask", "ys", "xs", "hull", "affine"):
        assert np.array_equal(getattr(a[0], key), getattr(b[0], key))
    assert "coarse_fft_search" not in b[2]


def test_bounded_legacy_miss_rescued_at_native_scale_with_exact_checks():
    asset, circle = _asset(), placement._circle(256)
    occupied = circle.copy()
    occupied[150:198, 150:198] = False
    cfg = {"max_attempts": 8}
    with _raises(placement.PlacementError, "cannot fit"):
        placement._find(asset, occupied, circle, np.random.default_rng(0), cfg)
    view, origin, search = placement._find(asset, occupied, circle, np.random.default_rng(0),
                                            {**cfg, "coarse_cfg_fallback023": True})
    assert search["coarse_fft_search"]["native_exact_passed"] is True
    assert search["coarse_fft_search"]["legacy_attempts_exhausted"] == 8
    assert search["coarse_fft_search"]["native_exact_checked"] <= 64
    assert search["coarse_fft_search"]["no_D_only"] is True
    assert not search["patch_scaling_permitted"] and not search["edge_fit"]
    assert view.scale == 1.0 and int(view.mask.sum()) == int(asset["mask"].sum())
    assert placement._inside_circle(view, origin, 256)
    assert exact_native_nonoverlap(view.mask, occupied, circle, origin)
    assert np.array_equal(view.factor_masks["C"], np.rot90(asset["mask"], view.rotation))


def test_coarse_proxy_zero_is_safe_but_never_final_authority():
    rng = np.random.default_rng(31415)
    for block in (8, 16):
        for _ in range(10):
            circle = placement._circle(96)
            occupied = (rng.random((96, 96)) < 0.04) & circle
            mask = rng.random((21, 29)) < 0.15
            proposals, stats = coarse_zero_origin_proposals(mask, occupied, circle,
                block=block, max_candidates=10000)
            assert stats.emitted_origins == len(proposals)
            assert all(exact_native_nonoverlap(mask, occupied, circle, origin)
                       for origin in proposals)


def test_invalid_flag_is_rejected_and_D_is_not_fallback_scope():
    asset, circle = _asset(), placement._circle(256)
    with _raises(placement.PlacementError, "must be a boolean"):
        placement._find(asset, np.zeros_like(circle), circle, np.random.default_rng(0),
                        {"max_attempts": 8, "coarse_cfg_fallback023": "true"})
    # A real D asset's anchor policy is exercised by the frozen placement tests;
    # the coarse helper itself refuses D before trying any candidate.
    from eafd_synthesis.coarse_fft023 import find_native_cfg_after_legacy_miss
    with _raises(ValueError, "no-D"):
        find_native_cfg_after_legacy_miss(_asset("D"), np.zeros_like(circle), circle,
            np.random.default_rng(0), legacy_attempts=8, legacy_failure_reasons={})


def test_bundled_C_F_G_native_pixels_and_components_remain_exact():
    asset, circle = _asset(), placement._circle(256)
    c = asset["mask"].copy()
    f = np.zeros_like(c); f[4:14, 5:17] = True
    g = np.zeros_like(c); g[10:20, 9:19] = True
    asset.update(factor_masks={"C": c, "F": f, "G": g}, primary_mask=c,
                 source_full_factor_pixels={"C": int(c.sum()), "F": int(f.sum()), "G": int(g.sum())},
                 source_selected_factor_pixels={"C": int(c.sum()), "F": int(f.sum()), "G": int(g.sum())},
                 selected_factor_component_ids={"C": [1], "F": [1], "G": [1]},
                 source_factor_component_count={"C": 1, "F": 1, "G": 1})
    placement._validate_asset(asset)
    occupied = circle.copy(); occupied[150:198, 150:198] = False
    view, origin, search = placement._find(asset, occupied, circle, np.random.default_rng(0),
                         {"max_attempts": 8, "coarse_cfg_fallback023": True})
    assert search["coarse_fft_search"]["native_exact_passed"]
    assert set(view.factor_masks) == {"C", "F", "G"}
    assert all(int(view.factor_masks[k].sum()) == int(asset["factor_masks"][k].sum())
               for k in ("C", "F", "G"))
    assert np.array_equal(view.mask, view.factor_masks["C"] | view.factor_masks["F"] |
                          view.factor_masks["G"])
    assert exact_native_nonoverlap(view.mask, occupied, circle, origin)


def test_spurious_fft_zeros_cannot_approve_colliding_native_support():
    asset, circle = _asset(), placement._circle(256)
    occupied = circle.copy()

    def false_zero_fft(blocked, support, mode):
        assert mode == "valid"
        return np.zeros((blocked.shape[0] - support.shape[0] + 1,
                         blocked.shape[1] - support.shape[1] + 1), dtype=float)

    with patch.object(coarse_fft023, "fftconvolve", side_effect=false_zero_fft):
        with _raises(placement.PlacementError, "cannot fit without clipping or overlap"):
            placement._find(asset, occupied, circle, np.random.default_rng(0),
                            {"max_attempts": 8, "coarse_cfg_fallback023": True})


def test_exhausted_coarse_geometry_is_retryable_but_integrity_errors_are_not():
    from eafd_synthesis.cfgd100_policy import retryable_geometry
    asset, circle = _asset(), placement._circle(256)
    try:
        placement._find(asset, circle.copy(), circle, np.random.default_rng(0),
                        {"max_attempts": 8, "coarse_cfg_fallback023": True})
    except placement.PlacementError as exc:
        assert retryable_geometry(exc)
        assert 'bounded coarse FFT native search exhausted' in str(exc)
    else:
        raise AssertionError('Fully occupied circle must not admit a patch')
    assert not retryable_geometry(placement.PlacementError('Source mask integrity mismatch'))
