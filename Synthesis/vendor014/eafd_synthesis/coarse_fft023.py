"""Experimental, search-only coarse FFT origin proposals for native masks.

The block proxy is conservative: an occupied/outside-circle pixel blocks its
entire block. No mask is resized for output. Callers MUST validate every
returned origin against the full-resolution placement contract before use.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import fftconvolve


@dataclass(frozen=True)
class SearchStats:
    block: int
    support_bbox_xyxy: tuple[int, int, int, int]
    coarse_shape_hw: tuple[int, int]
    coarse_support_shape_hw: tuple[int, int]
    coarse_zero_origins: int
    emitted_origins: int


def _pool_any(a: np.ndarray, block: int, *, fill: bool = False) -> np.ndarray:
    h, w = a.shape
    ph, pw = (-h) % block, (-w) % block
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)), constant_values=fill)
    return a.reshape(a.shape[0] // block, block, a.shape[1] // block, block).any(axis=(1, 3))


def coarse_zero_origin_proposals(
    mask: np.ndarray,
    occupied: np.ndarray,
    circle: np.ndarray,
    *,
    block: int = 8,
    max_candidates: int = 128,
    seed: int = 0,
) -> tuple[list[tuple[int, int]], SearchStats]:
    """Propose aligned native (x,y) origins; do not interpret as acceptance.

    The trimmed support's top-left is aligned to the output block grid, so
    ``origin = output_block*block - source_support_min``. Exact source support
    shape, 90-degree orientation and eventual output pixels remain native.
    For an aligned origin, a true zero proxy count implies no exact blocked
    overlap. Floating FFT arithmetic can yield false zeros, so exact checks
    are still mandatory. Coarse maxpool can reject an exact-valid origin.
    """
    if not (isinstance(mask, np.ndarray) and isinstance(occupied, np.ndarray)
            and isinstance(circle, np.ndarray) and mask.ndim == occupied.ndim == circle.ndim == 2
            and mask.dtype == occupied.dtype == circle.dtype == bool
            and occupied.shape == circle.shape and mask.any()):
        raise ValueError("Expected nonempty bool native support and equal-shape bool output maps")
    if not (isinstance(block, int) and 1 <= block <= 32 and isinstance(max_candidates, int)
            and max_candidates >= 1):
        raise ValueError("Invalid bounded block/candidate policy")
    sy, sx = np.nonzero(mask)
    x0, x1 = int(sx.min()), int(sx.max()) + 1
    y0, y1 = int(sy.min()), int(sy.max()) + 1
    support = _pool_any(mask[y0:y1, x0:x1], block, fill=False)
    blocked = _pool_any(occupied | ~circle, block, fill=True)
    shape = blocked.shape
    if support.shape[0] > shape[0] or support.shape[1] > shape[1]:
        return [], SearchStats(block, (x0, y0, x1, y1), shape, support.shape, 0, 0)
    # Floating convolution only suggests candidates; its zeros are never
    # trusted as final collision/circle decisions.
    overlap = fftconvolve(blocked.astype(np.float64), support[::-1, ::-1].astype(np.float64), mode="valid")
    valid_y, valid_x = np.nonzero(overlap < 0.5)
    count = len(valid_x)
    if count > max_candidates:
        selected = np.random.default_rng(seed).choice(count, size=max_candidates, replace=False)
        valid_x, valid_y = valid_x[selected], valid_y[selected]
    proposals = [(int(ix) * block - x0, int(iy) * block - y0)
                 for iy, ix in zip(valid_y, valid_x)]
    return proposals, SearchStats(block, (x0, y0, x1, y1), shape, support.shape,
                                  count, len(proposals))


def exact_native_nonoverlap(
    mask: np.ndarray, occupied: np.ndarray, circle: np.ndarray, origin: tuple[int, int]
) -> bool:
    """Minimal exact overlap/containment filter; caller still checks other policies."""
    sy, sx = np.nonzero(mask)
    ox, oy = origin
    x, y = sx + ox, sy + oy
    h, w = occupied.shape
    if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h:
        return False
    return bool(circle[y, x].all() and not occupied[y, x].any())


def find_native_cfg_after_legacy_miss(
    asset: dict[str, Any],
    occupied: np.ndarray,
    circle: np.ndarray,
    rng: np.random.Generator,
    *,
    legacy_attempts: int,
    legacy_failure_reasons: dict[str, int],
    block: int = 8,
    exact_trials_per_orientation: int = 8,
) -> tuple[Any, tuple[int, int], dict[str, Any]]:
    """Experimental fallback for no-D native C/F/G bundles only.

    This must be called only after the existing legacy search has failed. The
    Production's native `_view` and exact `_inside_circle` definitions are
    reused. Every candidate is checked
    against full-native mask, output circle, and occupied support. No D bundle,
    boundary policy, factor scores, or rendering policy is altered here.
    """
    from . import placement as placement_module

    factors = asset.get("factor_masks", {asset["factor"]: asset["mask"]})
    if "D" in factors or not set(factors).issubset({"C", "F", "G"}):
        raise ValueError("Coarse FFT fallback is limited to no-D native C/F/G bundles")
    size = len(circle)
    if occupied.shape != circle.shape or circle.shape != (size, size):
        raise ValueError("Expected equal-size square output maps")
    if not isinstance(exact_trials_per_orientation, int) or not 1 <= exact_trials_per_orientation <= 32:
        raise ValueError("Invalid bounded exact-trial limit")
    if not isinstance(legacy_failure_reasons, dict):
        raise ValueError("Expected legacy failure diagnostics")
    coarse_zero_total = 0
    native_exact_checked = 0
    orientation_records = []
    for orientation in rng.permutation(8).tolist():
        view = placement_module._view(asset, 1.0, orientation // 2, bool(orientation % 2))
        if int(view.mask.sum()) != int(asset["mask"].sum()):
            raise ValueError("Native orientation changed support pixel count")
        if view.enclosing_radius > size / 2 + 1e-8:
            orientation_records.append({"orientation": orientation, "skipped": "circle_MEC_impossible"})
            continue
        proposals, stats = coarse_zero_origin_proposals(
            view.mask, occupied, circle, block=block,
            max_candidates=exact_trials_per_orientation,
            seed=int(rng.integers(0, np.iinfo(np.int64).max)))
        coarse_zero_total += stats.coarse_zero_origins
        record = {"orientation": orientation, "coarse_zero_origins": stats.coarse_zero_origins,
                  "exact_checked": 0}
        orientation_records.append(record)
        for origin in proposals:
            native_exact_checked += 1
            record["exact_checked"] += 1
            if not placement_module._inside_circle(view, origin, size):
                continue
            px, py = view.xs + origin[0], view.ys + origin[1]
            if (px < 0).any() or (py < 0).any() or (px >= size).any() or (py >= size).any():
                continue
            if not circle[py, px].all() or occupied[py, px].any():
                continue
            radius = np.hypot(px - (size - 1) / 2, py - (size - 1) / 2)
            return view, origin, {
                "placement_attempts": legacy_attempts + native_exact_checked,
                "attempts_at_selected_scale": legacy_attempts + native_exact_checked,
                "attempts_per_scale_limit": legacy_attempts,
                "failed_candidate_reasons": dict(legacy_failure_reasons),
                "rejected_component_loss_scales": [],
                "D_boundary_anchor_validation": None,
                "native_scale_attempts": legacy_attempts + native_exact_checked,
                "edge_fit": False,
                "edge_fit_reason": "native_scale_CFG_coarse_FFT_origin_fallback",
                "edge_required_by": None,
                "d_scaling_forbidden_by_native_companions": False,
                "native_CFG_included": True,
                "patch_scaling_permitted": False,
                "d_scale_search_step": None,
                "d_min_scale": None,
                "d_boundary_band_pixels": None,
                "d_boundary_band_px": None,
                "D_support_minimum_radial_boundary_gap_pixels": None,
                "minimum_radial_boundary_gap_pixels": float(size / 2 - radius.max()),
                "support_minimum_enclosing_circle_radius_pixels": float(view.enclosing_radius),
                "coarse_fft_search": {"search_proxy_only": True, "block_px": block,
                    "native_exact_required": True, "legacy_attempts_exhausted": legacy_attempts,
                    "coarse_zero_origins_across_orientations": coarse_zero_total,
                    "native_exact_checked": native_exact_checked,
                    "native_exact_passed": True,
                    "legacy_failure_reasons": dict(legacy_failure_reasons),
                    "orientation_records": orientation_records,
                    "no_D_only": True,
                    "no_native_support_resize_or_shape_change": True,
                    "roundoff_false_zeros_filtered_by_exact_check": True,
                    "coarse_false_negatives_permitted": True},
            }
    raise placement_module.PlacementError(
        f"{asset['factor']} donor {asset['donor_id']} cannot fit without clipping or overlap; "
        f"legacy and bounded coarse FFT native search exhausted; proxy zeros {coarse_zero_total}, "
        f"exact checks {native_exact_checked}")
