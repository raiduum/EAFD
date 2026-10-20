"""Bounded synthetic D completion to a circular ROI's actual raster boundary.

This diagnostic callable changes no source artifact.  It adds separate synthetic
membership using exact RGB patches from the same pre-extension output D owner.
It does not infer physical damage, refit geometry, assign scores, or rescore D.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi


class DBoundaryFillError(ValueError):
    """The requested completion is rejected; ``diagnostics`` contains geometry facts."""

    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def _bool_mask(value, shape, name):
    if not isinstance(value, np.ndarray) or value.dtype != bool or value.shape != shape:
        raise DBoundaryFillError(f"{name} must be a bool mask of shape {shape}")
    return value


def _make_circle_geometry(n):
    c = (n - 1) / 2.
    y, x = np.ogrid[:n, :n]
    expected = (x - c) ** 2 + (y - c) ** 2 <= (n / 2.) ** 2
    pad = np.pad(expected, 1)
    boundary = expected & ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    by, bx = np.nonzero(boundary)
    for value in (expected, by, bx):
        value.setflags(write=False)
    return c, expected, by, bx


@lru_cache(maxsize=1)
def _circle_geometry_2048():
    """Only the production size is cached; caller-owned masks are never retained."""
    return _make_circle_geometry(2048)


def _circle_geometry(circle):
    if (not isinstance(circle, np.ndarray) or circle.dtype != bool or circle.ndim != 2
            or circle.shape[0] != circle.shape[1] or circle.shape[0] < 16
            or circle.shape[0] % 2):
        raise DBoundaryFillError("circle must be an even square bool raster with size>=16")
    n = circle.shape[0]
    c, expected, by, bx = (_circle_geometry_2048() if n == 2048
                          else _make_circle_geometry(n))
    if not np.array_equal(circle, expected):
        raise DBoundaryFillError("circle must use pixel-center distance <=size/2, center=(size-1)/2")
    return c, (by, bx)


@lru_cache(maxsize=1)
def _ray_coordinates_2048():
    """One pair of int32 ray tables, shared by row-major and angular scans.

    Do not cache another full table in angular order. Dense scans gather only
    their current 128-row chunk. Together with the circle and dense field these
    caches retain about 100 MiB per process, independent of the number of masks.
    Other raster sizes remain uncached; arithmetic and row order are unchanged.
    """
    c, _, by, bx = _circle_geometry_2048()
    t = np.linspace(0., 1., 2048 // 2 + 1)[None, :]
    xx = np.empty((len(bx), t.shape[1]), np.int32)
    yy = np.empty_like(xx)
    for i in range(0, len(bx), 128):
        ex, ey = bx[i:i + 128], by[i:i + 128]
        xx[i:i + 128] = np.floor(c + (ex[:, None] - c) * t + .5).astype(np.int32)
        yy[i:i + 128] = np.floor(c + (ey[:, None] - c) * t + .5).astype(np.int32)
    angles = np.mod(np.arctan2(by-c, bx-c), 2*np.pi)
    order = np.argsort(angles, kind="stable")
    for value in (xx, yy, order):
        value.setflags(write=False)
    return xx, yy, order


def _ray_coordinate_chunks(n, c, by, bx):
    cached, order = None, None
    if n == 2048 and c == (2048 - 1) / 2.:
        _, _, base_y, base_x = _circle_geometry_2048()
        if np.array_equal(by, base_y) and np.array_equal(bx, base_x):
            xx_all, yy_all, _ = _ray_coordinates_2048()
            cached = xx_all, yy_all
        else:
            # Preserve the private geometry override: only known coordinates
            # use the cache; any custom geometry follows the original formula.
            xx_all, yy_all, angular_order = _ray_coordinates_2048()
            if (np.array_equal(by, base_y[angular_order])
                    and np.array_equal(bx, base_x[angular_order])):
                cached, order = (xx_all, yy_all), angular_order
    t = np.linspace(0., 1., n // 2 + 1)[None, :] if cached is None else None
    for i in range(0, len(bx), 128):
        ex, ey = bx[i:i + 128], by[i:i + 128]
        if cached is None:
            xx = np.floor(c + (ex[:, None] - c) * t + .5).astype(np.int32)
            yy = np.floor(c + (ey[:, None] - c) * t + .5).astype(np.int32)
        else:
            rows = slice(i, i + 128) if order is None else order[i:i + 128]
            xx, yy = cached[0][rows], cached[1][rows]
        yield i, ex, ey, xx, yy


def _summary(values):
    if not values:
        return None
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95))}


def _ray_scan(d, circle, owners=None):
    c, (by, bx) = _circle_geometry(circle)
    n = d.shape[0]
    support = np.zeros_like(d)
    proposed_owner = np.full(d.shape, -1, np.int32) if owners is not None else None
    tails, gaps, contacts = [], [], []
    for i, ex, ey, xx, yy in _ray_coordinate_chunks(n, c, by, bx):
        hit = d[yy, xx]
        present = hit.any(axis=1)
        last = hit.shape[1] - 1 - np.argmax(hit[:, ::-1], axis=1)
        changed = np.ones_like(hit)
        changed[:, 1:] = (xx[:, 1:] != xx[:, :-1]) | (yy[:, 1:] != yy[:, :-1])
        tail = (np.arange(hit.shape[1])[None, :] > last[:, None]) & changed & present[:, None]
        steps = tail.sum(axis=1)
        lx, ly = xx[np.arange(len(ex)), last], yy[np.arange(len(ex)), last]
        gap = np.hypot(ex - c, ey - c) - np.hypot(lx - c, ly - c)
        tails.extend(steps[present].tolist())
        gaps.extend(gap[present].tolist())
        contacts.extend(d[ey[present], ex[present]].tolist())
        ty, tx = yy[tail], xx[tail]
        support[ty, tx] = True
        if owners is not None and len(ty):
            row_owner = owners[ly, lx]
            assigned = np.broadcast_to(row_owner[:, None], tail.shape)[tail]
            if np.any(assigned < 0):
                raise DBoundaryFillError("supported D ray has no source owner")
            flat = ty.astype(np.int64) * n + tx
            pairs = np.unique(np.column_stack((flat, assigned)), axis=0)
            if len(np.unique(pairs[:, 0])) != len(pairs):
                raise DBoundaryFillError("different D owners claim the same outward tail pixel")
            old = proposed_owner.ravel()[pairs[:, 0]]
            if np.any((old >= 0) & (old != pairs[:, 1])):
                raise DBoundaryFillError("different D owners claim the same outward tail pixel")
            proposed_owner.ravel()[pairs[:, 0]] = pairs[:, 1]
    count = len(tails)
    metrics = {"D_pixels": int(d.sum()), "boundary_pixels": len(bx),
        "D_boundary_contact_pixels": int(d[by, bx].sum()),
        "D_supported_boundary_rays": count, "contact_rays": int(sum(contacts)),
        "contact_fraction": float(sum(contacts) / count) if count else 0.,
        "nonzero_rim_rays": int(sum(v > 0 for v in tails)),
        "rim_unique_pixel_steps": _summary(tails), "radial_gap_px": _summary(gaps),
        "strict_zero_rim": bool(count and all(contacts) and max(tails) == 0)}
    return metrics, support, proposed_owner


def radial_rim_metrics(d: np.ndarray, circle: np.ndarray, *, include_support=False):
    """Same deterministic ray metric as the bounded fine-D fit diagnostic.

    Endpoints are every 4-neighbour raster boundary pixel. Each endpoint samples
    floor(center+t*(endpoint-center)+.5), t=linspace(0,1,size//2+1).
    Tail support is the unique successive pixels beyond each ray's last D hit.
    An endpoint with no D along its ray is outside the supported-ray population.
    """
    _circle_geometry(circle)
    _bool_mask(d, circle.shape, "D")
    if np.any(d & ~circle):
        raise DBoundaryFillError("D lies outside the circle")
    metrics, support, _ = _ray_scan(d, circle)
    return metrics, support if include_support else None


def _dense_geometry(circle):
    """Fixed angular field covering every ROI pixel, not only sampled rays."""
    c, (by, bx) = _circle_geometry(circle)
    if circle.shape[0] == 2048:
        return _dense_geometry_2048()
    return _make_dense_geometry(circle, c, by, bx)


@lru_cache(maxsize=1)
def _dense_geometry_2048():
    c, circle, by, bx = _circle_geometry_2048()
    geometry = _make_dense_geometry(circle, c, by, bx)
    for value in geometry[1:]:
        value.setflags(write=False)
    return geometry


def _make_dense_geometry(circle, c, by, bx):
    angles = np.mod(np.arctan2(by-c, bx-c), 2*np.pi)
    order = np.argsort(angles, kind="stable")
    angles, by, bx = angles[order], by[order], bx[order]
    flat = np.flatnonzero(circle).astype(np.int32)
    py, px = np.divmod(flat, circle.shape[1])
    pixel_angles = np.mod(np.arctan2(py-c, px-c), 2*np.pi)
    right = np.searchsorted(angles, pixel_angles, side="left") % len(angles)
    left = (right-1) % len(angles)
    dl = np.mod(pixel_angles-angles[left], 2*np.pi)
    dr = np.mod(angles[right]-pixel_angles, 2*np.pi)
    assigned = np.where(dl <= dr, left, right).astype(np.int32)
    return c, by, bx, flat, assigned, np.hypot(py-c, px-c)


def _dense_scan(d, circle, owners=None, geometry=None, filled_d=None):
    c, by, bx, flat, assigned, radii = geometry or _dense_geometry(circle)
    n = len(circle)
    present = np.zeros(len(bx), bool)
    last_radius = np.zeros(len(bx), np.float64)
    ray_owner = np.full(len(bx), -1, np.int32)
    for i, ex, ey, xx, yy in _ray_coordinate_chunks(n, c, by, bx):
        hit = d[yy,xx]
        valid = hit.any(axis=1)
        last = hit.shape[1]-1-np.argmax(hit[:,::-1],axis=1)
        ly, lx = yy[np.arange(len(ex)),last], xx[np.arange(len(ex)),last]
        present[i:i+len(ex)] = valid
        last_radius[i:i+len(ex)] = np.hypot(ly-c,lx-c)
        if owners is not None:
            ray_owner[i:i+len(ex)] = np.where(valid,owners[ly,lx],-1)
    eligible = present[assigned] & (radii > last_radius[assigned]+1e-9)
    missing = eligible & ~(d if filled_d is None else filled_d).ravel()[flat]
    support = np.zeros_like(d)
    support.ravel()[flat[missing]] = True
    proposed_owner = None
    if owners is not None:
        proposed_owner = np.full(d.shape,-1,np.int32)
        proposed_owner.ravel()[flat[missing]] = ray_owner[assigned[missing]]
        if np.any(proposed_owner[support]<0):
            raise DBoundaryFillError("dense outer-rim pixel has no assigned original D owner")
    metrics = {"ROI_pixel_centers_checked": len(flat), "D_supported_boundary_rays": int(present.sum()),
               "eligible_outer_field_pixels": int(eligible.sum()), "unfilled_outer_field_pixels": int(missing.sum()),
               "dense_zero_gap": not bool(np.any(missing))}
    return metrics, support, proposed_owner


def dense_outer_rim_metrics(d, circle, *, filled_d=None):
    """Audit coverage against ORIGINAL base D depths (never recomputed from filled D)."""
    _circle_geometry(circle)
    _bool_mask(d,circle.shape,"D")
    if np.any(d & ~circle):
        raise DBoundaryFillError("D lies outside the circle")
    if filled_d is not None:
        _bool_mask(filled_d,circle.shape,"filled_D")
        if np.any(d & ~filled_d) or np.any(filled_d & ~circle):
            raise DBoundaryFillError("filled_D must preserve base D inside the circle")
    metrics, _, _ = _dense_scan(d,circle,filled_d=filled_d)
    return metrics


def _support_hash(mask):
    return hashlib.sha256(np.packbits(mask.ravel(order="C"), bitorder="little").tobytes()).hexdigest()


def _preflight_signature(factor_masks, circle, d_owner_map, source_pure_d_mask,
                         max_radial_gap_px, max_extension_fraction):
    """Bind an ephemeral geometry plan to exact mask/owner/ROI/policy bytes."""
    if not isinstance(factor_masks, Mapping) or set(factor_masks) != set("CFGD"):
        raise DBoundaryFillError("factor_masks must contain exactly C,F,G,D")
    h = hashlib.sha256()
    for name, value in [("circle", circle), *((f, factor_masks[f]) for f in "CFGD"),
                        ("d_owner_map", d_owner_map), ("source_pure_d_mask", source_pure_d_mask)]:
        h.update(name.encode())
        if value is None:
            h.update(b"<NONE>")
            continue
        array = np.asarray(value)
        h.update(repr((array.shape, array.dtype.str)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(repr((float(max_radial_gap_px), float(max_extension_fraction))).encode())
    return h.hexdigest()


def preflight_d_boundary(factor_masks: Mapping[str, np.ndarray], circle: np.ndarray, *,
                         d_owner_map: np.ndarray,
                         source_pure_d_mask: np.ndarray | None = None,
                         max_radial_gap_px: float = 32., max_extension_fraction: float = .25):
    """Run the exact D closure/owner/cap checks without touching RGB.

    Returns an in-memory plan for one matching ``fill_d_boundary`` call. Its
    geometry is deterministic and independent of the later texture-copy seed.
    Rejections retain the same DBoundaryFillError text and diagnostics as the
    original pre-RGB portion of ``fill_d_boundary``.
    """
    c, _ = _circle_geometry(circle)
    shape = circle.shape
    if not isinstance(factor_masks, Mapping) or set(factor_masks) != set("CFGD"):
        raise DBoundaryFillError("factor_masks must contain exactly C,F,G,D")
    masks = {f: _bool_mask(factor_masks[f], shape, f) for f in "CFGD"}
    if any(np.any(m & ~circle) for m in masks.values()):
        raise DBoundaryFillError("input factor mask lies outside the circle")
    base = masks["D"]
    if not np.any(base):
        raise DBoundaryFillError("D is empty; no boundary completion may be invented")
    if (not isinstance(d_owner_map, np.ndarray) or d_owner_map.shape != shape
            or not np.issubdtype(d_owner_map.dtype, np.integer)
            or np.any(d_owner_map[base] < 0) or np.any(d_owner_map[~base] != -1)
            or np.any(d_owner_map > np.iinfo(np.int32).max)):
        raise DBoundaryFillError("d_owner_map must identify each base D pixel and use -1 elsewhere")
    if (not math.isfinite(max_radial_gap_px) or max_radial_gap_px <= 0
            or not math.isfinite(max_extension_fraction) or max_extension_fraction <= 0):
        raise DBoundaryFillError("limits must be finite positive explicit values; defaults are provisional32px and25%")
    cfg = masks["C"] | masks["F"] | masks["G"]
    pure = base & ~cfg
    if source_pure_d_mask is not None:
        proposed = _bool_mask(source_pure_d_mask, shape, "source_pure_d_mask")
        if np.any(proposed & ~pure):
            raise DBoundaryFillError("source_pure_d_mask includes non-D or companion C/F/G")
        pure = proposed
    working = base.copy()
    working_owner = d_owner_map.astype(np.int32, copy=True)
    before, proposal, proposed_owner = _ray_scan(working, circle, working_owner)
    if not before["D_supported_boundary_rays"]:
        raise DBoundaryFillError("nonempty D has no supported raster ray; cannot certify boundary completion",
                                 {"before_boundary_metrics": before, "base_D_pixels": int(base.sum())})
    owner_values = sorted(int(v) for v in np.unique(d_owner_map[base]))
    owner_base = {v: base & (d_owner_map == v) for v in owner_values}
    distances = {v: ndi.distance_transform_edt(~owner_base[v]) for v in owner_values}
    max_iterations = 16
    iterations = 0
    after = before
    for _ in range(max_iterations):
        if after["strict_zero_rim"]:
            break
        addition = proposal & ~working
        if not np.any(addition):
            raise DBoundaryFillError("radial closure stalled before strict zero rim")
        if np.any(addition & (~circle | cfg)):
            raise DBoundaryFillError("D extension would overwrite C/F/G or leave the circle")
        candidate = working | addition
        candidate_owner = working_owner.copy()
        candidate_owner[addition] = proposed_owner[addition]
        ext = candidate & ~base
        working, working_owner = candidate, candidate_owner
        iterations += 1
        after, proposal, proposed_owner = _ray_scan(working, circle, working_owner)
    # Preserve the complete legacy extension before adding dense inter-ray
    # pixels, so an upgraded result never removes any prior D membership.
    legacy_iterations = iterations
    legacy_extension_pixels = int((working & ~base).sum())
    dense_geometry = _dense_geometry(circle)
    dense_before, _, _ = _dense_scan(base, circle, d_owner_map, dense_geometry)
    dense_after_legacy, _, _ = _dense_scan(base, circle, d_owner_map, dense_geometry, filled_d=working)
    dense_after = dense_after_legacy
    while after["strict_zero_rim"] or iterations < max_iterations:
        dense_after, dense_proposal, dense_owner = _dense_scan(base, circle, d_owner_map, dense_geometry, filled_d=working)
        if after["strict_zero_rim"] and dense_after["dense_zero_gap"]:
            break
        if iterations >= max_iterations:
            break
        overlap = proposal & dense_proposal & ~working
        if np.any(overlap & (proposed_owner != dense_owner)):
            raise DBoundaryFillError("digital and dense fields assign different D owners to a new pixel")
        addition = (proposal | dense_proposal) & ~working
        if not np.any(addition):
            raise DBoundaryFillError("dense outer-rim closure stalled")
        if np.any(addition & (~circle | cfg)):
            raise DBoundaryFillError("dense D extension would overwrite C/F/G or leave the circle")
        new_owner = proposed_owner.copy()
        new_owner[dense_proposal] = dense_owner[dense_proposal]
        working_owner[addition] = new_owner[addition]
        working |= addition
        iterations += 1
        after, proposal, proposed_owner = _ray_scan(working, circle, working_owner)
    dense_after, _, _ = _dense_scan(base, circle, d_owner_map, dense_geometry, filled_d=working)
    extension = working & ~base
    requested_owner_metrics = []
    max_distance = 0.
    violations = []
    if before["radial_gap_px"]["max"] > max_radial_gap_px + 1e-6:
        violations.append("original_D_supported_ray_radial_gap")
    if int(extension.sum()) > max_extension_fraction * int(base.sum()) + 1e-9:
        violations.append("global_extension_fraction")
    for owner in owner_values:
        owned_ext = extension & (working_owner == owner)
        owner_distance = float(distances[owner][owned_ext].max()) if np.any(owned_ext) else 0.
        max_distance = max(max_distance, owner_distance)
        count = int(owned_ext.sum())
        row = {"owner_id": owner, "base_D_pixels": int(owner_base[owner].sum()),
               "extension_pixels": count, "extension_fraction_of_owner_D": float(count / owner_base[owner].sum()),
               "extension_fraction_of_ROI": float(count / circle.sum()),
               "max_distance_to_same_owner_base_D_px": owner_distance}
        requested_owner_metrics.append(row)
        if count > max_extension_fraction * int(owner_base[owner].sum()) + 1e-9:
            violations.append(f"owner_{owner}_extension_fraction")
        if owner_distance > max_radial_gap_px + 1e-6:
            violations.append(f"owner_{owner}_distance_to_original_D")
    requested = {"status": "GEOMETRY_REQUEST_COMPUTED_BEFORE_RGB_COPY",
        "requested_extension_pixels": int(extension.sum()), "ROI_pixels": int(circle.sum()),
        "requested_extension_fraction_of_ROI": float(extension.sum() / circle.sum()),
        "requested_extension_fraction_of_base_D": float(extension.sum() / base.sum()),
        "base_D_pixels": int(base.sum()), "before_boundary_metrics": before,
        "after_boundary_metrics": after, "closure_iterations": iterations,
        "closure_complete": bool(after["strict_zero_rim"] and dense_after["dense_zero_gap"]),
        "before_dense_outer_rim_metrics": dense_before, "after_legacy_dense_outer_rim_metrics": dense_after_legacy,
        "after_dense_outer_rim_metrics": dense_after, "legacy_closure_iterations": legacy_iterations,
        "dense_closure_iterations": iterations-legacy_iterations, "legacy_extension_pixels": legacy_extension_pixels,
        "max_extension_distance_to_base_D_px": max_distance,
        "requested_owner_metrics": requested_owner_metrics,
        "limits": {"max_radial_gap_px": float(max_radial_gap_px),
                   "max_extension_fraction": float(max_extension_fraction), "max_iterations": max_iterations},
        "cap_violations": violations}
    if not after["strict_zero_rim"] or not dense_after["dense_zero_gap"]:
        raise DBoundaryFillError("D digital+dense closure did not reach zero gaps within16 iterations", requested)
    if violations:
        raise DBoundaryFillError("D boundary completion exceeds explicit caps: " + ", ".join(violations), requested)
    # Patch availability depends only on the source masks and ownership. Do
    # this before any RGB work, and retain the exact candidates for filling.
    texture_candidates = {}
    for owner in owner_values:
        if not np.any(extension & (working_owner == owner)):
            continue
        source = pure & (d_owner_map == owner)
        for edge in (33, 17, 9, 7, 5, 3):
            centers = ndi.binary_erosion(source, structure=np.ones((edge, edge), bool), border_value=0)
            if np.any(centers):
                texture_candidates[owner] = (edge, np.column_stack(np.nonzero(centers)))
                break
        else:
            raise DBoundaryFillError("same-owner pure D has no3x3 texture patch; refusing pixel streak fill")
    return {
        "input_signature": _preflight_signature(factor_masks, circle, d_owner_map,
            source_pure_d_mask, max_radial_gap_px, max_extension_fraction),
        "c": c, "shape": shape, "masks": masks, "base": base, "pure": pure,
        "working": working, "working_owner": working_owner, "extension": extension,
        "owner_values": owner_values, "owner_base": owner_base, "distances": distances,
        "before": before, "after": after, "dense_before": dense_before,
        "dense_after_legacy": dense_after_legacy, "dense_after": dense_after,
        "iterations": iterations, "legacy_iterations": legacy_iterations,
        "legacy_extension_pixels": legacy_extension_pixels,
        "max_distance": max_distance, "requested": requested,
        "texture_candidates": texture_candidates,
    }


def fill_d_boundary(canvas: np.ndarray, factor_masks: Mapping[str, np.ndarray],
                    circle: np.ndarray, *, d_owner_map: np.ndarray,
                    source_pure_d_mask: np.ndarray | None = None,
                    max_radial_gap_px: float = 32., max_extension_fraction: float = .25,
                    seed: int = 0, preflight=None):
    """Return (new_rgb, new_masks, extension_mask, provenance).

    ``d_owner_map`` gives a nonnegative original D owner on base-D pixels and
    -1 everywhere else. All copied pixels come from that same owner's pure D
    in the INPUT canvas, excluding every C/F/G pixel. Private int32 arrays in
    provenance align with ``flatnonzero(extension_mask)`` and should be saved
    to NPZ: _extension_target_flat_indices, _extension_source_flat_indices,
    _extension_owner_ids.  They use pre_extension_output_pixels coordinates.
    Caps are finite positive explicit settings; defaults32px/25% are provisional
    implementation limits, not semantic damage thresholds. No automatic relaxation
    occurs. A cap rejection reports the full requested closure in error.diagnostics.
    Parent contribution/donor identifiers are attached by the caller's owner
    mapping. Existing D, RGB outside extension, C/F/G, and geometry are retained.
    """
    c, _ = _circle_geometry(circle)
    shape = circle.shape
    if (not isinstance(canvas, np.ndarray) or canvas.dtype != np.uint8
            or canvas.shape != (*shape, 3)):
        raise DBoundaryFillError("canvas must be uint8 RGB matching the circle")
    if preflight is None:
        plan = preflight_d_boundary(factor_masks, circle, d_owner_map=d_owner_map,
            source_pure_d_mask=source_pure_d_mask, max_radial_gap_px=max_radial_gap_px,
            max_extension_fraction=max_extension_fraction)
    else:
        plan = preflight
        if (not isinstance(plan, dict) or plan.get("input_signature") !=
                _preflight_signature(factor_masks, circle, d_owner_map,
                    source_pure_d_mask, max_radial_gap_px, max_extension_fraction)):
            raise DBoundaryFillError("D boundary preflight input or policy changed")
    masks, base, pure = plan["masks"], plan["base"], plan["pure"]
    working, working_owner, extension = plan["working"], plan["working_owner"], plan["extension"]
    owner_values, owner_base, distances = plan["owner_values"], plan["owner_base"], plan["distances"]
    before, after = plan["before"], plan["after"]
    dense_before, dense_after_legacy, dense_after = plan["dense_before"], plan["dense_after_legacy"], plan["dense_after"]
    iterations, legacy_iterations = plan["iterations"], plan["legacy_iterations"]
    max_iterations = 16
    legacy_extension_pixels, max_distance, requested = (
        plan["legacy_extension_pixels"], plan["max_distance"], plan["requested"])
    target_flat = np.flatnonzero(extension).astype(np.int32)
    source_map = np.full(shape, -1, np.int32)
    rng = np.random.default_rng(seed)
    n = shape[0]
    patches, owner_records = [], []
    texture_canvas = canvas.copy()
    source_use = np.zeros(shape, np.int32)
    max_distance = 0.
    for owner in owner_values:
        target = extension & (working_owner == owner)
        source = pure & (d_owner_map == owner)
        record = {"owner_id": owner, "base_D_pixels": int(owner_base[owner].sum()),
                  "pure_D_source_pixels": int(source.sum()), "extension_pixels": int(target.sum()),
                  "extension_fraction_of_owner_D": float(target.sum() / owner_base[owner].sum())}
        owner_records.append(record)
        if not np.any(target):
            continue
        max_distance = max(max_distance, float(distances[owner][target].max()))
        edge, candidates = plan["texture_candidates"][owner]
        record["texture_patch_edge"] = edge
        half = edge // 2
        remaining = target.copy()
        known = source.copy()
        # An outward front replaces the old fixed raster grid. Every output
        # pixel is assigned once; overlapping windows only offer a fixed-D
        # comparison context and never overwrite earlier pixels or base D.
        while np.any(remaining):
            fy, fx = np.nonzero(remaining)
            front_distance = distances[owner][fy, fx]
            nearest_front = np.flatnonzero(front_distance <= front_distance.min() + 1e-9)
            pick = int(nearest_front[int(rng.integers(len(nearest_front)))])
            cy_target, cx_target = int(fy[pick]), int(fx[pick])
            y0 = min(max(0, cy_target-half), n-edge)
            x0 = min(max(0, cx_target-half), n-edge)
            local_target = remaining[y0:y0+edge, x0:x0+edge]
            ay, ax = np.nonzero(local_target)
            oy, ox = ay+y0, ax+x0
            fixed = known[y0:y0+edge, x0:x0+edge]
            adjacent = ndi.binary_dilation(local_target, structure=np.ones((3, 3), bool)) & fixed
            reference = adjacent if np.any(adjacent) else fixed
            ry, rx = np.nonzero(reference)
            if len(ry) > 256:
                indices = np.linspace(0, len(ry)-1, 256).astype(np.int64)
                ry, rx = ry[indices], rx[indices]
            distance2 = ((candidates[:, 0]-(y0+half)).astype(np.float64)**2
                         + (candidates[:, 1]-(x0+half)).astype(np.float64)**2)
            local_count = min(192, len(candidates))
            ordered = np.lexsort((candidates[:, 1], candidates[:, 0], distance2))
            # Local candidates favor spatial coherence. A small deterministic
            # broad set permits a better photometric match without random tiles.
            broad = np.linspace(0, len(candidates)-1, min(64, len(candidates))).astype(np.int64)
            candidate_ids = np.unique(np.r_[ordered[:local_count], broad])
            sy_candidates = candidates[candidate_ids, 0]-half
            sx_candidates = candidates[candidate_ids, 1]-half
            if len(ry):
                proposed_rgb = canvas[sy_candidates[:, None]+ry, sx_candidates[:, None]+rx].astype(np.float64)
                fixed_rgb = texture_canvas[y0+ry, x0+rx].astype(np.float64)
                seam_mse = np.mean((proposed_rgb-fixed_rgb[None, :, :])**2, axis=(1, 2))
            else:
                seam_mse = np.zeros(len(candidate_ids), np.float64)
            sample = np.linspace(0, len(ay)-1, min(64, len(ay))).astype(np.int64)
            reuse = source_use[sy_candidates[:, None]+ay[sample], sx_candidates[:, None]+ax[sample]].mean(axis=1)
            score = seam_mse + .25*reuse + .0001*distance2[candidate_ids]
            selected = int(np.lexsort((candidate_ids, distance2[candidate_ids], score))[0])
            sy, sx = int(sy_candidates[selected]), int(sx_candidates[selected])
            src_y, src_x = sy+ay, sx+ax
            if not np.all(source[src_y, src_x]):
                raise DBoundaryFillError("selected texture patch leaves same-owner pure D")
            source_map[oy, ox] = src_y*n+src_x
            texture_canvas[oy, ox] = canvas[src_y, src_x]
            np.add.at(source_use, (src_y, src_x), 1)
            remaining[oy, ox] = False
            known[oy, ox] = True
            runs = []
            for row_y in np.unique(oy):
                row_x = ox[oy == row_y]
                cuts = np.r_[0, np.flatnonzero(np.diff(row_x)>1)+1, len(row_x)]
                for start, stop in zip(cuts[:-1], cuts[1:]):
                    runs.append([int(row_y), int(row_x[start]), int(row_x[stop-1])+1])
            patches.append({"patch_id": len(patches), "owner_id": owner, "edge": edge,
                "target_tile_bbox_xyxy": [x0, y0, x0+edge, y0+edge],
                "target_runs_y_x0_x1": runs,
                "source_patch_bbox_xyxy": [sx, sy, sx+edge, sy+edge],
                "copied_pixels": len(oy), "front_distance_to_original_owner_D_px": float(front_distance[pick]),
                "seam_reference_pixels": len(ry), "seam_reference_is_same_owner_pure_D_or_previous_exact_copy": True,
                "seam_RGB_MSE": float(seam_mse[selected]), "candidate_count": len(candidate_ids),
                "mean_source_reuse_before_copy": float(reuse[selected]),
                "selection_score": float(score[selected]), "source_displacement_px": float(np.sqrt(distance2[candidate_ids[selected]]))})
    source_flat = source_map.ravel()[target_flat]
    owner_ids = working_owner.ravel()[target_flat].astype(np.int32)
    if np.any(source_flat < 0):
        raise DBoundaryFillError("extension pixels lack source texture provenance")
    if (np.any(~pure.ravel()[source_flat])
            or np.any(d_owner_map.ravel()[source_flat] != owner_ids)
            or np.any(extension.ravel()[source_flat])):
        raise DBoundaryFillError("source pixels are not fixed pre-extension same-owner pure D")
    result = canvas.copy()
    result.reshape(-1, 3)[target_flat] = canvas.reshape(-1, 3)[source_flat]
    output_masks = {f: m.copy() for f, m in masks.items()}
    output_masks["D"] = working
    provenance = {"schema": "eafd.D_boundary_fill.v1",
        "status": "PASS_BOUNDED_D_BOUNDARY_TEXTURE_EXTENSION" if len(target_flat) else "PASS_ALREADY_ZERO_RIM_NO_EXTENSION",
        "copy_coordinate_frame": "pre_extension_output_pixels", "shape_hw": list(shape),
        "base_D_pixels": int(base.sum()), "extension_pixels": len(target_flat),
        "extension_fraction_of_base_D": float(len(target_flat) / base.sum()),
        "extension_fraction_of_ROI": float(len(target_flat) / circle.sum()), "ROI_pixels": int(circle.sum()),
        "requested_geometry": requested,
        "limits": {"max_radial_gap_px": float(max_radial_gap_px), "max_extension_fraction": float(max_extension_fraction),
                   "max_iterations": max_iterations, "texture_patch_edges": [33, 17, 9, 7, 5, 3],
                   "thresholds_are_implementation_choices": True},
        "before_boundary_metrics": before, "after_boundary_metrics": after,
        "before_dense_outer_rim_metrics": dense_before,
        "after_legacy_dense_outer_rim_metrics": dense_after_legacy,
        "after_dense_outer_rim_metrics": dense_after,
        "legacy_extension_pixels": legacy_extension_pixels,
        "legacy_closure_iterations": legacy_iterations, "dense_closure_iterations": iterations-legacy_iterations,
        "dense_outer_rim_definition": {"version": "nearest_B4_angle_radial_lastD_v1",
            "initialization": "legacy_digital_closure_then_dense_completion",
            "depth_reference": "original_base_D_before_any_extension",
            "tie_break": "circular_left_when_equal", "radial_tolerance_px": 1e-9,
            "owner_policy": "last_D_on_assigned_B4_ray", "coverage": "all_ROI_pixel_centers",
            "angle": "atan2(y-center,x-center) modulo2pi; stable-sorted B4 endpoints",
            "assignment": "circular nearest B4 angle; searchsorted side=left",
            "eligibility": "assigned ray has D and pixel radius exceeds lastD sample radial norm+tolerance",
            "addition": "dense missing field union legacy digital tail; preserve originalD and reject CFG/owner conflicts"},
        "radial_ray_definition": {"endpoint": "4-neighbour ROI boundary using zero padding",
            "center_xy": [c, c], "samples_per_ray": n // 2 + 1,
            "t": "linspace0..1 inclusive", "rounding": "floor(center+t*(endpoint-center)+0.5)",
            "support": "unique successive pixels after last D hit on each D-supported ray",
            "closure": "iterate tail union until final filled-D strict_zero_rim; all caps referenced to original baseD"},
        "closure_iterations": iterations, "max_extension_distance_to_base_D_px": max_distance,
        "owners": owner_records, "texture_patches": patches,
        "texture_copy_policy": {"version": "outward_front_exact_RGB_coherent_patches_v2",
            "fill_order": "minimum distance to original same-owner D; seeded tie order",
            "window_overlap": "allowed; actual target runs partition extension, fixed pixels never overwritten",
            "selection": "minimum fixed pure-D/exact-copy seam RGB MSE +0.25 mean source reuse +0.0001 source-center squared distance",
            "candidate_pool": "nearest192 plus at most64 deterministic broad candidates",
            "known_context_sample_cap": 256, "per_patch_reuse_sample_cap": 64,
            "photometric_blending": False, "minimum_cut_performed": False,
            "RGB_source": "immutable pre-extension same-owner pure-D canvas"},
        "source_pixel_max_reuse": int(source_use.max()),
        "unique_source_pixels": int(len(np.unique(source_flat))),
        "base_D_support_sha256": _support_hash(base), "pure_D_source_support_sha256": _support_hash(pure),
        "support_hash_encoding": "C-order bool flatten, numpy.packbits little bitorder, SHA256; not a file raw hash",
        "source_support_pixel_count": int(pure.sum()), "original_D_preserved": True,
        "CFG_unchanged": True, "exact_source_RGB_copy": True,
        "brightness_adjustment_applied": False, "blending_applied": False,
        "creates_new_synthetic_membership": bool(len(target_flat)),
        "confidence_policy": "inherit source-output pixel owner/contribution confidence; caller resolves native provenance",
        "physical_truth_claimed": False,
        "_extension_target_flat_indices": target_flat, "_extension_source_flat_indices": source_flat.astype(np.int32),
        "_extension_owner_ids": owner_ids}
    return result, output_masks, extension, provenance
