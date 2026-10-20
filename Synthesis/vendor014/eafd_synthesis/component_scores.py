"""Transfer only whole selected source components using their accepted score policy.

All geometry is measured in the original source frame and against its original
ROI.  These operational indices are not probabilities.  No multi-donor score
aggregation, resizing, image modification, or filesystem access happens here.
"""
from __future__ import annotations

import math
import copy
import hashlib
import sys
import threading
from collections import OrderedDict

import numpy as np
from scipy import ndimage

C_KEYS = ("area_ratio", "skeleton_length_over_sqrt_roi",
          "largest_connected_length_over_sqrt_roi", "branch_clusters_per_roi")
C_UNCERTAIN_FORMULA = "C_fixed_geometry_component_count_bonus_mean_component_confidence_v1"
STRUCTURE = np.ones((3, 3), np.uint8)
FROZEN_SCHEMA = "eafd.original_roi_area_disruption_score.v1"
NEGATIVE_SCHEMA = "eafd.new_negative_roi_area_disruption_score.v1"

# Process-local, bounded source geometry only. Source authority and score
# calculations are still checked by every caller. Neither cache key alone nor
# caller array identity is trusted: matching snapshots must also be byte-equal.
_COMPONENT_CACHE_MAX_BYTES = 128 * 1024 * 1024
_COMPONENT_CACHE = OrderedDict()
_COMPONENT_CACHE_BYTES = 0
_COMPONENT_CACHE_LOCK = threading.RLock()


def _snapshot_key(mask):
    contiguous = np.ascontiguousarray(mask)
    return (tuple(mask.shape), hashlib.sha256(memoryview(contiguous)).digest())


def _metadata_size(value):
    """Conservative retained Python-object bytes, including repeated values."""
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_metadata_size(k) + _metadata_size(v) for k, v in value.items())
    elif isinstance(value, (tuple, list)):
        size += sum(_metadata_size(v) for v in value)
    return size


def _clear_component_cache():
    global _COMPONENT_CACHE_BYTES
    with _COMPONENT_CACHE_LOCK:
        _COMPONENT_CACHE.clear()
        _COMPONENT_CACHE_BYTES = 0


def _component_cache_info():
    with _COMPONENT_CACHE_LOCK:
        return {"entries": len(_COMPONENT_CACHE), "accounted_bytes": _COMPONENT_CACHE_BYTES,
                "limit_bytes": _COMPONENT_CACHE_MAX_BYTES,
                "selections": sum(len(e["selections"]) for e in _COMPONENT_CACHE.values())}


def _evict_component_cache():
    global _COMPONENT_CACHE_BYTES
    while _COMPONENT_CACHE_BYTES > _COMPONENT_CACHE_MAX_BYTES and _COMPONENT_CACHE:
        _, old = _COMPONENT_CACHE.popitem(last=False)
        _COMPONENT_CACHE_BYTES -= old["bytes"]


def _number(value, name, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be a finite number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(name + " outside allowed range")
    return value


def _close(actual, expected, name):
    expected = _number(expected, name)
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(name + " mismatch against independently measured source")


def _boolean(value, shape, name):
    a = np.asarray(value)
    if a.dtype != np.bool_ or a.ndim != 2 or (shape is not None and a.shape != shape):
        raise ValueError(name + " must be an explicit native Boolean mask")
    return a


def component_selection(full_mask, selected_mask):
    """Verify a subset is a union of entire 8-connected source components."""
    global _COMPONENT_CACHE_BYTES
    full = _boolean(full_mask, None, "full_mask")
    selected = _boolean(selected_mask, full.shape, "selected_mask")
    if np.any(selected & ~full):
        raise ValueError("Selected support is outside the full source factor")
    with _COMPONENT_CACHE_LOCK:
        _evict_component_cache()
        key = _snapshot_key(full)
        entry = _COMPONENT_CACHE.get(key)
        if entry is not None and not np.array_equal(full, entry["full"]):
            # A digest collision must never become an authority shortcut.
            _COMPONENT_CACHE_BYTES -= entry["bytes"]
            del _COMPONENT_CACHE[key]
            entry = None
        if entry is None:
            labels, count = ndimage.label(full, structure=STRUCTURE)
            sizes = np.bincount(labels.ravel(), minlength=count + 1)
            snapshot = np.array(full, copy=True, order="C")
            for array in (snapshot, labels, sizes):
                array.flags.writeable = False
            entry = {"full": snapshot, "labels": labels, "count": int(count), "sizes": sizes,
                     "full_pixels": int(full.sum()), "selections": OrderedDict(),
                     "bytes": 4096 + sum(sys.getsizeof(a) for a in (snapshot, labels, sizes))}
            if entry["bytes"] <= _COMPONENT_CACHE_MAX_BYTES:
                _COMPONENT_CACHE[key] = entry
                _COMPONENT_CACHE_BYTES += entry["bytes"]
                _evict_component_cache()
        else:
            _COMPONENT_CACHE.move_to_end(key)
        labels, count, sizes = entry["labels"], entry["count"], entry["sizes"]
        selected_key = _snapshot_key(selected)
        prior = entry["selections"].get(selected_key)
        if prior is not None and np.array_equal(selected, prior["mask"]):
            entry["selections"].move_to_end(selected_key)
            # Return independent writable labels and fresh nested metadata,
            # preserving the original function's mutation/isolation semantics.
            return labels.copy(), copy.deepcopy(prior["metadata"])
        chosen = np.bincount(labels[selected], minlength=count + 1)
        ids = np.flatnonzero(chosen[1:]) + 1
        if np.any(chosen[ids] != sizes[ids]):
            raise ValueError("Selection slices a source connected component")
        metadata = _selection_metadata(full, selected, count, sizes, ids, entry["full_pixels"])
        if key in _COMPONENT_CACHE:
            if prior is not None:
                entry["bytes"] -= prior["bytes"]
                _COMPONENT_CACHE_BYTES -= prior["bytes"]
                del entry["selections"][selected_key]
            snapshot = np.array(selected, copy=True, order="C")
            snapshot.flags.writeable = False
            size = 4096 + sys.getsizeof(snapshot) + _metadata_size(metadata)
            # Bound selection variants as well as the shared full partition.
            while entry["selections"] and (len(entry["selections"]) >= 8 or
                                            entry["bytes"] + size > _COMPONENT_CACHE_MAX_BYTES):
                _, old = entry["selections"].popitem(last=False)
                entry["bytes"] -= old["bytes"]
                _COMPONENT_CACHE_BYTES -= old["bytes"]
            if entry["bytes"] + size <= _COMPONENT_CACHE_MAX_BYTES:
                entry["selections"][selected_key] = {"mask": snapshot,
                    "metadata": copy.deepcopy(metadata), "bytes": size}
                entry["bytes"] += size
                _COMPONENT_CACHE_BYTES += size
                _evict_component_cache()
        return labels.copy(), metadata


def _selection_metadata(full, selected, count, sizes, ids, full_pixels):
    return {
        "connectivity": 8,
        "component_order": "scipy.ndimage.label full native raster, row-major order",
        "full_component_ids": list(range(1, count + 1)),
        "selected_component_ids": ids.astype(int).tolist(),
        "full_component_count": int(count),
        "selected_component_count": int(len(ids)),
        "full_native_pixels": full_pixels,
        "selected_native_pixels": int(selected.sum()),
        "full_components": [{"component_id": i, "native_pixels": int(sizes[i])}
                            for i in range(1, count + 1)],
        "selected_components": [{"component_id": int(i), "native_pixels": int(sizes[i])}
                                for i in ids],
        "selected_is_full": bool(np.array_equal(full, selected)),
        "all_selected_components_preserved_whole": True,
    }


def _c_geometry(mask, roi_pixels, scales):
    # Exact source algorithm: crop native support, pad one zero pixel, Zhang
    # skeleton; count 8-connected skeletons and degree>=3 branch clusters.
    from skimage.morphology import skeletonize

    ys, xs = np.nonzero(mask)
    total = largest = branches = 0
    if len(xs):
        crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        sk = skeletonize(np.pad(crop, 1, mode="constant"), method="zhang")
        labels, count = ndimage.label(sk, structure=STRUCTURE)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        degree = ndimage.convolve(sk.astype(np.uint8), STRUCTURE, mode="constant", cval=0)
        degree -= sk.astype(np.uint8)
        _, branches = ndimage.label(sk & (degree >= 3), structure=STRUCTURE)
        total = int(sk.sum())
        largest = int(sizes.max()) if len(sizes) else 0
    raw = {"area_ratio": int(mask.sum()) / roi_pixels,
           "skeleton_length_over_sqrt_roi": total / math.sqrt(roi_pixels),
           "largest_connected_length_over_sqrt_roi": largest / math.sqrt(roi_pixels),
           "branch_clusters_per_roi": int(branches) / roi_pixels}
    if set(scales) != set(C_KEYS):
        raise ValueError("Exact four fixed C reference scales required")
    q95 = {k: _number(scales[k]["q95"], "C q95 " + k) for k in C_KEYS}
    if min(q95.values()) <= 0:
        raise ValueError("Positive C q95 reference scales required")
    ratios = {k: raw[k] / q95[k] for k in C_KEYS}
    clipped = {k: min(ratios[k], 1.0) for k in C_KEYS}
    geometry = math.fsum(clipped.values()) / 4
    return geometry, {"raw_features": raw, "q95": q95,
                      "unclipped_normalized_features": ratios,
                      "clipped_normalized_features": clipped,
                      "geometry_score": geometry,
                      "skeleton": {"skeleton_length_pixel_count": total,
                                   "largest_component_skeleton_length_pixel_count": largest,
                                   "branchpoint_degree_ge3_connected_cluster_count": int(branches),
                                   "backend": "skimage.morphology.skeletonize(method=zhang)",
                                   "connectivity": 8, "crop_zero_padding_pixels": 1}}


def _confidence_policy(source, factor):
    if source["schema"] == FROZEN_SCHEMA:
        return 1.0, "No uncertainty multiplier in the accepted source formula"
    adjustment = source.get("uncertainty_adjustment", {})
    if adjustment.get("formula") != "final_factor_score = geometry_score * visual_evidence_confidence":
        raise ValueError("Unsupported negative source confidence policy")
    confidence = _number(adjustment["confidence_by_factor"][factor], "Source confidence", 1)
    if factor != "C":
        _close(confidence, source["factor_authority"][factor]["confidence"], "Authority confidence")
    return confidence, "Accepted source visual evidence confidence; not calibrated probability"


def selected_component_score(row, roi, factor, full_mask, selected_mask, *, scoring_contract=None):
    """Return source-policy score for a union of selected whole native components.

    ``scoring_contract`` is the already raw-pin-verified JSON referenced by the
    source row. Required for unchanged Frozen C; unresolved C stores its own
    fixed normalization. The caller remains responsible for raw source binding.
    Full support is independently measured before returning the exact published
    score; unsupported source policies or inconsistent metadata raise ValueError.
    """
    if factor not in ("C", "F", "G", "D"):
        raise ValueError("Unsupported factor")
    roi = _boolean(roi, None, "ROI")
    if not roi.any():
        raise ValueError("Nonempty source ROI required")
    full = _boolean(full_mask, roi.shape, "full_mask")
    selected = _boolean(selected_mask, roi.shape, "selected_mask")
    if np.any(full & ~roi):
        raise ValueError("Source factor outside source ROI")
    _, selection = component_selection(full, selected)
    source = row["source_metadata"]
    if source.get("schema") not in (FROZEN_SCHEMA, NEGATIVE_SCHEMA):
        raise ValueError("Unsupported source scoring schema")
    expected_collection = "Frozen" if source["schema"] == FROZEN_SCHEMA else "negative"
    if row.get("collection") != expected_collection:
        raise ValueError("Source collection does not match scoring schema")
    if list(roi.shape) != row["native_shape_hw"]:
        raise ValueError("Source native frame mismatch")
    roi_pixels = int(roi.sum())
    if row["mask_counts"]["ROI"] != roi_pixels:
        raise ValueError("Source ROI pixel count mismatch")
    original = _number(row["primary_scores"]["factor_scores"][factor], "Original source score", 1)
    _close(original, row["factor_score_evidence"][factor]["score"], "Factor evidence score")
    _close(original, source["primary_scores"]["factor_scores"][factor], "Source metadata score")
    resolved = source.get("uncertainty_resolution", {}).get("resolved_factors", {}).get(factor)
    expected_pixels = resolved["evidence_pixels"] if resolved else row["mask_counts"][factor]
    if selection["full_native_pixels"] != expected_pixels:
        raise ValueError("Full source evidence pixel count mismatch")
    if resolved:
        _close(original, resolved["score"], "Resolved source score")
    if original == 0 and full.any():
        raise ValueError("Nonempty source support with zero accepted source score")
    if original > 0 and not full.any():
        raise ValueError("Positive accepted source score without source support")

    full_ids, selected_ids = selection["full_component_ids"], selection["selected_component_ids"]
    confidence_by_id = None
    if factor == "C" and resolved:
        if resolved.get("score_formula_id") != C_UNCERTAIN_FORMULA:
            raise ValueError("Unsupported resolved C formula")
        if resolved.get("evidence_kind") not in (
                "NEW_SOURCE_REVIEWED_C_PATH_CANDIDATE",
                "SOURCE_REVIEWED_NO_C_PATH_DELINEATED_OPERATIONAL_ZERO"):
            raise ValueError("Unsupported resolved C evidence policy")
        scales = resolved["normalization"]["reference_scales"]
        evidence = resolved["component_confidence_measurements"]
        if evidence.get("connectivity") != 8 or evidence.get("count") != len(full_ids):
            raise ValueError("C component confidence count/connectivity mismatch")
        if resolved["C_component_count"] != len(full_ids):
            raise ValueError("C declared component count mismatch")
        entries = evidence["components"]
        confidence_by_id = {}
        sizes = {v["component_id"]: v["native_pixels"] for v in selection["full_components"]}
        for entry in entries:
            cid = entry["component_id"]
            if cid not in sizes or cid in confidence_by_id or entry["native_pixels"] != sizes[cid]:
                raise ValueError("C source component identity/size mismatch")
            confidence_by_id[cid] = _number(entry["confidence"], "C component confidence", 1)
            paths = entry.get("contributing_path_confidences")
            if not paths:
                raise ValueError("C component confidence lacks contributing path evidence")
            _close(confidence_by_id[cid], min(_number(x, "Path confidence", 1) for x in paths),
                   "C component minimum-path confidence")
        if set(confidence_by_id) != set(full_ids):
            raise ValueError("Missing C source component confidence")
        mean = math.fsum(confidence_by_id.values()) / len(full_ids) if full_ids else 0.0
        _close(mean, evidence["mean_component_confidence"], "C mean confidence")
        _close(mean, resolved["confidence"], "C resolved confidence")
        formula_id = C_UNCERTAIN_FORMULA
        formula = "(g + g*(1-g)*(1-1/N))*mean(selected source component confidences); N=0 gives0"
    elif factor == "C" and expected_collection == "Frozen":
        if scoring_contract is None or scoring_contract.get("schema") != "eafd.roi_area_disruption_score_contract.v1":
            raise ValueError("Verified unchanged C scoring contract required")
        if scoring_contract.get("C", {}).get("definition") != "Existing four q95-clipped native features mean":
            raise ValueError("Unsupported unchanged C policy")
        scales = scoring_contract["C"]["reference_scales"]
        formula_id = "C_fixed_four_q95_clipped_native_feature_mean_v1"
        formula = "mean(min(each selected native feature/fixed q95,1)); no count/confidence addition"
    elif factor == "C":
        if source["factor_authority"]["C"].get("user_image_level_presence") is not False or full.any() or original != 0:
            raise ValueError("Negative C requires explicit accepted absence and empty support")
        formula_id, formula = "C_user_confirmed_absence_v1", "0"
    elif resolved:
        if factor != "G" or resolved.get("evidence_kind") != "CURRENT_G_HOLD_UNCERTAIN_LOCATION_AREA":
            raise ValueError("Unsupported resolved factor policy")
        if resolved.get("normalization", {}).get("q95_used") is not False:
            raise ValueError("Unsupported G normalization")
        confidence = _number(resolved["confidence"], "Resolved G confidence", 1)
        formula_id, formula = "G_ROI_area_source_uncertainty_v1", "selected_native_pixels/source_ROI_pixels*source_confidence"
    else:
        confidence, _ = _confidence_policy(source, factor)
        formula_id = "F_ROI_area_connected_count_source_confidence_v1" if factor == "F" else factor + "_ROI_area_source_confidence_v1"
        formula = "(A + A*(1-A)*(1-1/N))*source_confidence; N=0 gives0" if factor == "F" else "selected_native_pixels/source_ROI_pixels*source_confidence"
        if factor == "F":
            disruption = source["F_disruption_regions"]
            if disruption["connectivity"] != 8 or disruption["count"] != len(full_ids):
                raise ValueError("Source F connected component count mismatch")

    def measure(mask, ids):
        n = len(ids)
        area = int(mask.sum()) / roi_pixels
        if factor == "C" and expected_collection == "negative":
            return 0.0, {"geometry_score": 0.0, "confidence": 1.0, "user_confirmed_absence": True}
        if factor == "C":
            g, details = _c_geometry(mask, roi_pixels, scales)
            if confidence_by_id is None:
                return g, dict(details, count_bonus_applied=False, confidence_multiplier_applied=False)
            mean = math.fsum(confidence_by_id[i] for i in ids) / n if n else 0.0
            bonus = g * (1 - g) * (1 - 1 / n) if n else 0.0
            adjusted = g + bonus if n else 0.0
            return adjusted * mean, dict(details, component_count=n, count_bonus=bonus,
                count_adjusted_geometry_score=adjusted, mean_component_confidence=mean,
                component_confidences=[{"component_id": i, "confidence": confidence_by_id[i]} for i in ids],
                confidence_is_calibrated_probability=False)
        bonus = area * (1 - area) * (1 - 1 / n) if factor == "F" and n else 0.0
        g = area + bonus
        return g * confidence, {"raw_features": {"area_ratio": area}, "component_count": n,
                               "count_bonus": bonus, "geometry_score": g,
                               "confidence": confidence, "q95_used": False,
                               "confidence_is_calibrated_probability": False}

    full_measured, full_details = measure(full, full_ids)
    _close(full_measured, original, "Full accepted score formula")
    selected_measured, selected_details = ((full_measured, full_details) if selection["selected_is_full"]
                                          else measure(selected, selected_ids))
    # Return the accepted float itself for full support, after independent check.
    score = original if selection["selected_is_full"] else selected_measured
    return {"schema": "eafd.source_component_score_transfer.v1", "factor": factor,
            "source_id": row["id"], "source_collection": row["collection"],
            "original_source_score": original, "selected_source_score": score,
            "full_independently_measured_score": full_measured,
            "source_score_recomputed": full_measured,
            "selected_independently_measured_score": selected_measured,
            "original_full_formula_verified": True, "source_ROI_pixels": roi_pixels,
            **selection, "formula_id": formula_id, "formula": formula,
            "full_measurement": full_details, "selected_measurement": selected_details,
            "source_evidence_layer": row["factor_score_evidence"][factor]["layer_type"],
            "source_scoring_contract_ref": source.get("scoring_contract_ref"),
            "source_mask_ref": row["factor_score_evidence"][factor]["mask_ref"],
            "partial_score_method": "source_formula_remeasured_on_whole_selected_components",
            "area_fraction_score_approximation_used": False,
            "score_measured_before_placement": True, "physical_GT_or_probability": False}
