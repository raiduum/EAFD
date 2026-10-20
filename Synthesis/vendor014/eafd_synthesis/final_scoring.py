"""Final-mask positive score policy; importing this module runs no synthesis.

This module does not modify source scores or metadata or handle negative images.
Every confidence is explicit source evidence supplied by the caller, not an
estimated probability. Raw source references must be verified by the loader.
"""
from __future__ import annotations

import math
import json
from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from .catalog import FACTORS, WEIGHTS, score_vector
from .component_scores import STRUCTURE, _boolean, _c_geometry

POLICY = "final_visible_mask_source_confidence_v1"


def _confidence(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(name + " must be an explicit finite confidence")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(name + " must be within [0,1]")
    return value


def _source_ref(ref, name):
    """Keep enriched component provenance, requiring an embedded raw pin.

    The caller verifies these raw pins. This function only validates their
    explicit shape and JSON safety, and does not pretend to read source files.
    """
    if not isinstance(ref, Mapping) or not ref:
        raise ValueError(name + " needs an explicit source raw reference")
    try:
        copied = json.loads(json.dumps(dict(ref), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(name + " source evidence must be JSON data without arrays or nonfinite values") from exc

    def raw_pins(value):
        if isinstance(value, dict):
            if {"path", "sha256", "bytes"} <= set(value):
                path, sha, size = value["path"], value["sha256"], value["bytes"]
                if (not isinstance(path, str) or not path or not isinstance(sha, str) or len(sha) != 64
                        or any(c not in "0123456789abcdef" for c in sha)
                        or isinstance(size, bool) or not isinstance(size, int) or size < 0):
                    raise ValueError(name + " needs valid source sha256 and byte count")
                return 1
            return sum(raw_pins(v) for v in value.values())
        if isinstance(value, list):
            return sum(raw_pins(v) for v in value)
        return 0

    if raw_pins(copied) == 0:
        raise ValueError(name + " needs an explicit source raw reference")
    return copied


def _component_measurements(mask):
    labels, count = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    slices = ndimage.find_objects(labels)
    components = []
    for cid, bounds in enumerate(slices, 1):
        y, x = bounds
        components.append({"component_id": cid, "visible_pixels": int(sizes[cid]),
                           "bbox_xyxy": [x.start, y.start, x.stop, y.stop]})
    return labels, int(count), components


def _c_confidences(entries, components):
    if not isinstance(entries, Mapping):
        raise ValueError("C_component_confidences must explicitly map final component IDs to source evidence")
    normalized = {}
    for key, entry in entries.items():
        if isinstance(key, bool) or not (isinstance(key, (int, np.integer)) or
                isinstance(key, str) and key.isdigit() and str(int(key)) == key):
            raise ValueError("C confidence keys must be final positive component IDs")
        cid = int(key)
        if cid <= 0 or cid in normalized or not isinstance(entry, Mapping):
            raise ValueError("Duplicate or invalid final C component confidence")
        if "final_component_id" in entry and entry["final_component_id"] != cid:
            raise ValueError("C final component key and declared ID disagree")
        if "confidence" not in entry:
            raise ValueError("Each final C component needs explicit confidence; no default is allowed")
        confidence = _confidence(entry["confidence"], "C component confidence")
        refs = entry.get("source_refs")
        if not isinstance(refs, (list, tuple)) or not refs:
            raise ValueError("Each final C component needs source_refs")
        normalized[cid] = {"confidence": confidence,
                           "source_refs": [_source_ref(r, "C component") for r in refs]}
    if set(normalized) != {r["component_id"] for r in components}:
        raise ValueError("C confidences must cover exactly the actual final 8-connected components")
    return [dict(row, **normalized[row["component_id"]]) for row in components]


def _confidence_map(factor, mask, entry):
    if not isinstance(entry, Mapping) or "values" not in entry or "regions" not in entry:
        raise ValueError(factor + " requires explicit confidence values and source regions")
    values = np.asarray(entry["values"])
    if values.shape != mask.shape or not np.issubdtype(values.dtype, np.floating):
        raise ValueError(factor + " confidence values must be floating HW matching the output mask")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(factor + " confidence values outside [0,1]")
    if (values[~mask] != 0).any():
        raise ValueError(factor + " confidence map must be zero outside its final mask")
    regions = entry["regions"]
    if not isinstance(regions, (list, tuple)):
        raise ValueError(factor + " source regions must be an explicit list")
    covered = np.zeros(mask.shape, bool)
    seen = set()
    metadata = []
    for region in regions:
        if not isinstance(region, Mapping) or not isinstance(region.get("id"), str) or not region["id"]:
            raise ValueError(factor + " source region needs a unique ID")
        if region["id"] in seen:
            raise ValueError(factor + " source region IDs repeat")
        seen.add(region["id"])
        support = _boolean(region.get("mask"), mask.shape, factor + " source region mask")
        if not support.any() or (support & ~mask).any():
            raise ValueError(factor + " source region must be nonempty and inside its final mask")
        if (support & covered).any():
            raise ValueError(factor + " same-factor source regions must not overlap")
        if "confidence" not in region:
            raise ValueError(factor + " source region lacks explicit confidence")
        confidence = _confidence(region["confidence"], factor + " source region confidence")
        if factor == "F" and confidence != 1:
            raise ValueError("This F formula requires explicit source confidence 1")
        if not np.allclose(values[support], confidence, rtol=0, atol=1e-7):
            raise ValueError(factor + " map values disagree with the explicit source region confidence")
        covered |= support
        count = int(support.sum())
        metadata.append({"id": region["id"], "visible_pixels": count, "confidence": confidence,
                         "confidence_weighted_pixels": count * confidence,
                         "source_ref": _source_ref(region.get("source_ref"), factor + " source region")})
    if not np.array_equal(covered, mask):
        raise ValueError(factor + " source regions must cover the final factor mask exactly")
    if factor == "F" and mask.any() and not (values[mask] == 1).all():
        raise ValueError("This F formula requires confidence 1 at every final F pixel")
    weighted_pixels = math.fsum(row["confidence_weighted_pixels"] for row in metadata)
    return weighted_pixels, metadata


def final_mask_scores(masks, roi, C_component_confidences, factor_confidence_maps, scoring_contract):
    """Calculate positive scores from final output masks and actual ROI.

    C evidence is ``{final_component_id: {confidence, source_refs: [raw_ref]}}``.
    IDs are row-major scipy 8-connected labels of the final C mask, not donor
    IDs. Each F/G/D confidence entry has ``values`` (HW float) and ``regions``
    (list of ``{id, mask: HW bool, confidence, source_ref: raw_ref}``). Regions
    exactly partition that factor's output mask; they may span multiple final
    components. Confidence values are never inferred from missing evidence.
    """
    roi = _boolean(roi, None, "Final ROI")
    if not roi.any():
        raise ValueError("Nonempty final ROI required")
    if not isinstance(masks, Mapping) or set(masks) != set(FACTORS):
        raise ValueError("Exactly C/F/G/D final masks required")
    if not isinstance(factor_confidence_maps, Mapping) or set(factor_confidence_maps) != {"F", "G", "D"}:
        raise ValueError("Explicit F/G/D confidence maps required; C uses component evidence")
    if not isinstance(scoring_contract, Mapping) or scoring_contract.get("schema") != "eafd.roi_area_disruption_score_contract.v1":
        raise ValueError("Verified fixed source scoring contract required")
    scales = scoring_contract.get("C", {}).get("reference_scales")
    if not isinstance(scales, Mapping):
        raise ValueError("Fixed four-feature C reference scales required")
    roi_pixels = int(roi.sum())
    normalized_masks = {}
    records = {}
    for factor in FACTORS:
        mask = _boolean(masks[factor], roi.shape, factor + " final mask")
        if (mask & ~roi).any():
            raise ValueError(factor + " final mask extends outside the final ROI")
        normalized_masks[factor] = mask
        _, count, components = _component_measurements(mask)
        records[factor] = {"visible_pixels": int(mask.sum()), "ROI_pixels": roi_pixels,
                           "area_ratio": int(mask.sum()) / roi_pixels,
                           "component_count": count, "connectivity": 8,
                           "components": components,
                           "component_order": "scipy.ndimage.label final output raster, row-major order"}
    c = records["C"]
    c["component_confidences"] = _c_confidences(C_component_confidences, c["components"])
    geometry, details = _c_geometry(normalized_masks["C"], roi_pixels, scales)
    n = c["component_count"]
    mean = math.fsum(r["confidence"] for r in c["component_confidences"]) / n if n else 0.0
    bonus = geometry * (1 - geometry) * (1 - 1 / n) if n else 0.0
    c.update(details, count_bonus=bonus, count_adjusted_geometry_score=geometry + bonus,
             mean_component_confidence=mean, score=(geometry + bonus) * mean,
             formula="(g + g*(1-g)*(1-1/N))*mean(final_component_confidence); N=0 gives0")
    for factor in ("F", "G", "D"):
        record = records[factor]
        weighted_pixels, region_metadata = _confidence_map(factor, normalized_masks[factor], factor_confidence_maps[factor])
        area, count = record["area_ratio"], record["component_count"]
        bonus = area * (1 - area) * (1 - 1 / count) if factor == "F" and count else 0.0
        score = area + bonus if factor == "F" else weighted_pixels / roi_pixels
        record.update(count_bonus=bonus, geometry_score=area + bonus,
                      confidence_weighted_pixels=weighted_pixels,
                      mean_pixel_confidence=weighted_pixels / record["visible_pixels"] if record["visible_pixels"] else None,
                      source_confidence_regions=region_metadata, score=score, q95_used=False,
                      formula="A + A*(1-A)*(1-1/N); N=0 gives0; explicit F confidence1" if factor == "F" else
                              "sum(final_visible_source_region_pixels*source_confidence)/final_ROI_pixels")
    scores = {**score_vector({factor: records[factor]["score"] for factor in FACTORS}),
              "label_policy": "final_visible_mask_score_recalculation", "aggregation_policy": POLICY}
    evidence = {"schema": "eafd.final_mask_scores.v1", "policy": POLICY,
            "factor_measurements": records,
            "ROI_pixels": roi_pixels, "frame_shape_hw": list(roi.shape),
            "fixed_weights": dict(WEIGHTS), "fixed_weight_maximum": math.fsum(WEIGHTS.values()),
            "weights_softmax_applied": False, "final_geometry_remeasured": True,
            "source_scores_modified": False, "source_confidences_explicit": True,
            "source_raw_refs_require_verified_loader": True,
            "confidence_is_calibrated_probability": False, "physical_GT_or_probability": False}
    return {"scores": scores, "evidence": evidence}
