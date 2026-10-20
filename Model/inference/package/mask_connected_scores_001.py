"""Pure CPU inference scores tied to the exact visible independent CFGD masks.

This adapter preserves the production final-mask geometry and fixed weights.
Manual source confidence and neural sigmoid output have different meanings.
Absent explicit operational weights, unit weights are declared, never called
certainty. Optional segmentation probabilities are diagnostics only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

FACTORS = ("C", "F", "G", "D")
STRUCTURE = np.ones((3, 3), np.uint8)
WEIGHTS = dict(zip(FACTORS, (5.3907350237794, 2.3103150101911716,
                           2.3103150101911716, 0.7701050033970571)))
FIXED_MAXIMUM = math.fsum(WEIGHTS.values())
C_Q95 = {"area_ratio": 0.0008035082935120035,
         "skeleton_length_over_sqrt_roi": 0.27473168350255006,
         "largest_connected_length_over_sqrt_roi": 0.10135948183533569,
         "branch_clusters_per_roi": 5.231899589383081e-06}
SOURCE_CONTRACT = {"path": "Synthesis_Data/contracts/source/577933c0ed7e_scoring_contract_001.json",
                   "sha256": "47c502bcba4f561050af82c857d11188f5f90de2b551ec1301c9c9facf51c199",
                   "bytes": 7203}
SCORING_POLICY = "predicted_visible_mask_geometry_unit_operational_weights_v1"


def _mask(value, shape, name):
    a = np.asarray(value)
    if a.dtype != np.bool_ or a.ndim != 2 or (shape is not None and a.shape != shape):
        raise ValueError(name + " must be a Boolean HW mask")
    return a


def _weight(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(name + " must be a finite operational weight")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(name + " outside [0,1]")
    return value


def _c_geometry(mask, roi_pixels):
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
    ratios = {k: raw[k] / C_Q95[k] for k in C_Q95}
    clipped = {k: min(ratios[k], 1.0) for k in C_Q95}
    geometry = math.fsum(clipped.values()) / 4
    return geometry, {"raw_features": raw, "q95": dict(C_Q95),
                      "unclipped_normalized_features": ratios,
                      "clipped_normalized_features": clipped,
                      "geometry_score": geometry,
                      "skeleton": {"skeleton_length_pixel_count": total,
                                   "largest_component_skeleton_length_pixel_count": largest,
                                   "branchpoint_degree_ge3_connected_cluster_count": int(branches),
                                   "backend": "skimage.morphology.skeletonize(method=zhang)",
                                   "connectivity": 8, "crop_zero_padding_pixels": 1}}


def score_from_masks(masks, roi, *, C_component_confidences=None,
                     G_confidence_map=None, D_confidence_map=None,
                     segmentation_probabilities=None):
    """Return scores and geometry, never images or a direct score-head output.

    Masks are an exact four-factor dict or a Boolean array with shape 4HW.
    Each outside-ROI prediction must be gated by the caller before this call.
    Optional C weights must cover all row-major 8-connected component IDs.
    Optional G/D maps are explicit operational weights, zero outside the mask.
    Neural segmentation probabilities are recorded only as diagnostics.
    """
    roi = _mask(roi, None, "ROI")
    if not roi.any():
        raise ValueError("Nonempty ROI required")
    if not isinstance(masks, Mapping):
        masks = np.asarray(masks)
        if masks.shape != (4, *roi.shape) or masks.dtype != np.bool_:
            raise ValueError("Masks must be four Boolean factor planes")
        masks = dict(zip(FACTORS, masks))
    if set(masks) != set(FACTORS):
        raise ValueError("Exactly C/F/G/D masks required")
    masks = {f: _mask(masks[f], roi.shape, f) for f in FACTORS}
    if any((m & ~roi).any() for m in masks.values()):
        raise ValueError("Factor mask extends outside ROI")
    probabilities = None
    if segmentation_probabilities is not None:
        probabilities = np.asarray(segmentation_probabilities)
        if (probabilities.shape != (4, *roi.shape) or probabilities.dtype.kind != "f"
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()):
            raise ValueError("Segmentation probabilities must be finite 4HW floats in [0,1]")
    roi_pixels = int(roi.sum())
    records, labels_by_factor = {}, {}
    for fi, factor in enumerate(FACTORS):
        mask = masks[factor]
        labels, count = ndimage.label(mask, structure=STRUCTURE)
        labels_by_factor[factor] = labels
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        components = []
        for cid, bounds in enumerate(ndimage.find_objects(labels), 1):
            y, x = bounds
            row = {"component_id": cid, "visible_pixels": int(sizes[cid]),
                   "bbox_xyxy": [x.start, y.start, x.stop, y.stop]}
            if probabilities is not None:
                values = probabilities[fi, y, x][labels[y, x] == cid]
                row["segmentation_probability_diagnostic"] = {
                    "mean": float(values.mean(dtype=np.float64)),
                    "min": float(values.min()), "max": float(values.max()),
                    "used_as_score_multiplier": False,
                    "calibrated_physical_confidence": False}
            components.append(row)
        records[factor] = {"visible_pixels": int(mask.sum()), "ROI_pixels": roi_pixels,
                           "area_ratio": int(mask.sum()) / roi_pixels,
                           "component_count": int(count), "connectivity": 8,
                           "components": components,
                           "component_size_filter": None,
                           "component_order": "scipy.ndimage.label final output raster, row-major order"}
    c = records["C"]
    count = c["component_count"]
    expected_ids = set(range(1, count + 1))
    if C_component_confidences is None:
        component_weights = {cid: 1.0 for cid in expected_ids}
        c_basis = "unit operational weights; no manual uncertainty evidence available for new prediction"
    else:
        if not isinstance(C_component_confidences, Mapping):
            raise ValueError("C component confidences must map exact component IDs")
        component_weights = {}
        for cid, weight in C_component_confidences.items():
            if isinstance(cid, bool) or not isinstance(cid, (int, np.integer)) or int(cid) <= 0:
                raise ValueError("C component IDs must be positive integers")
            component_weights[int(cid)] = _weight(weight, "C component confidence")
        if set(component_weights) != expected_ids:
            raise ValueError("C component confidence coverage differs from actual final components")
        c_basis = "explicit caller operational component weights"
    geometry, details = _c_geometry(masks["C"], roi_pixels)
    mean = math.fsum(component_weights.values()) / count if count else 0.0
    bonus = geometry * (1 - geometry) * (1 - 1 / count) if count else 0.0
    c.update(details, count_bonus=bonus, count_adjusted_geometry_score=geometry + bonus,
             mean_component_confidence=mean,
             component_confidences=[{"component_id": cid, "confidence": component_weights[cid]}
                                    for cid in sorted(component_weights)],
             confidence_basis=c_basis, score=(geometry + bonus) * mean,
             formula="(g + g*(1-g)*(1-1/N))*mean(component_operational_weight); N=0 gives0")
    for factor, weights in (("F", None), ("G", G_confidence_map), ("D", D_confidence_map)):
        r, mask = records[factor], masks[factor]
        area, count = r["area_ratio"], r["component_count"]
        bonus = area * (1 - area) * (1 - 1 / count) if factor == "F" and count else 0.0
        if weights is None:
            weighted_pixels = float(r["visible_pixels"])
            basis = "unit operational weights; no manual uncertainty evidence available for new prediction"
        else:
            weights = np.asarray(weights)
            if (weights.shape != roi.shape or weights.dtype.kind != "f"
                    or not np.isfinite(weights).all() or (weights < 0).any()
                    or (weights > 1).any() or (weights[~mask] != 0).any()):
                raise ValueError(factor + " operational weights must be finite HW floats, zero outside mask")
            weighted_pixels = math.fsum(float(v) for v in weights[mask])
            basis = "explicit caller operational pixel weights"
        score = area + bonus if factor == "F" else weighted_pixels / roi_pixels
        r.update(count_bonus=bonus, geometry_score=area + bonus,
                 confidence_weighted_pixels=weighted_pixels,
                 mean_pixel_confidence=weighted_pixels / r["visible_pixels"] if r["visible_pixels"] else None,
                 confidence_basis=basis, score=score, q95_used=False,
                 formula="A + A*(1-A)*(1-1/N); N=0 gives0" if factor == "F" else
                         "sum(final_visible_pixels*operational_weight)/final_ROI_pixels")
    factors = {f: records[f]["score"] for f in FACTORS}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in factors.values()):
        raise ValueError("Computed factor score outside [0,1]")
    contributions = {f: WEIGHTS[f] * factors[f] for f in FACTORS}
    weighted = math.fsum(contributions.values())
    policy = SCORING_POLICY if all(v is None for v in (C_component_confidences, G_confidence_map, D_confidence_map)) else "predicted_visible_mask_geometry_explicit_operational_weights_v1"
    return {"schema": "eafd.mask_connected_inference_score.v1", "factor_scores": factors,
            "weighted_sum": weighted,
            "weighted_sum_normalized_by_fixed_maximum": weighted / FIXED_MAXIMUM,
            "normalized_weighted_sum": weighted / FIXED_MAXIMUM,
            "weighted_factor_contributions": contributions,
            "fixed_weights": dict(WEIGHTS), "fixed_weight_maximum": FIXED_MAXIMUM,
            "ROI_pixels": roi_pixels, "mask_statistics": records,
            "score_source": "final_predicted_factor_masks_and_final_ROI",
            "score_policy": policy, "score_method": "mask_geometry_unit_support_v1" if policy == SCORING_POLICY else "mask_geometry_explicit_operational_weights_v1",
            "confidence_source": "not_manual;unit_support_weight_not_probability" if policy == SCORING_POLICY else "explicit_caller_operational_weights_not_calibrated_probability",
            "geometry_scores": {f: records[f]["count_adjusted_geometry_score"] if f == "C" else records[f]["geometry_score"] for f in FACTORS},
            "component_counts": {f: records[f]["component_count"] for f in FACTORS},
            "geometry_source_contract": dict(SOURCE_CONTRACT),
            "neural_direct_score_heads_used": False,
            "segmentation_probability_used_as_uncertainty_multiplier": False,
            "category_or_filename_used_in_scoring": False,
            "physical_GT_or_calibrated_confidence_claimed": False,
            "empty_mask_gives_exact_zero": all(factors[f] == 0 for f in FACTORS if not masks[f].any())}


def score_from_confidence(confidence, roi):
    """Threshold after native confidence restoration, as existing mask export."""
    a = np.asarray(confidence)
    roi = _mask(roi, None, "ROI")
    if (a.shape != (4, *roi.shape) or a.dtype.kind != "f" or not np.isfinite(a).all()
            or (a < 0).any() or (a > 1).any()):
        raise ValueError("Confidence must be finite 4HW floats in [0,1]")
    return score_from_masks((a >= .5) & roi[None], roi, segmentation_probabilities=a)


def score_from_logits(logits, roi):
    """Only for already native-resolution logits; never silently resize."""
    from scipy.special import expit
    a = np.asarray(logits)
    roi = _mask(roi, None, "ROI")
    if a.shape != (4, *roi.shape) or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("Logits must be finite native 4HW floats")
    # Preserve the sign test in logit space. Tiny negative float32 logits can
    # round to sigmoid0.5, although their actual membership is below threshold.
    return score_from_masks((a >= 0) & roi[None], roi,
                            segmentation_probabilities=expit(a))
