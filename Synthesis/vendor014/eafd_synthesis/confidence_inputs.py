"""Bind final visible factor confidences to whole original source components.

No learned or calibrated confidence is invented. Legacy confirmed C had no
uncertainty multiplier; its operational weight is explicitly one. If separate
source C components meet in the final mask, the merged component conservatively
inherits their minimum confidence. The final scorer computes the image mean.
"""
from __future__ import annotations

import math
import hashlib
from collections.abc import Mapping

import numpy as np
from PIL import Image
from scipy import ndimage

from .component_scores import C_UNCERTAIN_FORMULA, FROZEN_SCHEMA, component_selection

FACTORS = ("C", "F", "G", "D")
STRUCTURE = np.ones((3, 3), np.uint8)


def _mask(value, shape, name):
    a = np.asarray(value)
    if a.dtype != np.bool_ or a.ndim != 2 or (shape is not None and a.shape != shape):
        raise ValueError(name + " must be an explicit Boolean mask in the required frame")
    return a


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(name + " must be integer")
    return int(value)


def _confidence(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be a numerical confidence")
    out = float(value)
    if not math.isfinite(out) or not 0 <= out <= 1:
        raise ValueError(name + " outside confidence range")
    return out


def transform_native_component(native_mask, placement, output_shape):
    """Reconstruct actual Pillow NN resize, quarter turn, flip and translation.

    Empty context outside the output canvas may be dropped. A factor component
    may never be clipped by the original crop or the output canvas.
    """
    full = _mask(native_mask, None, "native component")
    transform = placement["transform"]
    if transform.get("native_shape_hw") != list(full.shape):
        raise ValueError("Native component frame differs from placement")
    box = transform["original_bbox_xyxy"]
    if len(box) != 4:
        raise ValueError("Invalid source crop bbox")
    x0, y0, x1, y1 = [_integer(v, "source bbox coordinate") for v in box]
    if not (0 <= x0 < x1 <= full.shape[1] and 0 <= y0 < y1 <= full.shape[0]):
        raise ValueError("Source bbox outside native image")
    crop = full[y0:y1, x0:x1]
    if int(crop.sum()) != int(full.sum()):
        raise ValueError("Source crop slices a selected source component")
    if transform.get("source_crop_shape_hw") != list(crop.shape):
        raise ValueError("Source crop shape mismatch")
    if transform.get("rasterization") is not None:
        spec = transform["rasterization"]
        if not isinstance(spec, dict) or spec.get("schema") != "eafd.D_similarity_Pillow_affine.v1":
            raise ValueError("Unsupported fine D rasterization")
        shape = spec.get("output_shape_hw")
        coeff = spec.get("pillow_inverse_affine_coefficients")
        scale = placement.get("scale")
        if (not isinstance(shape, list) or len(shape) != 2 or any(_integer(v,"fine dimension") <= 0 or v > 8192 for v in shape)
                or spec.get("source_crop_shape_hw") != list(crop.shape)
                or transform.get("transformed_crop_shape_hw") != shape
                or not isinstance(coeff, list) or len(coeff) != 6 or not all(math.isfinite(float(v)) for v in coeff)
                or isinstance(scale,bool) or not isinstance(scale,(int,float)) or not 0 < scale <= 1.1
                or spec.get("uniform_scale") != scale):
            raise ValueError("Invalid fine D rasterization dimensions or coefficients")
        raster = np.asarray(Image.fromarray(crop.astype(np.int32)).transform((shape[1],shape[0]),
            Image.Transform.AFFINE, tuple(coeff), resample=Image.Resampling.NEAREST,fillcolor=0),dtype=np.int32)>0
        ox, oy = [_integer(v,"fine output origin") for v in transform["origin_xy"]]
        y,x=np.nonzero(raster);x,y=x+ox,y+oy
        if full.any() and not len(x):
            raise ValueError("Fine D transform removed the complete source component")
        if len(x) and (x.min()<0 or y.min()<0 or x.max()>=output_shape[1] or y.max()>=output_shape[0]):
            raise ValueError("Fine D transform clips a selected source component")
        result=np.zeros(output_shape,bool);result[y,x]=True
        return result
    scale = placement.get("scale")
    if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("Invalid recorded placement scale")
    h, w = crop.shape
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    expected_xy = (nw / w, nh / h)
    actual_xy = placement.get("scale_xy")
    if not isinstance(actual_xy, (list, tuple)) or len(actual_xy) != 2 or any(
            not math.isclose(float(a), b, abs_tol=1e-12, rel_tol=1e-12)
            for a, b in zip(actual_xy, expected_xy)):
        raise ValueError("Placement integer resize scale mismatch")
    raster = crop.copy() if scale == 1 else np.asarray(
        Image.fromarray(crop).resize((nw, nh), Image.Resampling.NEAREST), dtype=bool)
    degrees = _integer(transform["rotation_degrees_ccw"], "rotation")
    if degrees not in (0, 90, 180, 270):
        raise ValueError("Non-quarter-turn factor rotation")
    raster = np.rot90(raster, degrees // 90)
    if not isinstance(transform["flip_lr"], bool):
        raise ValueError("Reflection flag must be Boolean")
    if transform["flip_lr"]:
        raster = np.fliplr(raster)
    if transform.get("transformed_crop_shape_hw") != list(raster.shape):
        raise ValueError("Transformed component frame mismatch")
    if len(transform["origin_xy"]) != 2:
        raise ValueError("Invalid output origin")
    ox, oy = [_integer(v, "output origin") for v in transform["origin_xy"]]
    y, x = np.nonzero(raster)
    x, y = x + ox, y + oy
    if len(x) == 0 and full.any():
        raise ValueError("Selected component disappeared under transform")
    if len(x) and (x.min() < 0 or y.min() < 0 or x.max() >= output_shape[1] or y.max() >= output_shape[0]):
        raise ValueError("Output canvas clips a selected source component")
    result = np.zeros(output_shape, bool)
    result[y, x] = True
    return result


def _refs(row, cp, basis, component_id=None, confidence=None):
    f = cp["factor"]
    refs = {"donor_key": cp["donor_key"], "source_id": row["id"],
            "contribution_id": cp["contribution_id"],
            "original_ref": row["original_ref"],
            "metadata_ref": row["portable_metadata_ref"],
            "score_evidence_mask_ref": row["factor_score_evidence"][f]["mask_ref"],
            "confidence_basis": basis, "confidence_is_calibrated_probability": False}
    if component_id is not None:
        refs["source_component_id"] = int(component_id)
    if confidence is not None:
        refs["confidence"] = float(confidence)
    return refs


def _source_C_confidences(row, cp, selection):
    source = row["source_metadata"]
    resolved = source.get("uncertainty_resolution", {}).get("resolved_factors", {}).get("C")
    evidence = cp["component_score_evidence"]
    if evidence.get("selected_component_ids") != selection["selected_component_ids"]:
        raise ValueError("C selected score evidence component IDs mismatch")
    if evidence.get("full_component_count") != selection["full_component_count"]:
        raise ValueError("C selected score evidence full count mismatch")
    measured = evidence["selected_measurement"]
    if resolved:
        if resolved.get("score_formula_id") != C_UNCERTAIN_FORMULA or evidence.get("formula_id") != C_UNCERTAIN_FORMULA:
            raise ValueError("Unsupported source C confidence formula")
        original = resolved["component_confidence_measurements"]
        if original.get("connectivity") != 8 or original.get("count") != selection["full_component_count"]:
            raise ValueError("Source C confidence component count/connectivity mismatch")
        sizes = {v["component_id"]: v["native_pixels"] for v in selection["full_components"]}
        conf = {}
        for entry in original["components"]:
            cid = entry["component_id"]
            if cid in conf or cid not in sizes or entry["native_pixels"] != sizes[cid]:
                raise ValueError("Source C confidence component size/identity mismatch")
            conf[cid] = _confidence(entry["confidence"], "source C confidence")
        if set(conf) != set(sizes):
            raise ValueError("Missing original C component confidence")
        selected_conf = {i: conf[i] for i in selection["selected_component_ids"]}
        rows = measured["component_confidences"]
        published = {v["component_id"]: _confidence(v["confidence"], "selected C confidence") for v in rows}
        if len(rows) != len(published) or published != selected_conf:
            raise ValueError("Selected C confidence differs from original component authority")
        return selected_conf, "source_reviewed_native_component_confidence_preserved"
    if evidence.get("formula_id") != "C_fixed_four_q95_clipped_native_feature_mean_v1" or measured.get("confidence_multiplier_applied") is not False:
        raise ValueError("Legacy C no-multiplier evidence missing")
    return {i: 1.0 for i in selection["selected_component_ids"]}, "legacy_confirmed_C_no_source_uncertainty_multiplier_operational_weight_1"


def _source_FGD_confidence(row, cp):
    f = cp["factor"]
    resolved = row["source_metadata"].get("uncertainty_resolution", {}).get("resolved_factors", {}).get(f)
    if resolved:
        if f != "G" or resolved.get("evidence_kind") != "CURRENT_G_HOLD_UNCERTAIN_LOCATION_AREA":
            raise ValueError("Unsupported source FGD confidence policy")
        expected = _confidence(resolved["confidence"], "source resolved G confidence")
        basis = "source_G_HOLD_operational_confidence_preserved"
    else:
        expected, basis = 1.0, "accepted_source_factor_has_no_uncertainty_multiplier_operational_weight_1"
    value = _confidence(cp["component_score_evidence"]["selected_measurement"]["confidence"], "contribution confidence")
    if value != expected:
        raise ValueError("Factor confidence differs from accepted source policy")
    return value, basis


def build_final_score_inputs_from_sources(source_rows, source_masks, source_rois,
                                         contributions, contribution_masks, masks, roi, *,
                                         synthetic_extensions=None, extension_masks=None,
                                         extension_source_flat_indices=None, gap_completion=None,
                                         gap_pre_fill_valid=None, gap_source_flat_indices=None,
                                         gap_pre_fill_masks=None):
    """Build final confidence inputs from already verified native source arrays.

    ``source_masks`` uses ``(donor_key,factor)`` keys and ``source_rois`` donor
    keys. Source JSON and raster raw pins must be verified by the caller.
    Positive Frozen donors are required; negative augmentation retains its
    accepted original scores through a separate path.
    """
    roi = _mask(roi, None, "output ROI")
    if not roi.any() or set(masks) != set(FACTORS):
        raise ValueError("Nonempty output ROI and exact factor set required")
    masks = {f: _mask(masks[f], roi.shape, "final " + f) for f in FACTORS}
    if any(np.any(m & ~roi) for m in masks.values()):
        raise ValueError("Final factor outside output ROI")
    ids = [c["contribution_id"] for c in contributions]
    if len(ids) != len(set(ids)) or set(ids) != set(contribution_masks):
        raise ValueError("Contribution IDs/rasters are not one-to-one")
    gap = _gap_coordinates(roi, gap_completion, gap_pre_fill_valid, gap_source_flat_indices)
    unions = {f: np.zeros_like(roi) for f in FACTORS}
    c_labels, c_count = ndimage.label(masks["C"], structure=STRUCTURE)
    C_confidence = {i: {"confidence": 1.0, "source_refs": []} for i in range(1, c_count + 1)}
    FGD_confidence = {f: {"values": np.zeros(roi.shape, np.float64), "regions": []} for f in ("F", "G", "D")}
    label_cache = {}
    for cp in contributions:
        f, key, cid = cp["factor"], cp["donor_key"], cp["contribution_id"]
        if f not in FACTORS:
            raise ValueError("Unknown contribution factor")
        output = _mask(contribution_masks[cid], roi.shape, "contribution mask")
        if not output.any() or np.any(output & ~roi) or np.any(output & unions[f]):
            raise ValueError("Empty/outside-ROI or same-factor overlapping contributions")
        row = source_rows[key]
        if row.get("collection") != "Frozen" or row["source_metadata"].get("schema") != FROZEN_SCHEMA:
            raise ValueError("Final positive confidence requires current Frozen source policy")
        if cp.get("donor_id") != row["id"]:
            raise ValueError("Contribution donor identity mismatch")
        native_roi = _mask(source_rois[key], None, "native ROI")
        full = _mask(source_masks[(key, f)], native_roi.shape, "native factor")
        if np.any(full & ~native_roi):
            raise ValueError("Source factor outside native ROI")
        if (key, f) not in label_cache:
            label_cache[(key, f)] = ndimage.label(full, structure=STRUCTURE)[0]
        labels = label_cache[(key, f)]
        selected_ids = cp["selected_factor_component_ids"]
        if (not isinstance(selected_ids, list) or not selected_ids or
                any(isinstance(i, bool) or not isinstance(i, int) or i <= 0 for i in selected_ids) or
                selected_ids != sorted(set(selected_ids)) or max(selected_ids) > int(labels.max())):
            raise ValueError("Invalid selected native component IDs")
        selected = np.isin(labels, selected_ids)
        _, selection = component_selection(full, selected)
        if selection["selected_component_ids"] != selected_ids:
            raise ValueError("Declared selected source components differ from native mask")
        if cp.get("source_selected_pixels") != selection["selected_native_pixels"]:
            raise ValueError("Contribution selected native pixels mismatch")
        if cp.get("source_full_mask_pixels") != selection["full_native_pixels"]:
            raise ValueError("Contribution full native pixels mismatch")
        placement = cp["placement"]
        if placement.get("transform",{}).get("rasterization") is not None and f != "D":
            raise ValueError("Fine D rasterization cannot alter C/F/G source components")
        if f != "D" and placement.get("scale") != 1:
            raise ValueError("C/F/G source confidence geometry must preserve native scale")
        reconstructed = transform_native_component(selected, placement, roi.shape)
        if not np.array_equal(reconstructed, output):
            raise ValueError("Recorded transform does not reproduce actual contribution mask")
        unions[f] |= output
        if f == "C":
            conf, basis = _source_C_confidences(row, cp, selection)
            component_union = np.zeros_like(roi)
            for component_id in selected_ids:
                transferred = transform_native_component(labels == component_id, placement, roi.shape)
                component_union |= transferred
                base_finals = np.unique(c_labels[transferred])
                if len(base_finals) != 1 or base_finals[0] == 0:
                    raise ValueError("A whole source C component must map into one final C component")
                complete = transferred.copy()
                copied = np.zeros_like(roi)
                if gap is not None:
                    targets, sources = gap
                    copied.ravel()[targets[transferred.ravel()[sources]]] = True
                    complete |= copied
                finals = np.unique(c_labels[complete])
                if 0 in finals:
                    raise ValueError("Copied source C support is absent from final C mask")
                for final in finals:
                    final_id = int(final)
                    target = C_confidence[final_id]
                    target["confidence"] = min(target["confidence"], conf[component_id])
                    ref = _refs(row, cp, basis, component_id, conf[component_id])
                    copied_count = int(np.count_nonzero(copied & (c_labels == final_id)))
                    if copied_count:
                        ref.update(gap_copy_pixels_in_final_component=copied_count,
                            gap_coordinate_frame="pre_fill_output_pixel_centers",
                            gap_copy_method=gap_completion.get("method"),
                            original_source_mask_pixels_not_increased=True)
                    target["source_refs"].append(ref)
            if not np.array_equal(component_union, output):
                raise ValueError("Per-source C component maps do not cover actual contribution")
        else:
            confidence, basis = _source_FGD_confidence(row, cp)
            FGD_confidence[f]["values"][output] = confidence
            FGD_confidence[f]["regions"].append({"id": cid, "mask": output,
                "confidence": confidence, "source_ref": _refs(row, cp, basis, confidence=confidence)})
    _append_D_extension_confidence(source_rows, contributions, contribution_masks,
        unions, roi, FGD_confidence, synthetic_extensions, extension_masks,
        extension_source_flat_indices)
    if gap is not None:
        if not isinstance(gap_pre_fill_masks, Mapping) or set(gap_pre_fill_masks) != set(FACTORS):
            raise ValueError("Gap confidence reconstruction needs all four saved pre-fill masks")
        for f in FACTORS:
            saved = _mask(gap_pre_fill_masks[f], roi.shape, "saved pre-fill " + f)
            if not np.array_equal(saved, unions[f]) or np.any(unions[f] & ~gap_pre_fill_valid):
                raise ValueError("Pre-fill factor support differs from preserved source contributions: " + f)
        targets, sources = gap
        for f in ("F", "G", "D"):
            entry = FGD_confidence[f]
            for old in list(entry["regions"]):
                added = np.zeros_like(roi)
                added.ravel()[targets[old["mask"].ravel()[sources]]] = True
                if not added.any():
                    continue
                ref = dict(old["source_ref"])
                ref.update(gap_parent_confidence_region_id=old["id"],
                    membership_origin="nearest_valid_gap_copy",
                            gap_copy_method=gap_completion.get("method"),
                    gap_coordinate_frame="pre_fill_output_pixel_centers",
                    original_source_mask_pixels_not_increased=True)
                entry["regions"].append({"id":"gap_copy:"+old["id"],"mask":added,
                    "confidence":old["confidence"],"source_ref":ref})
            entry["values"].ravel()[targets] = entry["values"].ravel()[sources]
        for f in FACTORS:
            unions[f].ravel()[targets] = unions[f].ravel()[sources]
    for f in FACTORS:
        if not np.array_equal(unions[f], masks[f]):
            raise ValueError("Contribution union differs from final factor mask: " + f)
    if any(not item["source_refs"] for item in C_confidence.values()):
        raise ValueError("Final C component lacks original confidence authority")
    return C_confidence, FGD_confidence


def build_final_score_inputs(bundle, contributions, contribution_masks, masks, roi, *,
                             synthetic_extensions=None, extension_masks=None,
                             extension_source_flat_indices=None, gap_completion=None,
                             gap_pre_fill_valid=None, gap_source_flat_indices=None,
                             gap_pre_fill_masks=None):
    """Bundle adapter; reads only referenced donor source ROI/factor arrays."""
    rows, source_masks, source_rois = {}, {}, {}
    for cp in contributions:
        key = cp["donor_key"]
        if key not in rows:
            rows[key] = bundle.rows[key]
            _, source_rois[key], native_masks = bundle.load(key)
            for factor, native in native_masks.items():
                source_masks[(key, factor)] = native
    return build_final_score_inputs_from_sources(rows, source_masks, source_rois,
        contributions, contribution_masks, masks, roi,
        synthetic_extensions=synthetic_extensions, extension_masks=extension_masks,
        extension_source_flat_indices=extension_source_flat_indices,
        gap_completion=gap_completion, gap_pre_fill_valid=gap_pre_fill_valid,
        gap_source_flat_indices=gap_source_flat_indices, gap_pre_fill_masks=gap_pre_fill_masks)


def _gap_coordinates(roi, completion, valid, sources):
    if completion is None:
        if valid is not None or sources is not None:
            raise ValueError("Gap arrays require explicit completion provenance")
        return None
    if not isinstance(completion, Mapping):
        raise ValueError("Gap completion provenance must be a mapping")
    valid = _mask(valid, roi.shape, "pre-fill valid surface")
    if not valid.any() or np.any(valid & ~roi):
        raise ValueError("Pre-fill surface must be nonempty inside the final ROI")
    targets = np.flatnonzero(roi & ~valid)
    if (not isinstance(sources,np.ndarray) or sources.dtype != np.int32 or sources.ndim != 1
            or len(sources) != len(targets) or np.any(sources < 0) or np.any(sources >= roi.size)
            or not valid.ravel()[sources].all()):
        raise ValueError("Gap coordinates require int32 copied sources from immutable valid pre-fill pixels")
    return targets, sources


def _append_D_extension_confidence(source_rows, contributions, contribution_masks,
                                   unions, roi, result, records, masks, copy_indices):
    """New synthetic D membership inherits its verified parent's confidence.

    Native component replay above never receives these new pixels. Geometric
    outer-gap limits and RGB copying are additionally checked by validation.
    """
    records = [] if records is None else records
    masks = {} if masks is None else masks
    copy_indices = {} if copy_indices is None else copy_indices
    if not isinstance(records, list) or not isinstance(masks, dict) or not isinstance(copy_indices, dict):
        raise ValueError("Synthetic D extensions require an explicit list and raster/index mappings")
    ids = [r.get("extension_id") for r in records if isinstance(r, dict)]
    if (len(ids) != len(records) or any(not isinstance(v, str) or not v for v in ids)
            or len(set(ids)) != len(ids) or set(ids) != set(masks) or set(ids) != set(copy_indices)):
        raise ValueError("Synthetic D extension IDs and saved arrays must match exactly")
    parents = {cp["contribution_id"]: cp for cp in contributions}
    base_support = np.logical_or.reduce(list(unions.values()))
    cfg = unions["C"] | unions["F"] | unions["G"]
    added = np.zeros_like(roi)
    for record in records:
        eid = record["extension_id"]
        parent = parents.get(record.get("parent_contribution_id"))
        if not isinstance(parent, dict) or parent.get("factor") != "D":
            raise ValueError("Synthetic extension requires an existing D parent contribution")
        if (record.get("factor") != "D" or record.get("role") != "synthetic_D_boundary_extension"
                or record.get("coordinate_frame") != "pre_extension_output_pixels"
                or record.get("donor_key") != parent["donor_key"] or record.get("donor_id") != parent["donor_id"]
                or record.get("creates_new_synthetic_membership") is not True
                or record.get("original_D_preserved") is not True):
            raise ValueError("Synthetic D extension identity, coordinate frame or membership authority mismatch")
        extension = _mask(masks[eid], roi.shape, "synthetic D extension")
        count = int(extension.sum())
        if (not count or np.any(extension & (~roi | base_support | added))
                or _integer(record.get("visible_pixels"), "extension visible pixels") != count):
            raise ValueError("Synthetic D extension must be new nonempty disjoint in-ROI pixels with exact counts")
        indices = copy_indices[eid]
        if (not isinstance(indices, np.ndarray) or indices.dtype != np.int32
                or indices.ndim != 1 or len(indices) != count
                or np.any(indices < 0) or np.any(indices >= roi.size)):
            raise ValueError("Synthetic D copy indices must be int32[N] aligned with row-major extension pixels")
        pure_parent = contribution_masks[parent["contribution_id"]] & ~cfg
        if not pure_parent.ravel()[indices].all():
            raise ValueError("Synthetic D texture source must be the same parent's pure original transformed D")
        row = source_rows[parent["donor_key"]]
        confidence, basis = _source_FGD_confidence(row, parent)
        refs = _refs(row, parent, basis, confidence=confidence)
        refs.update(synthetic_extension_id=eid,
            membership_origin="new_synthetic_D_boundary_extension",
            parent_contribution_id=parent["contribution_id"],
            coordinate_frame="pre_extension_output_pixels",
            original_source_mask_pixels_not_increased=True,
            source_flat_indices_sha256=hashlib.sha256(indices.astype("<i4", copy=False).tobytes()).hexdigest(),
            extension_mask_sha256=hashlib.sha256(extension.tobytes()).hexdigest())
        result["D"]["values"][extension] = confidence
        result["D"]["regions"].append({"id": "synthetic_extension:" + eid,
            "mask": extension, "confidence": confidence, "source_ref": refs})
        added |= extension
    unions["D"] |= added
