"""Deterministic synthesis with final positive scores and inherited negative scores."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import Bundle, FACTORS, canonical_sha, file_ref, score_vector
from .surface import circle_mask, prepare_surface
from .gap_fill import fill_nearest_surface, NearestSurfaceFillError
from .placement import place_factors, PlacementError
from .d_boundary_fill import fill_d_boundary, DBoundaryFillError
from .validation import validate_sample
from .cfgd100_policy import retryable_geometry, GeometryExhausted
from .d_no_fit_preflight026 import precheck_selected_d


# The complete 83-donor QA report, source/catalog/policy pins, and the current
# placement implementation are checked before excluding a selected D donor.
D_NO_FIT_PROOF026_ENABLED = True


DEFAULT_CONFIG = {
    "schema": "eafd.circular_synthesis_config.v5", "seed": 20261013,
    "size": 2048, "positive_count": 20000, "negative_count": 2000,
    "C_fraction": 0.5, "max_source_cross_factor_overlap": None,
    "source_companion_policy": "whole_component_overlap_closure",
    "max_donor_combinations_per_sample": 160,
    "negative_brightness_gain_range": [0.9, 1.1],
    "negative_rotation_degrees_range": [0.0, 360.0],
    "placement": {"max_attempts": 128, "context_feather_px": 16,
                  "edge_band_px": 32, "allow_factor_overlap": False,
                  "d_fine_fit_enabled": True},
    "D_boundary_completion": {"required": True, "max_radial_gap_px": 32.0,
                              "max_extension_fraction": 0.25, "max_iterations": 16,
                              "source_policy": "same_parent_pre_extension_pure_D_RGB",
                              "collision_policy": "reject_donor_combination"},
    "nearest_surface_completion": {
        "required": True,
        "method": "nearest_local_quilt_exact_copy",
        "patch_policy": {
            "version": "nearest_local_valid_patch_quilt_v1",
            "candidate_edges": [33, 17],
            "edge_selection": "first_edge_with_any_fully_valid_source_square",
            "overlap_rule": "half_edge_floor",
            "stride_rule": "half_edge_floor_plus_one",
            "target_center_grid_origin_xy": [0, 0],
            "target_order": "ascending_center_distance_to_original_valid_then_y_then_x",
            "source_policy": "immutable_prefill_fully_valid_square",
            "locality": "source_target_center_distance <= minimum_eligible_distance +16",
            "locality_allowance_pixels": 16,
            "max_spatially_nearest_candidates": 1024,
            "overlap_sample_pixels": 64,
            "full_overlap_finalists": 8,
            "source_candidate_tie": "distance_then_y_then_x",
            "seam": "integer_capacity_4neighbor_graph_cut",
            "capacity_formula": "round(known_RGB_RMSE_i+known_RGB_RMSE_j+1)",
            "unknown_old_RGB_error": 0,
            "hard_capacity": "2*sum_undirected_neighbor_capacities+1",
            "hard_old": "prefillvalid_or_outsideROI_or_alreadycovered_patch_border",
            "hard_new": "uncovered_originalgap",
            "RGB_blending": False, "rescaling": False, "recursive_source_copy": False,
            "source_index_frame": "immutable_pre_fill_output_pixel_centers",
            "limits": ["Heuristic source shortlist plus one binary seam cut, not joint globally optimal texture synthesis.",
                       "Only final gap pixels can be overwritten; immutable valid sources and original labels are preserved."]},
        "source_policy": "immutable_pre_fill_valid_output_pixels",
        "label_policy": "same_source_index_CFGD_copy",
        "positive_stage_order": "prepare_place_D_close_nearest_fill_score",
        "negative_stage_order": "prepare_rotate_gain_nearest_fill_inherit_score"},
    "factor_component_subselection": False,
    "score_policy": "positive_final_visible_masks_negative_original_score_inheritance",
    "positive_score_aggregation": "final_visible_mask_source_confidence_v1",
    "split_policy": "UNASSIGNED_source_ancestry_recorded_do_not_randomly_split_images",
    "output_format": "lossless_RGB_PNG_plus_independent_CFGD_RGBA_channels",
}


def json_write(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    Path(path).write_text(raw, encoding="utf-8")


def image_write(path, array):
    Image.fromarray(array).save(path, compress_level=3)


def _source_summary(bundle, key):
    r = bundle.rows[key]
    return {"key": key, "id": r["id"], "collection": r["collection"],
            "original_ref": r["original_ref"], "ROI_ref": r["ROI_ref"],
            "metadata_ref": r["portable_metadata_ref"],
            "physical_specimen_group": r.get("experimental_context", {}).get("physical_specimen_group"),
            "experimental_context": r.get("experimental_context", {}),
            "original_sha256": r["original_ref"]["sha256"]}


def extension_payload_arrays(records, extension_masks, extension_source_flat_indices, shape):
    """Strict on-disk payload shared by the writer and independent readback."""
    ids = [r["extension_id"] for r in records]
    if any(not isinstance(k, str) or not k for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid or duplicate synthetic extension identity")
    if set(ids) != set(extension_masks) or set(ids) != set(extension_source_flat_indices):
        raise ValueError("Synthetic extension records and payload keys disagree")
    arrays = {}
    for r in records:
        eid = r["extension_id"]
        mask = extension_masks[eid]
        indices = extension_source_flat_indices[eid]
        if mask.dtype != np.bool_ or mask.shape != tuple(shape):
            raise ValueError("Invalid synthetic extension mask encoding")
        n = int(mask.sum())
        if indices.dtype != np.int32 or indices.shape != (n,):
            raise ValueError("Invalid synthetic extension source-index encoding")
        if n == 0 or r["visible_pixels"] != n or np.any(indices < 0) or np.any(indices >= np.prod(shape)):
            raise ValueError("Synthetic extension count or source indices are invalid")
        arrays["extension_" + eid] = mask
        arrays["source_flat_indices_" + eid] = indices
    return arrays


def read_extension_payload(path, records, shape):
    masks, indices = {}, {}
    with np.load(path, allow_pickle=False) as packed:
        if len(packed.files) != len(set(packed.files)):
            raise ValueError("Duplicate synthetic extension NPZ field")
        for name in packed.files:
            if name.startswith("extension_"):
                masks[name[len("extension_"):]] = packed[name]
            elif name.startswith("source_flat_indices_"):
                indices[name[len("source_flat_indices_"):]] = packed[name]
            else:
                raise ValueError("Unexpected synthetic extension NPZ field")
    extension_payload_arrays(records, masks, indices, shape)
    return masks, indices


def gap_payload_arrays(pre_fill_valid, source_flat_indices, pre_fill_masks, roi):
    """Persist enough evidence to replay both RGB and all four label copies."""
    if (not isinstance(pre_fill_valid, np.ndarray) or pre_fill_valid.dtype != np.bool_ or
            pre_fill_valid.shape != roi.shape or np.any(pre_fill_valid & ~roi) or not pre_fill_valid.any()):
        raise ValueError("Invalid nearest-fill pre-fill valid raster")
    n = int((roi & ~pre_fill_valid).sum())
    if (not isinstance(source_flat_indices, np.ndarray) or source_flat_indices.dtype != np.int32 or
            source_flat_indices.shape != (n,) or np.any(source_flat_indices < 0) or
            np.any(source_flat_indices >= roi.size)):
        raise ValueError("Invalid nearest-fill source-index encoding")
    if not np.all(pre_fill_valid.ravel()[source_flat_indices]):
        raise ValueError("Nearest-fill source index is not an original valid pixel")
    if set(pre_fill_masks) != set(FACTORS):
        raise ValueError("Nearest-fill pre-fill masks must contain exactly CFGD")
    arrays = {"pre_fill_valid": pre_fill_valid, "source_flat_indices": source_flat_indices}
    for f in FACTORS:
        mask = pre_fill_masks[f]
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != roi.shape or
                np.any(mask & ~pre_fill_valid)):
            raise ValueError("Invalid nearest-fill pre-fill " + f + " mask")
        arrays["pre_fill_mask_" + f] = mask
    return arrays


def read_gap_payload(path, roi):
    expected = {"pre_fill_valid", "source_flat_indices"} | {"pre_fill_mask_" + f for f in FACTORS}
    with np.load(path, allow_pickle=False) as packed:
        if len(packed.files) != len(set(packed.files)) or set(packed.files) != expected:
            raise ValueError("Unexpected or duplicate nearest-fill NPZ fields")
        valid, indices = packed["pre_fill_valid"], packed["source_flat_indices"]
        masks = {f: packed["pre_fill_mask_" + f] for f in FACTORS}
    gap_payload_arrays(valid, indices, masks, roi)
    return valid, indices, masks


def complete_nearest_surface(rgb, masks, valid, roi):
    """Finish only missing surface pixels, using immutable aligned RGB/labels."""
    before_masks = {f: masks[f].copy() for f in FACTORS}
    new_rgb, new_masks, provenance = fill_nearest_surface(rgb, masks, valid, roi)
    policy = DEFAULT_CONFIG["nearest_surface_completion"]
    patch_policy = provenance.get("patch_policy", {})
    if (provenance.get("method") != policy["method"] or patch_policy != policy["patch_policy"]):
        raise NearestSurfaceFillError("Nearest patch fill differs from the fixed configured method or patch policy")
    pre_valid = provenance.pop("_pre_fill_valid")
    indices = provenance.pop("_source_flat_indices")
    gap_payload_arrays(pre_valid, indices, before_masks, roi)
    if not np.array_equal(pre_valid, valid):
        raise NearestSurfaceFillError("Nearest-fill changed its input validity declaration")
    targets = roi & ~pre_valid
    if (not np.array_equal(new_rgb[~targets], rgb[~targets]) or
            not np.array_equal(new_rgb[targets], rgb.reshape(-1, 3)[indices])):
        raise NearestSurfaceFillError("Nearest-fill RGB is not the declared immutable source copy")
    for f in FACTORS:
        if (not np.array_equal(new_masks[f][~targets], before_masks[f][~targets]) or
                not np.array_equal(new_masks[f][targets], before_masks[f].ravel()[indices])):
            raise NearestSurfaceFillError("Nearest-fill " + f + " is not the declared aligned label copy")
    return new_rgb, new_masks, provenance, pre_valid, indices, before_masks


def complete_D_boundary(rgb, masks, roi, contributions, contribution_masks, policy, seed, *, preflight=None):
    """Complete the outer rim from same-parent pure D; retain every base raster."""
    parents = sorted((c for c in contributions if c["factor"] == "D"),
                     key=lambda c: c["contribution_id"])
    owner_map = np.full(roi.shape, -1, np.int32)
    for owner, parent in enumerate(parents):
        base = contribution_masks[parent["contribution_id"]]
        if np.any(base & (owner_map >= 0)):
            raise DBoundaryFillError("D_OWNER_COLLISION: base D parents overlap")
        owner_map[base] = owner
    if not np.array_equal(owner_map >= 0, masks["D"]):
        raise DBoundaryFillError("D_OWNER_COVERAGE: parent D masks do not cover base D")
    pure_d = masks["D"] & ~(masks["C"] | masks["F"] | masks["G"])
    new_rgb, new_masks, extension, provenance = fill_d_boundary(
        rgb, masks, roi, d_owner_map=owner_map, source_pure_d_mask=pure_d,
        max_radial_gap_px=policy["max_radial_gap_px"],
        max_extension_fraction=policy["max_extension_fraction"], seed=seed, preflight=preflight)
    target = provenance.pop("_extension_target_flat_indices")
    sources = provenance.pop("_extension_source_flat_indices")
    owners = provenance.pop("_extension_owner_ids")
    if any(provenance.get("limits", {}).get(k) != policy[k]
           for k in ("max_radial_gap_px", "max_extension_fraction", "max_iterations")):
        raise DBoundaryFillError("D_EXTENSION_POLICY: configured limits differ from fill provenance")
    expected = np.flatnonzero(extension).astype(np.int32)
    if any(a.dtype != np.int32 or a.shape != expected.shape for a in (target, sources, owners)):
        raise DBoundaryFillError("D_EXTENSION_PAYLOAD: invalid sparse coordinate arrays")
    if not np.array_equal(target, expected) or np.any(owners < 0) or np.any(owners >= len(parents)):
        raise DBoundaryFillError("D_EXTENSION_PAYLOAD: invalid target order or owner id")
    if (not np.array_equal(new_masks["D"], masks["D"] | extension) or
            np.any(extension & (masks["D"] | masks["C"] | masks["F"] | masks["G"])) or np.any(extension & ~roi) or
            any(not np.array_equal(new_masks[f], masks[f]) for f in "CFG") or
            not np.array_equal(new_rgb[~extension], rgb[~extension])):
        raise DBoundaryFillError("D_EXTENSION_PRESERVATION: base pixels or masks changed")
    records, extension_masks, source_indices = [], {}, {}
    for owner, parent in enumerate(parents):
        selected = owners == owner
        if not selected.any():
            continue
        eid = "D_boundary_owner_" + str(owner)
        mask = np.zeros(roi.shape, bool)
        mask.flat[target[selected]] = True
        idx = sources[selected]
        if (np.any(idx < 0) or np.any(idx >= roi.size) or
                not np.all(pure_d.ravel()[idx]) or not np.all(owner_map.ravel()[idx] == owner) or
                not np.array_equal(new_rgb[mask], rgb.reshape(-1, 3)[idx])):
            raise DBoundaryFillError("D_EXTENSION_SOURCE: copied pixels lack same-parent pure-D authority")
        records.append({"extension_id": eid, "parent_contribution_id": parent["contribution_id"],
            "donor_key": parent["donor_key"], "donor_id": parent["donor_id"], "owner_id": owner,
            "factor": "D", "role": "synthetic_D_boundary_extension",
            "membership_origin": "synthetic_boundary_completion",
            "coordinate_frame": "pre_extension_output_pixels", "visible_pixels": int(selected.sum()),
            "creates_new_synthetic_membership": True, "original_D_preserved": True,
            "boundary_fill_provenance": provenance})
        extension_masks[eid], source_indices[eid] = mask, idx.copy()
    extension_payload_arrays(records, extension_masks, source_indices, roi.shape)
    return new_rgb, new_masks, records, extension_masks, source_indices, provenance


def generate_positive(bundle, catalog, index, config, *, geometry_only=False, seed_override=None,
                      score_preflight_threshold=None):
    seed = int(config["seed"]) + index * 100003 + 17
    if seed_override is not None:
        if type(seed_override) is not int or seed_override < 0:
            raise ValueError("Explicit attempt seed must be a nonnegative integer")
        seed = seed_override
    rng = np.random.default_rng(seed)
    # Exact requested proportion, rather than a Bernoulli deviation in final counts.
    want_c = index < round(config["positive_count"] * config["C_fraction"])
    back_keys = sorted(bundle.groups["Background"])
    key = back_keys[(index + int(config["seed"])) % len(back_keys)]
    back_rgb, back_roi, _ = bundle.load(key)
    background, _, background_meta = prepare_surface(back_rgb, back_roi, {},
                                                      size=2048, seed=seed)
    background_valid = background_meta.pop("_valid_surface")
    failures = {}
    boundary_rejection_examples = []
    output_roi_pixels = int(circle_mask(2048).sum())
    initial_background_valid_pixels = int(background_valid.sum())
    pool = catalog["eligible"]
    info = {(r["key"], r["factor"]): r for r in catalog["rows"]}
    required = ["D", "F", "G"]
    for f in required:
        if not pool[f]:
            raise RuntimeError("No eligible whole-factor donors for " + f)
    for attempt in range(config["max_donor_combinations_per_sample"]):
        picked = {}
        used = set()
        for f in required:
            choices = [k for k in pool[f] if bundle.rows[k]["id"] not in used]
            if not want_c:
                choices = [k for k in choices if "C" not in info[k, f]["included_factors"]]
            if not choices:
                raise RuntimeError("Insufficient distinct donor originals")
            selected = choices[int(rng.integers(len(choices)))]
            picked[f] = selected
            used.add(bundle.rows[selected]["id"])
        if want_c and not any("C" in info[k, f]["included_factors"] for f, k in picked.items()):
            choices = [k for k in pool["C"] if bundle.rows[k]["id"] not in used]
            if not choices:
                failures["NO_DISTINCT_C_DONOR"] = failures.get("NO_DISTINCT_C_DONOR", 0) + 1
                continue
            picked["C"] = choices[int(rng.integers(len(choices)))]
        # The verified catalog records the exact same union pixel count as
        # asset['mask'].sum(). Reject impossible area before decoding unused
        # donor RGB and rebuilding its component/anchor rasters. No RNG is used.
        if sum(int(info[k, f]["patch_native_pixels"]) for f, k in picked.items()) > output_roi_pixels:
            failures["TOTAL_PATCH_AREA_EXCEEDS_CIRCLE"] = failures.get("TOTAL_PATCH_AREA_EXCEEDS_CIRCLE", 0) + 1
            continue
        if score_preflight_threshold is not None and not want_c:
            from .score_preflight import require_C_before_asset_load
            require_C_before_asset_load(catalog, info, picked, output_roi_pixels,
                                        initial_background_valid_pixels, score_preflight_threshold)
        if D_NO_FIT_PROOF026_ENABLED:
            try:
                precheck_selected_d(bundle, catalog, picked, config)
            except PlacementError as exc:
                if not retryable_geometry(exc):
                    raise
                reason = str(exc).split(":", 1)[0]
                failures[reason] = failures.get(reason, 0) + 1
                continue
        assets = [bundle.asset(k, f) for f, k in picked.items()]
        if sum(int(a["mask"].sum()) for a in assets) > output_roi_pixels:
            failures["TOTAL_PATCH_AREA_EXCEEDS_CIRCLE"] = failures.get("TOTAL_PATCH_AREA_EXCEEDS_CIRCLE", 0) + 1
            continue
        try:
            rgb, masks, placement_meta = place_factors(
                background, assets, seed=seed + 1009 * attempt, config=config["placement"],
                background_valid_mask=background_valid,
                d_boundary_policy=config["D_boundary_completion"],
                score_preflight_threshold=score_preflight_threshold if not want_c else None)
        except (PlacementError, DBoundaryFillError) as exc:
            if not retryable_geometry(exc):
                raise
            reason = str(exc).split(":", 1)[0]
            if isinstance(exc, DBoundaryFillError):
                reason = "D_BOUNDARY_COMPLETION_" + reason
                example = {"combination_attempt": attempt + 1, "reason": reason,
                           "donors": dict(picked), "diagnostics": getattr(exc, "diagnostics", None)}
                if len(boundary_rejection_examples) < 4:
                    boundary_rejection_examples.append(example)
                else:
                    boundary_rejection_examples[-1] = example
            failures[reason] = failures.get(reason, 0) + 1
            continue
        boundary_preflight = placement_meta.pop("_D_boundary_preflight")
        contribution_masks = placement_meta.pop("_contribution_masks")
        primary_core_masks = placement_meta.pop("_primary_core_masks")
        actual_valid = placement_meta.pop("_valid_surface")
        # Context validity is independently reconstructed from native sources
        # during saved-output verification; keep these private working rasters
        # out of JSON rather than presenting them as a separate authority.
        placement_meta.pop("_pasted_context_masks", None)
        contributions = []
        by_factor = {a["factor"]: a for a in assets}
        for p in placement_meta["placements"]:
            a = by_factor[p["factor"]]
            selected_scores = bundle.selected_score_evidence(a["key"], a["factor"])
            for cp in p["contributions"]:
                details = a["source_factor_details"][cp["factor"]]
                contributions.append({**cp, "contribution_id": cp["id"],
                    "donor_id": a["donor_id"], "donor_key": a["key"],
                    "source_score": details["score"],
                    "selected_source_score": selected_scores[cp["factor"]]["selected_source_score"],
                    "component_score_evidence": selected_scores[cp["factor"]],
                    "source_score_contract_ref": bundle.source_score_contract_ref,
                    "copied_native_fraction": cp["source_selected_pixels"] / cp["source_full_mask_pixels"],
                    "scale": p["scale"], "scale_xy": p["scale_xy"],
                    "placement": {k: v for k, v in p.items() if k != "contributions"},
                    "score_evidence_layer": details["score_evidence_layer"],
                    "uncertainty": details["uncertainty"], "source_refs": details["source_refs"],
                    "source_roi_pixels": a["source_roi_pixels"],
                    "physical_specimen_group": a["physical_specimen_group"],
                    "source_factor_authority": details["source_factor_authority"]})
        try:
            (rgb, masks, synthetic_extensions, extension_masks,
             extension_source_flat_indices, boundary_fill_provenance) = complete_D_boundary(
                rgb, masks, circle_mask(2048), contributions, contribution_masks,
                config["D_boundary_completion"], seed + 1009 * attempt, preflight=boundary_preflight)
        except DBoundaryFillError as exc:
            if not retryable_geometry(exc):
                raise
            reason = "D_BOUNDARY_COMPLETION_" + str(exc).split(":", 1)[0]
            failures[reason] = failures.get(reason, 0) + 1
            example = {"combination_attempt": attempt + 1, "reason": reason,
                       "donors": dict(picked), "diagnostics": getattr(exc, "diagnostics", None)}
            if len(boundary_rejection_examples) < 4:
                boundary_rejection_examples.append(example)
            else:
                boundary_rejection_examples[-1] = example
            continue
        extension_extra = {"synthetic_extensions": synthetic_extensions,
                           "extension_masks": extension_masks,
                           "extension_source_flat_indices": extension_source_flat_indices}
        for extension in extension_masks.values():
            actual_valid |= extension
        try:
            (rgb, masks, gap_completion, gap_pre_fill_valid, gap_source_flat_indices,
             gap_pre_fill_masks) = complete_nearest_surface(rgb, masks, actual_valid, circle_mask(2048))
        except NearestSurfaceFillError as exc:
            if not retryable_geometry(exc):
                raise
            reason = "NEAREST_SURFACE_COMPLETION_" + str(exc).split(":", 1)[0]
            failures[reason] = failures.get(reason, 0) + 1
            continue
        gap_extra = {"gap_completion": gap_completion, "gap_pre_fill_valid": gap_pre_fill_valid,
                     "gap_source_flat_indices": gap_source_flat_indices,
                     "gap_pre_fill_masks": gap_pre_fill_masks}
        if geometry_only:
            scores = None
            factors = {f: {"contributions": [c for c in contributions if c["factor"] == f]} for f in FACTORS}
            final_score_evidence = None
        else:
            from .confidence_inputs import build_final_score_inputs
            from .final_scoring import final_mask_scores
            c_confidences, factor_confidences = build_final_score_inputs(
                bundle, contributions, contribution_masks, masks, circle_mask(2048),
                **extension_extra, **gap_extra)
            scored = final_mask_scores(masks, circle_mask(2048), c_confidences, factor_confidences, bundle.source_score_contract)
            scores, final_score_evidence = scored["scores"], scored["evidence"]
            factors = {f: {"score":scores["factor_scores"][f],
                           "contributions":[c for c in contributions if c["factor"]==f],
                           "source_selected_pixels":sum(c["source_selected_pixels"] for c in contributions if c["factor"]==f)} for f in FACTORS}
        for f in FACTORS:
            factors[f]["visible_pixels"] = int(masks[f].sum())
            factors[f]["nearest_fill_added_pixels"] = int((masks[f] & ~gap_pre_fill_masks[f]).sum())
        factors["D"]["synthetic_extension_pixels"] = sum(r["visible_pixels"] for r in synthetic_extensions)
        factors["D"]["synthetic_extensions"] = [r["extension_id"] for r in synthetic_extensions]
        metadata = {"schema": "eafd.synthetic_circular_sample.v2", "id": f"positive_{index:06d}",
                    "image_class": 1, "seed": seed, "C_requested": want_c,
                    "generation_attempt_seed_override": seed_override,
                    "source": {"background_id": bundle.rows[key]["id"],
                               "background": _source_summary(bundle, key),
                               "donors": {f: _source_summary(bundle, k) for f, k in picked.items()}},
                    "background_transform": background_meta, "factors": factors, "scores": scores,
                    "final_score_evidence": final_score_evidence,
                    "contributions": contributions,
                    "_contribution_masks": contribution_masks, "_primary_core_masks": primary_core_masks,
                    "synthetic_extensions": synthetic_extensions,
                    "D_boundary_completion_policy": dict(config["D_boundary_completion"]),
                    "D_boundary_fill_provenance": boundary_fill_provenance,
                    "_extension_masks": extension_masks,
                    "_extension_source_flat_indices": extension_source_flat_indices,
                    "gap_completion_policy": dict(config["nearest_surface_completion"]),
                    "gap_completion": gap_completion,
                    "_gap_pre_fill_valid": gap_pre_fill_valid,
                    "_gap_source_flat_indices": gap_source_flat_indices,
                    "_gap_pre_fill_masks": gap_pre_fill_masks,
                    "placement_policy": {"allow_factor_overlap": True, "primary_core_overlap_allowed": False,
                                         "within_patch_intrinsic_multilabel_allowed": True,
                                         "companion_scope": "whole_component_overlap_closure"},
                    "placement": placement_meta, "selection_attempts": attempt + 1,
                    "rejected_combination_counts": failures,
                    "D_boundary_completion_rejection_examples": boundary_rejection_examples,
                    "input_manifest_sha256": bundle.manifest_ref["sha256"],
                    "config_sha256": canonical_sha(config),
                    "split": "unassigned", "score_is_calibrated_probability": False,
                    "physical_ground_truth_claimed": False,
                    "unmarked_pixels_are_exhaustive_physical_negative_GT": False}
        if geometry_only:
            metadata["schema"] = "eafd.unscored_geometry_preview.v1"
            metadata["status"] = "GEOMETRY_PREVIEW_ONLY_NOT_TRAINING_DATA"
            metadata["score_aggregation_selected"] = False
        return rgb, masks, metadata
    raise GeometryExhausted("No compliant donor placement after bounded attempts: " + json.dumps({
        "rejected_combination_counts": failures,
        "D_boundary_completion_rejection_examples": boundary_rejection_examples}))


def generate_negative(bundle, index, config):
    seed = int(config["seed"]) + index * 100003 + 991
    rng = np.random.default_rng(seed)
    keys = sorted(bundle.groups["negative"])
    key = keys[(index + int(config["seed"])) % len(keys)]
    row = bundle.rows[key]
    rgb, roi, source_masks = bundle.load(key)
    gain = float(rng.uniform(*config["negative_brightness_gain_range"]))
    angle = float(rng.uniform(*config["negative_rotation_degrees_range"]))
    rgb, masks, transform = prepare_surface(rgb, roi, source_masks, size=2048,
                                           angle_degrees=angle, brightness_gain=gain, seed=seed)
    actual_valid = transform.pop("_valid_surface")
    (rgb, masks, gap_completion, gap_pre_fill_valid, gap_source_flat_indices,
     gap_pre_fill_masks) = complete_nearest_surface(rgb, masks, actual_valid, circle_mask(2048))
    # Keep the exact values from the accepted source, including nonzero F/G/D.
    values = row["primary_scores"]["factor_scores"]
    scores = score_vector(values)
    scores["weighted_sum"] = row["combined_score"]["weighted_sum"]
    scores["weighted_sum_normalized_by_fixed_maximum"] = row["combined_score"]["weighted_sum_normalized_by_fixed_maximum"]
    scores["label_policy"] = "negative_original_score_inheritance"
    scale = transform.get("scale", transform.get("isotropic_scale"))
    if scale is None:
        raise ValueError("Surface normalization must expose its native-to-output isotropic scale")
    factors = {f: {"donor_id": row["id"], "score": float(values[f]), "source_score": float(values[f]),
                   "scale": scale, "visible_pixels": int(masks[f].sum()),
                   "nearest_fill_added_pixels": int((masks[f] & ~gap_pre_fill_masks[f]).sum()),
                   "source_mask_pixels": int(source_masks[f].sum()),
                   "source_refs": {"metadata_ref": row["portable_metadata_ref"],
                                   "score_evidence_mask_ref": row["factor_score_evidence"][f]["mask_ref"]},
                   "score_evidence_layer": row["factor_score_evidence"][f]["layer_type"],
                   "placement": {"same_original_whole_surface_transform": True}}
               for f in FACTORS}
    metadata = {"schema": "eafd.synthetic_circular_sample.v1", "id": f"negative_{index:06d}",
                "image_class": 0, "seed": seed,
                "source": {"negative_id": row["id"], "negative": _source_summary(bundle, key)},
                "surface_transform": transform, "factors": factors, "scores": scores,
                "scores_recomputed_from_final_masks": False,
                "geometry_changed_by_gap_copy": any(not np.array_equal(masks[f], gap_pre_fill_masks[f]) for f in FACTORS),
                "geometry_changed_by_gap_copy_scope": "CFGD_factor_masks",
                "surface_coverage_changed_by_gap_copy": bool(gap_source_flat_indices.size),
                "gap_completion_policy": dict(config["nearest_surface_completion"]),
                "gap_completion": gap_completion,
                "_gap_pre_fill_valid": gap_pre_fill_valid,
                "_gap_source_flat_indices": gap_source_flat_indices,
                "_gap_pre_fill_masks": gap_pre_fill_masks,
                "input_manifest_sha256": bundle.manifest_ref["sha256"],
                "config_sha256": canonical_sha(config), "split": "unassigned",
                "score_is_calibrated_probability": False, "physical_ground_truth_claimed": False,
                "unmarked_pixels_are_exhaustive_physical_negative_GT": False}
    return rgb, masks, metadata


def overlay_image(rgb, masks):
    colors = {"C": (235, 55, 65), "F": (250, 179, 35), "G": (30, 190, 105), "D": (40, 150, 235)}
    overlay = rgb.astype(np.float32).copy()
    count = sum((m.astype(np.uint8) for m in masks.values()), np.zeros(rgb.shape[:2], np.uint8))
    tint = np.zeros_like(overlay)
    for f in FACTORS:
        tint[masks[f]] += np.asarray(colors[f])
    active = count > 0
    overlay[active] = 0.55 * overlay[active] + 0.45 * tint[active] / count[active, None]
    return np.clip(overlay, 0, 255).astype(np.uint8)


def publish_sample(root, rgb, masks, metadata):
    root = Path(root)
    roi = circle_mask(2048)
    contribution_masks = metadata.pop("_contribution_masks", None)
    primary_core_masks = metadata.pop("_primary_core_masks", None)
    extension_masks = metadata.pop("_extension_masks", {})
    extension_source_flat_indices = metadata.pop("_extension_source_flat_indices", {})
    extension_records = metadata.get("synthetic_extensions", [])
    extension_arrays = extension_payload_arrays(
        extension_records, extension_masks, extension_source_flat_indices, roi.shape)
    gap_valid = metadata.pop("_gap_pre_fill_valid", None)
    gap_indices = metadata.pop("_gap_source_flat_indices", None)
    gap_masks = metadata.pop("_gap_pre_fill_masks", None)
    if "gap_completion" in metadata:
        gap_arrays = gap_payload_arrays(gap_valid, gap_indices, gap_masks, roi)
    elif any(v is not None for v in (gap_valid, gap_indices, gap_masks)) or "gap_completion_policy" in metadata:
        raise ValueError("Nearest-fill payload lacks its public declaration")
    else:
        gap_arrays = None
    kwargs = {} if contribution_masks is None else {"contribution_masks": contribution_masks,
                                                   "primary_core_masks": primary_core_masks}
    if "synthetic_extensions" in metadata:
        kwargs.update(synthetic_extensions=extension_records, extension_masks=extension_masks,
                      extension_source_flat_indices=extension_source_flat_indices)
    if gap_arrays is not None:
        kwargs.update(gap_completion=metadata["gap_completion"], gap_pre_fill_valid=gap_valid,
                      gap_source_flat_indices=gap_indices, gap_pre_fill_masks=gap_masks)
    validation = validate_sample(rgb, masks, roi, metadata, **kwargs)
    if validation["status"] != "PASS":
        raise ValueError("Sample validation rejected: " + json.dumps(validation["issues"]))
    metadata["validation"] = validation
    metadata["geometry"] = validation["geometry"]
    name = metadata["id"]
    target = root / "samples" / name
    if target.exists():
        raise FileExistsError(str(target))
    temp = root / "samples" / (".writing_" + name + "_" + uuid.uuid4().hex)
    temp.mkdir()
    image_write(temp / "image.png", rgb)
    packed = np.stack([masks[f].astype(np.uint8) * 255 for f in FACTORS], axis=-1)
    image_write(temp / "masks_rgba.png", packed)
    if contribution_masks is not None:
        np.savez_compressed(temp / "contributions.npz",
                            **{"contribution_" + k: v for k, v in contribution_masks.items()},
                            **{"core_" + k: v for k, v in primary_core_masks.items()})
    if "synthetic_extensions" in metadata:
        np.savez_compressed(temp / "d_extensions.npz", **extension_arrays)
    if gap_arrays is not None:
        np.savez_compressed(temp / "gap_completion.npz", **gap_arrays)
    Image.fromarray(overlay_image(rgb, masks)).save(temp / "overlay.jpg", quality=92)
    metadata["artifact_refs"] = {}
    artifacts = ["image.png", "masks_rgba.png", "overlay.jpg"]
    if contribution_masks is not None:
        artifacts.append("contributions.npz")
    if "synthetic_extensions" in metadata:
        artifacts.append("d_extensions.npz")
    if gap_arrays is not None:
        artifacts.append("gap_completion.npz")
    for item in artifacts:
        pin = file_ref(temp / item)
        pin["path"] = "samples/" + name + "/" + item
        metadata["artifact_refs"][item] = pin
    metadata["artifact_refs"]["ROI.png"] = file_ref(root / "ROI.png", root)
    metadata["mask_channel_order"] = list(FACTORS)
    metadata["mask_encoding"] = "RGBA channels are independent C,F,G,D memberships, not display alpha"
    metadata["artifact_path_base"] = "dataset output root"
    metadata["source_reference_base"] = "Synthesis_Data input root"
    json_write(temp / "metadata.json", metadata)
    # Reopen persisted lossless pixels before publishing a sample directory.
    saved_rgb = np.array(Image.open(temp / "image.png").convert("RGB"))
    saved_masks = np.array(Image.open(temp / "masks_rgba.png"))
    if not np.array_equal(saved_rgb, rgb) or not np.array_equal(saved_masks, packed):
        raise RuntimeError("PNG readback mismatch")
    if "synthetic_extensions" in metadata:
        saved_extensions, saved_indices = read_extension_payload(
            temp / "d_extensions.npz", extension_records, roi.shape)
        if any(not np.array_equal(saved_extensions[k], extension_masks[k]) or
               not np.array_equal(saved_indices[k], extension_source_flat_indices[k]) for k in extension_masks):
            raise RuntimeError("Synthetic extension NPZ readback mismatch")
    if gap_arrays is not None:
        saved_valid, saved_indices, saved_pre_masks = read_gap_payload(temp / "gap_completion.npz", roi)
        if (not np.array_equal(saved_valid, gap_valid) or not np.array_equal(saved_indices, gap_indices) or
                any(not np.array_equal(saved_pre_masks[f], gap_masks[f]) for f in FACTORS)):
            raise RuntimeError("Nearest-fill NPZ readback mismatch")
    os.rename(temp, target)
    return {"id": name, "image_class": metadata["image_class"],
            "metadata_ref": file_ref(target / "metadata.json", root),
            "image_sha256": metadata["artifact_refs"]["image.png"]["sha256"],
            "source": metadata["source"], "scores": metadata["scores"],
            "validation_status": "PASS"}


_WORKER = {}


def worker_init(input_root, output_root, catalog, config):
    global _WORKER
    _WORKER = {"bundle": Bundle(input_root), "output_root": output_root,
               "catalog": catalog, "config": config}


def worker_job(job):
    kind, index = job
    started = time.monotonic()
    try:
        if kind == "positive":
            result = generate_positive(_WORKER["bundle"], _WORKER["catalog"], index, _WORKER["config"])
        else:
            result = generate_negative(_WORKER["bundle"], index, _WORKER["config"])
        entry = publish_sample(_WORKER["output_root"], *result)
        return {"status": "PASS", "seconds": time.monotonic() - started, "entry": entry}
    except Exception as exc:
        import traceback
        return {"status": "FAIL", "job": job, "seconds": time.monotonic() - started,
                "error": type(exc).__name__ + ": " + str(exc), "traceback": traceback.format_exc()}
