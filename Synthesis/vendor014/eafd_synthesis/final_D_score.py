#!/usr/bin/env python3
"""Re-score a bounded013 final D extension from verified012/011 confidence.

This is a library/explicit preview CLI, not a generator or dataset publisher.
Existing candidate files are read only. RGB-only refresh has no score effect.
Import with the unchanged eafd_synthesis scoring package on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

FACTORS = "CFGD"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pin(path):
    p = Path(path)
    raw = p.read_bytes()
    return {"path": str(p.resolve()), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _check_pin(path, ref):
    actual = _pin(path)
    _require(isinstance(ref, dict) and all(actual[k] == ref.get(k) for k in ("sha256", "bytes")),
             "Raw pin mismatch: " + str(path))
    return actual


def _array_pin(array):
    a = np.ascontiguousarray(array)
    return {"shape": list(a.shape), "dtype": a.dtype.str,
            "bytes": a.nbytes, "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def _same_tree(actual, expected, name):
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and actual.keys() == expected.keys(), name + " keys differ")
        for key in expected:
            _same_tree(actual[key], expected[key], name + "." + str(key))
    elif isinstance(expected, list):
        _require(isinstance(actual, list) and len(actual) == len(expected), name + " list differs")
        for i, value in enumerate(expected):
            _same_tree(actual[i], value, name + "[" + str(i) + "]")
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        _require(isinstance(actual, (float, int)) and not isinstance(actual, bool)
                 and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), name + " numeric value differs")
    else:
        _require(actual == expected, name + " differs")


def _bool(mask, shape, name):
    _require(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 2
             and (shape is None or mask.shape == shape), name + " must be Boolean HW")
    return mask


def _negative_score_binding(scores, row):
    """Portable negatives keep factor and combined authority in separate fields."""
    _same_tree(scores["factor_scores"], row["primary_scores"]["factor_scores"], "Negative source factor_scores")
    for key in ("weighted_sum", "weighted_sum_normalized_by_fixed_maximum"):
        _same_tree(scores[key], row["combined_score"][key], "Negative source " + key)
    _require(scores.get("label_policy") == "negative_original_score_inheritance", "Negative inheritance policy changed")


def _source_region_partition(confidence, old_D):
    labels = np.full(old_D.shape, -1, np.int32)
    for index, region in enumerate(confidence["regions"]):
        mask = _bool(region["mask"], old_D.shape, "D confidence region")
        _require(mask.any() and not np.any(mask & (~old_D | (labels >= 0))),
                 "D confidence regions do not partition original D")
        _require(np.all(confidence["values"][mask] == region["confidence"]),
                 "D region confidence/map mismatch")
        labels[mask] = index
    _require(np.array_equal(labels >= 0, old_D), "Original D lacks complete confidence authority")
    return labels


def append_final_D_confidence(old_masks, roi, final_masks, confidence_maps,
                              new_D_mask, source_flat_indices, *, base_D_by_parent,
                              extension_id, parent_metadata_ref, geometry_provenance=None):
    """Append explicit new-membership regions; never mutate supplied masks/maps.

    Source indices refer to immutable parent-output pixel centers, in row-major
    new_D_mask order. They must select pure original transformed D contributions.
    The copied numerical confidence retains its source contribution/raw refs.
    Full final geometry is separately checked by the caller's closure proof.
    """
    _bool(roi, None, "ROI")
    _require(set(old_masks) == set(final_masks) == set(FACTORS), "Exactly CFGD masks required")
    for f in FACTORS:
        _bool(old_masks[f], roi.shape, "Parent " + f)
        _bool(final_masks[f], roi.shape, "Final " + f)
        _require(not np.any(old_masks[f] & ~roi) and not np.any(final_masks[f] & ~roi), "Factor outside ROI")
    for f in "CFG":
        _require(np.array_equal(old_masks[f], final_masks[f]), "013 must preserve " + f + " exactly")
    added = _bool(new_D_mask, roi.shape, "New D")
    occupied = np.logical_or.reduce([old_masks[f] for f in FACTORS])
    _require(not np.any(added & (~roi | occupied)), "New D must be unlabelled in-ROI parent pixels")
    _require(np.array_equal(final_masks["D"], old_masks["D"] | added), "Final D is not parent D plus declared additions")
    target = np.flatnonzero(added)
    sources = source_flat_indices
    _require(isinstance(sources, np.ndarray) and sources.dtype == np.int32 and sources.shape == (len(target),),
             "New D source indices must be int32[N] in row-major target order")
    _require(not np.any(sources < 0) and not np.any(sources >= roi.size), "New D source index outside canvas")
    _require(isinstance(extension_id, str) and extension_id, "New D extension identity required")
    _require(isinstance(parent_metadata_ref, dict) and len(parent_metadata_ref.get("sha256", "")) == 64,
             "Raw parent metadata reference required")
    D = confidence_maps["D"]
    _require(isinstance(D["values"], np.ndarray) and D["values"].shape == roi.shape
             and np.issubdtype(D["values"].dtype, np.floating), "Invalid parent D confidence map")
    region_ids = _source_region_partition(D, old_masks["D"])
    base_owners = np.full(roi.shape, -1, np.int32)
    parent_ids = sorted(base_D_by_parent)
    cfg = old_masks["C"] | old_masks["F"] | old_masks["G"]
    for index, cid in enumerate(parent_ids):
        base = _bool(base_D_by_parent[cid], roi.shape, "Original D contribution")
        _require(not np.any(base & ~old_masks["D"]) and not np.any(base & (base_owners >= 0)),
                 "Original D contribution support/owner conflict")
        base_owners[base] = index
    _require(np.all((base_owners.ravel()[sources] >= 0) & ~cfg.ravel()[sources]),
             "New D sources must be pure original transformed D, not old extensions or quilt copies")
    result = {f: {"values": confidence_maps[f]["values"].copy(),
                   "regions": [dict(r, mask=r["mask"].copy(), source_ref=copy.deepcopy(r["source_ref"]))
                               for r in confidence_maps[f]["regions"]]} for f in "FGD"}
    existing_ids = {r["id"] for r in result["D"]["regions"]}
    region_details = []
    selected = region_ids.ravel()[sources]
    for index in np.unique(selected):
        _require(index >= 0, "Copied D source has no confidence authority")
        parent = D["regions"][int(index)]
        selected_rows = np.flatnonzero(selected == index)
        support = np.zeros_like(roi)
        support.ravel()[target[selected_rows]] = True
        parent_cid = parent["source_ref"].get("contribution_id")
        _require(parent_cid in parent_ids and np.all(base_owners.ravel()[sources[selected_rows]] == parent_ids.index(parent_cid)),
                 "Source confidence contribution and source raster owner disagree")
        identity = "final_D_completion:" + extension_id + ":" + parent["id"]
        _require(identity not in existing_ids, "Duplicate final D confidence region identity")
        ref = copy.deepcopy(parent["source_ref"])
        ref.update(membership_origin="post_quilt_final_D_boundary_completion",
                   extension_id=extension_id, parent_confidence_region_id=parent["id"],
                   parent_metadata_ref=copy.deepcopy(parent_metadata_ref),
                   source_coordinate_frame="pre_final_D_completion_output_pixels",
                   source_selection="pure_original_transformed_D_same_parent",
                   original_source_mask_pixels_not_increased=True,
                   synthetic_membership_pixels_added=int(support.sum()),
                   source_flat_indices_sha256=_array_pin(sources[selected_rows])["sha256"],
                   extension_region_sha256=_array_pin(support)["sha256"])
        result["D"]["regions"].append({"id": identity, "mask": support,
            "confidence": parent["confidence"], "source_ref": ref})
        result["D"]["values"][support] = D["values"].ravel()[sources[selected_rows]]
        region_details.append({"id": identity, "parent_contribution_id": parent_cid,
                               "parent_confidence_region_id": parent["id"],
                               "pixels": int(support.sum()), "confidence": float(parent["confidence"]),
                               "confidence_weighted_pixels": float(support.sum() * parent["confidence"])})
    _source_region_partition(result["D"], final_masks["D"])
    proof = {"new_D_pixels": len(target), "new_D_mask": _array_pin(added),
             "source_flat_indices": _array_pin(sources), "regions": region_details,
             "confidence_weighted_pixels_added": math.fsum(r["confidence_weighted_pixels"] for r in region_details),
             "coordinate_frame": "pre_final_D_completion_output_pixels",
             "native_source_mask_pixels_added": 0, "CFGD_sources_reweighted_or_refitted": False,
             "geometry_provenance": copy.deepcopy(geometry_provenance)}
    return result, proof


def recompute_final_D_score(bundle, parent_sample_dir, roi, final_masks, new_D_mask,
                            source_flat_indices, *, extension_id="final_D_boundary_013",
                            geometry_provenance=None):
    """Return JSON-safe scores/final_score_evidence/score_update_proof only.

    The function writes nothing. Pass a verified current Bundle, immutable012
    sample directory, its ROI, final CFGD masks and new D/source-index arrays.
    Both positives must first reproduce original scores and complete evidence.
    Negatives require unchanged CFGD and inherit their exact source scores.
    """
    from eafd_synthesis.confidence_inputs import build_final_score_inputs
    from eafd_synthesis.final_scoring import final_mask_scores
    from eafd_synthesis.catalog import resolve_ref, WEIGHTS

    sample = Path(parent_sample_dir).resolve()
    metadata_path = sample / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    _require(metadata.get("input_manifest_sha256") == bundle.manifest_ref["sha256"], "Source bundle manifest binding changed")
    manifest = json.loads((bundle.root / "manifest.json").read_text())
    resolve_ref(bundle.root, next(r for r in manifest["files"] if r["path"] == "metadata.json"))
    refs = metadata["artifact_refs"]
    input_refs = {"parent_metadata": _pin(metadata_path)}
    for name in ("image.png", "masks_rgba.png"):
        input_refs[name] = _check_pin(sample / name, refs[name])
    roi_path = sample.parent.parent / "ROI.png"
    input_refs["ROI.png"] = _check_pin(roi_path, refs["ROI.png"])
    saved_roi = np.asarray(Image.open(roi_path).convert("L")) > 0
    _bool(roi, saved_roi.shape, "ROI")
    _require(np.array_equal(saved_roi, roi), "Parent ROI changed")
    rgba = np.asarray(Image.open(sample / "masks_rgba.png").convert("RGBA"))
    _require(metadata.get("mask_channel_order") == list(FACTORS) and set(np.unique(rgba)) <= {0, 255}, "Parent CFGD encoding invalid")
    old_masks = {f: rgba[..., i] > 0 for i, f in enumerate(FACTORS)}
    proof = {"schema": "eafd.final_D_score_update.v1", "status": "PASS", "id": metadata["id"],
             "parent_scores": copy.deepcopy(metadata["scores"]), "input_refs": input_refs,
             "input_manifest_ref": copy.deepcopy(bundle.manifest_ref),
             "source_score_contract_ref": copy.deepcopy(bundle.source_score_contract_ref),
             "RGB_refresh_changes_scores": False, "confidence_is_calibrated_probability": False,
             "positive_score_policy_unchanged": True}
    if metadata["image_class"] == 0:
        _require(set(final_masks) == set(FACTORS) and all(np.array_equal(old_masks[f], final_masks[f]) for f in FACTORS),
                 "Negative CFGD masks must be unchanged")
        _bool(new_D_mask, roi.shape, "Negative new D")
        _require(not new_D_mask.any() and isinstance(source_flat_indices, np.ndarray)
                 and source_flat_indices.dtype == np.int32 and source_flat_indices.shape == (0,), "Negative has no new D membership")
        source_key = metadata["source"]["negative"]["key"]
        _negative_score_binding(metadata["scores"], bundle.rows[source_key])
        proof.update(image_class=0, original_score_reproduction="EXACT_SOURCE_INHERITANCE", new_D_pixels=0,
                     all_scores_preserved=True, negative_source_metadata_ref=bundle.rows[source_key]["portable_metadata_ref"],
                     code_ref=_pin(Path(__file__)))
        return {"scores": copy.deepcopy(metadata["scores"]),
                "final_score_evidence": copy.deepcopy(metadata.get("final_score_evidence")), "score_update_proof": proof}
    _require(metadata["image_class"] == 1, "Unknown image class")
    arrays = {}
    for name in ("contributions.npz", "d_extensions.npz", "gap_completion.npz"):
        input_refs[name] = _check_pin(sample / name, refs[name])
        with np.load(sample / name, allow_pickle=False) as data:
            arrays[name] = {key: data[key].copy() for key in data.files}
    contributions = metadata["contributions"]
    for c in contributions:
        _same_tree(c["source_score_contract_ref"], bundle.source_score_contract_ref, "Source score contract")
    components = {c["contribution_id"]: arrays["contributions.npz"]["contribution_" + c["contribution_id"]]
                  for c in contributions}
    ext = metadata["synthetic_extensions"]
    gap = arrays["gap_completion.npz"]
    C, FGD = build_final_score_inputs(bundle, contributions, components, old_masks, roi,
        synthetic_extensions=ext,
        extension_masks={r["extension_id"]: arrays["d_extensions.npz"]["extension_" + r["extension_id"]] for r in ext},
        extension_source_flat_indices={r["extension_id"]: arrays["d_extensions.npz"]["source_flat_indices_" + r["extension_id"]] for r in ext},
        gap_completion=metadata["gap_completion"], gap_pre_fill_valid=gap["pre_fill_valid"],
        gap_source_flat_indices=gap["source_flat_indices"],
        gap_pre_fill_masks={f: gap["pre_fill_mask_" + f] for f in FACTORS})
    reproduced = final_mask_scores(old_masks, roi, C, FGD, bundle.source_score_contract)
    _same_tree(reproduced["scores"], metadata["scores"], "Original score reproduction")
    _same_tree(reproduced["evidence"], metadata["final_score_evidence"], "Original complete score evidence reproduction")
    updated_FGD, addition = append_final_D_confidence(old_masks, roi, final_masks, FGD,
        new_D_mask, source_flat_indices,
        base_D_by_parent={c["contribution_id"]: components[c["contribution_id"]] for c in contributions if c["factor"] == "D"},
        extension_id=extension_id, parent_metadata_ref=input_refs["parent_metadata"],
        geometry_provenance=geometry_provenance)
    scored = final_mask_scores(final_masks, roi, C, updated_FGD, bundle.source_score_contract)
    for f in "CFG":
        _same_tree(scored["scores"]["factor_scores"][f], metadata["scores"]["factor_scores"][f], "Preserved " + f + " score")
        _same_tree(scored["evidence"]["factor_measurements"][f], metadata["final_score_evidence"]["factor_measurements"][f], "Preserved " + f + " evidence")
    expected_delta = addition["confidence_weighted_pixels_added"] / int(roi.sum())
    actual_delta = scored["scores"]["factor_scores"]["D"] - metadata["scores"]["factor_scores"]["D"]
    _require(math.isclose(actual_delta, expected_delta, rel_tol=0, abs_tol=1e-12), "New D score delta differs from copied confidence-weighted area/ROI")
    _require(math.isclose(scored["scores"]["weighted_sum"] - metadata["scores"]["weighted_sum"],
                         expected_delta * WEIGHTS["D"], rel_tol=0, abs_tol=1e-12), "Weighted sum delta differs from fixed D weight")
    proof.update(image_class=1, original_score_reproduction="PASS_COMPLETE_SCORES_AND_EVIDENCE", CFG_scores_and_evidence_preserved=True,
                 **addition, D_score_delta=actual_delta, expected_D_score_delta=expected_delta,
                 weighted_sum_delta=scored["scores"]["weighted_sum"]-metadata["scores"]["weighted_sum"],
                 code_ref=_pin(Path(__file__)))
    return {"scores": scored["scores"], "final_score_evidence": scored["evidence"], "score_update_proof": proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--parent-sample", type=Path, required=True)
    parser.add_argument("--final-masks", type=Path, required=True, help="CFGD binary RGBA PNG")
    parser.add_argument("--extension-npz", type=Path, required=True, help="new_D_mask boolHW and source_flat_indices int32N")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _require(not args.output.exists(), "Output is exclusive; choose a new path")
    from eafd_synthesis.catalog import Bundle
    bundle = Bundle(args.bundle)
    roi = np.asarray(Image.open(args.parent_sample.parent.parent / "ROI.png").convert("L")) > 0
    rgba = np.asarray(Image.open(args.final_masks).convert("RGBA"))
    _require(set(np.unique(rgba)) <= {0, 255}, "Final masks must be binary")
    masks = {f: rgba[..., i] > 0 for i, f in enumerate(FACTORS)}
    with np.load(args.extension_npz, allow_pickle=False) as z:
        added, source = z["new_D_mask"].copy(), z["source_flat_indices"].copy()
    result = recompute_final_D_score(bundle, args.parent_sample, roi, masks, added, source)
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False); handle.write("\n")
    print(json.dumps({"status": "PASS", "output": str(args.output), "scores": result["scores"]}))


if __name__ == "__main__":
    main()
