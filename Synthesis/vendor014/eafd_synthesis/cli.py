"""Read and verify a saved synthesis sample for the current production pipeline."""

from __future__ import annotations

import json

import numpy as np

from PIL import Image

from .catalog import FACTORS, resolve_ref

from .engine import read_extension_payload, read_gap_payload

from .validation import validate_sample, validate_source_binding

def read_saved_sample(root, entry, source_rows, source_bundle=None):
    meta = json.loads(resolve_ref(root, entry["metadata_ref"]).read_text())
    refs = meta["artifact_refs"]
    for ref in refs.values():
        resolve_ref(root, ref)
    if any(entry[k] != meta[k] for k in ("id", "image_class", "scores", "source")):
        raise ValueError("Manifest entry and sample metadata disagree")
    rgb = np.array(Image.open(resolve_ref(root, refs["image.png"])).convert("RGB"))
    packed = np.array(Image.open(resolve_ref(root, refs["masks_rgba.png"])))
    if packed.shape != (2048, 2048, 4) or not np.isin(packed, [0, 255]).all():
        raise ValueError("Mask PNG is not the four-channel binary contract")
    roi = np.array(Image.open(resolve_ref(root, refs["ROI.png"])).convert("L")) > 0
    masks = {f: packed[:, :, i] > 0 for i, f in enumerate(FACTORS)}
    extra = {}
    source_extra = {}
    extension_records = meta.get("synthetic_extensions", [])
    if "synthetic_extensions" in meta:
        if meta["image_class"] != 1 or "d_extensions.npz" not in refs:
            raise ValueError("Synthetic extension records require positive sample payload")
        extension_masks, extension_indices = read_extension_payload(
            resolve_ref(root, refs["d_extensions.npz"]), extension_records, roi.shape)
    else:
        if "d_extensions.npz" in refs or "D_boundary_completion_policy" in meta:
            raise ValueError("Synthetic extension payload is missing its declaration")
        extension_masks, extension_indices = {}, {}
    extension_extra = {"synthetic_extensions": extension_records, "extension_masks": extension_masks,
                       "extension_source_flat_indices": extension_indices}
    if "gap_completion" in meta:
        if "gap_completion.npz" not in refs or "gap_completion_policy" not in meta:
            raise ValueError("Nearest-fill declaration requires its payload and policy")
        gap_valid, gap_indices, gap_masks = read_gap_payload(
            resolve_ref(root, refs["gap_completion.npz"]), roi)
        gap_extra = {"gap_completion": meta["gap_completion"], "gap_pre_fill_valid": gap_valid,
                     "gap_source_flat_indices": gap_indices, "gap_pre_fill_masks": gap_masks}
        if meta["image_class"] == 0:
            changed = any(not np.array_equal(masks[f], gap_masks[f]) for f in FACTORS)
            if (meta.get("scores_recomputed_from_final_masks") is not False or
                    meta.get("geometry_changed_by_gap_copy") is not changed or
                    meta.get("geometry_changed_by_gap_copy_scope") != "CFGD_factor_masks" or
                    meta.get("surface_coverage_changed_by_gap_copy") is not bool(gap_indices.size)):
                raise ValueError("Negative nearest-fill geometry and inherited-score declarations disagree")
    else:
        if "gap_completion.npz" in refs or "gap_completion_policy" in meta:
            raise ValueError("Nearest-fill artifact lacks its public declaration")
        gap_extra = {}
    if meta.get("schema") == "eafd.synthetic_circular_sample.v2":
        contribution_masks, primary_core_masks = {}, {}
        with np.load(resolve_ref(root, refs["contributions.npz"]), allow_pickle=False) as packed_parts:
            for name in packed_parts.files:
                value = packed_parts[name]
                if value.dtype != np.bool_ or value.shape != (2048, 2048):
                    raise ValueError("Invalid contribution raster encoding")
                if name.startswith("contribution_"):
                    contribution_masks[name[len("contribution_"):]] = value
                elif name.startswith("core_"):
                    primary_core_masks[name[len("core_"):]] = value
                else:
                    raise ValueError("Unexpected contribution artifact field")
        extra = {"contribution_masks": contribution_masks, "primary_core_masks": primary_core_masks}
        if source_bundle is None:
            raise ValueError("Full source masks are required for companion source verification")
        source_masks, source_rois = {}, {}
        for key in {c["donor_key"] for c in meta["contributions"]}:
            _, native_roi, originals = source_bundle.load(key)
            source_rois[key] = native_roi
            source_masks.update({(key, factor): originals[factor] for factor in FACTORS})
        source_extra = {"source_masks": source_masks, "contribution_masks": contribution_masks,
                        "source_rois": source_rois, "scoring_contract": source_bundle.source_score_contract,
                        "scoring_contract_ref": source_bundle.source_score_contract_ref}
        extra.update(extension_extra)
        source_extra.update(extension_extra)
        source_extra["output_image"] = rgb
    if gap_extra:
        if source_bundle is None:
            raise ValueError("Original ROI and masks are required for nearest-fill source verification")
        source_masks = source_extra.setdefault("source_masks", {})
        source_rois = source_extra.setdefault("source_rois", {})
        surface_key = meta["source"]["background" if meta["image_class"] else "negative"]["key"]
        _, native_roi, originals = source_bundle.load(surface_key)
        source_rois[surface_key] = native_roi
        # Background metadata has no factor mask authority. Its native ROI is
        # the required valid-support source; negative originals supply CFGD.
        source_masks.update({(surface_key, f): value for f, value in originals.items()})
        extra.update(gap_extra)
        source_extra.update(gap_extra)
        source_extra["output_image"] = rgb
    check = validate_sample(rgb, masks, roi, meta, **extra)
    if check["status"] != "PASS":
        raise ValueError("Stored sample invariant failed: " + json.dumps(check["issues"]))
    source_check = validate_source_binding(meta, source_rows, **source_extra)
    if source_check["status"] != "PASS":
        raise ValueError("Accepted original score binding failed: " + json.dumps(source_check["issues"]))
    return meta
