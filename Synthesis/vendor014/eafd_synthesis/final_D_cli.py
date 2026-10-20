"""Publish an append-only four-image terminal D preview from verified012.

Only positive D-bearing boundary arcs are completed. Negative samples are copied
byte for byte. Legacy012 claims remain scoped to their preserved parent stage.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image

from .catalog import Bundle
from .engine import overlay_image
from .d_boundary_fill import fill_d_boundary, dense_outer_rim_metrics, radial_rim_metrics
from .seam_damage import ownership_and_targets

FACTORS = "CFGD"
POLICY = {"version": "terminal_positive_D_arc_completion_v1", "max_radial_gap_px": 72.,
          "max_extension_fraction": .9, "native_source_ROI_clearance_px": 24.,
          "refresh_rim_width_px": 16., "refresh_inner_fade_px": 4.,
          "refresh_source_circle_clearance_px": 24.,
          "refresh_synthetic_D_including_gap_descendants": True,
          "negative_policy": "all_parent_sample_files_exact_byte_copy"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path):
    p = Path(path); raw = p.read_bytes()
    return {"path": str(p.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def relative_pin(path, root):
    result = pin(path); result["path"] = str(Path(path).relative_to(root)); return result


def write_json(path, value):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write("\n")


def verify_ref(root, ref):
    p = (Path(root) / ref["path"]).resolve()
    require(Path(root).resolve() in p.parents, "Artifact escapes its dataset root")
    actual = pin(p)
    require(all(actual[k] == ref[k] for k in ("sha256", "bytes")), "Raw pin mismatch: " + str(p))
    return p


def snapshot(root):
    return {str(p.relative_to(root)): pin(p) for p in sorted(root.rglob("*")) if p.is_file()}


def verify_snapshot(root, before):
    require(set(before) == {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}, "Parent file inventory changed")
    for name, ref in before.items():
        require(pin(root / name) == ref, "Immutable parent changed: " + name)


def negative_passthrough(sample, target, out, item):
    """Copy all files, including metadata, without relabelling prior validation."""
    before = snapshot(sample)
    shutil.copytree(sample, target)
    require(set(before) == set(snapshot(target)), "Negative file inventory differs")
    for name, ref in before.items():
        actual = pin(target / name)
        require(all(actual[k] == ref[k] for k in ("sha256", "bytes")), "Negative bytes changed: " + name)
    return {"id": item["id"], "image_class": 0,
            "metadata_ref": relative_pin(target / "metadata.json", out),
            "scores": copy.deepcopy(item["scores"]), "status": "NEGATIVE_ALL_FILES_BYTE_IDENTICAL",
            "new_D_pixels": 0, "all_sample_files_preserved": len(before)}


def publish_positive(bundle, sample, target, out, metadata, roi):
    from .final_D_source import source_guard
    from .final_D_refresh import refresh_rim
    from .final_D_score import recompute_final_D_score
    start = time.monotonic()
    rgb = np.array(Image.open(sample / "image.png").convert("RGB"))
    rgba = np.array(Image.open(sample / "masks_rgba.png").convert("RGBA"))
    require(rgba.shape[:2] == roi.shape and set(np.unique(rgba)) <= {0, 255}, "Parent masks invalid")
    masks = {f: rgba[..., i] > 0 for i, f in enumerate(FACTORS)}
    with np.load(sample / "gap_completion.npz", allow_pickle=False) as z:
        valid, gap_indices = z["pre_fill_valid"].copy(), z["source_flat_indices"].copy()
    owner, base_owner, _, owner_rows, _ = ownership_and_targets(metadata, sample, masks, valid, gap_indices, roi)
    safe, guard_rows = source_guard(bundle.root, metadata, base_owner, masks,
                                    output_clearance_px=POLICY["native_source_ROI_clearance_px"])
    geometry_rgb, final_masks, added, geometry = fill_d_boundary(
        rgb, masks, roi, d_owner_map=owner, source_pure_d_mask=safe,
        max_radial_gap_px=POLICY["max_radial_gap_px"],
        max_extension_fraction=POLICY["max_extension_fraction"], seed=int(metadata.get("seed", 0)))
    target_indices = geometry.pop("_extension_target_flat_indices")
    source_indices = geometry.pop("_extension_source_flat_indices")
    added_owners = geometry.pop("_extension_owner_ids")
    require(np.array_equal(target_indices, np.flatnonzero(added)), "Added D target ordering changed")
    require(source_indices.dtype == np.int32 and safe.ravel()[source_indices].all(), "D completion source outside guarded base D")
    require(np.array_equal(base_owner.ravel()[source_indices], added_owners), "D completion source owner differs")
    require(np.array_equal(geometry_rgb[added], rgb.reshape(-1, 3)[source_indices]), "Geometry RGB source replay differs")
    final_owner = owner.copy(); final_owner[added] = added_owners
    synthetic_D = final_masks["D"] & (base_owner < 0)
    final_rgb, refresh, refresh_stats = refresh_rim(
        rgb, geometry_rgb, final_masks, roi, final_owner, base_owner, safe,
        extension_mask=added, synthetic_D_mask=synthetic_D, rim_width=POLICY["refresh_rim_width_px"],
        inner_fade=POLICY["refresh_inner_fade_px"],
        source_circle_clearance=POLICY["refresh_source_circle_clearance_px"])
    refresh_indices = refresh_stats.pop("_source_flat_indices")
    refresh_alpha = refresh_stats.pop("_alpha")
    refresh_pool = refresh_stats.pop("_source_pool")
    refresh_proposal = refresh_stats.pop("_proposal_rgb")
    assigned_component = refresh_stats.pop("_assigned_component")
    base_component = refresh_stats.pop("_base_component")
    unresolved = refresh_stats.pop("_unresolved_mask")
    # Source eligibility has no brightness cutoff, but seam matching does use
    # RGB MSE. Do not confuse those with invariant final source luminance.
    refresh_stats.pop("source_selection_uses_brightness", None)
    refresh_stats.pop("no_brightness_gain_or_offset", None)
    refresh_stats.update(brightness_threshold_or_damage_classifier_used=False,
                         seam_matching_uses_RGB_MSE=True,
                         no_explicit_brightness_gain_or_offset=True)
    require(not any(k.startswith("_") for k in refresh_stats), "Unrecognized private refresh payload")
    require(refresh_indices.dtype == np.int32 and refresh_indices.shape == (int(refresh.sum()),), "Refresh source shape/type invalid")
    require(refresh_alpha.shape == refresh_indices.shape and np.isfinite(refresh_alpha).all(), "Refresh alpha invalid")
    require(refresh_proposal.shape == (len(refresh_indices), 3) and np.isfinite(refresh_proposal).all(), "Refresh proposal invalid")
    require(unresolved.dtype == bool and unresolved.shape == roi.shape and not unresolved.any(), "Terminal D texture refresh remains unresolved")
    require(((refresh_alpha >= 0) & (refresh_alpha <= 1)).all(), "Refresh alpha outside0..1")
    require(refresh_pool.ravel()[refresh_indices].all(), "Refresh source outside guarded pool")
    require(np.array_equal(final_owner[refresh], base_owner.ravel()[refresh_indices]), "Refresh parent owner mismatch")
    require(np.array_equal(assigned_component[refresh], base_component.ravel()[refresh_indices]), "Refresh source component mismatch")
    a = refresh_alpha[:, None].astype(np.float32)
    replay = np.rint(np.clip(geometry_rgb[refresh].astype(np.float32) * (1-a)
                            + refresh_proposal.astype(np.float32) * a, 0, 255)).astype(np.uint8)
    require(np.array_equal(final_rgb[refresh], replay), "Refresh RGB replay differs")
    require(np.array_equal(final_rgb[~refresh], geometry_rgb[~refresh]), "RGB changed outside refresh")
    require(np.array_equal(final_masks["D"], masks["D"] | added), "D membership differs from declared addition")
    require(all(np.array_equal(final_masks[f], masks[f]) for f in "CFG"), "CFG changed")
    require(not (added & (masks["C"] | masks["F"] | masks["G"])).any(), "New D overlaps protected CFG")
    require(np.array_equal(final_rgb[masks["C"] | masks["F"] | masks["G"]], rgb[masks["C"] | masks["F"] | masks["G"]]), "Protected CFG RGB changed")
    require(not final_rgb[~roi].any(), "Final RGB outside ROI")
    dense = dense_outer_rim_metrics(masks["D"], roi, filled_d=final_masks["D"])
    radial, _ = radial_rim_metrics(final_masks["D"], roi)
    require(dense["dense_zero_gap"] and radial["strict_zero_rim"], "Final D-bearing arc retains outer gap")
    scored = recompute_final_D_score(bundle, sample, roi, final_masks, added, source_indices,
                                      geometry_provenance=geometry)

    target.mkdir(); shutil.copytree(sample, target / "parent012")
    shutil.copy2(sample / "image.png", target / "before_terminal_D.png")
    shutil.copy2(sample / "masks_rgba.png", target / "before_terminal_D_masks_rgba.png")
    shutil.copy2(sample / "metadata.json", target / "parent012_metadata.json")
    Image.fromarray(geometry_rgb).save(target / "after_geometry_before_refresh.png")
    Image.fromarray(final_rgb).save(target / "image.png")
    encoded = np.stack([final_masks[f].astype(np.uint8)*255 for f in FACTORS], axis=-1)
    Image.fromarray(encoded).save(target / "masks_rgba.png")
    Image.fromarray(overlay_image(final_rgb, final_masks)).save(target / "overlay.jpg", quality=92)
    Image.fromarray(added.astype(np.uint8)*255).save(target / "added_D.png")
    Image.fromarray(refresh.astype(np.uint8)*255).save(target / "refreshed_D.png")
    with (target / "terminal_D_completion.npz").open("xb") as f:
        np.savez_compressed(f, pre_extension_D=masks["D"], extension_mask=added,
            source_flat_indices=source_indices, target_flat_indices=target_indices,
            source_owner_ids=added_owners,
            original_base_pure_D=(base_owner >= 0) & masks["D"] & ~(masks["C"] | masks["F"] | masks["G"]),
            source_guarded_pure_D=safe,
            pre_extension_owner_map=owner, original_base_owner_map=base_owner, final_owner_map=final_owner,
            synthetic_D_mask=synthetic_D, refresh_mask=refresh,
            refresh_source_flat_indices=refresh_indices, refresh_alpha=refresh_alpha,
            refresh_source_pool=refresh_pool, refresh_proposal_rgb=refresh_proposal,
            refresh_assigned_component_ids=assigned_component,
            original_base_component_ids=base_component, refresh_unresolved_mask=unresolved)
    fresh = {k: copy.deepcopy(metadata[k]) for k in
        ("id", "image_class", "seed", "source", "C_requested", "input_manifest_sha256",
         "split", "source_reference_base") if k in metadata}
    fresh.update(schema="eafd.terminal_D_completed_preview.v1", mask_channel_order=list(FACTORS),
        mask_encoding="RGBA channels each binary0/255", artifact_path_base="dataset_root",
        scores=scored["scores"], final_score_evidence=scored["final_score_evidence"],
        parent_generation_config_sha256=metadata.get("config_sha256"),
        score_update_proof=scored["score_update_proof"], score_is_calibrated_probability=False,
        physical_ground_truth_claimed=False, unmarked_pixels_are_exhaustive_physical_negative_GT=False,
        parent_stages={"parent012_metadata_ref": relative_pin(target/"parent012_metadata.json", out),
            "parent012_image_ref": relative_pin(target/"before_terminal_D.png", out),
            "parent012_masks_ref": relative_pin(target/"before_terminal_D_masks_rgba.png", out),
            "validation_and_RGB_claims_apply_to": "preserved012stage_only_not_terminal013",
            "original_parent_validation": copy.deepcopy(metadata["validation"]),
            "all_parent_sample_files_preserved_under": str((target/"parent012").relative_to(out))},
        terminal_D_completion={"policy": copy.deepcopy(POLICY), "new_D_pixels": int(added.sum()),
            "new_D_membership_origin": "positive_D_bearing_arc_outer_gap_completion",
            "whole_circle_D_added": False, "source_coordinate_frame": "before_terminal_D.png",
            "geometry": geometry, "after_dense_original_reference": dense, "after_radial": radial,
            "source_guard": guard_rows, "owner_rows": owner_rows, "refresh": refresh_stats,
            "refresh_RGB_original_D_in_scope": True, "RGB_exact_copy_claim_after_fade": False,
            "CFG_masks_unchanged": True, "CFG_RGB_unchanged": bool(np.array_equal(final_rgb[masks["C"]|masks["F"]|masks["G"]],rgb[masks["C"]|masks["F"]|masks["G"]])),
            "payload_ref": relative_pin(target/"terminal_D_completion.npz", out)},
        geometry={"shape_hw": list(roi.shape), "ROI_pixels": int(roi.sum()),
                  "factor_pixels": {f: int(final_masks[f].sum()) for f in FACTORS}},
        validation={"status": "PASS_TERMINAL_D_RGB_REPLAY_GEOMETRY_AND_SOURCE_CONFIDENCE_SCORE",
            "parent_raw_refs_verified": True, "positive_D_only_membership_added": True,
            "final_score_recomputed": True, "independent_audit_required": True,
            "physical_or_visual_realism_certified": False})
    fresh["artifact_refs"] = {str(p.relative_to(target)): relative_pin(p, out) for p in sorted(target.rglob("*")) if p.is_file()}
    fresh["artifact_refs"]["ROI.png"] = relative_pin(out/"ROI.png", out)
    write_json(target/"metadata.json", fresh)
    require(np.array_equal(np.array(Image.open(target/"image.png").convert("RGB")), final_rgb), "Saved RGB readback differs")
    require(np.array_equal(np.array(Image.open(target/"masks_rgba.png").convert("RGBA")), encoded), "Saved masks readback differs")
    with np.load(target/"terminal_D_completion.npz", allow_pickle=False) as z:
        require(np.array_equal(z["extension_mask"], added) and np.array_equal(z["refresh_source_flat_indices"], refresh_indices), "Saved proof readback differs")
    return {"id": metadata["id"], "image_class": 1, "metadata_ref": relative_pin(target/"metadata.json", out),
        "scores": fresh["scores"], "new_D_pixels": int(added.sum()), "refreshed_D_pixels": int(refresh.sum()),
        "status": fresh["validation"]["status"], "seconds": time.monotonic()-start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    parent, out = args.input.resolve(), args.output.resolve()
    require(not out.exists() and parent not in out.parents and out not in parent.parents, "Output must be a fresh independent directory")
    manifest = json.loads((parent/"manifest.json").read_text())
    require(manifest.get("status") == "PASS_BOUNDED_SEAM_REPAIR_REPLAY_PARENT_UNCHANGED", "Verified012 parent required")
    items = manifest["samples"]
    require(len(items) == 4 and len({r["id"] for r in items}) == 4, "Only approved four-image preview supported")
    require(sorted(r["image_class"] for r in items) == [0,0,1,1], "Exactly two positives and two negatives required")
    before = snapshot(parent); bundle = Bundle(args.input_root)
    out.mkdir(); (out/"samples").mkdir(); shutil.copy2(parent/"ROI.png", out/"ROI.png")
    roi = np.array(Image.open(out/"ROI.png").convert("L")) > 0
    rows=[]
    for item in items:
        mp = verify_ref(parent, item["metadata_ref"]); meta=json.loads(mp.read_text())
        require(meta["id"] == item["id"] and meta["image_class"] == item["image_class"], "Sample identity mismatch")
        require(meta["scores"] == item["scores"], "Manifest score mismatch")
        require(meta["input_manifest_sha256"] == bundle.manifest_ref["sha256"], "Source bundle changed")
        for ref in meta["artifact_refs"].values(): verify_ref(parent, ref)
        target = out/"samples"/meta["id"]
        row = negative_passthrough(mp.parent, target, out, item) if not meta["image_class"] else publish_positive(bundle, mp.parent, target, out, meta, roi)
        rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
    verify_snapshot(parent, before)
    write_json(out/"manifest.json", {"schema": "eafd.terminal_D_preview.v1",
        "status": "PASS_BOUNDED_TERMINAL_D_COMPLETION_AND_SCORE_REPLAY_PARENT_UNCHANGED",
        "parent_manifest_ref": pin(parent/"manifest.json"), "input_bundle_manifest_ref": copy.deepcopy(bundle.manifest_ref),
        "policy": POLICY, "samples": rows, "parent_files_unchanged": len(before),
        "production_22000_started": False, "code_refs": [pin(p) for p in sorted(Path(__file__).parent.glob("*.py"))],
        "limitations": ["Bounded two-positive/two-negative preview; no production quality certification.",
            "D RGB within declared terminal refresh changes; original brightness is not invariant.",
            "Parent012 validations apply only to preserved parent stages."]})


if __name__ == "__main__":
    main()
