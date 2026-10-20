"""Bounded, append-only seam refinement of an already verified saved dataset.

Generation/source-binding claims belong to the immutable parent pre_repair RGB.
The terminal RGB is separately reproduced from the declared repair proof.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .engine import overlay_image
from .seam_normal import repair_sample
from .seam_damage import ownership_and_targets, repair_group, solve


def pin(path):
    raw = Path(path).read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def write_json(path, value):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def verify_ref(root, ref):
    p = (root / ref["path"]).resolve()
    if root.resolve() not in p.parents:
        raise ValueError("Parent artifact path outside dataset")
    got = pin(p)
    if (got["sha256"], got["bytes"]) != (ref["sha256"], ref["bytes"]):
        raise ValueError("Parent raw pin mismatch: " + str(p))
    return p


def repair_one(parent, out, item, roi):
    start = time.monotonic()
    mp = verify_ref(parent, item["metadata_ref"])
    meta = json.loads(mp.read_text())
    for ref in meta["artifact_refs"].values():
        verify_ref(parent, ref)
    sample = mp.parent
    rgb = np.array(Image.open(sample / "image.png").convert("RGB"))
    rgba = np.array(Image.open(sample / "masks_rgba.png"))
    masks = {f: rgba[..., i] > 0 for i, f in enumerate("CFGD")}
    with np.load(sample / "gap_completion.npz", allow_pickle=False) as z:
        valid = z["pre_fill_valid"].copy()
        gap_indices = z["source_flat_indices"].copy()
    normal_out, normal, normal_stats = repair_sample(
        rgb, masks, valid, roi, meta["gap_completion"]["patches"])
    normal_indices = normal_stats.pop("_source_flat_indices")
    normal_alpha = normal_stats.pop("_alpha")
    normal_proposal = normal_stats.pop("_proposal_normal_rgb")
    owner, base_owner, requested_D, owners, D_geometry = ownership_and_targets(
        meta, sample, masks, valid, gap_indices, roi)
    bits = sum(masks[f].astype(np.uint8) * (1 << i) for i, f in enumerate("CFGD"))
    repaired_D_rgb = rgb.copy()
    D_map = np.full(roi.shape, -1, np.int32)
    groups = []
    for oi in np.unique(owner[requested_D]):
        for bit in np.unique(bits[requested_D & (owner == oi)]):
            group = (owner == oi) & (bits == bit)
            requested = requested_D & group
            mapped, info = repair_group(rgb, repaired_D_rgb, group, requested,
                                        (base_owner == oi) & group, int(oi), int(bit))
            groups.append(info)
            if mapped is not None:
                D_map[requested] = mapped[requested]
    repaired_D = D_map >= 0
    assert not (normal & repaired_D).any()
    assert not (normal & (bits != 0)).any()
    assert not (repaired_D & ~masks["D"]).any()
    assert np.array_equal(owner[repaired_D], owner.ravel()[D_map[repaired_D]])
    assert np.array_equal(bits[repaired_D], bits.ravel()[D_map[repaired_D]])
    D_proposal = np.zeros_like(rgb, np.float32)
    D_poisson = []
    for oi in np.unique(owner[repaired_D]):
        for bit in np.unique(bits[repaired_D & (owner == oi)]):
            group = (owner == oi) & (bits == bit)
            r = repaired_D & group
            pool = (base_owner == oi) & group & ~ndi.binary_dilation(requested_D & group, iterations=2)
            values, detail = solve(rgb, r, group, pool, D_map[r])
            detail.update(owner=int(oi), bitset=int(bit), pixels=int(r.sum()))
            D_proposal[r] = values
            D_poisson.append(detail)
    D_alpha = np.minimum(ndi.distance_transform_edt(repaired_D) / 2., 1.).astype(np.float32)
    a = D_alpha[repaired_D, None]
    repaired_D_rgb[repaired_D] = np.rint(np.clip(
        rgb[repaired_D].astype(np.float32) * (1-a) + D_proposal[repaired_D] * a, 0, 255)).astype(np.uint8)
    final = normal_out.copy()
    final[repaired_D] = repaired_D_rgb[repaired_D]
    repair = normal | repaired_D
    src_map = np.full(roi.shape, -1, np.int32)
    src_map[normal] = normal_indices
    src_map[repaired_D] = D_map[repaired_D]
    alpha_map = np.ones(roi.shape, np.float32)
    alpha_map[normal] = normal_alpha
    alpha_map[repaired_D] = D_alpha[repaired_D]
    proposal = rgb.astype(np.float32)
    proposal[normal] = normal_proposal
    proposal[repaired_D] = D_proposal[repaired_D]
    blend = np.rint(np.clip(rgb[repair].astype(np.float32) *
                           (1 - alpha_map[repair, None]) +
                           proposal[repair] * alpha_map[repair, None], 0, 255)).astype(np.uint8)
    assert np.array_equal(blend, final[repair])
    assert np.array_equal(final[~repair], rgb[~repair])
    assert not (repair & ~roi).any()
    sid = meta["id"]
    target = out / "samples" / sid
    target.mkdir()
    shutil.copy2(sample / "image.png", target / "pre_repair.png")
    shutil.copy2(mp, target / "parent_metadata.json")
    for name in ("masks_rgba.png", "contributions.npz", "gap_completion.npz", "d_extensions.npz"):
        if (sample / name).exists():
            shutil.copy2(sample / name, target / name)
    Image.fromarray(final).save(target / "image.png")
    Image.fromarray(overlay_image(final, masks)).save(target / "overlay.jpg", quality=92)
    np.savez_compressed(target / "repair.npz", repair_mask=repair,
                        authorized_normal=normal, authorized_D=requested_D,
                        source_flat_indices=src_map[repair], alpha=alpha_map[repair],
                        proposal_rgb=proposal[repair])
    Image.fromarray(repair.astype(np.uint8) * 255).save(target / "repaired_area.png")
    Image.fromarray((requested_D & ~repaired_D).astype(np.uint8) * 255).save(target / "unresolved_D.png")
    new = copy.deepcopy(meta)
    new["parent_validation"] = new.pop("validation")
    new["seam_repair"] = {
        "schema": "eafd.saved_seam_repair.v1",
        "blend_rule": "float32_alpha_clip_rint_uint8",
        "proposal_kind": "normal_and_D_Poisson",
        "RGB_evidence_scope": "pre_repair.png",
        "parent_metadata_ref": pin(target / "parent_metadata.json"),
        "pre_repair_image_ref": pin(target / "pre_repair.png"),
        "payload_ref": pin(target / "repair.npz"),
        "normal": normal_stats, "D_geometry": D_geometry,
        "D_owners": owners, "D_groups": groups,
        "D_poisson": D_poisson,
        "normal_repaired_pixels": int(normal.sum()),
        "D_repaired_pixels": int(repaired_D.sum()),
        "D_unresolved_pixels": int((requested_D & ~repaired_D).sum()),
        "changed_RGB_pixels": int(np.any(final != rgb, axis=-1).sum()),
        "mask_geometry_unchanged": True, "score_values_unchanged": True,
        "source_RGBA_copy_and_pre_fill_hash_claims_apply_to": "pre_repair.png only",
        "whole_final_original_valid_RGB_immutable_claim": False,
        "damage_brightness_gain_applied": False,
        "D_mean_luma_change_in_repair": float(np.mean((final[repaired_D].astype(np.float64)-rgb[repaired_D]) *
                                                     np.array([.2126, .7152, .0722]), axis=0).sum()) if repaired_D.any() else 0.,
        "physical_or_visual_realism_certified": False,
    }
    new["artifact_refs"] = {}
    for p in sorted(target.iterdir()):
        ref = pin(p)
        ref["path"] = str(p.relative_to(out))
        new["artifact_refs"][p.name] = ref
    ref = pin(out / "ROI.png"); ref["path"] = "ROI.png"
    new["artifact_refs"]["ROI.png"] = ref
    new["validation"] = {"status": "PASS_REPAIR_RGB_REPLAY_SAME_MASKS_AND_SCORE_AUTHORITY",
                         "parent_raw_refs_verified": True, "exact_replay": True,
                         "independent_audit_required": True}
    assert new["scores"] == meta["scores"]
    assert new.get("final_score_evidence") == meta.get("final_score_evidence")
    write_json(target / "metadata.json", new)
    assert np.array_equal(np.array(Image.open(target / "image.png").convert("RGB")), final)
    assert np.array_equal(np.array(Image.open(target / "masks_rgba.png")), rgba)
    ref = pin(target / "metadata.json"); ref["path"] = str((target / "metadata.json").relative_to(out))
    result = {"id": sid, "image_class": meta["image_class"], "metadata_ref": ref,
              "scores": new["scores"], "seconds": time.monotonic() - start,
              "normal_repaired_pixels": int(normal.sum()), "D_repaired_pixels": int(repaired_D.sum()),
              "unresolved_D_pixels": int((requested_D & ~repaired_D).sum())}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    parent, out = args.input.resolve(), args.output.resolve()
    manifest = json.loads((parent / "manifest.json").read_text())
    if manifest["status"] != "PASS_REQUESTED_COUNTS_AND_SAVED_PIXEL_LABEL_VERIFICATION":
        raise ValueError("Parent generation did not pass saved artifact verification")
    if not 1 <= len(manifest["samples"]) <= 4:
        raise ValueError("This command is restricted to the approved four-image preview")
    before = {str(p): pin(p) for p in parent.rglob("*") if p.is_file()}
    out.mkdir(exist_ok=False)
    (out / "samples").mkdir()
    shutil.copy2(parent / "ROI.png", out / "ROI.png")
    roi = np.array(Image.open(out / "ROI.png").convert("L")) > 0
    rows = [repair_one(parent, out, row, roi) for row in manifest["samples"]]
    for path, ref in before.items():
        if pin(path) != ref:
            raise ValueError("Parent artifact changed during seam repair")
    write_json(out / "manifest.json", {
        "schema": "eafd.seam_repaired_preview.v1",
        "status": "PASS_BOUNDED_SEAM_REPAIR_REPLAY_PARENT_UNCHANGED",
        "parent_manifest_ref": pin(parent / "manifest.json"),
        "source_generation_scope": "previous verified actual011 four images",
        "samples": rows, "parent_files_unchanged": len(before),
        "production_22000_started": False,
        "code_refs": [pin(p) for p in sorted(Path(__file__).parent.glob("*.py"))],
        "limitations": ["Preview only; visual realism requires inspection.",
                        "Unrepairable same-owner D regions remain explicit, never filled with normal RGB.",
                        "All original source-binding RGB statements apply to pre_repair.png."]})


if __name__ == "__main__":
    main()
