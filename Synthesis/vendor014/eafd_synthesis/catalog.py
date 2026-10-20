"""Read only the current portable bundle; never search historical mask paths."""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

FACTORS = ("C", "F", "G", "D")
WEIGHTS = dict(zip(FACTORS, (5.3907350237794, 2.3103150101911716,
                           2.3103150101911716, 0.7701050033970571)))
EXPECTED_COUNTS = {"Frozen": 327, "negative": 145, "Background": 90}


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_ref(path, root=None):
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(p.relative_to(root) if root else p),
            "sha256": h.hexdigest(), "bytes": p.stat().st_size}


def resolve_ref(root, ref, verify=True):
    rel = Path(ref["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Nonportable or unsafe active reference: " + str(rel))
    p = Path(root) / rel
    if p.is_symlink() or not p.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Reference escapes source bundle")
    if verify:
        pin = file_ref(p)
        if any(pin[k] != ref[k] for k in ("sha256", "bytes")):
            raise ValueError("Source pin mismatch: " + str(p))
    return p


def read_ref(root, ref):
    return json.loads(resolve_ref(root, ref).read_text())


def read_image(path, mode):
    with Image.open(path) as im:
        im.load()
        # Coordinates are stored-raster coordinates: never EXIF transpose.
        a = np.array(im.convert(mode))
    return a


def bbox(mask):
    # Preserve the reference exception behavior for unsupported dimensionality.
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        y, x = np.nonzero(mask)
        return None if len(y) == 0 else [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
    yy = np.flatnonzero(np.any(mask, axis=1))
    if not len(yy):
        return None
    xx = np.flatnonzero(np.any(mask, axis=0))
    return [int(xx[0]), int(yy[0]), int(xx[-1])+1, int(yy[-1])+1]


def component_companion_selection(masks, primary, *, labelled=None):
    """Expand through overlapping whole 8-connected components, never fragments."""
    from scipy import ndimage
    if labelled is None:
        labelled = {f: ndimage.label(masks[f], structure=np.ones((3, 3), np.uint8)) for f in FACTORS}
    selected_ids = {f: set(range(1, labelled[f][1] + 1)) if f == primary else set() for f in FACTORS}
    core = masks[primary].copy()
    while True:
        changed = False
        for f in FACTORS:
            labels, _ = labelled[f]
            present_ids = np.flatnonzero(np.bincount(labels[core], minlength=labelled[f][1] + 1))
            touched = {int(v) for v in present_ids if v}
            added = touched - selected_ids[f]
            if added:
                selected_ids[f].update(added)
                core |= np.isin(labels, list(added))
                changed = True
        if not changed:
            break
    selected = {f: np.isin(labelled[f][0], sorted(ids)) for f, ids in selected_ids.items() if ids}
    return {"selected_masks": selected, "core": core,
            "included_factors": [f for f in FACTORS if f in selected],
            "selected_factor_component_ids": {f: sorted(ids) for f, ids in selected_ids.items()},
            "source_factor_component_count": {f: int(labelled[f][1]) for f in FACTORS}}


def companion_closure(masks, primary):
    selected = component_companion_selection(masks, primary)
    return selected["included_factors"], selected["core"]


def score_vector(values):
    v = {f: float(values[f]) for f in FACTORS}
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in v.values()):
        raise ValueError("Nonfinite or out-of-range factor score")
    weighted = math.fsum(WEIGHTS[f] * v[f] for f in FACTORS)
    return {"factor_scores": v, "weighted_sum": weighted,
            "weighted_sum_normalized_by_fixed_maximum": weighted / math.fsum(WEIGHTS.values())}


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("collection_counts") != EXPECTED_COUNTS:
        raise ValueError("Unexpected input collection")
    if manifest.get("status") != "PASS_LOCAL_PORTABLE_DATA_READY_FOR_SERVER_TRANSFER":
        raise ValueError("Source bundle has not passed its packaging QA")
    paths = set()
    for ref in manifest["files"]:
        if ref["path"] in paths:
            raise ValueError("Duplicate payload path")
        paths.add(ref["path"])
        resolve_ref(root, ref)
    actual = {str(p.relative_to(root)) for p in root.rglob("*")
              if p.is_file() and p.name != ".DS_Store"}
    if actual != paths | {"manifest.json"}:
        raise ValueError("Unlisted or missing input files")
    index = json.loads((root / "metadata.json").read_text())
    if len(index["rows"]) != 562:
        raise ValueError("Unexpected source index size")
    return {"status": "PASS_INPUT_BUNDLE_RAW_PINS", "files": len(paths),
            "manifest_ref": file_ref(root / "manifest.json"),
            "index_ref": file_ref(root / "metadata.json"), "collections": EXPECTED_COUNTS}


class Bundle:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest_ref = file_ref(self.root / "manifest.json")
        index = json.loads((self.root / "metadata.json").read_text())
        self.index_ref = file_ref(self.root / "metadata.json")
        manifest = json.loads((self.root / "manifest.json").read_text())
        contract_path = "contracts/source/577933c0ed7e_scoring_contract_001.json"
        self.source_score_contract_ref = next(r for r in manifest["files"] if r["path"] == contract_path)
        self.source_score_contract = read_ref(self.root, self.source_score_contract_ref)
        self.rows = {}
        self.groups = {k: [] for k in EXPECTED_COUNTS}
        for entry in index["rows"]:
            key = entry["collection"] + "/" + entry["id"]
            if key in self.rows:
                raise ValueError("Duplicate source identity")
            row = read_ref(self.root, entry["metadata_ref"])
            if row["id"] != entry["id"] or row["collection"] != entry["collection"]:
                raise ValueError("Index to metadata identity mismatch")
            if row["collection"] != "Background":
                for f in FACTORS:
                    if row["factor_score_evidence"][f]["score"] != row["primary_scores"]["factor_scores"][f]:
                        raise ValueError("Score evidence is not bound to the published factor score")
            row["portable_metadata_ref"] = entry["metadata_ref"]
            self.rows[key] = row
            self.groups[entry["collection"]].append(key)
        if {k: len(v) for k, v in self.groups.items()} != EXPECTED_COUNTS:
            raise ValueError("Collection membership mismatch")

    @lru_cache(maxsize=6)
    def load(self, key):
        row = self.rows[key]
        rgb = read_image(resolve_ref(self.root, row["original_ref"]), "RGB")
        roi = read_image(resolve_ref(self.root, row["ROI_ref"]), "L") > 0
        if list(roi.shape) != row["native_shape_hw"] or rgb.shape[:2] != roi.shape:
            raise ValueError("Native frame mismatch: " + key)
        masks = {}
        if row["collection"] != "Background":
            for f in FACTORS:
                ref = row["factor_score_evidence"][f]["mask_ref"]
                masks[f] = read_image(resolve_ref(self.root, ref), "L") > 0
                if masks[f].shape != roi.shape:
                    raise ValueError("Factor frame mismatch")
        for array in [rgb, roi, *masks.values()]:
            array.flags.writeable = False
        return rgb, roi, masks

    @lru_cache(maxsize=8)
    def selection(self, key, primary):
        _, _, masks = self.load(key)
        return component_companion_selection(masks, primary, labelled=self.component_labels(key))

    @lru_cache(maxsize=2)
    def component_labels(self, key):
        from scipy import ndimage
        _, _, masks = self.load(key)
        return {f: ndimage.label(masks[f], structure=np.ones((3, 3), np.uint8)) for f in FACTORS}

    @lru_cache(maxsize=32)
    def selected_score_evidence(self, key, primary):
        from .component_scores import selected_component_score
        _, roi, masks = self.load(key)
        selection = self.selection(key, primary)
        return {f: selected_component_score(self.rows[key], roi, f, masks[f], selected,
                                           scoring_contract=self.source_score_contract)
                for f, selected in selection["selected_masks"].items()}

    def factor_info(self, key, factor, size=2048, preserve_companions=False):
        row = self.rows[key]
        _, roi, masks = self.load(key)
        primary_mask = masks[factor]
        selection = self.selection(key, factor) if preserve_companions else None
        included, mask = (selection["included_factors"], selection["core"]) if preserve_companions else ([factor], primary_mask)
        n = int(primary_mask.sum())
        info = {"key": key, "donor_id": row["id"], "factor": factor,
                "score": row["primary_scores"]["factor_scores"][factor],
                "native_pixels": n, "patch_native_pixels": int(mask.sum()), "included_factors": included,
                "bbox_xyxy": bbox(mask),
                "pixels_outside_source_ROI": int((mask & ~roi).sum()),
                "score_evidence_layer": row["factor_score_evidence"][factor]["layer_type"],
                "source_overlap_pixels": {}, "eligibility_issues": []}
        other = np.zeros_like(mask)
        for f in FACTORS:
            if f != factor:
                info["source_overlap_pixels"][f] = int((primary_mask & masks[f]).sum())
                other |= masks[f]
        overlap = int((primary_mask & other).sum())
        info["source_cross_factor_overlap_fraction"] = overlap / max(n, 1)
        if not n or float(info["score"]) <= 0:
            info["eligibility_issues"].append("EMPTY_OR_ZERO_SCORE")
        if info["pixels_outside_source_ROI"]:
            info["eligibility_issues"].append("SUPPORT_OUTSIDE_SOURCE_ROI")
        if n:
            y, x = np.nonzero(mask)
            cx = (x.min() + x.max()) / 2
            cy = (y.min() + y.max()) / 2
            radius = float(np.sqrt(((x - cx) ** 2 + (y - cy) ** 2).max()))
            info["bbox_center_enclosing_radius_px"] = radius
            if radius > size / 2 - 3:
                from scipy.spatial import ConvexHull, QhullError
                from .placement import _enclosing_circle
                rows = np.flatnonzero(mask.any(axis=1))
                left = mask[rows].argmax(axis=1)
                right = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
                endpoints = np.concatenate((np.column_stack((left, rows)), np.column_stack((right, rows))))
                try:
                    points = endpoints[ConvexHull(endpoints).vertices]
                except QhullError:
                    points = endpoints
                center, radius = _enclosing_circle(points)
                info["minimum_enclosing_circle_center_xy"] = center.tolist()
            info["enclosing_radius_used_for_fit_px"] = radius
            info["native_circle_fit_conservative"] = radius <= (size / 2 - 2)
            info["D_only_scale_exception_permitted"] = included == ["D"]
            if included != ["D"] and not info["native_circle_fit_conservative"]:
                info["eligibility_issues"].append("WHOLE_PATCH_NATIVE_SCALE_DOES_NOT_FIT")
        return info

    def asset(self, key, factor, context=24):
        row = self.rows[key]
        rgb, roi, masks = self.load(key)
        selection = self.selection(key, factor)
        included, mask = selection["included_factors"], selection["core"]
        box = bbox(mask)
        if box is None:
            raise ValueError("Cannot instantiate empty factor")
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0 - context), max(0, y0 - context)
        x1, y1 = min(roi.shape[1], x1 + context), min(roi.shape[0], y1 + context)
        context_mask = roi[y0:y1, x0:x1].copy()
        for f in FACTORS:
            context_mask &= ~masks[f][y0:y1, x0:x1]
        # Only selected whole components are restored into the copied patch.
        context_mask |= mask[y0:y1, x0:x1] & roi[y0:y1, x0:x1]
        uncertainty = row["source_metadata"].get("uncertainty_resolution", {}).get("resolved_factors", {}).get(factor)
        details = {}
        for f in FACTORS:
            details[f] = {
                "score": float(row["primary_scores"]["factor_scores"][f]),
                "score_evidence_layer": row["factor_score_evidence"][f]["layer_type"],
                "uncertainty": row["source_metadata"].get("uncertainty_resolution", {}).get("resolved_factors", {}).get(f),
                "source_factor_authority": row["source_metadata"].get("factor_authority", {}).get(f),
                "source_refs": {"original_ref": row["original_ref"], "ROI_ref": row["ROI_ref"],
                                "metadata_ref": row["portable_metadata_ref"],
                                "score_evidence_mask_ref": row["factor_score_evidence"][f]["mask_ref"]}}
        boundary_anchor_fields = {}
        if "D" in included:
            from .placement import source_D_boundary_anchors
            anchors, anchor_metadata = source_D_boundary_anchors(roi, selection["selected_masks"]["D"])
            padded_roi = np.pad(roi, 1, constant_values=False)
            roi_interior4 = (roi & padded_roi[:-2, 1:-1] & padded_roi[2:, 1:-1]
                             & padded_roi[1:-1, :-2] & padded_roi[1:-1, 2:])
            actual_d_roi_contact = selection["selected_masks"]["D"] & roi & ~roi_interior4
            boundary_anchor_fields = {"source_d_boundary_anchors": anchors[y0:y1, x0:x1].copy(),
                                      "source_d_boundary_anchor_metadata": anchor_metadata,
                                      "source_d_roi_contact_mask": actual_d_roi_contact[y0:y1, x0:x1].copy(),
                                      "source_d_roi_contact_definition": "selected D intersect full native ROI 4-neighbour inner boundary; zero padding outside original"}
        return {"factor": factor, "donor_id": row["id"], "key": key,
                **boundary_anchor_fields,
                "rgb": rgb[y0:y1, x0:x1].copy(),
                "mask": mask[y0:y1, x0:x1].copy(),
                "primary_mask": masks[factor][y0:y1, x0:x1].copy(),
                "context_mask": context_mask.copy(),
                "factor_masks": {f: selection["selected_masks"][f][y0:y1, x0:x1].copy() for f in included},
                "included_factors": included,
                "source_selected_factor_pixels": {f: int(selection["selected_masks"][f].sum()) for f in included},
                "selected_factor_component_ids": selection["selected_factor_component_ids"],
                "source_factor_component_count": selection["source_factor_component_count"],
                "source_full_factor_pixels": {f: int(masks[f].sum()) for f in FACTORS},
                "source_factor_details": details,
                "original_bbox_xyxy": [x0, y0, x1, y1],
                "native_shape_hw": list(roi.shape), "source_roi_bbox_xyxy": bbox(roi),
                "source_roi_pixels": int(roi.sum()),
                "score": float(row["primary_scores"]["factor_scores"][factor]),
                "score_evidence_layer": row["factor_score_evidence"][factor]["layer_type"],
                "uncertainty": uncertainty,
                "factor_authority": row["source_metadata"].get("factor_authority", {}).get(factor),
                "physical_specimen_group": row.get("experimental_context", {}).get("physical_specimen_group"),
                "metadata_refs": {"original_ref": row["original_ref"],
                                  "ROI_ref": row["ROI_ref"],
                                  "metadata_ref": row["portable_metadata_ref"],
                                  "score_evidence_mask_ref": row["factor_score_evidence"][factor]["mask_ref"]}}


def build_catalog(bundle, max_source_overlap=None):
    rows = []
    eligible = {f: [] for f in FACTORS}
    for key in bundle.groups["Frozen"]:
        for factor in FACTORS:
            info = bundle.factor_info(key, factor, preserve_companions=max_source_overlap is None)
            if max_source_overlap is not None and info["source_cross_factor_overlap_fraction"] > max_source_overlap:
                info["eligibility_issues"].append("SOURCE_OTHER_FACTOR_PIXEL_OVERLAP")
            if not info["eligibility_issues"]:
                eligible[factor].append(key)
            rows.append(info)
    return {"schema": "eafd.whole_factor_catalog.v2",
            "bundle_manifest_sha256": bundle.manifest_ref["sha256"],
            "size": 2048, "component_subselection": False,
            "max_source_cross_factor_overlap": max_source_overlap,
            "source_companion_policy": "whole_component_overlap_closure" if max_source_overlap is None else "strict_isolated_factors",
            "eligible": eligible, "counts": {f: len(v) for f, v in eligible.items()},
            "rows": rows}
