from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import math
import multiprocessing
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .catalog import Bundle, FACTORS, build_catalog, canonical_sha, file_ref, resolve_ref, verify_bundle
from .engine import DEFAULT_CONFIG, json_write, worker_init, worker_job, read_extension_payload, read_gap_payload
from .surface import circle_mask
from .validation import validate_sample, validate_source_binding


def code_refs():
    root = Path(__file__).parent.parent
    paths = sorted((root / "eafd_synthesis").glob("*.py")) + [root / "requirements.txt"]
    return [file_ref(p, root) for p in paths]


def load_config(args):
    if args.command == "qa" and args.positive + args.negative > 64:
        raise ValueError("Development QA is bounded to at most 64 samples")
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = json.loads(Path(args.config).read_text())
        for k, v in override.items():
            if k not in cfg:
                raise ValueError("Unknown config key: " + k)
            if k in ("placement", "D_boundary_completion", "nearest_surface_completion"):
                if not isinstance(v, dict) or (k != "placement" and set(v) - set(cfg[k])):
                    raise ValueError("Invalid nested config keys: " + k)
                cfg[k].update(v)
            else:
                cfg[k] = v
    cfg["positive_count"], cfg["negative_count"] = args.positive, args.negative
    if args.seed is not None:
        cfg["seed"] = args.seed
    if cfg["size"] != 2048 or not 0 <= cfg["C_fraction"] <= 1:
        raise ValueError("Only 2048 outputs and valid C_fraction are accepted")
    if args.command == "generate" and (args.positive, args.negative) != (20000, 2000):
        raise ValueError("Production contract is exactly 20000 positive + 2000 negative")
    if min(args.positive, args.negative) < 0 or args.positive + args.negative == 0:
        raise ValueError("Empty or negative request")
    if cfg["max_source_cross_factor_overlap"] is not None or cfg["source_companion_policy"] != "whole_component_overlap_closure":
        raise ValueError("The approved policy preserves whole companion factors through overlap closure")
    if cfg["factor_component_subselection"] is not False:
        raise ValueError("Primary factor component subselection is not permitted")
    if cfg["positive_score_aggregation"] != "final_visible_mask_source_confidence_v1":
        raise ValueError("The user-approved positive score policy is final visible-mask recalculation")
    d = cfg["D_boundary_completion"]
    if (d["required"] is not True or d["source_policy"] != "same_parent_pre_extension_pure_D_RGB" or
            d["collision_policy"] != "reject_donor_combination"):
        raise ValueError("D boundary completion and same-parent pure-D provenance are required")
    if (isinstance(d["max_radial_gap_px"], bool) or isinstance(d["max_extension_fraction"], bool) or
            not isinstance(d["max_radial_gap_px"], (int, float)) or
            not isinstance(d["max_extension_fraction"], (int, float)) or
            not math.isfinite(d["max_radial_gap_px"]) or not math.isfinite(d["max_extension_fraction"]) or
            d["max_radial_gap_px"] <= 0 or d["max_extension_fraction"] <= 0):
        raise ValueError("D completion limits must be explicit positive finite values")
    if type(d["max_iterations"]) is not int or d["max_iterations"] != 16:
        raise ValueError("The D completion implementation uses an explicit 16-iteration bound")
    if cfg["nearest_surface_completion"] != DEFAULT_CONFIG["nearest_surface_completion"]:
        raise ValueError("Nearest local-patch quilting requires the fixed patch, seam, and stage policy")
    if cfg["schema"] != "eafd.circular_synthesis_config.v5":
        raise ValueError("Nearest-local-quilt completion requires an explicit version 5 generation contract")
    return cfg


def load_catalog(args, bundle, config):
    actual = build_catalog(bundle, config["max_source_cross_factor_overlap"])
    if args.catalog:
        c = json.loads(Path(args.catalog).read_text())
        if canonical_sha(c) != canonical_sha(actual):
            raise ValueError("Catalog differs from current complete source-mask closure and geometry")
    else:
        c = actual
    if any(not c["eligible"][f] for f in "FGD"):
        raise ValueError("Catalog lacks required factor donors")
    return c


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


def verify_output(root, input_root=None):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    binding = json.loads((root / "run_binding.json").read_text())
    config = json.loads((root / "config.json").read_text())
    if canonical_sha(config) != binding["config_sha256"]:
        raise ValueError("Saved config was changed")
    catalog = json.loads((root / "catalog.json").read_text())
    if canonical_sha(catalog) != binding["catalog_sha256"]:
        raise ValueError("Saved catalog was changed")
    for ref in binding["code_snapshot_refs"]:
        resolve_ref(root, ref)
    input_root = Path(input_root) if input_root else Path(binding["input_manifest_ref"]["path"]).parent
    final_input_verification = verify_bundle(input_root)
    bundle = Bundle(input_root)
    if bundle.manifest_ref["sha256"] != binding["input_manifest_ref"]["sha256"]:
        raise ValueError("Accepted source manifest changed")
    if any(bundle.index_ref[k] != binding["input_index_ref"][k] for k in ("sha256", "bytes")):
        raise ValueError("Accepted source metadata index changed")
    expected = binding["requested_counts"]
    if expected != {"positive": config["positive_count"], "negative": config["negative_count"]}:
        raise ValueError("Requested counts disagree with the saved config")
    counts = {"positive": 0, "negative": 0}
    seen = set()
    image_hashes = set()
    c_positive_count = 0
    for entry in manifest["samples"]:
        if entry["id"] in seen:
            raise ValueError("Duplicate sample identity")
        seen.add(entry["id"])
        meta = read_saved_sample(root, entry, bundle.rows, bundle)
        if (meta["config_sha256"] != binding["config_sha256"] or
                meta["input_manifest_sha256"] != binding["input_manifest_ref"]["sha256"]):
            raise ValueError("Persisted source/config binding mismatch")
        if config.get("nearest_surface_completion", {}).get("required") is True:
            if (meta.get("gap_completion_policy") != config["nearest_surface_completion"] or
                    "gap_completion" not in meta or "gap_completion.npz" not in meta["artifact_refs"] or
                    meta["gap_completion"].get("method") != config["nearest_surface_completion"]["method"]):
                raise ValueError("Saved sample omits or changes the fixed nearest-fill run policy")
            patch_policy = meta["gap_completion"].get("patch_policy", {})
            if patch_policy != config["nearest_surface_completion"]["patch_policy"]:
                raise ValueError("Saved sample changes the configured nearest-patch candidate policy")
        kind = "positive" if meta["image_class"] else "negative"
        counts[kind] += 1
        if kind == "positive":
            c_positive_count += int(meta["C_requested"])
            if meta["scores"]["aggregation_policy"] != config["positive_score_aggregation"]:
                raise ValueError("Sample score aggregation differs from configured policy")
            if config.get("D_boundary_completion", {}).get("required") is True:
                if (meta.get("D_boundary_completion_policy") != config["D_boundary_completion"] or
                        "synthetic_extensions" not in meta or "d_extensions.npz" not in meta["artifact_refs"]):
                    raise ValueError("Saved positive sample omits required D boundary completion")
                limits = meta.get("D_boundary_fill_provenance", {}).get("limits", {})
                if any(limits.get(k) != config["D_boundary_completion"][k]
                       for k in ("max_radial_gap_px", "max_extension_fraction", "max_iterations")):
                    raise ValueError("Saved D completion provenance differs from the fixed run policy")
        rgb_sha = meta["artifact_refs"]["image.png"]["sha256"]
        if rgb_sha in image_hashes:
            raise ValueError("Exact duplicate RGB outputs")
        image_hashes.add(rgb_sha)
    if counts != expected:
        raise ValueError("Actual saved counts do not match requested counts")
    if c_positive_count != round(expected["positive"] * config["C_fraction"]):
        raise ValueError("Positive C membership count differs from the configured proportion")
    return {"status": "PASS_SAVED_OUTPUT_HASHES_GEOMETRY_FINAL_POSITIVE_AND_INHERITED_NEGATIVE_SCORES",
            "counts": counts, "unique_RGB": len(image_hashes), "positive_C_count": c_positive_count,
            "final_input_verification": final_input_verification,
            "semantic_visual_quality_certified": False}


def review_html(root, entries):
    import html
    blocks = []
    for e in entries:
        sid = html.escape(e["id"])
        blocks.append(f'<article><h2>{sid}</h2><div><a href="samples/{sid}/image.png"><img src="samples/{sid}/image.png"></a>'
                      f'<a href="samples/{sid}/overlay.jpg"><img src="samples/{sid}/overlay.jpg"></a></div>'
                      f'<a href="samples/{sid}/metadata.json">Metadata / scores / provenance</a></article>')
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>2048 synthesis QA</title>'
        '<style>body{font:16px system-ui;background:#15212b;color:#eee;margin:24px}a{color:#8cf}'
        'article{margin:24px 0;border-bottom:1px solid #456;padding-bottom:20px}img{width:46%;max-width:900px}</style>'
        '<h1>2048 circular synthesis review</h1><p>Left: RGB. Right: C red / F amber / G green / D blue. '
        'Positive scores use final masks and ROI; negative scores retain original labels. '
        'Automated checks do not certify physical realism.</p>'
        + ''.join(blocks), encoding='utf-8')


def run(args):
    config = load_config(args)
    print(json.dumps({"stage": "VERIFY_SOURCE_BUNDLE", "input": str(args.input)}), flush=True)
    source_check = verify_bundle(args.input)
    bundle = Bundle(args.input)
    print(json.dumps({"stage": "BUILD_WHOLE_COMPONENT_CATALOG", "source_status": source_check["status"]}), flush=True)
    catalog = load_catalog(args, bundle, config)
    print(json.dumps({"stage": "CATALOG_READY", "eligible": catalog["counts"]}), flush=True)
    output = Path(args.output).resolve()
    assert_disjoint_roots(bundle.root, output)
    # New namespace only. Existing output is never silently replaced or appended.
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    Image.fromarray(circle_mask(2048).astype(np.uint8) * 255).save(output / "ROI.png")
    json_write(output / "config.json", config)
    json_write(output / "catalog.json", catalog)
    snapshot = output / "code_snapshot"
    snapshot.mkdir()
    code_root = Path(__file__).parent.parent
    snapshot_refs = []
    for ref in code_refs():
        target = snapshot / ref["path"]
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(code_root / ref["path"], target)
        snapshot_refs.append(file_ref(target, output))
    binding = {"schema": "eafd.synthesis_run_binding.v1", "mode": args.command,
               "config_sha256": canonical_sha(config), "input_manifest_ref": bundle.manifest_ref,
               "catalog_sha256": canonical_sha(catalog), "code_snapshot_refs": snapshot_refs,
               "input_index_ref": bundle.index_ref, "input_raw_verification": source_check,
               "code_refs": code_refs(), "python": sys.version, "platform": platform.platform(),
               "workers": args.workers, "start_unix_time": time.time(),
               "requested_counts": {"positive": args.positive, "negative": args.negative},
               "production_requested_counts": {"positive": 20000, "negative": 2000},
               "catalog_policy": config["source_companion_policy"],
               "catalog_donor_counts": catalog["counts"],
               "known_selection_bias": "Geometry-ineligible donors and rejected combinations are recorded; QA does not establish production distribution"}
    from importlib.metadata import version
    binding["runtime_packages"] = {name:version(name) for name in ("numpy","Pillow","scipy","scikit-image")}
    json_write(output / "run_binding.json", binding)
    lock = (output / "writer.lock").open("w")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = iter([("positive", i) for i in range(args.positive)] + [("negative", i) for i in range(args.negative)])
    entries, failures = [], []
    started = time.monotonic()
    with (output / "progress.jsonl").open("x") as progress:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                initializer=worker_init, initargs=(str(bundle.root), str(output), catalog, config)) as pool:
            pending = {}
            def submit():
                job = next(jobs, None)
                if job is not None:
                    pending[pool.submit(worker_job, job)] = job
            for _ in range(args.workers):
                submit()
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    result = future.result()
                    progress.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    progress.flush()
                    if result["status"] == "PASS":
                        entries.append(result["entry"])
                    else:
                        failures.append(result)
                    print(json.dumps({"completed": len(entries), "failed": len(failures),
                                      "last_status": result["status"], "seconds": round(time.monotonic()-started, 2)}), flush=True)
                    if not failures:
                        submit()
    manifest = {"schema": "eafd.synthetic_circular_dataset.v1",
                "status": "FAIL_PARTIAL_OUTPUT_PRESERVED" if failures else "GENERATED_PENDING_DISK_VERIFICATION",
                "samples": sorted(entries, key=lambda e: e["id"]), "failures": failures,
                "seconds": time.monotonic() - started}
    json_write(output / "manifest.json", manifest)
    review_html(output, manifest["samples"])
    if failures:
        print(json.dumps({"status": manifest["status"], "first_failure": failures[0]}, ensure_ascii=False))
        return 1
    print(json.dumps({"stage": "VERIFY_SAVED_OUTPUTS", "samples": len(entries)}), flush=True)
    try:
        check = verify_output(output, bundle.root)
    except Exception as exc:
        failure = {"status": "FAIL_SAVED_OUTPUT_VERIFICATION", "stage": "verify_output",
                   "error_type": type(exc).__name__, "error": str(exc),
                   "generated_samples": len(entries), "outputs_preserved": True}
        json_write(output / "verification_failure.json", failure)
        manifest["status"] = failure["status"]
        manifest["verification_failure_ref"] = file_ref(output / "verification_failure.json", output)
        json_write(output / "manifest.json", manifest)
        print(json.dumps(failure, ensure_ascii=False), flush=True)
        return 1
    json_write(output / "verification.json", check)
    manifest["status"] = "PASS_REQUESTED_COUNTS_AND_SAVED_PIXEL_LABEL_VERIFICATION"
    manifest["verification_ref"] = file_ref(output / "verification.json", output)
    json_write(output / "manifest.json", manifest)
    json_write(output / "completion.json", {"status": manifest["status"], "mode": args.command,
                "counts": check["counts"], "manifest_ref": file_ref(output / "manifest.json", output),
                "seconds": time.monotonic() - started, "semantic_visual_quality_certified": False})
    print(json.dumps({"output": str(output), **check}))
    return 0


def assert_disjoint_roots(input_root, output_root):
    source, output = Path(input_root).resolve(), Path(output_root).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Input and output roots must be disjoint; source bundle cannot be modified")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Source-pinned 2048 circular synthesis")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    for name in ["qa", "generate"]:
        p = sub.add_parser(name)
        p.add_argument("--input", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--catalog")
        p.add_argument("--config")
        p.add_argument("--seed", type=int)
        p.add_argument("--workers", type=int, default=2 if name == "qa" else 16)
        p.add_argument("--positive", type=int, default=4 if name == "qa" else 20000)
        p.add_argument("--negative", type=int, default=2 if name == "qa" else 2000)
    p = sub.add_parser("verify")
    p.add_argument("--output", required=True)
    p.add_argument("--input")
    args = parser.parse_args(argv)
    if args.command == "preflight":
        out = Path(args.output)
        assert_disjoint_roots(args.input, out)
        out.mkdir(parents=True, exist_ok=False)
        pin = verify_bundle(args.input)
        cat = build_catalog(Bundle(args.input))
        json_write(out / "input_verification.json", pin)
        json_write(out / "catalog.json", cat)
        print(json.dumps({"input_status": pin["status"], "eligible_donors": cat["counts"]}))
        return 0
    if args.command == "verify":
        print(json.dumps(verify_output(args.output, args.input)))
        return 0
    if not 1 <= args.workers <= 96:
        parser.error("workers must be between 1 and 96")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
