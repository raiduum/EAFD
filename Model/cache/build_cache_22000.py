#!/usr/bin/env python3
"""Build a lossless native cache from the completed, pinned 22,000-image run.

This prepares data only. No split, resampling, target rewriting, or training occurs.
"""
import argparse
import concurrent.futures as futures
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time

import numpy as np
from PIL import Image

SCHEMA = "eafd.cnn034_native_cache22k.v1"
FACTORS = ["C", "F", "G", "D"]
SHAPE = (2048, 2048)
ROI_PIXELS = 3294288
COUNTS = {"positive": 20000, "negative": 2000}
WEIGHTS = {"C": 5.3907350237794, "F": 2.3103150101911716,
           "G": 2.3103150101911716, "D": .7701050033970571}
MAXIMUM = sum(WEIGHTS.values())
SOURCE_COMPLETE = "PASS_EXACT_COUNTS_AND_INDEPENDENT_SAMPLE_AUDIT"
RESERVE_BYTES = 64 * 1024 ** 3


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stat_identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def stable_read(path, expected=None):
    """Hash the exact bytes parsed/decoded; detect replacement or concurrent writes."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Symlink source rejected: " + str(path))
    with path.open("rb") as stream:
        before = stream.fileno()
        st0 = os.fstat(before)
        raw = stream.read()
        st1 = os.fstat(before)
    st2 = path.stat()
    if not (stat_identity(st0) == stat_identity(st1) == stat_identity(st2)):
        raise ValueError("Source changed while reading: " + str(path))
    ref = {"path": str(path), "sha256": sha(raw), "bytes": len(raw)}
    if expected is not None and any(ref[k] != expected[k] for k in ("sha256", "bytes")):
        raise ValueError("Source raw pin mismatch: " + str(path))
    return raw, ref


def stable_hash(path):
    path = Path(path)
    with path.open("rb") as stream:
        st0 = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
        st1 = os.fstat(stream.fileno())
    if not (stat_identity(st0) == stat_identity(st1) == stat_identity(path.stat())):
        raise ValueError("File changed while hashing: " + str(path))
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": st1.st_size}


def safe_source_path(root, ref):
    relative = Path(ref["path"])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Source reference must remain relative to source root")
    root = Path(root).resolve()
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Source reference escapes source root")
    return path


def guard_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Cache output must be separate from source and its ancestors")
    if output.exists():
        raise FileExistsError("Fresh output required; existing output is preserved: " + str(output))
    return output


def exclusive_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress_write(output, value):
    tmp = Path(output) / (".progress-" + str(time.time_ns()) + ".json")
    exclusive_json(tmp, value)
    os.replace(tmp, Path(output) / "progress.json")


def sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def circle_roi(shape=SHAPE):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2
            <= (min(h, w) / 2) ** 2)


def decode_png(raw, mode, shape=SHAPE):
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG" or image.mode != mode or image.size != (shape[1], shape[0]):
            raise ValueError("Expected native PNG " + mode + " with shape " + str(shape))
        result = np.array(image, dtype=np.uint8, copy=True)
    return result


def factor_planes(rgba):
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Mask must have four uint8 RGBA membership planes")
    if not np.all((rgba == 0) | (rgba == 255)):
        raise ValueError("Source mask channels must be binary 0/255")
    return np.moveaxis(rgba != 0, -1, 0)


def pack_masks(planes):
    if planes.ndim != 3 or planes.shape[0] != 4:
        raise ValueError("Four independent factor planes required")
    return np.packbits(planes.reshape(4, -1), axis=1, bitorder="little")


def unpack_masks(packed, shape):
    h, w = map(int, shape)
    if packed.dtype != np.uint8 or packed.shape != (4, (h * w + 7) // 8):
        raise ValueError("Malformed packed mask shape/dtype")
    return np.unpackbits(packed, axis=1, count=h * w,
                         bitorder="little").reshape(4, h, w).astype(bool)


def score_targets(row, metadata):
    """Check the established weighted formula; retain source numeric values exactly."""
    saved = metadata["scores"]
    if saved != row["scores"]:
        raise ValueError("Latest metadata scores differ from manifest scores")
    factors = saved["factor_scores"]
    values = [factors[f] for f in FACTORS]
    all_values = values + [saved["weighted_sum"], saved["weighted_sum_normalized_by_fixed_maximum"]]
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
           for x in all_values):
        raise ValueError("All score targets must be finite numeric values")
    if any(x < 0 or x > 1 for x in values):
        raise ValueError("Factor scores outside established [0,1] range")
    summed = sum(factors[f] * WEIGHTS[f] for f in FACTORS)
    if not math.isclose(saved["weighted_sum"], summed, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Weighted sum target formula mismatch")
    if not math.isclose(saved["weighted_sum_normalized_by_fixed_maximum"],
                        summed / MAXIMUM, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Normalized sum target formula mismatch")
    return saved, values


def verify_source_closure(source, manifest_ref, completion_ref, actual_ref):
    raw, manifest_pin = stable_read(Path(source) / "manifest.json", manifest_ref)
    manifest = json.loads(raw)
    completion_raw, completion_pin = stable_read(Path(source) / "completion.json", completion_ref)
    completion = json.loads(completion_raw)
    actual_raw, actual_pin = stable_read(actual_ref["path"], actual_ref)
    actual = json.loads(actual_raw)
    if (manifest.get("status") != SOURCE_COMPLETE or completion.get("status") != SOURCE_COMPLETE
            or manifest.get("counts") != COUNTS or manifest.get("requested_counts") != COUNTS
            or completion.get("counts") != COUNTS or completion.get("requested_counts") != COUNTS
            or completion.get("failed_count") != 0):
        raise ValueError("Source does not have exact completed 20,000/2,000 counts")
    if (actual.get("status") != "PASS_DRIVER_RETURN_AND_EXACT_COMPLETION"
            or actual.get("actual_returncode") != 0 or actual.get("supervisor_error") is not None):
        raise ValueError("Source actual return does not confirm successful completion")
    for found, expected in ((completion["manifest_ref"], manifest_pin),
                            (actual["completion"]["manifest_ref"], manifest_pin),
                            (actual["completion"]["completion_ref"], completion_pin)):
        if any(found[k] != expected[k] for k in ("sha256", "bytes")):
            raise ValueError("Source completion/raw return binding mismatch")
    rows = manifest["samples"]
    if len(rows) != sum(COUNTS.values()) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Source sample count/uniqueness mismatch")
    counts = {"positive": sum(r["image_class"] == 1 for r in rows),
              "negative": sum(r["image_class"] == 0 for r in rows)}
    if counts != COUNTS:
        raise ValueError("Source row classes do not match exact counts")
    for row in rows:
        sid = row["id"]
        if not re.fullmatch(r"(positive|negative)_\d{6}", sid):
            raise ValueError("Malformed sample id")
        expected_class = 1 if sid.startswith("positive_") else 0
        if row["image_class"] != expected_class or row["index"] != int(sid.rsplit("_", 1)[1]):
            raise ValueError("Source id/class/index mismatch")
        if row.get("independent_audit", {}).get("status") != "PASS":
            raise ValueError("Source sample lacks passed independent admission audit")
    expected_ids = {f"{label}_{i:06d}" for label, n in COUNTS.items() for i in range(n)}
    if {r["id"] for r in rows} != expected_ids:
        raise ValueError("Source ids are not exactly the requested range")
    return rows, {"manifest": manifest_pin, "completion": completion_pin, "actual_return": actual_pin}


_WORKER = None


def worker_init(source, output, reserve):
    global _WORKER
    _WORKER = (Path(source), Path(output), int(reserve), circle_roi())


def write_sample(item):
    ordinal, row = item
    source, output, reserve, roi = _WORKER
    if shutil.disk_usage(output).free < reserve + 32_000_000:
        raise RuntimeError("Cache disk reserve guard reached")
    sid = row["id"]
    refs = row["artifact_refs"]
    selected = {"image": refs["image.png"], "masks": refs["masks_rgba.png"],
                "metadata": row["metadata_ref"]}
    if row["metadata_ref"] != refs["metadata.json"]:
        raise ValueError("Metadata source ref disagreement")
    originals, source_refs = {}, {}
    for key, ref in selected.items():
        path = safe_source_path(source, ref)
        expected_path = source / "samples" / sid / {"image": "image.png", "masks": "masks_rgba.png", "metadata": "metadata.json"}[key]
        if path != expected_path:
            raise ValueError("Source row points to another sample")
        raw, source_refs[key] = stable_read(path, ref)
        originals[key] = raw
    metadata = json.loads(originals["metadata"])
    if metadata["id"] != sid or metadata["image_class"] != row["image_class"]:
        raise ValueError("Metadata sample identity mismatch")
    if metadata.get("mask_channel_order") != FACTORS or metadata.get("split") != "unassigned":
        raise ValueError("Source channel order or unassigned split changed")
    rgb = decode_png(originals["image"], "RGB")
    rgb_pixel_sha = sha(rgb.tobytes())
    if rgb_pixel_sha != row["RGB_pixel_sha256"]:
        raise ValueError("Decoded native RGB pixel digest mismatch")
    planes = factor_planes(decode_png(originals["masks"], "RGBA"))
    factor_pixels = {f: int(planes[i].sum()) for i, f in enumerate(FACTORS)}
    if factor_pixels != row["factor_pixels"]:
        raise ValueError("All four native factor pixel counts must match source")
    if metadata.get("geometry", {}).get("ROI_pixels") != ROI_PIXELS:
        raise ValueError("Source ROI count changed")
    if np.any(planes[:, ~roi]) or np.any(rgb[~roi] != 0):
        raise ValueError("RGB or factor membership occurs outside fixed native ROI")
    saved, values = score_targets(row, metadata)
    if row["image_class"] == 0 and (values[0] != 0 or factor_pixels["C"] != 0):
        raise ValueError("Latest negative C contract requires observed zero score and zero mask")
    directory = output / "samples" / sid
    directory.mkdir(parents=False, exist_ok=False)
    rgb_path, masks_path = directory / "rgb.npy", directory / "masks.npz"
    with rgb_path.open("xb") as stream:
        np.save(stream, rgb, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    packed = pack_masks(planes)
    with masks_path.open("xb") as stream:
        np.savez_compressed(stream, shape_hw=np.array(SHAPE, dtype=np.int64), masks_packed=packed)
        stream.flush()
        os.fsync(stream.fileno())
    reloaded = np.load(rgb_path, mmap_mode="r", allow_pickle=False)
    if reloaded.dtype != np.uint8 or reloaded.shape != (*SHAPE, 3) or not np.array_equal(rgb, reloaded):
        raise ValueError("Lossless native RGB mmap parity failure")
    if sha(reloaded.tobytes()) != rgb_pixel_sha:
        raise ValueError("Reopened RGB mmap digest mismatch")
    with np.load(masks_path, allow_pickle=False) as cached:
        if tuple(cached["shape_hw"]) != SHAPE:
            raise ValueError("Cached mask geometry mismatch")
        reopened_planes = unpack_masks(cached["masks_packed"], SHAPE)
    if not np.array_equal(planes, reopened_planes):
        raise ValueError("Independent C/F/G/D overlap/alpha membership parity failure")
    cache_refs = {}
    for name, path in (("rgb", rgb_path), ("masks", masks_path)):
        ref = stable_hash(path)
        ref["path"] = str(path.relative_to(output))
        cache_refs[name] = ref
    # Reread source after durable output creation. A changed source aborts this run.
    source_file_stats = {}
    for key, ref in source_refs.items():
        stable_read(ref["path"], ref)
        source_file_stats[key] = list(stat_identity(Path(ref["path"]).stat()))
    sync_dir(directory)
    payload = {"schema": SCHEMA, "sample_id": sid, "image_class": row["image_class"],
               "index": row["index"], "split": "unassigned", "native_shape_hw": list(SHAPE),
               "source_refs": source_refs, "source_file_stats": source_file_stats,
               "cache_refs": cache_refs,
               "native_rgb_ref": cache_refs["rgb"], "masks_ref": cache_refs["masks"],
               "RGB_pixel_sha256": rgb_pixel_sha, "factor_pixels": factor_pixels,
               "ROI_pixels": ROI_PIXELS, "factor_target4": values, "target_valid": [True] * 4,
               "sum_target": saved["weighted_sum"], "sum_valid": True,
               "scores_normalized5": values + [saved["weighted_sum_normalized_by_fixed_maximum"]],
               "source_label_policy": saved["label_policy"], "source_scores": saved,
               "factor_scores": saved["factor_scores"], "weighted_sum": saved["weighted_sum"],
               "normalized_weighted_sum": saved["weighted_sum_normalized_by_fixed_maximum"],
               "score_valid": [True] * 5, "mask_valid": "complete_roi_all_four",
               "parity": {"native_RGB_exact": True, "four_factor_planes_exact": True,
                          "source_raw_pins_stable": True, "source_scores_preserved": True}}
    raw = canonical(payload)
    return sid, ordinal, raw, sha(raw)


def run(args):
    started = time.monotonic()
    source = Path(args.source).resolve(strict=True)
    output = guard_output(source, args.output)
    rows, source_pins = verify_source_closure(source,
        {"sha256": args.manifest_sha256, "bytes": args.manifest_bytes},
        {"sha256": args.completion_sha256, "bytes": args.completion_bytes},
        {"path": str(Path(args.actual_return).resolve(strict=True)),
         "sha256": args.actual_return_sha256, "bytes": args.actual_return_bytes})
    pilot = args.limit is not None or bool(args.sample_id)
    if args.sample_id:
        if len(set(args.sample_id)) != len(args.sample_id):
            raise ValueError("Duplicate pilot sample id")
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[sid] for sid in args.sample_id]
        if args.limit is not None and args.limit != len(rows):
            raise ValueError("Named pilot subset and limit disagree")
    elif args.limit is not None:
        if not 1 <= args.limit < sum(COUNTS.values()):
            raise ValueError("Pilot limit must be between 1 and 21,999")
        # A small real-data pilot covers both production classes.
        positives = [r for r in rows if r["image_class"] == 1]
        negatives = [r for r in rows if r["image_class"] == 0]
        n_negative = min(len(negatives), args.limit // 2)
        rows = negatives[:n_negative] + positives[:args.limit - n_negative]
    rows = sorted(rows, key=lambda row: row["id"])
    counts = {"positive": sum(r["image_class"] == 1 for r in rows),
              "negative": sum(r["image_class"] == 0 for r in rows)}
    if not 1 <= args.workers <= 64:
        raise ValueError("Worker count must be between 1 and 64")
    if args.reserve_bytes < RESERVE_BYTES:
        raise ValueError("Disk reserve must retain at least 64 GiB")
    output.parent.mkdir(parents=True, exist_ok=True)
    estimate = math.ceil(340_000_000_000 * len(rows) / sum(COUNTS.values()))
    if shutil.disk_usage(output.parent).free < estimate + args.reserve_bytes:
        raise RuntimeError("Insufficient space for native cache plus disk reserve")
    output.mkdir(exist_ok=False)
    (output / "samples").mkdir()
    roi = circle_roi()
    if int(roi.sum()) != ROI_PIXELS:
        raise ValueError("Fixed circle ROI pixel count mismatch")
    roi_path = output / "ROI.npy"
    with roi_path.open("xb") as stream:
        np.save(stream, roi, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not np.array_equal(np.load(roi_path, mmap_mode="r", allow_pickle=False), roi):
        raise ValueError("Shared ROI mmap parity failure")
    roi_ref = stable_hash(roi_path)
    roi_ref["path"] = "ROI.npy"
    scope = "pilot" if pilot else "native_22000"
    package = Path(__file__).resolve().parent
    code_pins = {path.name: stable_hash(path) for path in sorted(package.glob("*.py"))}
    for name in ("gray_roi_030.py", "whole_roi_float_023.py"):
        if name not in code_pins:
            raise ValueError("Approved preprocessing source copy missing: " + name)
    header = {"schema": SCHEMA, "factor_order": FACTORS,
              "score_order": FACTORS + ["normalized_weighted_sum"],
              "counts": counts, "total_rows": len(rows), "scope": scope,
              "shape_hw": list(SHAPE), "ROI_pixels": ROI_PIXELS, "source_pins": source_pins,
              "source_root": str(source), "roi_ref": roi_ref, "split": "unassigned",
              "code_pins": code_pins,
              "native_RGB_uint8_lossless": True, "mask_bitorder": "little",
              "mask_encoding": "four_independent_binary_planes_C_F_G_D_without_display_alpha"}
    db_path = output / "index.sqlite"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value BLOB NOT NULL)")
        conn.execute("CREATE TABLE samples(sample_id TEXT PRIMARY KEY,ordinal INTEGER NOT NULL UNIQUE,payload BLOB NOT NULL,sha256 TEXT NOT NULL)")
        conn.execute("INSERT INTO metadata VALUES(?,?)", ("header", canonical(header)))
        conn.commit()
        complete, next_item, last_progress = 0, 0, 0.0
        done_counts = {"positive": 0, "negative": 0}
        with futures.ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init,
                    initargs=(str(source), str(output), args.reserve_bytes)) as pool:
            pending = {}
            while next_item < len(rows) or pending:
                if shutil.disk_usage(output).free < args.reserve_bytes:
                    raise RuntimeError("Cache disk reserve guard reached")
                while next_item < len(rows) and len(pending) < args.workers * 2:
                    fut = pool.submit(write_sample, (next_item, rows[next_item]))
                    pending[fut] = rows[next_item]["image_class"]
                    next_item += 1
                ready, _ = futures.wait(pending, timeout=20, return_when=futures.FIRST_COMPLETED)
                for fut in ready:
                    cls = pending.pop(fut)
                    sid, ordinal, raw, digest = fut.result()
                    conn.execute("INSERT INTO samples VALUES(?,?,?,?)", (sid, ordinal, raw, digest))
                    complete += 1
                    done_counts["positive" if cls else "negative"] += 1
                now = time.monotonic()
                if complete % 64 == 0 or now - last_progress >= 20:
                    conn.commit()
                    report = {"schema": SCHEMA, "status": "BUILDING", "scope": scope,
                              "completed": complete, "counts": done_counts, "requested_counts": counts,
                              "elapsed_seconds": now - started, "workers": args.workers,
                              "disk_free_bytes": shutil.disk_usage(output).free}
                    progress_write(output, report)
                    print(json.dumps(report, allow_nan=False), flush=True)
                    last_progress = now
        conn.commit()
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        if conn.execute("SELECT count(*) FROM samples").fetchone()[0] != len(rows) or done_counts != counts:
            raise ValueError("Final cache exact counts mismatch")
        for sid, raw, digest in conn.execute("SELECT sample_id,payload,sha256 FROM samples ORDER BY ordinal"):
            if sha(raw) != digest:
                raise ValueError("Cached index payload digest mismatch")
            payload = json.loads(raw)
            if payload["sample_id"] != sid or not all(payload["parity"].values()):
                raise ValueError("Final cache payload parity or identity missing")
            for ref in payload["cache_refs"].values():
                path = safe_source_path(output, ref)
                if path.stat().st_size != ref["bytes"]:
                    raise ValueError("Final cached file missing or size changed")
            for key, ref in payload["source_refs"].items():
                if list(stat_identity(Path(ref["path"]).stat())) != payload["source_file_stats"][key]:
                    raise ValueError("Source sample changed after cache verification")
    except Exception as exc:
        conn.commit()
        exclusive_json(output / "cache_failed.json", {"schema": SCHEMA, "status": "FAILED",
                     "error": type(exc).__name__ + ": " + str(exc), "source_pins": source_pins,
                     "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        conn.close()
    # Pin closure documents again after every sample has been verified and durably written.
    for ref in source_pins.values():
        stable_read(ref["path"], ref)
    for ref in code_pins.values():
        stable_read(ref["path"], ref)
    index_ref = stable_hash(db_path)
    index_ref["path"] = "index.sqlite"
    sync_dir(output / "samples")
    result = {"schema": SCHEMA, "status": "CACHE22K_PILOT_COMPLETE" if pilot else "CACHE22K_COMPLETE",
              "production_scope": scope, "scope": scope, "counts": counts, "total_rows": len(rows),
              "source_pins": source_pins, "source_root": str(source), "index_ref": index_ref,
              "code_pins": code_pins,
              "roi_ref": roi_ref, "factor_order": FACTORS, "native_shape_hw": list(SHAPE),
              "all_samples_native_RGB_and_four_factor_exact": True,
              "all_sample_raw_source_refs_stable": True, "all_source_scores_preserved": True,
              "source_closure_unchanged": True, "SQLite_integrity": "ok", "split": "unassigned",
              "workers": args.workers, "elapsed_seconds": time.monotonic() - started,
              "training_started": False, "disk_free_bytes": shutil.disk_usage(output).free}
    exclusive_json(output / "cache_completed.json", result)
    progress_write(output, result)
    sync_dir(output)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--reserve-bytes", type=int, default=RESERVE_BYTES)
    for label in ("manifest", "completion", "actual-return"):
        p.add_argument("--" + label + "-sha256", required=True)
        p.add_argument("--" + label + "-bytes", type=int, required=True)
    p.add_argument("--actual-return", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--sample-id", action="append", default=[])
    return p


if __name__ == "__main__":
    run(parser().parse_args())
