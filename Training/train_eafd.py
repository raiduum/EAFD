#!/usr/bin/env python3
"""Single-file EAFD segmentation training, preparation, evaluation and inference.

Runtime implementation lives only in this file. See README.md for the data and
score contract; four sigmoid masks are not calibrated physical probabilities.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import signal
import sys
import tempfile
import time
import warnings
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

FACTORS = ("C", "F", "G", "D")
VERSION = "1.2.0"
INDEX_SCHEMA = "eafd.training_index.v1"
CHECKPOINT_SCHEMA = "eafd.segmentation_checkpoint.v1"


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# DATA_BEGIN: dataset/index/cache implementation (single-file section).

class DataContractError(ValueError):
    """A source image, mask or index does not satisfy the training contract."""


def _data_error(sample: str, message: str) -> DataContractError:
    return DataContractError(f"{sample}: {message}")


def _score_level(score: float) -> str | None:
    return "H" if score >= .75 else "M" if score >= .5 else "L" if score >= .25 else None


def _data_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise DataContractError(f"Dataset paths must be relative and stay inside data_dir: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise DataContractError(f"Dataset path escapes data_dir: {relative}")
    return resolved


def _binary_png(path: Path, foreground: int, shape: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "PNG":
            raise DataContractError(f"A binary PNG is required: {path}")
        # Accept redundant RGB encoding, but never silently discard a colour or alpha channel.
        if image.mode in ("1", "L", "P"):
            values = np.asarray(image.convert("RGB") if image.mode == "P" else image.convert("L"))
        else:
            values = np.asarray(image)
        if values.ndim == 3:
            if values.shape[2] not in (3, 4) or not np.all(values[..., :3] == values[..., :1]):
                raise DataContractError(f"Mask is not grayscale: {path}")
            if values.shape[2] == 4 and not np.all(values[..., 3] == 255):
                raise DataContractError(f"Transparent mask is ambiguous: {path}")
            values = values[..., 0]
        if values.ndim != 2 or not np.all((values == 0) | (values == 255)):
            raise DataContractError(f"Mask contains values other than 0 and 255: {path}")
        if shape is not None and tuple(values.shape) != tuple(shape):
            raise DataContractError(f"Mask shape {values.shape} != RGB shape {shape}: {path}")
        return np.asarray(values == foreground, dtype=bool)


def _cover_roi(roi: np.ndarray, height: int, width: int) -> np.ndarray:
    """Production's exact cover / nearest / integer-center-crop transform."""
    old_h, old_w = roi.shape
    scale = max(width / old_w, height / old_h)
    new_w, new_h = max(width, round(old_w * scale)), max(height, round(old_h * scale))
    left, top = (new_w - width) // 2, (new_h - height) // 2
    image = Image.fromarray(roi.astype(np.uint8) * 255).resize(
        (new_w, new_h), Image.Resampling.NEAREST)
    return np.asarray(image.crop((left, top, left + width, top + height))) == 255


def _roi_semantic_hash(roi: np.ndarray, policy: str) -> str:
    digest = hashlib.sha256(policy.encode())
    digest.update(int(roi.shape[0]).to_bytes(4, "big"))
    digest.update(int(roi.shape[1]).to_bytes(4, "big"))
    digest.update(np.packbits(roi, bitorder="big").tobytes())
    return digest.hexdigest()


def _atomic_png(path: Path, binary: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            Image.fromarray(binary.astype(np.uint8) * 255).save(handle, format="PNG")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class SampleStore:
    """Validated native-resolution samples; bounded process-local or lossless disk cache.

    Disk layout is HWC uint8: RGB in channels 0:3, then C/F/G/D/ROI in bits 0:5.
    This is not a lossy resized cache. Cache keys include contract metadata and every
    source's size/mtime_ns; optional SHA checks also detect same-stat modifications.
    """

    def __init__(self, data_dir, cache_mode="ram", cache_dir=None, ram_cache_mb=256,
                 verify_hashes=False):
        if cache_mode not in ("none", "ram", "disk"):
            raise ValueError("cache_mode must be none, ram or disk")
        if ram_cache_mb < 0:
            raise ValueError("ram_cache_mb must be nonnegative")
        self.data_dir = Path(data_dir).resolve()
        self.cache_mode = cache_mode
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        if cache_mode == "disk" and self.cache_dir is None:
            raise ValueError("disk cache requires cache_dir")
        self.ram_limit = int(ram_cache_mb * 1024 * 1024)
        self.verify_hashes = verify_hashes
        self._pid = os.getpid()
        self._lru = OrderedDict()
        self._ram_bytes = 0

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_lru=OrderedDict(), _ram_bytes=0, _pid=None)
        return state

    def _sources(self, record):
        sources = [(_data_path(self.data_dir, record["image_path"]), record.get("image_sha256"))]
        sources.extend((_data_path(self.data_dir, path), record.get("mask_sha256", {}).get(factor))
                       for factor, path in sorted(record["mask_paths"].items()))
        sources.append((Path(record["roi"]["path"]), record["roi"].get("file_sha256")))
        return sources

    def _key(self, record):
        stats = []
        for path, expected_hash in self._sources(record):
            info = path.stat()  # Missing sources must not be hidden by a cached sample.
            if self.verify_hashes:
                if not expected_hash or file_sha256(path) != expected_hash:
                    raise _data_error(record["id"], f"SHA256 missing or mismatched: {path}")
            stats.append((str(path.resolve()), info.st_size, info.st_mtime_ns))
        return stable_hash({"schema": "eafd.lossless_cache.v1", "record": record, "stats": stats})

    def _decode(self, record):
        sample = record["id"]
        with Image.open(_data_path(self.data_dir, record["image_path"])) as image:
            if image.mode != "RGB":
                raise _data_error(sample, f"Synthetic RGB must have RGB mode, got {image.mode}")
            rgb = np.array(image, dtype=np.uint8)
        shape = tuple(rgb.shape[:2])
        if "height" in record and shape != (record["height"], record["width"]):
            raise _data_error(sample, "RGB dimensions changed after preparation")
        roi = _binary_png(Path(record["roi"]["path"]), 255)
        if record["roi"]["transform"] == "cover_nearest_center_crop":
            roi = _cover_roi(roi, *shape)
        elif record["roi"]["transform"] != "identity" or roi.shape != shape:
            raise _data_error(sample, "Per-ID ROI shape/transform mismatch")
        if int(roi.sum()) != record["specimen_pixel_count"] or not roi.any():
            raise _data_error(sample, "Specimen denominator does not match the authoritative ROI")
        target = np.zeros((4, *shape), dtype=bool)
        for channel, factor in enumerate(FACTORS):
            if record["mask_status"][factor] == "emitted":
                target[channel] = _binary_png(_data_path(self.data_dir, record["mask_paths"][factor]), 0, shape)
                if not target[channel].any():
                    raise _data_error(sample, f"Emitted {factor} mask is empty")
            if int(target[channel].sum()) != record["factor_pixel_counts"][factor]:
                raise _data_error(sample, f"{factor} pixel count mismatch")
        if np.any(target & ~roi[None]):
            raise _data_error(sample, "Factor mask extends outside authoritative specimen ROI")
        if record.get("d_subset_f_required", False) and np.any(target[3] & ~target[1]):
            raise _data_error(sample, "D extends outside F despite the recorded synthesis D-subset-F postcondition")
        union = np.any(target, axis=0)
        if record["mask_status"]["EAFD"] == "emitted":
            eafd = _binary_png(_data_path(self.data_dir, record["mask_paths"]["EAFD"]), 0, shape)
            if not np.array_equal(eafd, union):
                raise _data_error(sample, "EAFD mask must equal C | F | G | D exactly")
        elif union.any():
            raise _data_error(sample, "EAFD is omitted although a retained factor is nonempty")
        if int(union.sum()) != record["final_total_pixel_count"]:
            raise _data_error(sample, "EAFD union pixel count mismatch")
        return rgb, target, roi

    def _disk_load(self, path, record):
        packed = np.load(path, mmap_mode="r", allow_pickle=False)
        if packed.dtype != np.uint8 or packed.shape != (record["height"], record["width"], 4):
            raise DataContractError(f"Invalid packed cache shape/dtype: {path}")
        bits = packed[..., 3]
        if np.any(bits & 224):
            raise DataContractError(f"Invalid packed cache bits: {path}")
        target = np.stack([(bits & (1 << k)) != 0 for k in range(4)])
        roi = (bits & 16) != 0
        if (int(roi.sum()) != record["specimen_pixel_count"] or np.any(target & ~roi[None])
                or int(np.any(target, axis=0).sum()) != record["final_total_pixel_count"]
                or (record.get("d_subset_f_required", False) and np.any(target[3] & ~target[1]))
                or any(int(target[k].sum()) != record["factor_pixel_counts"][factor]
                       for k, factor in enumerate(FACTORS))):
            raise DataContractError(f"Packed cache masks/counts disagree with the record: {path}")
        return packed[..., :3], target, roi

    def _disk_write(self, path, arrays):
        rgb, target, roi = arrays
        packed = np.empty((*roi.shape, 4), dtype=np.uint8)
        packed[..., :3] = rgb
        packed[..., 3] = roi.astype(np.uint8) << 4
        for channel in range(4):
            packed[..., 3] |= target[channel].astype(np.uint8) << channel
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.save(handle, packed, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load(self, record):
        if self._pid != os.getpid():
            self._pid, self._lru, self._ram_bytes = os.getpid(), OrderedDict(), 0
        key = self._key(record)
        if self.cache_mode == "ram" and key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        cache_path = self.cache_dir / key[:2] / (key + ".npy") if self.cache_mode == "disk" else None
        if cache_path is not None and cache_path.exists():
            try:
                return self._disk_load(cache_path, record)
            except (OSError, ValueError, EOFError):
                warnings.warn(f"Rebuilding corrupt cache entry: {cache_path}")
        arrays = self._decode(record)
        if cache_path is not None:
            self._disk_write(cache_path, arrays)
            return self._disk_load(cache_path, record)
        for array in arrays:
            array.setflags(write=False)
        if self.cache_mode == "ram":
            size = sum(array.nbytes for array in arrays)
            while self._lru and self._ram_bytes + size > self.ram_limit:
                _, old = self._lru.popitem(last=False)
                self._ram_bytes -= sum(array.nbytes for array in old)
            if size <= self.ram_limit:
                self._lru[key] = arrays
                self._ram_bytes += size
        return arrays


def _discover_manifests(data_dir: Path, supplied) -> list[Path]:
    if supplied:
        paths = [(Path(path) if Path(path).is_absolute() else data_dir / path).resolve() for path in supplied]
    else:
        canonical = data_dir / "synthetic_manifest.jsonl"
        numbered = []
        for path in data_dir.glob("synthetic_manifest_*.jsonl"):
            suffix = path.stem.removeprefix("synthetic_manifest_")
            if suffix.isdigit():
                numbered.append((int(suffix), path.resolve()))
        if canonical.exists() and numbered:
            raise DataContractError("Both canonical and numbered manifests exist; select one set with --manifests")
        paths = [canonical.resolve()] if canonical.exists() else [path for _, path in sorted(numbered)]
    if not paths or len(paths) != len(set(paths)):
        raise DataContractError("No manifests found, or the same manifest was selected twice")
    names = [path.name for path in paths]
    if "synthetic_manifest.jsonl" in names and any(name.startswith("synthetic_manifest_") for name in names):
        raise DataContractError("Do not combine canonical and numbered manifests")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def _lean_record(raw: dict, data_dir: Path, roi: dict) -> dict:
    sample = raw.get("synthetic_id")
    if not isinstance(sample, str) or not sample or Path(sample).name != sample or sample in (".", ".."):
        raise DataContractError("synthetic_id must be a nonempty filename-safe string")
    record = {"id": sample, "synthetic_index": raw.get("synthetic_index"),
              "image_path": raw.get("image_path"), "image_sha256": raw.get("image_sha256"),
              "mask_paths": {}, "mask_sha256": {}, "mask_status": {},
              "factor_pixel_counts": {}, "factor_scores": {}, "factor_levels": {}, "roi": roi}
    if not isinstance(record["image_path"], str):
        raise _data_error(sample, "image_path is required")
    _data_path(data_dir, record["image_path"])
    for factor in (*FACTORS, "EAFD"):
        status = raw.get("mask_status", {}).get(factor)
        if status not in ("emitted", "omitted_below_0.25"):
            raise _data_error(sample, f"{factor}: explicit emitted/omitted_below_0.25 status is required")
        score = raw.get("eafd_score") if factor == "EAFD" else raw.get("factor_scores", {}).get(factor)
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise _data_error(sample, f"{factor}: a finite recorded score in [0,1] is required")
        level = raw.get("eafd_level") if factor == "EAFD" else raw.get("factor_levels", {}).get(factor)
        if level != _score_level(score) or (status == "emitted") != (score >= .25):
            raise _data_error(sample, f"{factor}: status/level disagrees with recorded score thresholds")
        path = raw.get("mask_paths", {}).get(factor)
        if status == "emitted":
            if not isinstance(path, str) or not path:
                raise _data_error(sample, f"{factor}: emitted mask path is missing")
            _data_path(data_dir, path)
            record["mask_paths"][factor] = path
            record["mask_sha256"][factor] = raw.get("mask_sha256", {}).get(factor)
        elif path:
            raise _data_error(sample, f"{factor}: omitted mask still has an emitted path")
        record["mask_status"][factor] = status
        if factor != "EAFD":
            count = raw.get("factor_pixel_counts", {}).get(factor)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise _data_error(sample, f"{factor}: nonnegative integer pixel count required")
            if status != "emitted" and count != 0:
                raise _data_error(sample, f"{factor}: omitted mask must have zero retained pixels")
            record["factor_pixel_counts"][factor] = count
            record["factor_scores"][factor] = score
            record["factor_levels"][factor] = level
    for field in ("specimen_pixel_count", "final_total_pixel_count"):
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if field == "specimen_pixel_count" else 0):
            raise _data_error(sample, f"Invalid {field}")
        record[field] = value
    retained = [factor for factor in FACTORS if record["mask_status"][factor] == "emitted"]
    if set(raw.get("retained_factors", [])) != set(retained):
        raise _data_error(sample, "retained_factors differs from emitted mask status")
    record["combo"] = "".join(retained) or "negative"
    record["eafd_score"], record["eafd_level"] = raw["eafd_score"], raw["eafd_level"]
    record["stratum"] = record["combo"] + "/" + (record["eafd_level"] or "none")
    for field in ("synthesis_mode", "scoring_policy_id", "c_score_policy_id", "background_sample_id",
                  "background_dataset_fingerprint", "background_manifest_sha256", "donor_bank_set_fingerprint",
                  "recipe_config_fingerprint", "composition_recipe_config_fingerprint", "schema_version",
                  "source_clean_provenance", "source_declared_clean", "damage_classification_target"):
        record[field] = raw.get(field)
    if not record["scoring_policy_id"] or not record["c_score_policy_id"]:
        raise _data_error(sample, "Recorded factor/C score policy IDs are required; scores are not reconstructed")
    placements = raw.get("recipe", {}).get("placements", [])
    # This checks an input label-generation promise, not a physical claim or a
    # mandatory relation between new model predictions.
    record["d_subset_f_required"] = bool(raw.get("placement_transform", {}).get("policy", {}).get(
        "d_subset_f_postcondition", False))
    record["donor_ids"] = sorted({str(place.get("donor_dataset_fingerprint", "")) + ":" +
                                  str(place["donor_sample_id"]) for place in placements if place.get("donor_sample_id")})
    record["donor_asset_ids"] = sorted({str(place["asset_id"]) for place in placements if place.get("asset_id")})
    return record


def _stratified_split(records: list[dict], train_count: int, val_count: int, seed: int):
    if train_count < 1 or val_count < 1 or train_count + val_count != len(records):
        raise DataContractError(f"Selected {len(records)} records, but train_count + val_count = "
                                f"{train_count} + {val_count}; set exact counts (also for --limit smoke runs)")
    groups = defaultdict(list)
    for record in records:
        groups[record["stratum"]].append(record["id"])
    ideal = {key: len(ids) * val_count / len(records) for key, ids in groups.items()}
    quotas = {key: math.floor(value) for key, value in ideal.items()}
    rank = sorted(groups, key=lambda key: (-(ideal[key] - quotas[key]), stable_hash([seed, key])))
    for key in rank[:val_count - sum(quotas.values())]:
        quotas[key] += 1
    train_ids, val_ids, strata = [], [], {}
    for key in sorted(groups):
        ids = sorted(groups[key], key=lambda sample: stable_hash([seed, "split", sample]))
        count = quotas[key]
        val_ids.extend(ids[:count])
        train_ids.extend(ids[count:])
        strata[key] = {"all": len(ids), "train": len(ids) - count, "val": count}
    # Mixing strata here avoids consecutive class blocks in consumers without a sampler.
    train_ids.sort(key=lambda sample: stable_hash([seed, "train_order", sample]))
    val_ids.sort(key=lambda sample: stable_hash([seed, "val_order", sample]))
    return {"seed": seed, "train": train_ids, "val": val_ids, "strata": strata,
            "policy": "fixed_image_id_largest_remainder_negative_combo_eafd_grade_v1"}


def _source_overlap_report(records, splits):
    assignment = {sample: "train" for sample in splits["train"]}
    assignment.update({sample: "val" for sample in splits["val"]})
    sets = {split: {"backgrounds": set(), "donors": set(), "donor_assets": set()} for split in ("train", "val")}
    for record in records:
        target = sets[assignment[record["id"]]]
        target["backgrounds"].add(str(record.get("background_dataset_fingerprint")) + ":" + str(record.get("background_sample_id")))
        target["donors"].update(record["donor_ids"])
        target["donor_assets"].update(record["donor_asset_ids"])
    return {"interpretation": "Synthetic image-ID validation; shared donor/background sources are not independent real specimens.",
            **{key: {"train_unique": len(sets["train"][key]), "val_unique": len(sets["val"][key]),
                      "shared_unique": len(sets["train"][key] & sets["val"][key])}
               for key in ("backgrounds", "donors", "donor_assets")}}


def prepare_dataset(args) -> None:
    """Read-only validation of sources, then persist a compact, fixed image-ID split."""
    data_dir, index_dir = Path(args.data_dir).resolve(), Path(args.index_dir).resolve()
    if (index_dir / "dataset.json").exists():
        raise DataContractError(f"Index already exists; choose a new index_dir to preserve the fixed split: {index_dir}")
    manifests = _discover_manifests(data_dir, getattr(args, "manifests", None))
    roi_dir = Path(args.roi_dir).resolve() if getattr(args, "roi_dir", None) else None
    background_path = Path(args.background_manifest).resolve() if getattr(args, "background_manifest", None) else None
    backgrounds, artifact_root, background_digest, background_fingerprint = {}, None, None, None
    background_file_digest = None
    if roi_dir is None:
        if background_path is None:
            raise DataContractError("Supply --background-manifest or --roi-dir; ROI inference is deliberately unsupported")
        with background_path.open(encoding="utf-8") as handle:
            document = json.load(handle)
        # The synthesis contract calls this 'sha256' but hashes canonical JSON,
        # not the original file's whitespace/indentation. Keep both provenances.
        background_digest, background_fingerprint = stable_hash(document), document.get("dataset_fingerprint")
        background_file_digest = file_sha256(background_path)
        artifact_root_value = getattr(args, "background_artifact_root", None) or document.get("artifact_root")
        if not artifact_root_value:
            raise DataContractError("Background artifact_root is absent; supply --background-artifact-root")
        artifact_root = Path(artifact_root_value).expanduser()
        if not artifact_root.is_absolute():
            artifact_root = background_path.parent / artifact_root
        for sample in document.get("samples", []):
            key = sample.get("sample_id")
            if not key or key in backgrounds:
                raise DataContractError("Background manifest contains missing/duplicate sample IDs")
            backgrounds[key] = sample
    index_dir.mkdir(parents=True, exist_ok=True)
    exported_rois = {}

    def resolve_roi(raw):
        sample_id = raw.get("synthetic_id", "")
        if not isinstance(sample_id, str) or Path(sample_id).name != sample_id or sample_id in ("", ".", ".."):
            raise DataContractError("Invalid synthetic ID for ROI lookup")
        if roi_dir is not None:
            source = roi_dir / (sample_id + "_ROI.png")
            key, transform, policy = sample_id, "identity", "explicit_per_synthetic_id_roi_v1"
            binary = None
        else:
            key = raw.get("background_sample_id")
            if key not in backgrounds:
                raise _data_error(sample_id, f"Background {key!r} is absent from the supplied manifest")
            if raw.get("background_dataset_fingerprint") != background_fingerprint:
                raise _data_error(sample_id, "Background dataset fingerprint mismatch")
            if raw.get("background_manifest_sha256") != background_digest:
                raise _data_error(sample_id, "Background manifest canonical JSON SHA256 mismatch (relocate artifacts, not manifest contents)")
            sample = backgrounds[key]
            source = _data_path(artifact_root.resolve(), sample["specimen_roi_path"])
            transform, policy = "cover_nearest_center_crop", sample.get("specimen_roi_policy_id")
            binary = None
        if key in exported_rois:
            return exported_rois[key]
        if roi_dir is None:
            if not sample.get("specimen_roi_file_sha256") or file_sha256(source) != sample["specimen_roi_file_sha256"]:
                raise _data_error(sample_id, f"Background ROI file SHA256 mismatch: {source}")
            binary = _binary_png(source, 255)
            if int(binary.sum()) != sample.get("specimen_pixel_count"):
                raise _data_error(sample_id, "Prepared background ROI pixel count mismatch")
            if not policy or _roi_semantic_hash(binary, policy) != sample.get("specimen_roi_sha256"):
                raise _data_error(sample_id, "Prepared background ROI semantic hash mismatch")
        else:
            binary = _binary_png(source, 255)
        destination = index_dir / "rois" / (stable_hash([key, policy, file_sha256(source)]) + ".png")
        _atomic_png(destination, binary)
        locator = {"path": str(destination), "transform": transform, "policy_id": policy,
                   "file_sha256": file_sha256(destination), "source_file_sha256": file_sha256(source)}
        exported_rois[key] = locator
        return locator

    limit = int(getattr(args, "limit", 0))
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    workers = max(1, int(getattr(args, "prepare_workers", 4)))
    store = SampleStore(data_dir, cache_mode="none", verify_hashes=getattr(args, "verify_hashes", False))
    cache_mode = getattr(args, "cache_mode", "ram")
    warming = bool(getattr(args, "build_cache", False))
    if warming and cache_mode != "disk":
        raise ValueError("--build-cache requires --cache-mode disk; RAM caches are worker-local and ephemeral")
    warmer = SampleStore(data_dir, cache_mode="disk", cache_dir=getattr(args, "cache_dir", None)) if warming else None
    records, seen_ids, seen_images, seen_image_hashes = [], set(), set(), set()
    manifest_info, batch = [], []

    def validate(record):
        rgb, target, roi = store.load(record)
        record["height"], record["width"] = rgb.shape[:2]
        if warmer is not None:
            key = warmer._key(record)
            warmer._disk_write(warmer.cache_dir / key[:2] / (key + ".npy"), (rgb, target, roi))
        return record

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for manifest in manifests:
            read_count = 0
            with manifest.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if limit and len(seen_ids) >= limit:
                        break
                    if not line.strip():
                        raise DataContractError(f"Blank manifest record: {manifest}:{line_no}")
                    try:
                        raw = json.loads(line)
                        record = _lean_record(raw, data_dir, resolve_roi(raw))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise DataContractError(f"{manifest}:{line_no}: {exc}") from exc
                    if record["id"] in seen_ids or record["image_path"] in seen_images:
                        raise _data_error(record["id"], "Duplicate synthetic ID or image path across selected manifests")
                    image_hash = record.get("image_sha256")
                    if image_hash and image_hash in seen_image_hashes:
                        raise _data_error(record["id"], "Duplicate image SHA256 across distinct IDs; identical RGB must not cross splits")
                    seen_ids.add(record["id"])
                    seen_images.add(record["image_path"])
                    if image_hash:
                        seen_image_hashes.add(image_hash)
                    read_count += 1
                    batch.append(record)
                    if len(batch) >= workers * 2:
                        records.extend(executor.map(validate, batch))
                        batch.clear()
                        if len(records) % 1000 < workers * 2:
                            print(f"prepare: validated {len(records)} images", flush=True)
            manifest_info.append({"path": str(manifest), "sha256": file_sha256(manifest), "selected_records": read_count})
            if limit and len(seen_ids) >= limit:
                break
        if batch:
            records.extend(executor.map(validate, batch))
    splits = _stratified_split(records, int(args.train_count), int(args.val_count), int(args.seed))
    descriptor, temporary = tempfile.mkstemp(prefix="records.", suffix=".jsonl.tmp", dir=index_dir)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, index_dir / "records.jsonl")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    atomic_json(index_dir / "splits.json", splits)
    metadata = {"schema": INDEX_SCHEMA, "version": VERSION, "data_dir": str(data_dir),
                "record_count": len(records), "train_count": len(splits["train"]), "val_count": len(splits["val"]),
                "manifests": manifest_info, "records_sha256": file_sha256(index_dir / "records.jsonl"),
                "background_manifest_canonical_sha256": background_digest,
                "background_manifest_file_sha256": background_file_digest,
                "splits_sha256": file_sha256(index_dir / "splits.json"), "strata": splits["strata"],
                "roi_policy": "authoritative_export_no_inferred_fallback", "roi_count": len(exported_rois),
                "factor_order": list(FACTORS), "factor_foreground": 0, "roi_foreground": 255,
                "score_policy_ids": sorted({record["scoring_policy_id"] for record in records}),
                "c_score_policy_ids": sorted({record["c_score_policy_id"] for record in records}),
                "source_overlap": _source_overlap_report(records, splits),
                "validation_semantics": "Held-out synthetic IDs, not held-out source specimens; real test is never used for selection.",
                "source_hashes_verified": bool(getattr(args, "verify_hashes", False)),
                "cache_built": warming}
    metadata["fingerprint"] = stable_hash(metadata)
    atomic_json(index_dir / "dataset.json", metadata)  # Completion marker is written last.
    print(json.dumps({"index_dir": str(index_dir), "records": len(records), "train": len(splits["train"]),
                      "val": len(splits["val"]), "source_overlap": metadata["source_overlap"]}, ensure_ascii=False), flush=True)


def load_index(index_dir: Path, split: str) -> tuple[list[dict], dict]:
    index_dir = Path(index_dir).resolve()
    if split == "validation":
        split = "val"
    if split not in ("train", "val", "all"):
        raise ValueError("split must be train, val or all")
    with (index_dir / "dataset.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema") != INDEX_SCHEMA or metadata.get("factor_order") != list(FACTORS):
        raise DataContractError("Unsupported training index schema or factor order")
    fingerprint_body = {key: value for key, value in metadata.items() if key != "fingerprint"}
    if stable_hash(fingerprint_body) != metadata.get("fingerprint"):
        raise DataContractError("Index metadata fingerprint mismatch")
    for name in ("records", "splits"):
        path = index_dir / ("records.jsonl" if name == "records" else "splits.json")
        if file_sha256(path) != metadata.get(name + "_sha256"):
            raise DataContractError(f"Index {name} hash mismatch")
    with (index_dir / "splits.json").open(encoding="utf-8") as handle:
        splits = json.load(handle)
    train_ids, val_ids = splits["train"], splits["val"]
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids) or set(train_ids) & set(val_ids):
        raise DataContractError("Split IDs are duplicated or overlap")
    if len(train_ids) != metadata["train_count"] or len(val_ids) != metadata["val_count"]:
        raise DataContractError("Split lengths differ from metadata")
    selected = train_ids + val_ids if split == "all" else splits[split]
    selected_set, all_ids, records_by_id = set(selected), set(), {}
    with (index_dir / "records.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["id"] in all_ids:
                raise DataContractError("Duplicate record ID in index")
            all_ids.add(record["id"])
            if record["id"] in selected_set:
                records_by_id[record["id"]] = record
    if all_ids != set(train_ids) | set(val_ids) or len(all_ids) != metadata["record_count"]:
        raise DataContractError("Index records and split IDs differ")
    metadata = dict(metadata, split=split, split_ids=selected, index_dir=str(index_dir))
    return [records_by_id[sample] for sample in selected], metadata


class TileDataset(Dataset):
    """Native-resolution tiles with immutable, worker-count-independent epoch seeds."""

    def __init__(self, records, store, tile_size=512, tiles_per_image=1, seed=42,
                 augment=True, hflip=.5, vflip=.5, rotate90=True, brightness=.1,
                 contrast=.1, saturation=.05, crop_c_probability=.25):
        if tile_size < 1 or tiles_per_image < 1:
            raise ValueError("tile_size and tiles_per_image must be positive")
        if any(not 0 <= value <= 1 for value in (hflip, vflip, crop_c_probability)):
            raise ValueError("Flip and C crop probabilities must be in [0,1]")
        if any(not 0 <= value <= 1 for value in (brightness, contrast, saturation)):
            raise ValueError("Colour augmentation magnitudes must be in [0,1]")
        self.records, self.store = records, store
        self.tile_size, self.tiles_per_image, self.seed = int(tile_size), int(tiles_per_image), int(seed)
        self.augment, self.hflip, self.vflip, self.rotate90 = augment, hflip, vflip, rotate90
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation
        self.crop_c_probability = crop_c_probability

    def __len__(self):
        return len(self.records) * self.tiles_per_image

    def __getitem__(self, index):
        flat_index, epoch = index if isinstance(index, (tuple, list)) else (index, 0)
        flat_index, epoch = int(flat_index), int(epoch)
        if not 0 <= flat_index < len(self):
            raise IndexError(flat_index)
        image_index, view = divmod(flat_index, self.tiles_per_image)
        record = self.records[image_index]
        seed = int(stable_hash([self.seed, epoch, record["id"], view])[:16], 16)
        rng = np.random.default_rng(seed)
        rgb, target, roi = self.store.load(record)
        height, width, size = rgb.shape[0], rgb.shape[1], self.tile_size
        max_x, max_y = max(0, width - size), max(0, height - size)
        if rng.random() < self.crop_c_probability and target[0].any():
            points = np.flatnonzero(target[0])
            point = int(points[int(rng.integers(len(points)))])
            point_y, point_x = divmod(point, width)
            low_x, high_x = max(0, point_x - size + 1), min(point_x, max_x)
            low_y, high_y = max(0, point_y - size + 1), min(point_y, max_y)
            x = int(rng.integers(low_x, high_x + 1)) if high_x >= low_x else 0
            y = int(rng.integers(low_y, high_y + 1)) if high_y >= low_y else 0
        else:
            x, y = int(rng.integers(max_x + 1)), int(rng.integers(max_y + 1))
        crop_h, crop_w = min(size, height - y), min(size, width - x)
        tile = np.zeros((size, size, 3), dtype=np.uint8)
        masks = np.zeros((4, size, size), dtype=bool)
        valid = np.zeros((size, size), dtype=bool)
        tile[:crop_h, :crop_w] = rgb[y:y+crop_h, x:x+crop_w]
        masks[:, :crop_h, :crop_w] = target[:, y:y+crop_h, x:x+crop_w]
        valid[:crop_h, :crop_w] = roi[y:y+crop_h, x:x+crop_w]
        if self.augment:
            if rng.random() < self.hflip:
                tile, masks, valid = tile[:, ::-1], masks[:, :, ::-1], valid[:, ::-1]
            if rng.random() < self.vflip:
                tile, masks, valid = tile[::-1], masks[:, ::-1], valid[::-1]
            if self.rotate90:
                turns = int(rng.integers(4))
                tile, masks, valid = np.rot90(tile, turns), np.rot90(masks, turns, axes=(1, 2)), np.rot90(valid, turns)
            image = Image.fromarray(np.ascontiguousarray(tile))
            for enhancer, magnitude in ((ImageEnhance.Brightness, self.brightness),
                                        (ImageEnhance.Contrast, self.contrast),
                                        (ImageEnhance.Color, self.saturation)):
                if magnitude:
                    image = enhancer(image).enhance(float(rng.uniform(1 - magnitude, 1 + magnitude)))
            tile = np.asarray(image)
        return {"image": torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1), dtype=np.float32)) / 255.,
                "target": torch.from_numpy(np.ascontiguousarray(masks, dtype=np.float32)),
                "valid": torch.from_numpy(np.ascontiguousarray(valid[None], dtype=np.float32)),
                "id": record["id"], "view": view, "epoch": epoch}

# DATA_END


# MODEL_BEGIN: encoder/decoder/loss implementation (single-file section).
class _ConvNormAct(nn.Sequential):
    """Spatial decoder block; GroupNorm also supports very small batches."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        groups = math.gcd(8, out_channels)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )


class _DecoderStep(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.block = _ConvNormAct(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, size: tuple[int, int],
                skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            if skip.shape[-2:] != size:
                raise RuntimeError("DECODER_SKIP_SHAPE_MISMATCH")
            x = torch.cat((x, skip), dim=1)
        return self.block(x)


class _CHighResBranch(nn.Module):
    """Independent native-resolution C encoder/decoder, with frozen-base context.

    RGB is encoded at strides 1, 2 and 4 rather than enlarged or super-resolved.
    All four ConvNeXt stage maps are projected and fused at quarter resolution;
    independent half/full-resolution RGB skips then recover the C mask. There
    is no input from the old C logit, no old-positive gate, and no residual
    addition to the old C prediction. Context maps are detached by the caller's
    frozen-base policy in C-only training, not by this reusable module itself.
    """

    @staticmethod
    def validate_settings(channels, context_channels, initial_probability):
        try:
            channels = tuple(channels)
        except TypeError as error:
            raise ValueError('C_HIGHRES_CHANNELS_REQUIRE_THREE_POSITIVE_INTEGERS') from error
        if (len(channels) != 3 or any(isinstance(c, bool) or not isinstance(c, int) or c <= 0
                                     for c in channels)):
            raise ValueError('C_HIGHRES_CHANNELS_REQUIRE_THREE_POSITIVE_INTEGERS')
        if (isinstance(context_channels, bool) or not isinstance(context_channels, int)
                or context_channels <= 0):
            raise ValueError('C_CONTEXT_CHANNELS_REQUIRE_POSITIVE_INTEGER')
        if (isinstance(initial_probability, bool) or not isinstance(initial_probability, (int, float))
                or not math.isfinite(initial_probability) or not 0 < initial_probability < 1):
            raise ValueError('C_INITIAL_PROBABILITY_MUST_BE_FINITE_AND_STRICTLY_BETWEEN_ZERO_ONE')
        return channels, context_channels, float(initial_probability)

    def __init__(self, encoder_channels: Sequence[int],
                 channels: Sequence[int] = (32, 64, 128), context_channels: int = 32,
                 initial_probability: float = .01, gradient_checkpointing: bool = False):
        super().__init__()
        channels, context_channels, initial_probability = self.validate_settings(
            channels, context_channels, initial_probability)
        encoder_channels = tuple(encoder_channels)
        if (len(encoder_channels) != 4 or any(isinstance(c, bool) or not isinstance(c, int) or c <= 0
                                            for c in encoder_channels)):
            raise ValueError('C_HIGHRES_REQUIRES_FOUR_ENCODER_CHANNEL_COUNTS')
        self.channels = channels
        self.encoder_channels = encoder_channels
        self.context_channels = context_channels
        self.gradient_checkpointing = bool(gradient_checkpointing)
        full_channels, half_channels, quarter_channels = channels
        self.rgb_full = _ConvNormAct(3, full_channels)
        self.rgb_half = _ConvNormAct(full_channels, half_channels, stride=2)
        self.rgb_quarter = _ConvNormAct(half_channels, quarter_channels, stride=2)
        # Avoid spatial normalization on individual stage maps: the deepest
        # map may legitimately be 1x1 for a batch-one 32-pixel smoke-test tile.
        self.context_projections = nn.ModuleList([
            nn.Conv2d(c, context_channels, kernel_size=1, bias=False) for c in encoder_channels
        ])
        self.context_fusion = _ConvNormAct(quarter_channels + 4 * context_channels, quarter_channels)
        self.decoder_half = _DecoderStep(quarter_channels, half_channels, half_channels)
        self.decoder_full = _DecoderStep(half_channels, full_channels, full_channels)
        self.head = nn.Conv2d(full_channels, 1, kernel_size=1)
        # A sparse foreground prior is only an initialization, not a threshold,
        # gate or calibrated damage probability. Small nonzero head weights
        # allow gradients through the whole new path from the first update.
        nn.init.normal_(self.head.weight, mean=0., std=1e-3)
        nn.init.constant_(self.head.bias, math.log(initial_probability) - math.log1p(-initial_probability))

    def _run(self, block, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            # Non-reentrant checkpointing also trains projections/first RGB
            # blocks whose inputs do not require gradients (the base is frozen).
            from torch.utils.checkpoint import checkpoint
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, rgb: torch.Tensor, features: Sequence[torch.Tensor]) -> torch.Tensor:
        # EAFDModel validates pixel range and native dimensions before its one
        # encoder pass. Guard the exact multiscale feature contract here too.
        if len(features) != 4:
            raise RuntimeError('C_HIGHRES_REQUIRES_ALL_FOUR_ENCODER_FEATURES')
        height, width = rgb.shape[-2:]
        for feature, channels, stride in zip(features, self.encoder_channels, (4, 8, 16, 32)):
            if feature.shape != (rgb.shape[0], channels, height // stride, width // stride):
                raise RuntimeError('C_HIGHRES_CONTEXT_FEATURE_SHAPE_MISMATCH')
        full = self._run(self.rgb_full, rgb)
        half = self._run(self.rgb_half, full)
        quarter = self._run(self.rgb_quarter, half)
        context = [F.interpolate(self._run(projection, feature), size=quarter.shape[-2:],
                                 mode='bilinear', align_corners=False)
                   for projection, feature in zip(self.context_projections, features)]
        fused = self._run(self.context_fusion, torch.cat((quarter, *context), dim=1))
        decoded = self._run(self.decoder_half, fused, half.shape[-2:], half)
        decoded = self._run(self.decoder_full, decoded, full.shape[-2:], full)
        return self.head(decoded)


def _load_encoder_checkpoint(encoder: nn.Module, path: Path) -> dict[str, Any]:
    """Load dense timm/official ConvNeXt V2 encoder tensors, strictly.

    Only classifier/final-classification-norm tensors may be discarded. Sparse
    FCMAE training checkpoints must first be converted to a dense checkpoint;
    arbitrary partial encoders and full EAFD training checkpoints are rejected.
    """
    from timm.models.convnext import checkpoint_filter_fn

    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ENCODER_CHECKPOINT_NOT_FOUND: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("ENCODER_CHECKPOINT_MUST_CONTAIN_A_STATE_DICT")
    state = payload
    for key in ("state_dict", "model", "model_ema", "encoder"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break
    if not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                            for k, v in state.items()):
        raise ValueError("ENCODER_CHECKPOINT_MUST_CONTAIN_ONLY_NAMED_TENSORS")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    if all(k.startswith("encoder.") for k in state):
        state = {k.removeprefix("encoder."): v for k, v in state.items()}
    checkpoint_format = "timm_dense"
    if any(k.startswith("downsample_layers.") for k in state):
        if any(k.endswith(".kernel") for k in state):
            raise ValueError("SPARSE_FCMAE_CHECKPOINT_REQUIRES_DENSE_CONVERSION")
        state = checkpoint_filter_fn(state, encoder)
        checkpoint_format = "official_dense"
    discarded = sorted(k for k in state if k.startswith(("head.", "norm.", "norm_pre.")))
    state = {k: v for k, v in state.items() if k not in discarded}
    # No strict=False fallback: a missing stem, block, GRN or downsampler fails.
    encoder.load_state_dict(state, strict=True)
    return {"source": "local_checkpoint", "path": str(path),
            "sha256": file_sha256(path), "format": checkpoint_format,
            "discarded_classifier_keys": discarded}


class EAFDModel(nn.Module):
    """Full ConvNeXt V2 spatial encoder and a four-label segmentation decoder.

    Input is unnormalized float RGB in [0, 1]. Output contains logits in fixed
    C, F, G, D order, NOT softmax classes or calibrated frost probabilities.
    The optional detail/refinement paths are learned convolutions, not mask
    dilation, topology repair, grade prediction, or physical-causality rules.
    C-highres is a separate native-RGB multiscale encoder/decoder, not an image
    enlargement or the small legacy residual refiner. Its C head starts fresh;
    only the unchanged base F/G/D function is preserved in C-only training.
    """

    def __init__(self,
                 encoder_name: str = "convnextv2_base.fcmae_ft_in22k_in1k_384",
                 pretrained: bool = True, encoder_checkpoint: str | None = None,
                 decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
                 detail_branch: bool = False, c_refinement: bool = False,
                 detail_channels: int = 16, drop_path: float = 0.1,
                 gradient_checkpointing: bool = False, c_highres: bool = False,
                 c_highres_channels: Sequence[int] = (32, 64, 128),
                 c_context_channels: int = 32, c_initial_probability: float = .01):
        super().__init__()
        if not isinstance(c_highres, bool):
            raise ValueError('C_HIGHRES_MUST_BE_BOOLEAN')
        if c_highres and c_refinement:
            raise ValueError('C_HIGHRES_AND_C_REFINEMENT_ARE_MUTUALLY_EXCLUSIVE')
        c_highres_channels, c_context_channels, c_initial_probability = _CHighResBranch.validate_settings(
            c_highres_channels, c_context_channels, c_initial_probability)
        try:
            import timm
        except ImportError as error:
            raise ImportError("EAFDModel requires timm; install Training requirements first") from error
        architecture = encoder_name.split(".", 1)[0]
        expected = {
            "convnextv2_base": ((128, 256, 512, 1024), (3, 3, 27, 3)),
            "convnextv2_atto": ((40, 80, 160, 320), (2, 2, 6, 2)),
        }
        if architecture not in expected:
            raise ValueError("ENCODER_NOT_SUPPORTED: use convnextv2_base; atto is for explicit smoke tests")
        decoder_channels = tuple(int(c) for c in decoder_channels)
        if len(decoder_channels) != 5 or any(c <= 0 for c in decoder_channels):
            raise ValueError("DECODER_CHANNELS_REQUIRE_FIVE_POSITIVE_INTEGERS")
        if not isinstance(detail_channels, int) or detail_channels <= 0:
            raise ValueError("DETAIL_CHANNELS_MUST_BE_A_POSITIVE_INTEGER")
        if not math.isfinite(drop_path) or not 0 <= drop_path < 1:
            raise ValueError("DROP_PATH_MUST_BE_IN_ZERO_ONE_RANGE")
        # First load the complete classifier strictly. Removing its head only
        # afterwards avoids timm's features_only classifier-mismatch relaxation.
        encoder = timm.create_model(
            encoder_name, pretrained=bool(pretrained and encoder_checkpoint is None),
            pretrained_strict=True, in_chans=3, drop_path_rate=drop_path,
        )
        features = encoder.feature_info
        channels = tuple(int(item["num_chs"]) for item in features)
        reductions = tuple(int(item["reduction"]) for item in features)
        depths = tuple(len(stage.blocks) for stage in encoder.stages)
        if (channels, depths) != expected[architecture] or reductions != (4, 8, 16, 32):
            raise RuntimeError(f"ENCODER_FEATURE_CONTRACT_MISMATCH: {channels}, {depths}, {reductions}")
        if len(encoder.stages) != 4 or not hasattr(encoder, "stem"):
            raise RuntimeError("ENCODER_REQUIRES_STEM_AND_FOUR_COMPLETE_STAGES")
        cfg = encoder.pretrained_cfg
        mean, std = cfg.get("mean"), cfg.get("std")
        if (mean is None or std is None or len(mean) != 3 or len(std) != 3
                or not all(math.isfinite(float(v)) for v in (*mean, *std))
                or any(float(v) <= 0 for v in std)):
            raise RuntimeError("ENCODER_NORMALIZATION_CONFIG_INVALID")
        self.register_buffer("rgb_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        encoder.head = nn.Identity()
        encoder.norm_pre = nn.Identity()
        self.encoder = encoder
        self.encoder_channels = channels
        self.encoder_reductions = reductions
        self.encoder_initialization = {"source": "timm_pretrained" if pretrained else "random",
                                       "model": encoder_name}
        if encoder_checkpoint is not None:
            self.encoder_initialization = _load_encoder_checkpoint(encoder, Path(encoder_checkpoint))
        if gradient_checkpointing:
            if not callable(getattr(encoder, "set_grad_checkpointing", None)):
                raise RuntimeError("ENCODER_GRADIENT_CHECKPOINTING_UNSUPPORTED")
            encoder.set_grad_checkpointing(True)
            if not all(getattr(stage, "grad_checkpointing", False) for stage in encoder.stages):
                raise RuntimeError("ENCODER_GRADIENT_CHECKPOINTING_NOT_ENABLED")
        self.detail_branch = bool(detail_branch)
        self.c_refinement = bool(c_refinement)
        self.c_highres = c_highres
        self._c_only_training = False
        if self.detail_branch:
            self.detail_full = _ConvNormAct(3, detail_channels)
            self.detail_half = _ConvNormAct(detail_channels, detail_channels, stride=2)
        extra = detail_channels if self.detail_branch else 0
        inputs = (channels[3], *decoder_channels[:-1])
        skips = (channels[2], channels[1], channels[0], extra, extra)
        self.decoder = nn.ModuleList([
            _DecoderStep(in_c, skip_c, out_c)
            for in_c, skip_c, out_c in zip(inputs, skips, decoder_channels)
        ])
        self.factor_head = nn.Conv2d(decoder_channels[-1], len(FACTORS), kernel_size=1)
        if self.c_refinement:
            # C-only learned residual uses RGB, the full-resolution decoder
            # features, and its initial C logit. F/G/D logits are unchanged.
            self.c_refiner = nn.Sequential(
                _ConvNormAct(decoder_channels[-1] + 3 + 1, detail_channels),
                nn.Conv2d(detail_channels, 1, kernel_size=3, padding=1),
            )
        if self.c_highres:
            self.c_highres_branch = _CHighResBranch(
                channels, channels=c_highres_channels, context_channels=c_context_channels,
                initial_probability=c_initial_probability, gradient_checkpointing=gradient_checkpointing)
        self.model_config = {
            "encoder_name": encoder_name, "pretrained": bool(pretrained),
            "encoder_checkpoint": str(encoder_checkpoint) if encoder_checkpoint is not None else None,
            "decoder_channels": list(decoder_channels), "detail_branch": self.detail_branch,
            "c_refinement": self.c_refinement, "detail_channels": detail_channels,
            "drop_path": drop_path, "gradient_checkpointing": bool(gradient_checkpointing),
            "c_highres": self.c_highres, "c_highres_channels": list(c_highres_channels),
            "c_context_channels": c_context_channels, "c_initial_probability": c_initial_probability,
        }

    @staticmethod
    def _validate_rgb(rgb: torch.Tensor) -> None:
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("MODEL_INPUT_REQUIRES_FLOAT_B3HW_RGB")
        if rgb.shape[0] < 1 or min(rgb.shape[-2:]) < 32 or any(d % 32 for d in rgb.shape[-2:]):
            raise ValueError("MODEL_INPUT_HEIGHT_WIDTH_MUST_BE_POSITIVE_MULTIPLES_OF_32; pad explicitly")
        if not bool(torch.isfinite(rgb).all()) or bool((rgb < 0).any()) or bool((rgb > 1).any()):
            raise ValueError("MODEL_INPUT_RGB_MUST_BE_FINITE_IN_ZERO_ONE_RANGE")

    def forward_encoder(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        """Return all four completed stages, before any pooling/classifier."""
        self._validate_rgb(rgb)
        x = (rgb - self.rgb_mean) / self.rgb_std
        x = self.encoder.stem(x)
        features = []
        height, width = rgb.shape[-2:]
        for stage, channels, reduction in zip(self.encoder.stages, self.encoder_channels,
                                                self.encoder_reductions):
            x = stage(x)
            if x.shape[1:] != (channels, height // reduction, width // reduction):
                raise RuntimeError(f"ENCODER_RUNTIME_FEATURE_SHAPE_MISMATCH: {tuple(x.shape)}")
            features.append(x)
        return features

    def set_c_only_training(self, enabled: bool = True) -> None:
        """Freeze the *entire* shared base, not just the F/G/D output heads.

        Keep the base in evaluation mode even after train() or validation. This
        disables drop-path and preserves its F/G/D function during either C-only
        training mode. Highres trains its entire new encoder/context/decoder;
        legacy refinement trains only the residual.
        This execution policy is saved in the run args, not in inference weights.
        """
        if enabled and not (self.c_refinement or self.c_highres):
            raise ValueError('C_ONLY_TRAINING_REQUIRES_C_REFINEMENT_OR_C_HIGHRES')
        self._c_only_training = bool(enabled)
        active = 'c_highres_branch.' if self.c_highres else 'c_refiner.'
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(not enabled or name.startswith(active))
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._c_only_training:
            active = 'c_highres_branch' if self.c_highres else 'c_refiner'
            for name, child in self.named_children():
                if name != active:
                    child.eval()
        return self

    def _forward_base(self, rgb: torch.Tensor):
        features = self.forward_encoder(rgb)
        height, width = rgb.shape[-2:]
        full = half = None
        if self.detail_branch:
            full = self.detail_full(rgb)
            half = self.detail_half(full)
        x = features[-1]
        for block, skip in zip(self.decoder[:3], reversed(features[:-1])):
            x = block(x, tuple(skip.shape[-2:]), skip)
        x = self.decoder[3](x, (height // 2, width // 2), half)
        x = self.decoder[4](x, (height, width), full)
        logits = self.factor_head(x)
        return x, logits, features

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # no_grad avoids storing Base activations in C-only experiments. The
        # C-only branches still receive native RGB. Reuse the same encoder
        # features for C-highres context; never run the Base encoder twice.
        with torch.no_grad() if self._c_only_training else contextlib.nullcontext():
            x, logits, features = self._forward_base(rgb)
        if self.c_highres:
            c_logits = self.c_highres_branch(rgb, features)
            logits = torch.cat((c_logits, logits[:, 1:]), dim=1)
        if self.c_refinement:
            delta = self.c_refiner(torch.cat((x, rgb, logits[:, :1]), dim=1))
            logits = torch.cat((logits[:, :1] + delta, logits[:, 1:]), dim=1)
        return logits


def _soft_c_skeleton(values: torch.Tensor, valid: torch.Tensor,
                     iterations: int) -> torch.Tensor:
    """Differentiable 2D morphological skeleton approximation inside an ROI.

    This independently implemented pooling construction follows the soft
    skeleton idea in Shit et al., CVPR 2021, Algorithms 1--2:
    https://arxiv.org/abs/2003.07311 . It is a training surrogate, NOT a hard
    thinning operation or a guarantee about predicted crack connectivity.
    Invalid/image-border neighbours are neutral for erosion; opening and each
    accumulated layer remain inside the ROI. Unknown padding therefore cannot
    create a foreground/background boundary used by this auxiliary term.
    """
    valid = valid.bool()
    layer = torch.where(valid, values.float(), 0.)

    def erode(value):
        neutral = torch.where(valid, value, 1.)
        padded = F.pad(neutral, (1, 1, 1, 1), value=1.)
        minimum = -F.max_pool2d(-padded, kernel_size=3, stride=1)
        return torch.where(valid, minimum, 0.)

    def residue(value):
        opened = F.max_pool2d(erode(value), kernel_size=3, stride=1, padding=1)
        return F.relu(value - opened) * valid

    skeleton = residue(layer)
    for _ in range(iterations):
        layer = erode(layer)
        ridge = residue(layer)
        # Soft union keeps each pixel within [0, 1], without editing labels.
        skeleton = skeleton + (1. - skeleton) * ridge
    return skeleton * valid


def _c_topology_loss(probability: torch.Tensor, target: torch.Tensor,
                     valid: torch.Tensor, iterations: int) -> torch.Tensor:
    """Mean foreground soft-clDice loss for eligible C-positive images only.

    Empty-C images are handled by the ordinary BCE/Dice terms, not rewarded as
    perfect skeleton matches. A crop whose C fills its whole valid support may
    have no extractable skeleton within the iteration budget; it is excluded
    from this auxiliary term while remaining supervised by BCE/Dice.
    """
    dimensions = (1, 2, 3)
    eligible = (target * valid).sum(dim=dimensions) > 0
    if not bool(eligible.any()):
        return probability.sum() * 0.
    probability, target, valid = probability[eligible], target[eligible], valid[eligible]
    predicted_skeleton = _soft_c_skeleton(probability, valid, iterations)
    with torch.no_grad():
        target_skeleton = _soft_c_skeleton(target, valid, iterations)
    target_mass = target_skeleton.sum(dim=dimensions)
    usable = (target_mass > 0).to(probability.dtype)
    epsilon = 1e-6
    precision = ((predicted_skeleton * target).sum(dim=dimensions) + epsilon) / (
        predicted_skeleton.sum(dim=dimensions) + epsilon)
    sensitivity = ((target_skeleton * probability).sum(dim=dimensions) + epsilon) / (
        target_mass + epsilon)
    score = 2. * precision * sensitivity / (precision + sensitivity).clamp_min(epsilon)
    return ((1. - score).clamp(0., 1.) * usable).sum() / usable.sum().clamp_min(1.)


class SegmentationLoss(nn.Module):
    """Per-factor BCE + soft Dice, ignoring pixels outside the valid ROI.

    A negative factor remains supervised through BCE. Padding/ROI masking is
    applied before arithmetic, so even all-invalid batches return finite zero
    with a valid gradient path. Factors are averaged separately, not pooled
    into one foreground mask dominated by the large F/G/D regions. Optional
    C-only soft-clDice is an additional, independently weighted objective; it
    changes neither the main targets nor the F/G/D loss/gradient. Its default
    zero weight preserves the previous BCE+Dice calculation exactly.
    """

    def __init__(self, bce_weight: float = 1, dice_weight: float = 1,
                 factor_weights: Sequence[float] = (1, 1, 1, 1),
                 pos_weights: Sequence[float] = (1, 1, 1, 1), dice_smooth: float = 1,
                 c_topology_weight: float = 0., c_skeleton_iterations: int = 10):
        super().__init__()
        if (not all(math.isfinite(float(v)) and v >= 0 for v in (bce_weight, dice_weight))
                or bce_weight + dice_weight <= 0):
            raise ValueError("LOSS_WEIGHTS_REQUIRE_NONNEGATIVE_FINITE_VALUES_AND_POSITIVE_TOTAL")
        if not math.isfinite(dice_smooth) or dice_smooth <= 0:
            raise ValueError("DICE_SMOOTH_MUST_BE_FINITE_AND_POSITIVE")
        if (len(factor_weights) != 4
                or not all(math.isfinite(float(v)) and v >= 0 for v in factor_weights)
                or sum(factor_weights) <= 0):
            raise ValueError("FACTOR_WEIGHTS_REQUIRE_FOUR_NONNEGATIVE_VALUES_AND_POSITIVE_TOTAL")
        if (len(pos_weights) != 4
                or not all(math.isfinite(float(v)) and v > 0 for v in pos_weights)):
            raise ValueError("POS_WEIGHTS_REQUIRE_FOUR_POSITIVE_FINITE_VALUES")
        if not math.isfinite(c_topology_weight) or c_topology_weight < 0:
            raise ValueError("C_TOPOLOGY_WEIGHT_REQUIRES_NONNEGATIVE_FINITE_VALUE")
        if (isinstance(c_skeleton_iterations, bool) or not isinstance(c_skeleton_iterations, int)
                or not 1 <= c_skeleton_iterations <= 64):
            raise ValueError("C_SKELETON_ITERATIONS_REQUIRE_INTEGER_IN_1_TO_64")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.dice_smooth = float(dice_smooth)
        self.c_topology_weight = float(c_topology_weight)
        self.c_skeleton_iterations = c_skeleton_iterations
        self.register_buffer("factor_weights", torch.tensor(factor_weights, dtype=torch.float32))
        self.register_buffer("pos_weights", torch.tensor(pos_weights, dtype=torch.float32).view(1, 4, 1, 1))

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or logits.shape[1] != 4 or target.shape != logits.shape:
            raise ValueError("LOSS_REQUIRES_MATCHING_B4HW_LOGITS_TARGET_IN_C_F_G_D_ORDER")
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)
        if (valid.ndim != 4 or valid.shape[0] != logits.shape[0]
                or valid.shape[-2:] != logits.shape[-2:] or valid.shape[1] not in (1, 4)):
            raise ValueError("LOSS_VALID_MASK_REQUIRES_BHW_B1HW_OR_B4HW")
        valid = valid.to(device=logits.device)
        if not bool(((valid == 0) | (valid == 1)).all()):
            raise ValueError("LOSS_VALID_MASK_MUST_BE_BINARY")
        keep = valid.bool().expand_as(logits)
        # Compute loss in float32 under AMP; ignore invalid NaN/Inf placeholders.
        prediction = torch.where(keep, logits.float(), 0.0)
        truth = torch.where(keep, target.to(device=logits.device, dtype=torch.float32), 0.0)
        if not bool(torch.isfinite(prediction).all()):
            raise ValueError("LOSS_LOGITS_NONFINITE_INSIDE_VALID_ROI")
        if not bool(torch.isfinite(truth).all()) or bool(((truth < 0) | (truth > 1)).any()):
            raise ValueError("LOSS_TARGET_MUST_BE_FINITE_IN_ZERO_ONE_RANGE_INSIDE_VALID_ROI")
        weight = keep.float()
        axes = (0, 2, 3)
        counts = weight.sum(dim=axes)
        bce = F.binary_cross_entropy_with_logits(
            prediction, truth, reduction="none", pos_weight=self.pos_weights,
        )
        per_factor_bce = (bce * weight).sum(dim=axes) / counts.clamp_min(1)
        probability = prediction.sigmoid() * weight
        intersection = (probability * truth).sum(dim=axes)
        denominator = probability.sum(dim=axes) + truth.sum(dim=axes)
        per_factor_dice = 1 - (2 * intersection + self.dice_smooth) / (denominator + self.dice_smooth)
        active_weights = self.factor_weights * (counts > 0)
        per_factor = self.bce_weight * per_factor_bce + self.dice_weight * per_factor_dice
        base_loss = (per_factor * active_weights).sum() / active_weights.sum().clamp_min(1e-12)
        if self.c_topology_weight == 0:
            return base_loss
        topology = _c_topology_loss(probability[:, :1], truth[:, :1], keep[:, :1],
                                    self.c_skeleton_iterations)
        return base_loss + self.c_topology_weight * topology
# MODEL_END


# RUNNER_BEGIN: CLI, train/evaluate/predict and resumable execution.

class EpochSampler(Sampler):
    """Stateless sample/epoch keys; checkpoint cursor counts consumed batches.

    DDP training pads at most world_size-1 sample keys, as DistributedSampler
    does. Validation never uses this sampler and never pads/repeats records.
    """
    def __init__(self, size, batch_size, seed, epoch=0, rank=0, world_size=1,
                 start_batch=0, max_batches=0):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch, self.rank, self.world_size = epoch, rank, world_size
        self.start_batch, self.max_batches = start_batch, max_batches

    @property
    def batches(self):
        count = math.ceil(math.ceil(self.size / self.world_size) / self.batch_size)
        return min(count, self.max_batches) if self.max_batches else count

    def __iter__(self):
        order = np.random.default_rng(self.seed + self.epoch).permutation(self.size).tolist()
        needed = math.ceil(self.size / self.world_size) * self.world_size
        if order:
            order += (order * math.ceil((needed - len(order)) / len(order)))[:needed - len(order)]
        local = order[self.rank:needed:self.world_size]
        end = min(len(local), self.batches * self.batch_size)
        for position in range(self.start_batch * self.batch_size, end):
            yield (local[position], self.epoch)

    def __len__(self):
        end = min(math.ceil(self.size / self.world_size), self.batches * self.batch_size)
        return max(0, end - self.start_batch * self.batch_size)


class WholeImageDataset(Dataset):
    def __init__(self, records, store):
        self.records, self.store = records, store

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rgb, target, roi = self.store.load(self.records[index])
        return self.records[index]['id'], rgb, target, roi


def list_collate(items):
    return items


def init_worker(worker_id, threads=1):
    torch.set_num_threads(threads)


def loader_options(args, device):
    from functools import partial
    options = dict(num_workers=args.num_workers,
                   pin_memory=args.pin_memory and device.type == 'cuda')
    if args.num_workers:
        options.update(persistent_workers=args.persistent_workers,
                       prefetch_factor=args.prefetch_factor,
                       multiprocessing_context=args.multiprocessing_context,
                       worker_init_fn=partial(init_worker, threads=args.worker_threads))
    return options


def setup_runtime(args):
    if args.gpu_ids:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.interop_threads)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local = int(os.environ.get('LOCAL_RANK', '0'))
    choice = args.device
    if choice == 'auto':
        choice = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(choice)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; use a CUDA PyTorch build or --device cpu')
        if world > 1:
            device = torch.device('cuda', local)
        elif device.index is None:
            device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
        torch.backends.cudnn.benchmark = args.cudnn_benchmark and not args.deterministic
    if world > 1:
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Distributed training supports CPU/gloo or CUDA/nccl, not MPS')
        torch.distributed.init_process_group(backend='nccl' if device.type == 'cuda' else 'gloo')
    torch.use_deterministic_algorithms(args.deterministic)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % (2**32))
    torch.manual_seed(args.seed + rank)
    precision = args.precision
    if precision == 'auto':
        precision = 'fp16' if device.type == 'cuda' else 'fp32'
    if precision == 'fp16' and device.type != 'cuda':
        raise ValueError('fp16 training is enabled only on CUDA; use fp32 (or CPU bf16)')
    if precision == 'bf16' and device.type == 'mps':
        raise ValueError('Use fp32 for this MPS implementation')
    if precision == 'bf16' and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('This CUDA device does not support bf16')
    args.resolved_precision = precision
    return device, rank, world


def amp_context(device, precision):
    if precision == 'fp32':
        return contextlib.nullcontext()
    dtype = torch.float16 if precision == 'fp16' else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def reduce_array(values, device, world):
    tensor = torch.as_tensor(values, dtype=torch.float64, device=device if device.type == 'cuda' else 'cpu')
    if world > 1:
        torch.distributed.all_reduce(tensor)
    return tensor.cpu().numpy()


def tile_positions(length, tile, stride):
    if length <= 0 or tile <= 0 or not 0 < stride <= tile:
        raise ValueError('Require positive size and 0 < stride <= tile_size (no uncovered pixels)')
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


class _ValidationInterrupted(Exception):
    """Internal control flow; partial image predictions must never become metrics."""


@torch.inference_mode()
def predict_probabilities(model, rgb, tile_size, stride, batch_size, device, precision='fp32',
                          stop_requested=None):
    """Uniform positive overlap weights, native pixel coordinates, threshold last."""
    height, width = rgb.shape[:2]
    coords = [(y, x) for y in tile_positions(height, tile_size, stride)
              for x in tile_positions(width, tile_size, stride)]
    sums = np.zeros((4, height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    model.eval()
    for start in range(0, len(coords), batch_size):
        if stop_requested is not None and stop_requested():
            raise _ValidationInterrupted()
        selected = coords[start:start + batch_size]
        tiles = []
        for y, x in selected:
            crop = rgb[y:y + tile_size, x:x + tile_size]
            crop = np.pad(crop, ((0, tile_size - crop.shape[0]),
                                 (0, tile_size - crop.shape[1]), (0, 0)), mode='edge')
            tiles.append(np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.float32) / 255.)
        inputs = torch.from_numpy(np.stack(tiles)).to(device)
        with amp_context(device, precision):
            logits = model(inputs)
        if logits.shape != (len(selected), 4, tile_size, tile_size) or not torch.isfinite(logits).all():
            raise RuntimeError('Invalid prediction shape or nonfinite logits')
        probabilities = logits.float().sigmoid().cpu().numpy()
        for (y, x), probability in zip(selected, probabilities):
            h, w = min(tile_size, height - y), min(tile_size, width - x)
            sums[:, y:y + h, x:x + w] += probability[:, :h, :w]
            weights[y:y + h, x:x + w] += 1
        if stop_requested is not None and stop_requested():
            raise _ValidationInterrupted()
    if not np.all(weights > 0):
        raise RuntimeError('Uncovered pixels in tiling')
    return sums / weights[None]


class Metrics:
    """Pixel-pooled and positive-image metrics; empty labels reported separately."""
    def __init__(self):
        # rows C,F,G,D,EAFD; inter,pred,true,pos_dice,pos_n,empty_fp,empty_n,area_abs
        self.values = np.zeros((5, 8), np.float64)
        self.images = 0
        self.negative_images = 0
        self.negative_fp = 0
        self.fg_distinct_correct = 0
        self.fg_distinct_count = 0
        self.d_outside_f = 0
        self.d_pixels = 0

    def update(self, predictions, target, roi):
        predictions = np.asarray(predictions, bool) & roi[None]
        target = np.asarray(target, bool) & roi[None]
        p = np.concatenate((predictions, predictions.any(0, keepdims=True)))
        t = np.concatenate((target, target.any(0, keepdims=True)))
        denom = int(roi.sum())
        if not denom:
            raise ValueError('Empty specimen ROI')
        for f in range(5):
            intersect = int((p[f] & t[f]).sum())
            predicted, truth = int(p[f].sum()), int(t[f].sum())
            self.values[f, :3] += (intersect, predicted, truth)
            if truth:
                self.values[f, 3:5] += (2 * intersect / (predicted + truth), 1)
            else:
                self.values[f, 5:7] += (int(predicted > 0), 1)
            self.values[f, 7] += abs(predicted - truth) / denom
        self.images += 1
        if not t[4].any():
            self.negative_images += 1
            self.negative_fp += int(p[4].any())
        distinct = (target[1] ^ target[2]) & roi
        self.fg_distinct_count += int(distinct.sum())
        self.fg_distinct_correct += int((distinct & (predictions[1] == target[1]) &
                                       (predictions[2] == target[2])).sum())
        self.d_outside_f += int((predictions[3] & ~predictions[1]).sum())
        self.d_pixels += int(predictions[3].sum())

    def summarize(self, device=torch.device('cpu'), world=1):
        values = reduce_array(self.values, device, world)
        counts = reduce_array([self.images, self.negative_images, self.negative_fp,
                               self.fg_distinct_correct, self.fg_distinct_count,
                               self.d_outside_f, self.d_pixels], device, world)
        images, negative, negative_fp, fg_correct, fg_total, d_outside, d_pixels = counts
        result = {'images': int(images), 'factors': {}}
        available = []
        for name, row in zip((*FACTORS, 'EAFD'), values):
            intersection, predicted, truth, dice_sum, positive_n, empty_fp, empty_n, area = row
            union = predicted + truth - intersection
            metric = {'dice': float(2 * intersection / (predicted + truth)) if predicted + truth else 1.,
                      'iou': float(intersection / union) if union else 1.,
                      'precision': float(intersection / predicted) if predicted else None,
                      'recall': float(intersection / truth) if truth else None,
                      'positive_image_dice': float(dice_sum / positive_n) if positive_n else None,
                      'positive_images': int(positive_n),
                      'empty_target_images': int(empty_n),
                      'empty_target_false_positive_rate': float(empty_fp / empty_n) if empty_n else None,
                      'specimen_area_ratio_mae': float(area / images) if images else None}
            result['factors'][name] = metric
            if name != 'EAFD' and positive_n:
                available.append(metric['positive_image_dice'])
        result['negative_images'] = int(negative)
        result['negative_image_false_positive_rate'] = float(negative_fp / negative) if negative else None
        result['fg_exclusive_pixel_accuracy'] = float(fg_correct / fg_total) if fg_total else None
        result['raw_D_outside_F_pixels'] = int(d_outside)
        result['raw_D_outside_F_fraction'] = float(d_outside / d_pixels) if d_pixels else None
        result['selection_score'] = (float(np.mean(available)) if available else
                                     (1. - float(negative_fp / negative) if negative else 0.))
        result['selection_definition'] = 'macro_positive_image_factor_dice; all-negative fallback=1-FPR'
        return result


def make_store(args, meta):
    return SampleStore(Path(args.data_dir or meta['data_dir']), cache_mode=args.cache_mode,
                       cache_dir=args.cache_dir, ram_cache_mb=args.ram_cache_mb,
                       verify_hashes=args.verify_hashes)


def model_config(args):
    return dict(encoder_name=args.encoder, pretrained=args.pretrained,
                encoder_checkpoint=str(args.encoder_checkpoint) if args.encoder_checkpoint else None,
                decoder_channels=tuple(args.decoder_channels), detail_branch=args.detail_branch,
                c_refinement=args.c_refinement, detail_channels=args.detail_channels,
                c_highres=args.c_highres, c_highres_channels=tuple(args.c_highres_channels),
                c_context_channels=args.c_context_channels,
                c_initial_probability=args.c_initial_probability,
                drop_path=args.drop_path, gradient_checkpointing=args.gradient_checkpointing)


def unwrap(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def capture_rng(device):
    state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if device.type == 'cuda':
        state['device'] = torch.cuda.get_rng_state(device)
    elif device.type == 'mps' and hasattr(torch.mps, 'get_rng_state'):
        state['device'] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'device' in state and device.type == 'cuda':
        torch.cuda.set_rng_state(state['device'].cpu(), device)
    elif 'device' in state and device.type == 'mps':
        torch.mps.set_rng_state(state['device'].cpu())


def atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, *, with_hash=False):
    # Full optimizer/RNG state contains Python objects. Only load trusted files.
    # Hash and deserialize the same open inode: an atomic latest.pt replacement
    # must not record the new file's digest against the old file's loaded weights.
    with Path(path).open('rb') as handle:
        before = os.fstat(handle.fileno())
        digest = None
        if with_hash:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                hasher.update(chunk)
            digest = hasher.hexdigest()
            handle.seek(0)
        checkpoint = torch.load(handle, map_location='cpu', weights_only=False)
        after = os.fstat(handle.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('CHECKPOINT_CHANGED_DURING_LOAD: use a finalized or immutable checkpoint')
    if not isinstance(checkpoint, dict) or checkpoint.get('schema') != CHECKPOINT_SCHEMA:
        raise ValueError('Not a supported EAFD training checkpoint')
    return (checkpoint, digest) if with_hash else checkpoint


def inherit_checkpoint_config(args, checkpoint):
    """Inherit exact architecture for warm-start/resume, checking explicit flags.

    C-only modes may add their entire previously absent C path, never replace
    a partially compatible base. A new high-resolution path starts C afresh;
    it is not an exact continuation of the old residual experiment. Adding
    the shared RGB detail branch is still forbidden (base decoder shapes change).
    """
    config = dict(checkpoint['model_config'])
    config.update(pretrained=False, encoder_checkpoint=None)
    # v1.0/v1.1 checkpoints predate the independent high-resolution C path.
    for key, value in dict(c_highres=False, c_highres_channels=[32, 64, 128],
                           c_context_channels=32, c_initial_probability=.01).items():
        config.setdefault(key, value)
    new_highres = args.train_mode == 'c-highres' and not config['c_highres']
    if args.train_mode == 'c-highres':
        if config['c_refinement']:
            raise ValueError('C_HIGHRES_REQUIRES_BASELINE_WITHOUT_C_REFINEMENT: '
                             'initialize from the original joint baseline, not the residual run')
        if new_highres and args.resume:
            raise ValueError('C_HIGHRES_RESUME_REQUIRES_ITS_OWN_CHECKPOINT: use --init-from for a new branch')
        config['c_highres'] = True
        if new_highres:
            for key in ('c_highres_channels', 'c_context_channels', 'c_initial_probability'):
                config[key] = getattr(args, key)
            # Checkpointing is an execution policy, not a change to base tensors.
            # It can be selected for the NEW C branch, then is locked on resume.
            if 'gradient_checkpointing' in getattr(args, '_explicit_model_fields', ()):
                config['gradient_checkpointing'] = args.gradient_checkpointing
    if args.train_mode == 'c-refine':
        if config['c_highres']:
            raise ValueError('C_REFINEMENT_AND_HIGHRES_ARE_MUTUALLY_EXCLUSIVE')
        config['c_refinement'] = True
    mapping = {'encoder': 'encoder_name', 'pretrained': 'pretrained',
               'encoder_checkpoint': 'encoder_checkpoint', 'decoder_channels': 'decoder_channels',
               'detail_branch': 'detail_branch', 'c_refinement': 'c_refinement',
               'detail_channels': 'detail_channels', 'drop_path': 'drop_path',
               'gradient_checkpointing': 'gradient_checkpointing',
               'c_highres': 'c_highres', 'c_highres_channels': 'c_highres_channels',
               'c_context_channels': 'c_context_channels',
               'c_initial_probability': 'c_initial_probability'}
    explicit = getattr(args, '_explicit_model_fields', ())
    for name, key in mapping.items():
        requested, inherited = getattr(args, name), config[key]
        if isinstance(requested, (tuple, list)):
            requested = list(requested)
        if isinstance(inherited, (tuple, list)):
            inherited = list(inherited)
        if name in explicit and requested != inherited:
            raise ValueError(f'CHECKPOINT_ARCHITECTURE_CONFLICT: --{name.replace("_", "-")} '
                             f'must match inherited value {inherited!r}')
        setattr(args, name, inherited)
    return model_config(args)


def load_initial_weights(model, checkpoint, allow_new_c_refiner=False, allow_new_c_highres=False):
    """Copy complete trusted EAFD weights, never optimizer/RNG/epoch state.

    A zero-initialized new C residual starts with the exact baseline prediction.
    An independent high-resolution C path is newly learned (NOT zero-residual
    initialized); only F/G/D remain equal to the base. Reject every other
    missing, unexpected or shape-mismatched parameter/buffer.
    """
    state = checkpoint.get('model')
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('INITIAL_CHECKPOINT_REQUIRES_COMPLETE_MODEL_TENSORS')
    expected = model.state_dict()
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    mismatched = [k for k in set(expected) & set(state) if expected[k].shape != state[k].shape]
    allowed = {k for k in expected if k.startswith('c_refiner.')}
    new_refiner = bool(allow_new_c_refiner and allowed and missing == allowed
                       and not checkpoint.get('model_config', {}).get('c_refinement', False)
                       and not any(k.startswith('c_refiner.') for k in state))
    allowed_highres = {k for k in expected if k.startswith('c_highres_branch.')}
    new_highres = bool(allow_new_c_highres and allowed_highres and missing == allowed_highres
                       and not checkpoint.get('model_config', {}).get('c_highres', False)
                       and not checkpoint.get('model_config', {}).get('c_refinement', False)
                       and not any(k.startswith(('c_highres_branch.', 'c_refiner.')) for k in state))
    if unexpected or mismatched or (missing and not (new_refiner or new_highres)):
        raise ValueError(f'INITIAL_MODEL_CONTRACT_MISMATCH: missing={sorted(missing)}, '
                         f'unexpected={sorted(unexpected)}, shape={sorted(mismatched)}')
    if new_refiner:
        nn.init.zeros_(model.c_refiner[-1].weight)
        nn.init.zeros_(model.c_refiner[-1].bias)
    if new_refiner or new_highres:
        combined = model.state_dict()
        combined.update(state)
        model.load_state_dict(combined, strict=True)
    else:
        model.load_state_dict(state, strict=True)
    return {'new_zero_initialized_c_refiner': new_refiner,
            'new_independent_c_highres': new_highres,
            'c_prediction_inherited': not new_highres,
            'inherited_tensor_count': len(state), 'new_tensor_keys': sorted(missing)}


def select_validation_score(validation, selection_metric):
    """Keep the original segmentation metrics; select a checkpoint separately."""
    if selection_metric == 'c-iou':
        c = validation['factors']['C']
        if c['positive_images'] <= 0:
            raise ValueError('C_IOU_SELECTION_REQUIRES_C_POSITIVE_VALIDATION_IMAGES')
        validation['macro_positive_image_factor_dice'] = validation['selection_score']
        validation['selection_score'] = c['iou']
        validation['selection_definition'] = 'C pooled exact-pixel IoU, including C-absent false positives'
    return validation['selection_score']


def checkpoint_dataset_fingerprint(checkpoint, path):
    fingerprint = checkpoint.get('dataset_fingerprint')
    if fingerprint:
        return fingerprint
    # Version 1.0 checkpoints recorded this only in their adjacent run.json.
    run_path = Path(path).resolve().parent / 'run.json'
    if run_path.is_file():
        with run_path.open() as handle:
            run = json.load(handle)
        if run.get('signature') == checkpoint.get('signature'):
            fingerprint = run.get('dataset', {}).get('fingerprint')
            if fingerprint:
                return fingerprint
    raise ValueError('INITIAL_DATASET_PROVENANCE_MISSING: keep the matching legacy run.json '
                     'next to the checkpoint; no unchecked split changes are allowed')


def save_training(path, model, optimizer, scheduler, scaler, cursor, config, signature,
                  args, device, rank, world, best_score):
    local_rng = capture_rng(device)
    all_rng = [None] * world
    if world > 1:
        torch.distributed.all_gather_object(all_rng, local_rng)
    else:
        all_rng[0] = local_rng
    if rank == 0:
        payload = {'schema': CHECKPOINT_SCHEMA, 'version': VERSION,
                   'model': unwrap(model).state_dict(), 'model_config': config,
                   'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                   'scaler': scaler.state_dict(), 'cursor': cursor, 'rng_by_rank': all_rng,
                   'signature': signature, 'best_score': best_score,
                   'initialization': getattr(args, 'initialization', None),
                   'dataset_fingerprint': getattr(args, 'dataset_fingerprint', None),
                   'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   'versions': runtime_versions(), 'source_sha256': file_sha256(Path(__file__))}
        atomic_checkpoint(path, payload)
    if world > 1:
        torch.distributed.barrier()


def runtime_versions():
    import timm
    return {'python': sys.version.split()[0], 'torch': torch.__version__,
            'timm': timm.__version__, 'numpy': np.__version__}


def training_signature(args, meta, config, world, device):
    names = ('seed', 'epochs', 'batch_size', 'grad_accum', 'tiles_per_image', 'tile_size',
             'lr', 'encoder_lr', 'optimizer', 'weight_decay', 'betas', 'eps', 'momentum',
             'scheduler', 'warmup_epochs', 'min_lr_ratio', 'bce_weight', 'dice_weight',
             'factor_weights', 'pos_weights', 'dice_smooth', 'grad_clip', 'augment',
             'hflip', 'vflip', 'rotate90', 'brightness', 'contrast', 'saturation',
             'crop_c_probability', 'train_steps_per_epoch', 'resolved_precision',
             'deterministic', 'tf32', 'cudnn_benchmark', 'thresholds', 'tile_stride',
             'val_every', 'limit_val', 'val_batch_size', 'train_mode', 'selection_metric',
             'c_topology_weight', 'c_skeleton_iterations')
    # Source file identity is intentionally strict: resume a run with the same code.
    return stable_hash({'dataset': meta['fingerprint'], 'model': config, 'world_size': world,
                        'device_type': device.type, 'versions': runtime_versions(),
                        'source': file_sha256(Path(__file__)),
                        'initialization': getattr(args, 'initialization', None),
                        'training': {k: getattr(args, k) for k in names}})


def evaluate_loader(model, loader, args, device, rank=0, world=1, stop_requested=None):
    """Return complete metrics, or None when stopped (never partial metrics).

    Validation shards have unequal lengths, possibly zero images. Every rank
    therefore participates in the same image-round collectives even when its
    iterator is exhausted. A signal on one rank stops all at the next round;
    local prediction also checks between tile batches. The longest outstanding
    image on another rank bounds propagation, not the whole validation shard.
    """
    metric = Metrics()
    thresholds = np.asarray(args.thresholds, np.float32)[:, None, None]
    evaluated = 0
    samples = (sample for batch in loader for sample in batch)
    locally_interrupted = False
    while True:
        stop = locally_interrupted or (stop_requested is not None and stop_requested())
        sample = None if stop else next(samples, None)
        # Match collectives across exhausted/active/interrupted ranks. Do not
        # reduce a stop flag inside per-rank tile loops, whose lengths differ.
        status = reduce_array([int(stop), int(sample is not None)], device, world)
        if status[0]:
            return None
        if not status[1]:
            break
        if sample is not None:
            _, rgb, target, roi = sample
            try:
                probability = predict_probabilities(unwrap(model), rgb, args.tile_size,
                                                    args.tile_stride, args.val_batch_size,
                                                    device, args.resolved_precision,
                                                    stop_requested=stop_requested)
            except _ValidationInterrupted:
                locally_interrupted = True
                continue
            metric.update(probability >= thresholds, target, roi)
            evaluated += 1
            if rank == 0 and args.val_log_every and evaluated % args.val_log_every == 0:
                print(json.dumps({'event': 'validation_progress_rank0', 'images': evaluated}), flush=True)
    return metric.summarize(device, world)


def train(args):
    device, rank, world = setup_runtime(args)
    records, meta = load_index(args.index_dir, 'train')
    val_records, val_meta = load_index(args.index_dir, 'val')
    if meta['fingerprint'] != val_meta['fingerprint']:
        raise ValueError('Train and validation dataset fingerprints disagree')
    if not records or not val_records:
        raise ValueError('Both train and validation must be nonempty')
    resume_path = args.output_dir / 'latest.pt' if args.resume == 'latest' else args.resume
    saved = load_checkpoint(resume_path) if resume_path else None
    initial, initial_sha256 = load_checkpoint(args.init_from, with_hash=True) if args.init_from else (None, None)
    args.dataset_fingerprint = meta['fingerprint']
    args.initialization = saved.get('initialization') if saved else None
    if initial:
        if checkpoint_dataset_fingerprint(initial, args.init_from) != meta['fingerprint']:
            raise ValueError('INITIAL_DATASET_SPLIT_MISMATCH: reuse the baseline index and split')
        config = inherit_checkpoint_config(args, initial)
        args.initialization = {'checkpoint': str(args.init_from.resolve()),
                               'sha256': initial_sha256,
                               'source_signature': initial.get('signature'),
                               'source_cursor': initial.get('cursor'),
                               'dataset_fingerprint': meta['fingerprint'],
                               'policy': 'complete_base_weights_new_optimizer_scheduler_rng_cursor'}
    elif saved and (args.initialization or args.train_mode in ('c-refine', 'c-highres')):
        config = inherit_checkpoint_config(args, saved)
    else:
        config = model_config(args)
    c_only = args.train_mode in ('c-refine', 'c-highres')
    if c_only:
        path_key = 'c_refinement' if args.train_mode == 'c-refine' else 'c_highres'
        if not (initial or saved) or not config[path_key]:
            raise ValueError('C_ONLY_REQUIRES_INIT_FROM_OR_ITS_OWN_RESUME')
        if args.factor_weights not in ([1.] * 4, [1., 0., 0., 0.]):
            raise ValueError('C_ONLY_FACTOR_WEIGHTS: omit --factor-weights or use 1 0 0 0')
        args.factor_weights = [1., 0., 0., 0.]
    if args.selection_metric == 'auto':
        args.selection_metric = 'c-iou' if c_only else 'macro-positive-dice'
    selected_val = val_records[:args.limit_val] if args.limit_val else val_records
    if args.selection_metric == 'c-iou' and not any(r['factor_pixel_counts']['C'] > 0 for r in selected_val):
        raise ValueError('C_IOU_SELECTION_REQUIRES_C_POSITIVE_VALIDATION_IMAGES')
    signature = training_signature(args, meta, config, world, device)
    if saved and saved['signature'] != signature:
        raise ValueError('RESUME_CONTRACT_MISMATCH: keep data split, code, model, world size, device type, '
                         'training hyperparameters and library versions unchanged; '
                         'workers/cache/log cadence may change')
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not saved and any(args.output_dir.iterdir()):
            raise ValueError('Output directory is not empty; use a new directory or --resume latest')
        atomic_json(args.output_dir / 'run.json', {'version': VERSION, 'signature': signature,
                    'model': config, 'dataset': meta, 'world_size': world,
                    'initialization': args.initialization,
                    'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    if world > 1:
        torch.distributed.barrier()
    load_config = dict(config)
    if saved or initial:
        load_config.update(pretrained=False, encoder_checkpoint=None)
    model = EAFDModel(**load_config).to(device)
    if saved:
        model.load_state_dict(saved['model'], strict=True)
    elif initial:
        initialized = load_initial_weights(model, initial,
                         allow_new_c_refiner=args.train_mode == 'c-refine',
                         allow_new_c_highres=args.train_mode == 'c-highres')
        if rank == 0:
            print(json.dumps({'event': 'warm_start', **initialized, 'initialization': args.initialization}), flush=True)
    if c_only:
        model.set_c_only_training()
    # Release source optimizer state: this experiment intentionally starts fresh.
    del initial
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model,
                    device_ids=[device.index] if device.type == 'cuda' else None)
    encoder_ids = {id(parameter) for parameter in unwrap(model).encoder.parameters()}
    groups = [{'params': [p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids],
               'lr': args.encoder_lr},
              {'params': [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids],
               'lr': args.lr}]
    groups = [group for group in groups if group['params']]
    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay,
                                      betas=tuple(args.betas), eps=args.eps)
    else:
        optimizer = torch.optim.SGD(groups, weight_decay=args.weight_decay, momentum=args.momentum)
    store = make_store(args, meta)
    dataset = TileDataset(records, store, tile_size=args.tile_size,
                          tiles_per_image=args.tiles_per_image, seed=args.seed,
                          augment=args.augment, hflip=args.hflip, vflip=args.vflip,
                          rotate90=args.rotate90, brightness=args.brightness,
                          contrast=args.contrast, saturation=args.saturation,
                          crop_c_probability=args.crop_c_probability)
    sampler = EpochSampler(len(dataset), args.batch_size, args.seed, rank=rank,
                           world_size=world, max_batches=args.train_steps_per_epoch)
    batches = sampler.batches
    updates_per_epoch = math.ceil(batches / args.grad_accum)
    total_updates = updates_per_epoch * args.epochs
    warmup = round(updates_per_epoch * args.warmup_epochs)

    def schedule(step):
        if warmup and step < warmup:
            return max(1e-8, (step + 1) / warmup)
        if args.scheduler == 'none':
            return 1.
        fraction = min(1., max(0., (step - warmup) / max(1, total_updates - warmup)))
        return args.min_lr_ratio + (1. - args.min_lr_ratio) * .5 * (1. + math.cos(math.pi * fraction))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and args.resolved_precision == 'fp16')
    criterion = SegmentationLoss(bce_weight=args.bce_weight, dice_weight=args.dice_weight,
                                 factor_weights=tuple(args.factor_weights), pos_weights=tuple(args.pos_weights),
                                 dice_smooth=args.dice_smooth,
                                 c_topology_weight=args.c_topology_weight,
                                 c_skeleton_iterations=args.c_skeleton_iterations).to(device)
    cursor = {'epoch': 0, 'next_batch': 0, 'global_step': 0}
    best_score = -1.
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        cursor, best_score = saved['cursor'], saved['best_score']
        restore_rng(saved['rng_by_rank'][rank], device)
    if args.max_steps and cursor['global_step'] >= args.max_steps:
        if rank == 0:
            print('Checkpoint already reached --max-steps; raise/remove the cap to continue.', flush=True)
        return
    # A private loader generator prevents worker startup from changing model/drop-path RNG.
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        generator=generator, **loader_options(args, device))
    if args.limit_val:
        val_records = val_records[:args.limit_val]
    val_dataset = WholeImageDataset(val_records[rank::world], make_store(args, meta))
    val_loader = DataLoader(val_dataset, batch_size=1, collate_fn=list_collate,
                            generator=torch.Generator().manual_seed(args.seed + 1),
                            **loader_options(args, device))
    interrupted = [False]

    def request_stop(signum, frame):
        interrupted[0] = True

    previous_signals = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    if rank == 0:
        print(json.dumps({'event': 'start', 'device': str(device), 'world_size': world,
                          'train_images': len(records), 'val_images': len(val_records),
                          'epoch_batches_per_rank': batches, 'parameter_count': sum(p.numel() for p in model.parameters()),
                          'effective_batch': args.batch_size * args.grad_accum * world,
                          'train_mode': args.train_mode,
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                          'selection_metric': args.selection_metric,
                          'resume_cursor': cursor}, ensure_ascii=False), flush=True)
    started = time.monotonic()

    def synchronized_stop():
        return bool(reduce_array([int(interrupted[0])], device, world)[0])

    def pause_checkpoint(stage):
        save_training(args.output_dir / 'latest.pt', model, optimizer, scheduler, scaler,
                      dict(cursor), config, signature, args, device, rank, world, best_score)
        if rank == 0:
            print(json.dumps({'event': 'paused', 'stage': stage, **cursor,
                              'checkpoint': str(args.output_dir / 'latest.pt')}), flush=True)

    try:
        while cursor['epoch'] < args.epochs:
            if synchronized_stop():
                pause_checkpoint('before_epoch')
                return
            epoch = cursor['epoch']
            sampler.epoch, sampler.start_batch = epoch, cursor['next_batch']
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.
            window_length = min(args.grad_accum, batches - cursor['next_batch'])
            for batch_idx, batch in enumerate(loader, start=cursor['next_batch']):
                window_offset = batch_idx % args.grad_accum
                if window_offset == 0:
                    window_length = min(args.grad_accum, batches - batch_idx)
                    accumulated_loss = 0.
                boundary = window_offset + 1 == window_length
                sync = contextlib.nullcontext() if boundary or world == 1 else model.no_sync()
                with sync:
                    inputs = batch['image'].to(device, non_blocking=True)
                    target = batch['target'].to(device, non_blocking=True)
                    valid = batch['valid'].to(device, non_blocking=True)
                    with amp_context(device, args.resolved_precision):
                        logits = model(inputs)
                        loss = criterion(logits, target, valid)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss; resume last complete checkpoint after diagnosis')
                    scaler.scale(loss / window_length).backward()
                accumulated_loss += float(loss.detach()) / window_length
                if not boundary:
                    continue
                scaler.unscale_(optimizer)
                # fp16 overflow is handled by GradScaler (skip step and reduce
                # scale); it is not an unrecoverable training error. Other
                # precision modes fail on nonfinite gradients, even without clipping.
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip or float('inf'),
                                               error_if_nonfinite=not scaler.is_enabled())
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # Overflow consumes data but does not advance optimizer/scheduler steps.
                advanced = scaler.get_scale() >= old_scale
                optimizer.zero_grad(set_to_none=True)
                if advanced:
                    scheduler.step()
                    cursor['global_step'] += 1
                cursor['next_batch'] = batch_idx + 1
                stop = interrupted[0] or (args.max_steps > 0 and cursor['global_step'] >= args.max_steps)
                if world > 1:
                    stop = bool(reduce_array([int(stop)], device, world)[0])
                if args.log_every and cursor['global_step'] % args.log_every == 0 and rank == 0:
                    print(json.dumps({'event': 'train', **cursor, 'loss_rank0': accumulated_loss,
                                      'encoder_lr': (0. if c_only else optimizer.param_groups[0]['lr']),
                                      'decoder_lr': optimizer.param_groups[-1]['lr'],
                                      'elapsed_seconds': round(time.monotonic() - started, 1)}, ensure_ascii=False), flush=True)
                due = args.save_every_steps > 0 and advanced and cursor['global_step'] % args.save_every_steps == 0
                if due or stop:
                    save_training(args.output_dir / 'latest.pt', model, optimizer, scheduler, scaler,
                                  dict(cursor), config, signature, args, device, rank, world, best_score)
                if stop:
                    if rank == 0:
                        print(json.dumps({'event': 'paused', **cursor, 'checkpoint': str(args.output_dir / 'latest.pt')}), flush=True)
                    return
            # next_batch == batches also handles resuming a checkpoint just before validation.
            if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
                # Persist the completed epoch's training before potentially long
                # validation. Resume this cursor by repeating validation only.
                save_training(args.output_dir / 'latest.pt', model, optimizer, scheduler, scaler,
                              dict(cursor), config, signature, args, device, rank, world, best_score)
                validation = evaluate_loader(model, val_loader, args, device, rank, world,
                                             stop_requested=lambda: interrupted[0])
                stopped = synchronized_stop()
                if validation is None or stopped:
                    pause_checkpoint('validation')
                    return
                select_validation_score(validation, args.selection_metric)
                improved = validation['selection_score'] > best_score
                if improved:
                    best_score = validation['selection_score']
                if rank == 0:
                    atomic_json(args.output_dir / f'validation_epoch_{epoch + 1:04d}.json', validation)
                    print(json.dumps({'event': 'validation', 'epoch': epoch + 1, **validation}, ensure_ascii=False), flush=True)
            else:
                improved = False
            cursor['epoch'], cursor['next_batch'] = epoch + 1, 0
            save_training(args.output_dir / 'latest.pt', model, optimizer, scheduler, scaler,
                          dict(cursor), config, signature, args, device, rank, world, best_score)
            if improved:
                save_training(args.output_dir / 'best.pt', model, optimizer, scheduler, scaler,
                              dict(cursor), config, signature, args, device, rank, world, best_score)
            if synchronized_stop():
                pause_checkpoint('after_epoch')
                return
        if rank == 0:
            print(json.dumps({'event': 'completed', **cursor, 'best_score': best_score}), flush=True)
    finally:
        for signum, handler in previous_signals.items():
            signal.signal(signum, handler)


def checkpoint_model(args, device):
    saved = load_checkpoint(args.checkpoint)
    config = dict(saved['model_config'])
    config.update(pretrained=False, encoder_checkpoint=None)
    model = EAFDModel(**config).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    return model, saved


def evaluate(args):
    device, rank, world = setup_runtime(args)
    records, meta = load_index(args.index_dir, args.split)
    if args.limit_val:
        records = records[:args.limit_val]
    model, saved = checkpoint_model(args, device)
    loader = DataLoader(WholeImageDataset(records[rank::world], make_store(args, meta)),
                        batch_size=1, collate_fn=list_collate, **loader_options(args, device))
    summary = evaluate_loader(model, loader, args, device, rank, world)
    summary.update(dataset_fingerprint=meta['fingerprint'], checkpoint=str(args.checkpoint),
                   checkpoint_sha256=file_sha256(args.checkpoint), split=args.split,
                   thresholds=args.thresholds, tile_size=args.tile_size, tile_stride=args.tile_stride,
                   grade_estimation='not_implemented; segmentation_metrics_only')
    if rank == 0:
        atomic_json(args.output, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def predict(args):
    device, rank, world = setup_runtime(args)
    if world != 1:
        raise ValueError('predict uses one process; use --val-batch-size for tile batching')
    model, saved = checkpoint_model(args, device)
    paths = []
    for supplied in args.input:
        if supplied.is_dir():
            paths.extend(sorted(p for p in supplied.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff')))
        else:
            paths.append(supplied)
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('Require at least one image with unique stems')
    if args.roi and len(paths) != 1:
        raise ValueError('--roi is for one image; use --roi-dir for multiple images')
    if not args.roi and not args.roi_dir:
        raise ValueError('Supply --roi (one image) or --roi-dir with <image_stem>_ROI.png; white=specimen')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError('Prediction output must be empty to prevent overwriting previous masks')
    (args.output_dir / 'raw_masks').mkdir()
    for path in paths:
        with Image.open(path) as image:
            rgb = np.array(image.convert('RGB'))
        roi_path = args.roi or args.roi_dir / (path.stem + '_ROI.png')
        with Image.open(roi_path) as image:
            pixels = np.asarray(image.convert('L'))
        if pixels.shape != rgb.shape[:2] or not np.all((pixels == 0) | (pixels == 255)) or not (pixels == 255).any():
            raise ValueError(f'Invalid same-resolution white-foreground specimen ROI: {roi_path}')
        roi = pixels == 255
        probabilities = predict_probabilities(model, rgb, args.tile_size, args.tile_stride,
                                               args.val_batch_size, device, args.resolved_precision)
        masks = (probabilities >= np.asarray(args.thresholds)[:, None, None]) & roi[None]
        result = {'image': str(path), 'checkpoint_sha256': file_sha256(args.checkpoint),
                  'output_contract': 'raw_segmentation_v1_NOT_HML', 'specimen_pixels': int(roi.sum()),
                  'thresholds': dict(zip(FACTORS, args.thresholds)), 'factors': {},
                  'score_status': 'not_computed: C requires a separately trained image-level score model',
                  'eafd_semantics': 'exact union of raw predicted factors; no score gating or physical probability'}
        result['raw_D_outside_F_pixels'] = int((masks[3] & ~masks[1]).sum())
        for factor, mask in zip((*FACTORS, 'EAFD'), (*masks, masks.any(0))):
            destination = args.output_dir / 'raw_masks' / f'{path.stem}_{factor}.png'
            Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).save(destination)
            result['factors'][factor] = {'mask': str(destination.relative_to(args.output_dir)),
                                        'pixels': int(mask.sum()), 'specimen_area_ratio': float(mask.sum() / roi.sum())}
        if args.save_probabilities:
            np.savez_compressed(args.output_dir / (path.stem + '_probabilities.npz'),
                                probabilities=probabilities, factors=np.asarray(FACTORS))
        atomic_json(args.output_dir / (path.stem + '.json'), result)
        print(json.dumps({'event': 'predicted', 'image': str(path)}, ensure_ascii=False), flush=True)


# AUDIT_C_BEGIN: read-only source-mask and optional checkpoint diagnostics.
def _audit_c_dependencies():
    try:
        from scipy import ndimage
        from skimage.morphology import skeletonize
    except ImportError as error:
        raise RuntimeError('audit-c requires scipy and scikit-image; install Training/requirements.txt') from error
    return ndimage, skeletonize


def audit_c_select_records(records, samples=24, negative_samples=8, seed=42):
    """Reproducible C-size rank strata, not a prevalence-representative sample."""
    if (samples < 0 or negative_samples < 0 or not 1 <= samples + negative_samples <= 256):
        raise ValueError('audit-c requires 1..256 total requested samples, with nonnegative counts')
    positive = sorted((r for r in records if r['factor_pixel_counts']['C'] > 0),
                      key=lambda r: (r['factor_pixel_counts']['C'], r['id']))
    negative = sorted((r for r in records if r['factor_pixel_counts']['C'] == 0),
                      key=lambda r: (stable_hash([seed, 'C-negative', r['id']]), r['id']))
    result = []
    count = min(samples, len(positive))
    if count:
        for group, ranks in enumerate(np.array_split(np.arange(len(positive)), count)):
            rank = min((int(v) for v in ranks),
                       key=lambda v: (stable_hash([seed, 'C-positive', positive[v]['id']]), v))
            result.append({'record': positive[rank], 'selection': {
                'stratum': 'C-positive_size_rank', 'rank': rank, 'rank_base': 0,
                'size_rank_quantile_bin': [group / count, (group + 1) / count]}})
    result.extend({'record': r, 'selection': {'stratum': 'C-absent_random'}}
                  for r in negative[:negative_samples])
    return result


def audit_c_geometry(mask):
    """Native-pixel morphology; width proxies are orientation-dependent, not physical widths."""
    ndimage, skeletonize = _audit_c_dependencies()
    # SampleStore deliberately returns read-only arrays; older skimage versions
    # require a writable buffer even though source labels must remain immutable.
    mask = np.array(mask, dtype=bool, copy=True, order='C')
    if mask.ndim != 2:
        raise ValueError('C geometry requires a 2D binary mask')
    area = int(mask.sum())
    skeleton = skeletonize(mask)
    length = int(skeleton.sum())
    labels, components = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    component_sizes = np.bincount(labels.ravel())[1:]
    # Zero padding makes distance-to-background well defined for boundary-touching masks.
    distances = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    widths = 2 * distances[skeleton] - 1
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    return {
        'foreground_pixels': area, 'skeleton_pixels': length,
        'area_per_skeleton_pixel_width_approx_px': area / length if length else None,
        'centerline_2edt_minus1_width_approx_px': {
            f'p{q}': float(np.percentile(widths, q)) if length else None
            for q in (10, 25, 50, 75, 90)},
        'centerline_width_approx_le1px_fraction': float(np.mean(widths <= 1 + 1e-8)) if length else None,
        'centerline_width_approx_le2px_fraction': float(np.mean(widths <= 2 + 1e-8)) if length else None,
        'foreground_removed_by_3x3_erosion_fraction': float(1 - eroded.sum() / area) if area else None,
        'components_8connected': int(components),
        'components_le5px': int((component_sizes <= 5).sum()),
        'largest_component_fraction': float(component_sizes.max() / area) if area else None,
        'interpretation': 'Digital-grid width approximations only; thin/disconnected does not mean incorrect label.'}


def _audit_c_strict_overlap(prediction, target, roi):
    """Unrelaxed binary metrics, shared by all channels without skeleton computation."""
    prediction, target, roi = (np.asarray(v, dtype=bool) for v in (prediction, target, roi))
    if prediction.ndim != 2 or prediction.shape != target.shape or prediction.shape != roi.shape:
        raise ValueError('Audit prediction, target and ROI must have matching 2D shapes')
    prediction, target = prediction & roi, target & roi
    p, t = int(prediction.sum()), int(target.sum())
    intersection = int((prediction & target).sum())
    union = p + t - intersection
    return {'prediction_pixels': p, 'target_pixels': t, 'true_positive_pixels': intersection,
              'false_positive_pixels': p - intersection, 'false_negative_pixels': t - intersection,
              'iou': intersection / union if union else None,
              'dice': 2 * intersection / (p + t) if p + t else None,
              'precision': intersection / p if p else None,
              'recall': intersection / t if t else None,
              'negative_target_has_false_positive': bool(p) if not t else None}


def audit_c_pair_metrics(prediction, target, roi):
    """Strict overlap stays separate from tolerance and skeleton diagnostics."""
    ndimage, skeletonize = _audit_c_dependencies()
    strict = _audit_c_strict_overlap(prediction, target, roi)
    prediction = np.asarray(prediction, dtype=bool) & np.asarray(roi, dtype=bool)
    target = np.asarray(target, dtype=bool) & np.asarray(roi, dtype=bool)
    p, t = strict['prediction_pixels'], strict['target_pixels']
    # Explicit empty-mask handling avoids scipy's implicit virtual-background distances.
    to_target = ndimage.distance_transform_edt(~target) if t else np.full(target.shape, np.inf)
    to_prediction = ndimage.distance_transform_edt(~prediction) if p else np.full(target.shape, np.inf)
    tolerant = {}
    for radius in (1, 2):
        precision = float((prediction & (to_target <= radius)).sum() / p) if p else None
        recall = float((target & (to_prediction <= radius)).sum() / t) if t else None
        harmonic = (2 * precision * recall / (precision + recall)
                    if precision is not None and recall is not None and precision + recall else
                    (0.0 if p + t else None))
        tolerant[str(radius)] = {'precision': precision, 'recall': recall, 'f1': harmonic}
    sp, st = skeletonize(prediction), skeletonize(target)
    lp, lt = int(sp.sum()), int(st.sum())
    topology_precision = float((sp & target).sum() / lp) if lp else None
    topology_recall = float((st & prediction).sum() / lt) if lt else None
    denominator = (topology_precision or 0) + (topology_recall or 0)
    cldice = (2 * topology_precision * topology_recall / denominator
              if lp and lt and denominator else (0.0 if p + t else None))
    return {'strict': strict,
            'tolerance_diagnostic_only': {'radius_units': 'native_image_pixels',
                'distance': 'Euclidean; symmetric precision/recall matching, no one-to-one matching',
                'radii': tolerant},
            'skeleton_diagnostic_only': {'prediction_skeleton_pixels': lp, 'target_skeleton_pixels': lt,
                'topology_precision': topology_precision, 'topology_recall': topology_recall,
                'cldice': cldice},
            'empty_convention': 'Both empty: overlap/clDice undefined (null); one empty: overlap/clDice zero.'}


def _audit_c_gallery_image(rgb, target, prediction=None):
    """Visual review only: GT red; prediction cyan; errors FP red/FN blue/TP green."""
    from PIL import ImageDraw
    def overlay(mask, color):
        result = rgb.copy()
        result[mask] = np.rint(.35 * result[mask] + .65 * np.asarray(color)).astype(np.uint8)
        return result
    panels = [('RGB', rgb), ('GT C (red)', overlay(target, (255, 40, 40)))]
    if prediction is not None:
        error = rgb.copy()
        error[target & prediction] = (30, 220, 60)
        error[prediction & ~target] = (255, 40, 40)
        error[target & ~prediction] = (40, 90, 255)
        panels.extend([('Predicted C (cyan)', overlay(prediction, (0, 225, 255))),
                       ('TP green | FP red | FN blue', error)])
    height, width = rgb.shape[:2]
    canvas = Image.new('RGB', (width * len(panels), height + 28), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, (title, pixels) in enumerate(panels):
        canvas.paste(Image.fromarray(pixels), (index * width, 28))
        draw.text((index * width + 4, 6), title, fill='black')
    return canvas


def audit_c(args):
    """Bounded read-only audit: outputs never overwrite source masks or previous reports."""
    import html
    _audit_c_dependencies()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('audit-c supports one process only')
    if args.cache_mode == 'disk':
        raise ValueError('audit-c permits only none/ram caches to confine all writes to its output directory')
    if (not args.c_thresholds or len(args.c_thresholds) > 20
            or any(not math.isfinite(v) or not 0 < v < 1 for v in args.c_thresholds)):
        raise ValueError('Require 1..20 finite C sweep thresholds in (0,1)')
    records, meta = load_index(args.index_dir, args.split)
    selected = audit_c_select_records(records, args.samples, args.negative_samples, args.seed)
    if not selected:
        raise ValueError('No eligible C-positive/C-absent records for requested audit sample counts')
    data_dir = Path(args.data_dir or meta['data_dir']).resolve()
    index_dir, output_dir = Path(args.index_dir).resolve(), Path(args.output_dir).resolve()
    if any(output_dir.is_relative_to(root) for root in (data_dir, index_dir)):
        raise ValueError('audit-c output must be outside the source data and training index directories')
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError('audit-c output must be new or empty; previous audit output is never overwritten')
    store = make_store(args, meta)
    sources = {path.resolve() for selected_item in selected
               for path, _ in store._sources(selected_item['record'])}
    sources.update(index_dir / name for name in ('dataset.json', 'records.jsonl', 'splits.json'))
    if args.checkpoint:
        sources.add(Path(args.checkpoint).resolve())
    if any(output_dir == path or output_dir.is_relative_to(path.parent)
           for path in sources if path.suffix.lower() == '.png' and not path.is_relative_to(data_dir)
           and not path.is_relative_to(index_dir)):
        raise ValueError('audit-c output must be outside external source ROI directories')
    hashes_before = {str(path): file_sha256(path) for path in sorted(sources)}
    model, saved, device = None, None, torch.device('cpu')
    if args.checkpoint:
        device, rank, world = setup_runtime(args)
        model, saved = checkpoint_model(args, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive subdirectory creation also rejects another writer racing for this output.
    (output_dir / 'samples').mkdir()
    (output_dir / 'gallery').mkdir()
    report = {'schema': 'eafd.c_mask_audit.v1', 'dataset_fingerprint': meta['fingerprint'],
              'split': args.split, 'seed': args.seed, 'native_pixel_geometry': True,
              'sampling': {'policy': 'C-positive size-rank-stratified plus deterministic C-absent sample',
                  'representative_of_dataset_prevalence': False,
                  'C_absent_includes_surface_only': True,
                  'available_C_positive': sum(r['factor_pixel_counts']['C'] > 0 for r in records),
                  'available_C_absent': sum(r['factor_pixel_counts']['C'] == 0 for r in records),
                  'requested_C_positive': args.samples, 'requested_C_absent': args.negative_samples,
                  'selected_total': len(selected)},
              'checkpoint': str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
              'checkpoint_sha256': hashes_before[str(Path(args.checkpoint).resolve())] if args.checkpoint else None,
              'checkpoint_cursor': saved.get('cursor') if saved else None,
              'device': str(device), 'thresholds': dict(zip(FACTORS, args.thresholds)),
              'c_threshold_sweep': sorted(set(args.c_thresholds)),
              'tile_size': args.tile_size, 'tile_stride': args.tile_stride,
              'interpretation': ('Exploratory, non-representative visual annotation/model audit only. '
                                'Tolerance and clDice do not replace strict overlap. No H/M/L, '
                                'physical validation, automatic label correction, or mask widening.'),
              'samples': []}
    cards = []
    for index, item in enumerate(selected):
        record = item['record']
        rgb, target, roi = store.load(record)
        sample = {'id': record['id'], 'selection': item['selection'],
                  'image_path': str(_data_path(data_dir, record['image_path'])),
                  'C_mask_path': str(_data_path(data_dir, record['mask_paths']['C']))
                  if 'C' in record['mask_paths'] else None,
                  'donor_ids': record.get('donor_ids', []),
                  'donor_asset_ids': record.get('donor_asset_ids', []),
                  'background_sample_id': record.get('background_sample_id'),
                  'specimen_pixels': int(roi.sum()), 'C_area_ratio_ROI': float(target[0].sum() / roi.sum()),
                  'target_geometry': audit_c_geometry(target[0]),
                  'source_sha256_before': {str(path.resolve()): hashes_before[str(path.resolve())]
                                          for path, _ in store._sources(record)}}
        prediction = None
        if model is not None:
            with torch.inference_mode():
                probabilities = predict_probabilities(model, rgb, args.tile_size, args.tile_stride,
                    args.val_batch_size, device, args.resolved_precision)
            predictions = (probabilities >= np.asarray(args.thresholds)[:, None, None]) & roi[None]
            prediction = predictions[0]
            sample['strict_factors'] = {factor: _audit_c_strict_overlap(pred, truth, roi)
                for factor, pred, truth in zip((*FACTORS, 'EAFD'),
                    (*predictions, predictions.any(0)), (*target, target.any(0)))}
            sample['C_at_primary_threshold'] = audit_c_pair_metrics(prediction, target[0], roi)
            sample['C_threshold_sweep'] = {
                str(threshold): audit_c_pair_metrics((probabilities[0] >= threshold) & roi, target[0], roi)
                for threshold in sorted(set(args.c_thresholds))}
            sample['predicted_C_geometry'] = audit_c_geometry(prediction)
        stem = f'{index:03d}_{stable_hash(record["id"])[:12]}'
        sample['gallery'] = f'gallery/{stem}.png'
        _audit_c_gallery_image(rgb, target[0], prediction).save(output_dir / sample['gallery'])
        atomic_json(output_dir / 'samples' / f'{stem}.json', sample)
        report['samples'].append(sample)
        cards.append(f'<section><h2>{html.escape(record["id"])}</h2>'
                     f'<p>{html.escape(str(item["selection"]))}</p>'
                     f'<p>Donor IDs: {html.escape(str(sample["donor_ids"]))}</p>'
                     f'<p><a href="samples/{stem}.json">Metrics and provenance</a> | '
                     f'<a href="{sample["gallery"]}">Open native-resolution panels</a></p>'
                     f'<img src="{sample["gallery"]}" alt="C source/prediction review"></section>')
        print(json.dumps({'event': 'audit_c_sample', 'completed': index + 1,
                          'total': len(selected), 'id': record['id']}), flush=True)
    hashes_after = {path: file_sha256(Path(path)) for path in hashes_before}
    if hashes_after != hashes_before:
        raise DataContractError('Source files changed during audit; report not finalized. Re-run on immutable sources.')
    report['source_integrity'] = {'unchanged': True, 'checked_files': len(hashes_before),
                                'sha256_before': hashes_before, 'sha256_after': hashes_after}
    atomic_json(output_dir / 'report.json', report)
    document = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>EAFD C audit</title>'
                '<style>body{font:16px system-ui;margin:24px;max-width:1800px}section{margin:32px 0}'
                'img{max-width:100%;height:auto;border:1px solid #aaa}p{overflow-wrap:anywhere}</style>'
                '<h1>EAFD C mask audit</h1><p>' + html.escape(report['interpretation']) + '</p>'
                '<p>Size-stratified sample, not a prevalence estimate. Pixels are native image pixels, '
                'not physical crack widths. Click each image for full-resolution comparison.</p>'
                '<p><a href="report.json">Complete JSON report and source integrity checks</a></p>'
                + ''.join(cards) + '</html>')
    with (output_dir / 'index.html').open('x', encoding='utf-8') as handle:
        handle.write(document)
    print(json.dumps({'event': 'audit_c_complete', 'output_dir': str(output_dir),
                      'source_files_unchanged': True}), flush=True)


def add_audit_c_parser(sub):
    parser = sub.add_parser('audit-c', help='Read-only C source geometry and optional checkpoint audit')
    add_cache_arguments(parser)
    add_runtime_arguments(parser)
    parser.set_defaults(device='cpu', precision='fp32', cache_mode='none', verify_hashes=True)
    parser.add_argument('--index-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='New/empty directory outside source data/index')
    parser.add_argument('--split', choices=('train', 'val', 'all'), default='val')
    parser.add_argument('--samples', type=int, default=24, help='C-positive size-rank-stratified samples')
    parser.add_argument('--negative-samples', type=int, default=8, help='C-absent samples, including surface-only images')
    parser.add_argument('--checkpoint', type=Path, help='Optional trusted checkpoint; omitted means source-only audit')
    parser.add_argument('--c-thresholds', nargs='+', type=float, default=[.3, .4, .5, .6, .7],
                        help='Exploratory C threshold sweep; does not change training or labels')
    return parser
# AUDIT_C_END


def add_cache_arguments(parser):
    parser.add_argument('--data-dir', type=Path, help='Override original image/mask root; prepare requires this')
    parser.add_argument('--cache-mode', choices=('none', 'ram', 'disk'), default='ram')
    parser.add_argument('--cache-dir', type=Path, help='Disk cache directory, separate from original data')
    parser.add_argument('--ram-cache-mb', type=int, default=256, help='LRU limit PER worker/process in MiB')
    parser.add_argument('--verify-hashes', action=argparse.BooleanOptionalAction, default=False,
                        help='Check supplied image/mask SHA256 hashes, in addition to contract checks')


def add_runtime_arguments(parser):
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:N, or mps')
    parser.add_argument('--gpu-ids', help='CUDA_VISIBLE_DEVICES, e.g. 0,1; use torchrun --nproc_per_node=2 for two GPUs')
    parser.add_argument('--cpu-threads', type=int, default=16)
    parser.add_argument('--interop-threads', type=int, default=1)
    parser.add_argument('--worker-threads', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=16, help='DataLoader workers PER distributed rank')
    parser.add_argument('--pin-memory', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--multiprocessing-context', choices=('spawn', 'forkserver', 'fork'), default='spawn')
    parser.add_argument('--precision', choices=('auto', 'fp32', 'fp16', 'bf16'), default='auto')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--tf32', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--cudnn-benchmark', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tile-size', type=int, default=512)
    parser.add_argument('--tile-stride', type=int, default=256)
    parser.add_argument('--val-batch-size', type=int, default=4, help='Inference tiles per device batch, not full images')
    parser.add_argument('--thresholds', nargs=4, type=float, default=[.5] * 4, metavar=('C', 'F', 'G', 'D'))
    parser.add_argument('--limit-val', type=int, default=0, help='Explicit validation subset for smoke runs; 0=all')
    parser.add_argument('--val-log-every', type=int, default=100, help='Validation progress interval in full images, rank 0')


class _RecordModelValue(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._explicit_model_fields = (*getattr(namespace, '_explicit_model_fields', ()), self.dest)


class _RecordModelBoolean(argparse.BooleanOptionalAction):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        namespace._explicit_model_fields = (*getattr(namespace, '_explicit_model_fields', ()), self.dest)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--version', action='version', version=VERSION)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='Validate source manifests and create compact index + fixed split')
    add_cache_arguments(prepare)
    prepare.add_argument('--index-dir', type=Path, required=True)
    prepare.add_argument('--manifests', nargs='+', type=Path, help='Explicit manifests (relative to data-dir or absolute)')
    prepare.add_argument('--background-manifest', type=Path)
    prepare.add_argument('--background-artifact-root', type=Path, help='Override relocated background artifact root')
    prepare.add_argument('--roi-dir', type=Path, help='Alternatively, same-size <synthetic_id>_ROI.png (255=specimen)')
    prepare.add_argument('--train-count', type=int, default=90000)
    prepare.add_argument('--val-count', type=int, default=10000)
    prepare.add_argument('--seed', type=int, default=42)
    prepare.add_argument('--prepare-workers', type=int, default=16)
    prepare.add_argument('--limit', type=int, default=0, help='Explicit source record limit for smoke tests only')
    prepare.add_argument('--build-cache', action=argparse.BooleanOptionalAction, default=False)
    train_parser = sub.add_parser('train', help='Train four-factor segmentation (torchrun supported)')
    add_cache_arguments(train_parser)
    add_runtime_arguments(train_parser)
    train_parser.add_argument('--index-dir', type=Path, required=True)
    train_parser.add_argument('--output-dir', type=Path, required=True)
    train_parser.add_argument('--encoder', default='convnextv2_base.fcmae_ft_in22k_in1k_384', action=_RecordModelValue)
    train_parser.add_argument('--pretrained', action=_RecordModelBoolean, default=True)
    train_parser.add_argument('--encoder-checkpoint', type=Path, action=_RecordModelValue,
                              help='Trusted local encoder weights, NOT a complete EAFD checkpoint')
    train_parser.add_argument('--decoder-channels', type=int, nargs=5, default=[256, 128, 64, 32, 16], action=_RecordModelValue)
    train_parser.add_argument('--detail-branch', action=_RecordModelBoolean, default=False)
    train_parser.add_argument('--c-refinement', action=_RecordModelBoolean, default=False)
    train_parser.add_argument('--c-highres', action=_RecordModelBoolean, default=False,
                              help='Independent native-resolution C encoder/decoder, not a residual or super-resolution')
    train_parser.add_argument('--c-highres-channels', type=int, nargs=3, default=[32, 64, 128],
                              action=_RecordModelValue, metavar=('FULL', 'HALF', 'QUARTER'),
                              help='C RGB encoder widths at strides 1, 2, 4; affects memory/compute')
    train_parser.add_argument('--c-context-channels', type=int, default=32, action=_RecordModelValue,
                              help='Projection width per ConvNeXt context stage in the C path')
    train_parser.add_argument('--c-initial-probability', type=float, default=.01, action=_RecordModelValue,
                              help='New C head bias sigmoid prior, NOT a calibrated damage probability')
    train_parser.add_argument('--detail-channels', type=int, default=16, action=_RecordModelValue)
    train_parser.add_argument('--drop-path', type=float, default=.1, action=_RecordModelValue)
    train_parser.add_argument('--gradient-checkpointing', action=_RecordModelBoolean, default=False)
    train_parser.add_argument('--train-mode', choices=('joint', 'c-refine', 'c-highres'), default='joint',
                              help='C-only modes freeze a complete baseline: residual correction or independent high-resolution C')
    train_parser.add_argument('--selection-metric', choices=('auto', 'macro-positive-dice', 'c-iou'), default='auto',
                              help='auto: macro positive Dice for joint, strict pooled C IoU for C-only modes')
    train_parser.add_argument('--epochs', type=int, default=50)
    train_parser.add_argument('--batch-size', type=int, default=12, help='Training tile microbatch PER GPU/rank')
    train_parser.add_argument('--grad-accum', type=int, default=4)
    train_parser.add_argument('--tiles-per-image', type=int, default=1, help='Stochastic native-resolution crops per image per epoch')
    train_parser.add_argument('--optimizer', choices=('adamw', 'sgd'), default='adamw')
    train_parser.add_argument('--lr', type=float, default=1e-4, help='New decoder/head learning rate')
    train_parser.add_argument('--encoder-lr', type=float, default=1e-5)
    train_parser.add_argument('--weight-decay', type=float, default=.01)
    train_parser.add_argument('--betas', nargs=2, type=float, default=[.9, .999])
    train_parser.add_argument('--eps', type=float, default=1e-8)
    train_parser.add_argument('--momentum', type=float, default=.9)
    train_parser.add_argument('--scheduler', choices=('cosine', 'none'), default='cosine')
    train_parser.add_argument('--warmup-epochs', type=float, default=3.)
    train_parser.add_argument('--min-lr-ratio', type=float, default=.01)
    train_parser.add_argument('--bce-weight', type=float, default=1.)
    train_parser.add_argument('--dice-weight', type=float, default=1.)
    train_parser.add_argument('--factor-weights', type=float, nargs=4, default=[1.] * 4, metavar=('C', 'F', 'G', 'D'))
    train_parser.add_argument('--pos-weights', type=float, nargs=4, default=[1.] * 4, metavar=('C', 'F', 'G', 'D'))
    train_parser.add_argument('--dice-smooth', type=float, default=1.)
    train_parser.add_argument('--c-topology-weight', type=float, default=0.,
                              help='C-only soft centerline Dice auxiliary; 0 preserves original BCE+Dice')
    train_parser.add_argument('--c-skeleton-iterations', type=int, default=10,
                              help='Soft skeleton depth, 1..64; no mask dilation or relabeling')
    train_parser.add_argument('--grad-clip', type=float, default=1., help='Gradient norm cap; 0 disables')
    train_parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=True)
    train_parser.add_argument('--hflip', type=float, default=.5)
    train_parser.add_argument('--vflip', type=float, default=.5)
    train_parser.add_argument('--rotate90', action=argparse.BooleanOptionalAction, default=True)
    train_parser.add_argument('--brightness', type=float, default=.1)
    train_parser.add_argument('--contrast', type=float, default=.1)
    train_parser.add_argument('--saturation', type=float, default=.05)
    train_parser.add_argument('--crop-c-probability', type=float, default=.25)
    restart = train_parser.add_mutually_exclusive_group()
    restart.add_argument('--resume', help='Exact continuation of this experiment; trusted path or latest')
    restart.add_argument('--init-from', type=Path,
                         help='Start a NEW experiment from a trusted full EAFD checkpoint, inheriting its architecture and split')
    train_parser.add_argument('--save-every-steps', type=int, default=500)
    train_parser.add_argument('--val-every', type=int, default=1)
    train_parser.add_argument('--log-every', type=int, default=20)
    train_parser.add_argument('--max-steps', type=int, default=0, help='Pause after this many total optimizer steps; 0=no cap')
    train_parser.add_argument('--train-steps-per-epoch', type=int, default=0, help='Explicit microbatch cap for pilots; 0=all')
    evaluate_parser = sub.add_parser('evaluate', help='Whole-image held-out segmentation evaluation')
    add_cache_arguments(evaluate_parser)
    add_runtime_arguments(evaluate_parser)
    evaluate_parser.add_argument('--index-dir', type=Path, required=True)
    evaluate_parser.add_argument('--checkpoint', type=Path, required=True)
    evaluate_parser.add_argument('--split', choices=('train', 'val'), default='val',
                                 help='Current index is synthetic; independent real test labels need a separate adapter')
    evaluate_parser.add_argument('--output', type=Path, required=True)
    predict_parser = sub.add_parser('predict', help='Export raw four-factor masks and exact union; NO H/M/L grades')
    add_runtime_arguments(predict_parser)
    predict_parser.add_argument('--checkpoint', type=Path, required=True)
    predict_parser.add_argument('--input', nargs='+', type=Path, required=True)
    predict_parser.add_argument('--roi', type=Path)
    predict_parser.add_argument('--roi-dir', type=Path)
    predict_parser.add_argument('--output-dir', type=Path, required=True)
    predict_parser.add_argument('--save-probabilities', action=argparse.BooleanOptionalAction, default=False)
    add_audit_c_parser(sub)
    return parser


def validate_args(args):
    for name, value in vars(args).items():
        items = value if isinstance(value, (tuple, list)) else [value]
        if any(isinstance(v, float) and not math.isfinite(v) for v in items):
            raise ValueError(f'{name} must contain finite numbers')
    for name in ('tile_size', 'tile_stride', 'batch_size', 'val_batch_size', 'grad_accum', 'epochs',
                 'tiles_per_image', 'cpu_threads', 'interop_threads', 'worker_threads', 'prefetch_factor',
                 'val_every', 'prepare_workers', 'detail_channels', 'c_context_channels', 'dice_smooth', 'eps'):
        if hasattr(args, name) and getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in ('num_workers', 'ram_cache_mb', 'train_count', 'val_count', 'limit', 'limit_val',
                 'max_steps', 'train_steps_per_epoch', 'save_every_steps', 'log_every', 'val_log_every', 'warmup_epochs',
                 'grad_clip', 'weight_decay', 'bce_weight', 'dice_weight', 'brightness', 'contrast', 'saturation'):
        if hasattr(args, name) and getattr(args, name) < 0:
            raise ValueError(f'--{name.replace("_", "-")} cannot be negative')
    for name in ('hflip', 'vflip', 'crop_c_probability', 'drop_path', 'min_lr_ratio'):
        if hasattr(args, name) and not 0 <= getattr(args, name) <= 1:
            raise ValueError(f'{name} must be in [0,1]')
    if hasattr(args, 'tile_size') and (args.tile_size < 32 or args.tile_size % 32 or args.tile_stride > args.tile_size):
        raise ValueError('tile-size must be >=32 and divisible by 32; stride cannot exceed tile-size')
    if hasattr(args, 'thresholds') and any(not 0 < v < 1 for v in args.thresholds):
        raise ValueError('Four pixel thresholds must be in (0,1), not H/M/L score cutoffs')
    if getattr(args, 'cache_mode', None) == 'disk' and not args.cache_dir:
        raise ValueError('--cache-mode disk requires --cache-dir')
    if args.command == 'prepare' and not args.data_dir:
        raise ValueError('prepare requires --data-dir')
    if args.command == 'train':
        if args.c_topology_weight < 0 or not 1 <= args.c_skeleton_iterations <= 64:
            raise ValueError('C topology weight must be nonnegative; skeleton iterations must be 1..64')
        if args.train_mode in ('c-refine', 'c-highres') and not (args.init_from or args.resume):
            raise ValueError(f'{args.train_mode} requires --init-from (new experiment) or --resume (its continuation)')
        if ((args.c_highres or args.train_mode == 'c-highres')
                and (args.c_refinement or args.train_mode == 'c-refine')):
            raise ValueError('C_REFINEMENT_AND_HIGHRES_ARE_MUTUALLY_EXCLUSIVE')
        if any(v <= 0 for v in args.c_highres_channels) or not 0 < args.c_initial_probability < 1:
            raise ValueError('C highres widths must be positive and initial probability must be in (0,1)')
        if args.init_from and args.encoder_checkpoint:
            raise ValueError('--init-from and --encoder-checkpoint are different initialization modes')
        if args.lr <= 0 or args.encoder_lr <= 0 or args.bce_weight + args.dice_weight <= 0:
            raise ValueError('Positive learning rates and at least one nonzero loss term are required')
        if any(v <= 0 for v in (*args.decoder_channels, *args.pos_weights)):
            raise ValueError('Decoder widths and positive class weights must be positive')
        if any(v < 0 for v in args.factor_weights) or sum(args.factor_weights) == 0:
            raise ValueError('Factor loss weights must be nonnegative with a positive sum')
        if any(not 0 <= v < 1 for v in args.betas):
            raise ValueError('Adam betas must be in [0,1)')


def main(argv=None):
    args = build_parser().parse_args(argv)
    validate_args(args)
    try:
        {'prepare': prepare_dataset, 'train': train, 'evaluate': evaluate,
         'predict': predict, 'audit-c': audit_c}[args.command](args)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
# RUNNER_END
