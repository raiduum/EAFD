from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .color import (
    extract_relative_log_appearance,
    linear_to_srgb,
    srgb_to_linear,
)
from .constants import FACTORS, OVERALL_MASK, SPECIMEN_ROI_POLICY
from .errors import InputContractError
from .mask_io import load_logical_mask
from .records import AssetRecord, RawSampleRecord
from .regions import grouped_regions
from .specimen_roi import load_sealed_production_specimen_roi
from .utils import read_json, sha256_file, stable_digest, write_json_atomic


ASSET_BANK_SCHEMA_VERSION = "eafd.factor_asset_bank.v5"
_SEMANTIC_COMPANION_POLICY = "intersecting_component_iou_v1"
_EIGHT_CONNECTED_STRUCTURE = np.ones((3, 3), dtype=np.uint8)
_ASSET_BANK_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "raw_dataset_fingerprint",
    "source_annotation_manifest_sha256",
    "asset_config_fingerprint",
    "factor_order",
    "normalized_size",
    "appearance_encoding",
    "source_scoring_policy",
    "source_specimen_roi_policy",
    "assets",
)


def asset_bank_fingerprint(manifest: dict[str, Any]) -> str:
    """Return the path-independent canonical identity of a donor bank."""
    try:
        payload = {
            key: manifest[key] for key in _ASSET_BANK_FINGERPRINT_FIELDS
        }
    except KeyError as exc:
        raise InputContractError(
            f"DONOR_BANK_FINGERPRINT_FIELD_MISSING: {exc.args[0]}"
        ) from exc
    return stable_digest(payload)


def load_source_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        if "A" in image.mode:
            rgba = image.convert("RGBA")
            base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(base, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)


def _expanded_bbox(
    bbox: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    margin: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - margin),
        max(0, y0 - margin),
        min(width, x1 + margin),
        min(height, y1 + margin),
    )


def _healthy_estimate(
    donor_linear: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    if not support.any():
        return donor_linear.copy()
    if support.all():
        raise InputContractError("asset support has no healthy context pixels")
    _, indices = ndimage.distance_transform_edt(
        support,
        return_distances=True,
        return_indices=True,
    )
    healthy = donor_linear[indices[0], indices[1]]
    return ndimage.gaussian_filter(healthy, sigma=(1.2, 1.2, 0.0)).astype(
        np.float32
    )


def _resize_float(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if array.ndim == 2:
        image = Image.fromarray(array.astype(np.float32), mode="F")
        return np.asarray(
            image.resize(size, resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    channels = [_resize_float(array[:, :, index], size) for index in range(array.shape[2])]
    return np.stack(channels, axis=2)


def _resize_binary_conservative(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    source = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    if size[0] < source.width or size[1] < source.height:
        coverage = np.asarray(
            source.resize(size, resample=Image.Resampling.BOX), dtype=np.uint8
        )
        return coverage > 0
    return (
        np.asarray(source.resize(size, resample=Image.Resampling.NEAREST), dtype=np.uint8)
        > 0
    )


def _letterbox_asset(
    donor_rgb: np.ndarray,
    healthy_rgb: np.ndarray,
    log_luminance_ratio: np.ndarray,
    log_chroma_ratio: np.ndarray,
    semantic_masks: np.ndarray,
    alpha: np.ndarray,
    *,
    normalized_size: int,
) -> dict[str, np.ndarray]:
    height, width = donor_rgb.shape[:2]
    inner = max(8, normalized_size - 8)
    scale = min(inner / max(width, 1), inner / max(height, 1))
    resized_width = max(1, min(normalized_size, int(round(width * scale))))
    resized_height = max(1, min(normalized_size, int(round(height * scale))))
    size = (resized_width, resized_height)
    x0 = (normalized_size - resized_width) // 2
    y0 = (normalized_size - resized_height) // 2
    x1, y1 = x0 + resized_width, y0 + resized_height

    donor_canvas = np.zeros((normalized_size, normalized_size, 3), dtype=np.uint8)
    healthy_canvas = np.zeros_like(donor_canvas)
    luminance_canvas = np.zeros((normalized_size, normalized_size), dtype=np.float16)
    chroma_canvas = np.zeros(
        (normalized_size, normalized_size, 3), dtype=np.float16
    )
    semantic_canvas = np.zeros(
        (len(FACTORS), normalized_size, normalized_size), dtype=np.uint8
    )
    alpha_canvas = np.zeros((normalized_size, normalized_size), dtype=np.float16)
    donor_canvas[y0:y1, x0:x1] = np.asarray(
        Image.fromarray(donor_rgb, mode="RGB").resize(
            size, resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    healthy_canvas[y0:y1, x0:x1] = np.asarray(
        Image.fromarray(healthy_rgb, mode="RGB").resize(
            size, resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    luminance_canvas[y0:y1, x0:x1] = _resize_float(
        log_luminance_ratio, size
    ).astype(np.float16)
    chroma_canvas[y0:y1, x0:x1] = _resize_float(
        log_chroma_ratio, size
    ).astype(np.float16)
    alpha_canvas[y0:y1, x0:x1] = _resize_float(alpha, size).astype(np.float16)
    for index in range(len(FACTORS)):
        semantic_canvas[index, y0:y1, x0:x1] = _resize_binary_conservative(
            semantic_masks[index], size
        ).astype(np.uint8)
    alpha_canvas *= np.any(semantic_canvas > 0, axis=0).astype(np.float16)
    return {
        "donor_rgb": donor_canvas,
        "healthy_rgb": healthy_canvas,
        "relative_log_luminance": luminance_canvas,
        "relative_log_chroma": chroma_canvas,
        "semantic_masks": semantic_canvas,
        "soft_alpha": alpha_canvas,
        "content_box_xyxy": np.asarray([x0, y0, x1, y1], dtype=np.int32),
    }


def _primary_region_crop(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    region_support: np.ndarray | None = None,
) -> np.ndarray:
    x0, y0, x1, y1 = crop_bbox
    rx0, ry0, rx1, ry1 = region_bbox
    primary_region = np.zeros_like(masks[primary_factor], dtype=bool)
    if region_support is None:
        selected = masks[primary_factor][ry0:ry1, rx0:rx1]
    else:
        selected = np.asarray(region_support, dtype=bool)
        expected_shape = (ry1 - ry0, rx1 - rx0)
        if selected.shape != expected_shape:
            raise ValueError("region support and region bbox dimensions differ")
        if np.any(selected & ~masks[primary_factor][ry0:ry1, rx0:rx1]):
            raise ValueError("region support is not a subset of the primary mask")
    primary_region[ry0:ry1, rx0:rx1] = selected
    return np.ascontiguousarray(primary_region[y0:y1, x0:x1], dtype=bool)


def _primary_only_semantic_planes(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    region_support: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    """Return the mandatory base variant for one primary region.

    D is structurally a subset of F throughout the four-factor contract.  Its
    base variant therefore carries an identical F plane while remaining free
    of any unrelated F component from the surrounding crop.
    """
    primary_crop = _primary_region_crop(
        primary_factor,
        masks,
        crop_bbox,
        region_bbox,
        region_support,
    )
    planes = np.zeros(
        (len(FACTORS), *primary_crop.shape),
        dtype=bool,
    )
    planes[FACTORS.index(primary_factor)] = primary_crop
    if primary_factor == "D":
        planes[FACTORS.index("F")] = primary_crop
    semantic_factors = tuple(
        factor for index, factor in enumerate(FACTORS) if planes[index].any()
    )
    overlap_fractions = {factor: 1.0 for factor in semantic_factors}
    return planes, semantic_factors, overlap_fractions


def _qualifying_intersecting_components(
    candidate: np.ndarray,
    primary: np.ndarray,
    *,
    overlap_threshold: float,
) -> tuple[np.ndarray, float]:
    """Keep only 8-connected candidate components associated with primary.

    Association is deliberately component-local: a component must intersect
    the primary support and its intersection-over-union with that support must
    meet the configured threshold.  Spatially unrelated components elsewhere
    in the expanded crop can therefore never leak into a composite asset.
    """
    binary = np.asarray(candidate, dtype=bool)
    labels, component_count = ndimage.label(
        binary,
        structure=_EIGHT_CONNECTED_STRUCTURE,
    )
    retained = np.zeros_like(binary)
    maximum_iou = 0.0
    for label_id in range(1, int(component_count) + 1):
        component = labels == label_id
        intersection = int(np.count_nonzero(component & primary))
        if intersection == 0:
            continue
        union = int(np.count_nonzero(component | primary))
        iou = intersection / float(max(union, 1))
        maximum_iou = max(maximum_iou, iou)
        if iou >= overlap_threshold:
            retained |= component
    return np.ascontiguousarray(retained), maximum_iou


def _semantic_planes_for_region(
    primary_factor: str,
    masks: dict[str, np.ndarray],
    crop_bbox: tuple[int, int, int, int],
    region_bbox: tuple[int, int, int, int],
    *,
    region_support: np.ndarray | None = None,
    overlap_threshold: float,
    semantic_companion_policy: str = _SEMANTIC_COMPANION_POLICY,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, float]]:
    if semantic_companion_policy != _SEMANTIC_COMPANION_POLICY:
        raise InputContractError(
            "UNSUPPORTED_SEMANTIC_COMPANION_POLICY: "
            f"{semantic_companion_policy}"
        )
    planes, _, overlap_fractions = _primary_only_semantic_planes(
        primary_factor,
        masks,
        crop_bbox,
        region_bbox,
        region_support,
    )
    primary_crop = planes[FACTORS.index(primary_factor)]
    x0, y0, x1, y1 = crop_bbox
    for index, factor in enumerate(FACTORS):
        if factor == primary_factor:
            continue
        candidate = masks[factor][y0:y1, x0:x1]
        plane, maximum_iou = _qualifying_intersecting_components(
            candidate,
            primary_crop,
            overlap_threshold=overlap_threshold,
        )
        overlap_fractions[factor] = maximum_iou
        if plane.any():
            planes[index] |= plane

    # Preserve the global D subset F invariant even when D entered as a
    # qualified secondary companion rather than as the primary factor.
    d_index = FACTORS.index("D")
    f_index = FACTORS.index("F")
    f_had_support = bool(planes[f_index].any())
    if planes[d_index].any():
        planes[f_index] |= planes[d_index]
        if not f_had_support:
            overlap_fractions["F"] = overlap_fractions.get("D", 0.0)
    semantic_factors = tuple(
        factor for index, factor in enumerate(FACTORS) if planes[index].any()
    )
    return planes, semantic_factors, overlap_fractions


def _write_asset_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def build_asset_bank(
    raw_manifest: str | Path | dict[str, Any],
    *,
    output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    manifest = read_json(raw_manifest) if isinstance(raw_manifest, (str, Path)) else raw_manifest
    if manifest.get("schema_version") != "eafd.raw_manifest.v3":
        raise InputContractError("unsupported raw manifest schema")
    if manifest.get("factor_order") != list(FACTORS):
        raise InputContractError("RAW_FACTOR_ORDER_MISMATCH")
    if (
        manifest.get("index_config_fingerprint")
        != stable_digest(config["index"])
    ):
        raise InputContractError("RAW_INDEX_POLICY_MISMATCH")
    if (
        manifest.get("scoring_policy") != config["scoring"]
        or manifest.get("scoring_policy_fingerprint")
        != stable_digest(config["scoring"])
    ):
        raise InputContractError("RAW_SCORING_POLICY_MISMATCH")
    if (
        manifest.get("specimen_roi_policy") != SPECIMEN_ROI_POLICY
        or manifest.get("specimen_roi_policy_fingerprint")
        != stable_digest(SPECIMEN_ROI_POLICY)
    ):
        raise InputContractError("RAW_SPECIMEN_ROI_POLICY_MISMATCH")
    raw_root = Path(manifest["raw_root"])
    destination = Path(output_root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    index_config = config["index"]
    asset_config = config["assets"]
    harmonization_config = config["harmonization"]
    normalized_size = int(asset_config["normalized_size"])
    semantic_companion_policy = str(asset_config["semantic_companion_policy"])
    if semantic_companion_policy != _SEMANTIC_COMPANION_POLICY:
        raise InputContractError(
            "UNSUPPORTED_SEMANTIC_COMPANION_POLICY: "
            f"{semantic_companion_policy}"
        )
    overlap_threshold = float(asset_config["overlap_semantic_fraction"])
    config_fingerprint = stable_digest(
        {
            "assets": asset_config,
            "appearance_encoding": {
                "mode": harmonization_config["mode"],
                "epsilon": harmonization_config["epsilon"],
                "shadow_chroma_floor": harmonization_config[
                    "shadow_chroma_floor"
                ],
            },
            "scoring": config["scoring"],
            "specimen_roi": SPECIMEN_ROI_POLICY,
        }
    )
    records: list[AssetRecord] = []
    dedupe: set[str] = set()

    for sample_data in manifest["samples"]:
        sample = RawSampleRecord.from_dict(sample_data)
        image_path = raw_root / sample.image_path
        if not image_path.is_file():
            raise InputContractError(f"RAW_FILE_MISSING: {sample.image_path}")
        if sha256_file(image_path) != sample.image_sha256:
            raise InputContractError(
                f"RAW_HASH_MISMATCH_AFTER_INDEX: {sample.image_path}"
            )
        image = load_source_rgb(image_path)
        height, width = image.shape[:2]
        masks: dict[str, np.ndarray] = {}
        for factor in FACTORS:
            record = sample.masks[factor]
            masks[factor] = load_logical_mask(
                raw_root,
                record,
                expected_size=(width, height),
                config=index_config,
            )
        overall_mask = load_logical_mask(
            raw_root,
            sample.masks[OVERALL_MASK],
            expected_size=(width, height),
            config=index_config,
        )
        if sample.specimen_roi_policy_id != SPECIMEN_ROI_POLICY["policy_id"]:
            raise InputContractError(
                f"SPECIMEN_ROI_POLICY_MISMATCH: {sample.sample_id}"
            )
        specimen_roi = load_sealed_production_specimen_roi(
            raw_root,
            sample.specimen_roi_path,
            expected_size=(width, height),
            expected_file_sha256=sample.specimen_roi_file_sha256,
            expected_canonical_sha256=sample.specimen_roi_sha256,
            expected_pixel_count=sample.specimen_pixel_count,
            expected_policy_id=sample.specimen_roi_policy_id,
        )
        for factor, mask in masks.items():
            if np.any(mask & ~specimen_roi):
                raise InputContractError(
                    f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                    f"{sample.sample_id}/{factor}"
                )
        if np.any(overall_mask & ~specimen_roi):
            raise InputContractError(
                f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                f"{sample.sample_id}/{OVERALL_MASK}"
            )

        for primary_factor in FACTORS:
            binary = masks[primary_factor]
            if not binary.any():
                continue
            maximum_assets = int(
                asset_config["maximum_assets_per_factor_per_source"]
            )
            emitted_for_primary = 0
            regions = grouped_regions(
                binary,
                grouping_gap_pixels=int(
                    asset_config["grouping_gap_pixels"][primary_factor]
                ),
                minimum_pixels=int(asset_config["minimum_pixels"][primary_factor]),
            )[:maximum_assets]
            for region in regions:
                if emitted_for_primary >= maximum_assets:
                    break
                margin = max(
                    int(asset_config["context_margin_min_pixels"]),
                    int(
                        round(
                            max(width, height)
                            * float(asset_config["context_margin_fraction"])
                        )
                    ),
                )
                crop_bbox = _expanded_bbox(
                    region.bbox_xyxy,
                    width=width,
                    height=height,
                    margin=margin,
                )
                primary_masks, primary_factors, primary_overlap = (
                    _primary_only_semantic_planes(
                        primary_factor,
                        masks,
                        crop_bbox,
                        region.bbox_xyxy,
                        region.support_mask,
                    )
                )
                composite_masks, composite_factors, composite_overlap = (
                    _semantic_planes_for_region(
                        primary_factor,
                        masks,
                        crop_bbox,
                        region.bbox_xyxy,
                        region_support=region.support_mask,
                        overlap_threshold=overlap_threshold,
                        semantic_companion_policy=semantic_companion_policy,
                    )
                )
                variants = [
                    (
                        "primary_only",
                        primary_masks,
                        primary_factors,
                        primary_overlap,
                    )
                ]
                if not np.array_equal(composite_masks, primary_masks):
                    variants.append(
                        (
                            "composite",
                            composite_masks,
                            composite_factors,
                            composite_overlap,
                        )
                    )
                x0, y0, x1, y1 = crop_bbox
                donor_rgb = image[y0:y1, x0:x1]
                donor_linear = srgb_to_linear(donor_rgb)
                all_factor_damage = np.logical_or.reduce(
                    [masks[factor][y0:y1, x0:x1] for factor in FACTORS]
                )
                context_exclusion = all_factor_damage | overall_mask[y0:y1, x0:x1]
                if context_exclusion.all():
                    continue
                healthy_linear = _healthy_estimate(
                    donor_linear, context_exclusion
                )

                remaining_assets = maximum_assets - emitted_for_primary
                for variant_kind, semantic_masks, semantic_factors, overlap in variants[
                    :remaining_assets
                ]:
                    support = np.any(semantic_masks, axis=0)
                    if not support.any() or support.all():
                        continue
                    log_luminance_ratio, log_chroma_ratio = (
                        extract_relative_log_appearance(
                            donor_linear,
                            healthy_linear,
                            support,
                            epsilon=float(harmonization_config["epsilon"]),
                            shadow_chroma_floor=float(
                                harmonization_config["shadow_chroma_floor"]
                            ),
                        )
                    )
                    if primary_factor == "C":
                        alpha = support.astype(np.float32)
                    else:
                        inner_distance = ndimage.distance_transform_edt(support)
                        feather = max(float(asset_config["feather_pixels"]), 1.0)
                        alpha = np.where(
                            support,
                            np.clip(inner_distance / feather, 0.35, 1.0),
                            0.0,
                        ).astype(np.float32)
                    arrays = _letterbox_asset(
                        donor_rgb,
                        linear_to_srgb(healthy_linear),
                        log_luminance_ratio,
                        log_chroma_ratio,
                        semantic_masks,
                        alpha,
                        normalized_size=normalized_size,
                    )
                    signature = stable_digest(
                        {
                            "source_dataset_fingerprint": manifest[
                                "dataset_fingerprint"
                            ],
                            "sample": sample.sample_id,
                            "source_image_sha256": sample.image_sha256,
                            "primary": primary_factor,
                            "variant": variant_kind,
                            "bbox": list(crop_bbox),
                            "semantics": list(semantic_factors),
                            "selected_semantic_geometry_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    semantic_masks,
                                    dtype=np.uint8,
                                ).tobytes()
                            ).hexdigest(),
                            "semantic_scores": {
                                factor: sample.masks[factor].score
                                for factor in semantic_factors
                            },
                            "semantic_mask_sha256": {
                                factor: sample.masks[factor].sha256
                                for factor in semantic_factors
                            },
                            "config": config_fingerprint,
                        }
                    )
                    if signature in dedupe:
                        continue
                    dedupe.add(signature)
                    asset_id = f"asset_{signature}"
                    relative_path = (
                        Path("assets") / primary_factor / f"{asset_id}.npz"
                    )
                    asset_path = destination / relative_path
                    _write_asset_npz(asset_path, arrays)
                    semantic_pixel_counts = {
                        factor: int(np.count_nonzero(semantic_masks[index]))
                        for index, factor in enumerate(FACTORS)
                        if semantic_masks[index].any()
                    }
                    records.append(
                        AssetRecord(
                            asset_id=asset_id,
                            primary_factor=primary_factor,
                            semantic_factors=semantic_factors,
                            asset_kind=(
                                "factor_patch"
                                if variant_kind == "primary_only"
                                else "composite_patch"
                            ),
                            source_sample_id=sample.sample_id,
                            source_mask_path=sample.masks[primary_factor].path,
                            source_level=str(sample.masks[primary_factor].level),
                            source_score=float(sample.masks[primary_factor].score),
                            sampling_weight=max(
                                float(sample.masks[primary_factor].score), 0.25
                            ),
                            semantic_factor_scores={
                                factor: float(sample.masks[factor].score)
                                for factor in semantic_factors
                            },
                            path=relative_path.as_posix(),
                            sha256=sha256_file(asset_path),
                            source_bbox_xyxy=crop_bbox,
                            source_pixel_count=region.pixel_count,
                            source_width=width,
                            source_height=height,
                            normalized_size=normalized_size,
                            source_specimen_area_fraction=(
                                region.pixel_count
                                / float(sample.specimen_pixel_count)
                            ),
                            semantic_pixel_counts=semantic_pixel_counts,
                            overlap_fractions={
                                key: float(value)
                                for key, value in overlap.items()
                            },
                            source_dataset_fingerprint=manifest[
                                "dataset_fingerprint"
                            ],
                            source_image_sha256=sample.image_sha256,
                        )
                    )
                    emitted_for_primary += 1

    records.sort(key=lambda record: record.asset_id)
    asset_manifest = {
        "schema_version": ASSET_BANK_SCHEMA_VERSION,
        "raw_dataset_fingerprint": manifest["dataset_fingerprint"],
        "source_annotation_manifest_sha256": manifest[
            "annotation_manifest_sha256"
        ],
        "asset_config_fingerprint": config_fingerprint,
        "factor_order": list(FACTORS),
        "normalized_size": normalized_size,
        "appearance_encoding": {
            "mode": harmonization_config["mode"],
            "epsilon": float(harmonization_config["epsilon"]),
            "shadow_chroma_floor": float(
                harmonization_config["shadow_chroma_floor"]
            ),
        },
        "source_scoring_policy": dict(config["scoring"]),
        "source_specimen_roi_policy": dict(SPECIMEN_ROI_POLICY),
        "assets": [record.to_dict() for record in records],
    }
    asset_manifest["asset_bank_fingerprint"] = asset_bank_fingerprint(
        asset_manifest
    )
    asset_manifest["summary"] = {
        "asset_count": len(records),
        "factor_patch_count": sum(
            record.asset_kind == "factor_patch" for record in records
        ),
        "composite_patch_count": sum(
            record.asset_kind == "composite_patch" for record in records
        ),
        "assets_containing_factor": {
            factor: sum(factor in record.semantic_factors for record in records)
            for factor in FACTORS
        },
    }
    write_json_atomic(destination / "asset_manifest.json", asset_manifest)
    return asset_manifest
