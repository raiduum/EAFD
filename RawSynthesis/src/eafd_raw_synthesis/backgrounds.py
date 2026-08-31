from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .assets import load_source_rgb
from .constants import FACTORS, OVERALL_MASK, SPECIMEN_ROI_POLICY
from .mask_io import load_logical_mask
from .records import BackgroundSampleRecord, RawSampleRecord
from .errors import InputContractError
from .specimen_roi import load_sealed_production_specimen_roi
from .utils import sha256_file


def _cover_geometry(
    source_size: tuple[int, int], target_size: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    source_width, source_height = source_size
    target_width, target_height = target_size
    scale = max(target_width / source_width, target_height / source_height)
    resized = (
        max(target_width, int(round(source_width * scale))),
        max(target_height, int(round(source_height * scale))),
    )
    left = (resized[0] - target_width) // 2
    top = (resized[1] - target_height) // 2
    return resized, (left, top, left + target_width, top + target_height)


def _resize_rgb_cover(rgb: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(rgb, mode="RGB")
    resized, crop = _cover_geometry(image.size, target_size)
    return np.asarray(
        image.resize(resized, resample=Image.Resampling.BILINEAR).crop(crop),
        dtype=np.uint8,
    )


def _resize_mask_cover(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L")
    resized, crop = _cover_geometry(image.size, target_size)
    return (
        np.asarray(
            image.resize(resized, resample=Image.Resampling.NEAREST).crop(crop),
            dtype=np.uint8,
        )
        > 0
    )


class BackgroundStore:
    def __init__(
        self,
        raw_root: str | Path,
        samples: Iterable[RawSampleRecord],
        *,
        output_height: int,
        output_width: int,
        index_config: dict[str, Any],
        cache_items: int = 64,
    ) -> None:
        self.raw_root = Path(raw_root)
        self.samples = {sample.sample_id: sample for sample in samples}
        self.target_size = (int(output_width), int(output_height))
        self.index_config = index_config
        self.cache_items = max(1, int(cache_items))
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _load(self, sample_id: str) -> dict[str, Any]:
        sample = self.samples[sample_id]
        source_path = self.raw_root / sample.image_path
        if not source_path.is_file():
            raise InputContractError(f"RAW_FILE_MISSING: {sample.image_path}")
        if sha256_file(source_path) != sample.image_sha256:
            raise InputContractError(
                f"RAW_HASH_MISMATCH_AFTER_INDEX: {sample.image_path}"
            )
        source_rgb = load_source_rgb(source_path)
        rgb = _resize_rgb_cover(source_rgb, self.target_size)
        source_factor_masks = []
        for factor in FACTORS:
            decoded = load_logical_mask(
                self.raw_root,
                sample.masks[factor],
                expected_size=(sample.image_width, sample.image_height),
                config=self.index_config,
            )
            source_factor_masks.append(decoded)
        overall = load_logical_mask(
            self.raw_root,
            sample.masks[OVERALL_MASK],
            expected_size=(sample.image_width, sample.image_height),
            config=self.index_config,
        )
        if sample.specimen_roi_policy_id != SPECIMEN_ROI_POLICY["policy_id"]:
            raise InputContractError(
                f"SPECIMEN_ROI_POLICY_MISMATCH: {sample.sample_id}"
            )
        specimen_roi = load_sealed_production_specimen_roi(
            self.raw_root,
            sample.specimen_roi_path,
            expected_size=(sample.image_width, sample.image_height),
            expected_file_sha256=sample.specimen_roi_file_sha256,
            expected_canonical_sha256=sample.specimen_roi_sha256,
            expected_pixel_count=sample.specimen_pixel_count,
            expected_policy_id=sample.specimen_roi_policy_id,
        )
        for factor, mask in zip(FACTORS, source_factor_masks, strict=True):
            if np.any(mask & ~specimen_roi):
                raise InputContractError(
                    f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                    f"{sample.sample_id}/{factor}"
                )
        if np.any(overall & ~specimen_roi):
            raise InputContractError(
                f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                f"{sample.sample_id}/{OVERALL_MASK}"
            )
        factor_masks = [
            _resize_mask_cover(mask, self.target_size)
            for mask in source_factor_masks
        ]
        return {
            "sample_id": sample.sample_id,
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
            "factor_masks": np.ascontiguousarray(np.stack(factor_masks), dtype=bool),
            "factor_scores": np.asarray(
                [sample.masks[factor].score for factor in FACTORS],
                dtype=np.float64,
            ),
            "overall_mask": np.ascontiguousarray(
                _resize_mask_cover(overall, self.target_size), dtype=bool
            ),
            "surface_mask": np.ascontiguousarray(
                _resize_mask_cover(specimen_roi, self.target_size), dtype=bool
            ),
            "verified_clean": sample.source_role == "clean",
        }

    def get(self, sample_id: str) -> dict[str, Any]:
        if sample_id in self.cache:
            value = self.cache.pop(sample_id)
            self.cache[sample_id] = value
            return value
        value = self._load(sample_id)
        self.cache[sample_id] = value
        while len(self.cache) > self.cache_items:
            self.cache.popitem(last=False)
        return value

    def batch(self, sample_ids: Iterable[str]) -> dict[str, Any]:
        items = [self.get(sample_id) for sample_id in sample_ids]
        return {
            "sample_ids": [item["sample_id"] for item in items],
            "rgb": np.stack([item["rgb"] for item in items]),
            "factor_masks": np.stack([item["factor_masks"] for item in items]),
            "factor_scores": np.stack([item["factor_scores"] for item in items]),
            "overall_mask": np.stack([item["overall_mask"] for item in items]),
            "surface_mask": np.stack([item["surface_mask"] for item in items]),
            "verified_clean": np.asarray(
                [item["verified_clean"] for item in items], dtype=bool
            ),
        }


class CleanBackgroundStore(BackgroundStore):
    """Load declared-Normal RGB backgrounds with sealed ROI and zero damage."""

    def __init__(
        self,
        raw_root: str | Path,
        artifact_root: str | Path,
        samples: Iterable[BackgroundSampleRecord],
        *,
        output_height: int,
        output_width: int,
        cache_items: int = 64,
    ) -> None:
        super().__init__(
            raw_root,
            samples,  # type: ignore[arg-type]
            output_height=output_height,
            output_width=output_width,
            index_config={},
            cache_items=cache_items,
        )
        self.raw_root = Path(raw_root).resolve()
        self.artifact_root = Path(artifact_root).resolve()

    def _load(self, sample_id: str) -> dict[str, Any]:
        sample = self.samples[sample_id]
        if not isinstance(sample, BackgroundSampleRecord):
            raise InputContractError(
                f"BACKGROUND_RECORD_TYPE_MISMATCH: {sample_id}"
            )
        image_member = Path(sample.image_path)
        source_path = (self.raw_root / image_member).resolve()
        if image_member.is_absolute() or not source_path.is_relative_to(self.raw_root):
            raise InputContractError(
                f"BACKGROUND_IMAGE_PATH_OUTSIDE_RAW_ROOT: {sample.image_path}"
            )
        if not source_path.is_file():
            raise InputContractError(f"BACKGROUND_SOURCE_MISSING: {sample.sample_id}")
        if sha256_file(source_path) != sample.image_sha256:
            raise InputContractError(
                f"BACKGROUND_SOURCE_HASH_MISMATCH: {sample.sample_id}"
            )
        source_rgb = load_source_rgb(source_path)
        if (source_rgb.shape[1], source_rgb.shape[0]) != (
            sample.width,
            sample.height,
        ):
            raise InputContractError(
                f"BACKGROUND_SOURCE_DIMENSION_MISMATCH: {sample.sample_id}"
            )
        if sample.source_role != "clean":
            raise InputContractError(
                f"BACKGROUND_NOT_DECLARED_CLEAN: {sample.sample_id}"
            )
        if sample.specimen_roi_policy_id != SPECIMEN_ROI_POLICY["policy_id"]:
            raise InputContractError(
                f"SPECIMEN_ROI_POLICY_MISMATCH: {sample.sample_id}"
            )
        specimen_roi = load_sealed_production_specimen_roi(
            self.artifact_root,
            sample.specimen_roi_path,
            expected_size=(sample.width, sample.height),
            expected_file_sha256=sample.specimen_roi_file_sha256,
            expected_canonical_sha256=sample.specimen_roi_sha256,
            expected_pixel_count=sample.specimen_pixel_count,
            expected_policy_id=sample.specimen_roi_policy_id,
        )
        rgb = _resize_rgb_cover(source_rgb, self.target_size)
        surface = _resize_mask_cover(specimen_roi, self.target_size)
        empty = np.zeros((len(FACTORS), surface.shape[0], surface.shape[1]), dtype=bool)
        return {
            "sample_id": sample.sample_id,
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
            "factor_masks": empty,
            "factor_scores": np.zeros(len(FACTORS), dtype=np.float64),
            "overall_mask": np.zeros_like(surface, dtype=bool),
            "surface_mask": np.ascontiguousarray(surface, dtype=bool),
            "verified_clean": True,
        }
