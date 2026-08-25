from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from scipy import ndimage

from .assets import load_source_rgb
from .constants import FACTORS, OVERALL_MASK
from .mask_io import decode_binary_mask
from .records import RawSampleRecord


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


def _largest_component(binary: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(
        binary, structure=np.ones((3, 3), dtype=np.uint8)
    )
    if not count:
        return np.zeros_like(binary, dtype=bool)
    counts = np.bincount(labels.reshape(-1))
    counts[0] = 0
    return labels == int(np.argmax(counts))


def estimate_surface_mask(rgb: np.ndarray) -> np.ndarray:
    """Estimate the specimen support; fall back to a conservative center ellipse."""
    height, width = rgb.shape[:2]
    border = max(2, int(round(min(height, width) * 0.025)))
    border_pixels = np.concatenate(
        (
            rgb[:border].reshape(-1, 3),
            rgb[-border:].reshape(-1, 3),
            rgb[:, :border].reshape(-1, 3),
            rgb[:, -border:].reshape(-1, 3),
        ),
        axis=0,
    ).astype(np.float32)
    background = np.median(border_pixels, axis=0)
    distance = np.linalg.norm(rgb.astype(np.float32) - background, axis=2)
    threshold = max(14.0, float(np.percentile(distance, 58.0)))
    candidate = distance > threshold
    candidate = ndimage.binary_closing(
        candidate,
        structure=np.ones((7, 7), dtype=bool),
        iterations=2,
    )
    candidate = ndimage.binary_fill_holes(_largest_component(candidate))
    fraction = float(np.mean(candidate))
    if 0.28 <= fraction <= 0.94:
        return np.ascontiguousarray(candidate, dtype=bool)
    yy, xx = np.ogrid[:height, :width]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    rx, ry = width * 0.46, height * 0.46
    ellipse = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2 <= 1.0
    return np.ascontiguousarray(ellipse, dtype=bool)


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
        source_rgb = load_source_rgb(self.raw_root / sample.image_path)
        rgb = _resize_rgb_cover(source_rgb, self.target_size)
        factor_masks = []
        for factor in FACTORS:
            decoded = decode_binary_mask(
                self.raw_root / sample.masks[factor].path,
                expected_size=(sample.image_width, sample.image_height),
                config=self.index_config,
            ).binary
            factor_masks.append(_resize_mask_cover(decoded, self.target_size))
        overall = decode_binary_mask(
            self.raw_root / sample.masks[OVERALL_MASK].path,
            expected_size=(sample.image_width, sample.image_height),
            config=self.index_config,
        ).binary
        return {
            "sample_id": sample.sample_id,
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
            "factor_masks": np.ascontiguousarray(np.stack(factor_masks), dtype=bool),
            "overall_mask": np.ascontiguousarray(
                _resize_mask_cover(overall, self.target_size), dtype=bool
            ),
            "surface_mask": estimate_surface_mask(rgb),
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
            "overall_mask": np.stack([item["overall_mask"] for item in items]),
            "surface_mask": np.stack([item["surface_mask"] for item in items]),
            "verified_clean": np.asarray(
                [item["verified_clean"] for item in items], dtype=bool
            ),
        }

