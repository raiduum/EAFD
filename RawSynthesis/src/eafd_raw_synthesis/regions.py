from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class MaskRegion:
    bbox_xyxy: tuple[int, int, int, int]
    pixel_count: int
    span_pixels: float
    support_mask: np.ndarray


def grouped_regions(
    mask: np.ndarray,
    *,
    grouping_gap_pixels: int,
    minimum_pixels: int,
) -> list[MaskRegion]:
    """Find spatial clusters while retaining only original hard-mask pixels."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if not binary.any():
        return []
    support = binary
    if grouping_gap_pixels > 0:
        support = ndimage.binary_dilation(
            binary,
            structure=np.ones((3, 3), dtype=bool),
            iterations=int(grouping_gap_pixels),
        )
    labels, count = ndimage.label(
        support,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    regions: list[MaskRegion] = []
    for label_id in range(1, int(count) + 1):
        assigned = binary & (labels == label_id)
        ys, xs = np.nonzero(assigned)
        pixel_count = int(xs.size)
        if pixel_count < int(minimum_pixels):
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        region_support = np.ascontiguousarray(
            assigned[y0:y1, x0:x1],
            dtype=bool,
        )
        region_support.setflags(write=False)
        regions.append(
            MaskRegion(
                bbox_xyxy=(x0, y0, x1, y1),
                pixel_count=pixel_count,
                span_pixels=float(np.hypot(x1 - x0, y1 - y0)),
                support_mask=region_support,
            )
        )
    return sorted(regions, key=lambda item: (-item.pixel_count, item.bbox_xyxy))
