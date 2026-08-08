from __future__ import annotations

import io
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .utils import sha256_bytes


def pack_semantic_bits(
    masks: Mapping[str, np.ndarray],
    bit_order: Sequence[str],
) -> np.ndarray:
    if len(bit_order) > 8:
        raise ValueError("A uint8 semantic-bit mask supports at most eight classes")
    shape: tuple[int, int] | None = None
    packed: np.ndarray | None = None
    for bit, name in enumerate(bit_order):
        if name not in masks:
            raise ValueError(f"Missing semantic mask: {name}")
        mask = np.asarray(masks[name])
        if mask.ndim != 2:
            raise ValueError(f"Mask {name} must be two-dimensional")
        if shape is None:
            shape = mask.shape
            packed = np.zeros(shape, dtype=np.uint8)
        elif mask.shape != shape:
            raise ValueError("All semantic masks must share one shape")
        assert packed is not None
        packed |= (mask > 0).astype(np.uint8) << bit
    if packed is None:
        raise ValueError("bit_order cannot be empty")
    return packed


def unpack_semantic_bits(
    packed: np.ndarray,
    bit_order: Sequence[str],
) -> dict[str, np.ndarray]:
    values = np.asarray(packed, dtype=np.uint8)
    if values.ndim != 2:
        raise ValueError("Packed semantic mask must be two-dimensional")
    return {
        name: ((values >> bit) & 1).astype(np.uint8)
        for bit, name in enumerate(bit_order)
    }


def encode_mask_png(mask: np.ndarray, *, binary: bool = False) -> bytes:
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("PNG mask must be two-dimensional")
    if binary:
        values = values.astype(np.uint8) * 255
    else:
        values = values.astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(values, mode="L").save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def decode_mask_png(payload: bytes, *, strict: bool = False) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as opened:
        if strict and (opened.format != "PNG" or opened.mode != "L"):
            raise ValueError(
                "Mask artifact must be a single-channel uint8 PNG in mode L"
            )
        mask = np.asarray(opened if strict else opened.convert("L"), dtype=np.uint8).copy()
    return mask


def semantic_mask_record(
    path: str,
    payload: bytes,
    packed: np.ndarray,
    bit_order: Sequence[str],
) -> dict[str, Any]:
    height, width = packed.shape
    counts = {
        name: int(np.count_nonzero((packed >> bit) & 1))
        for bit, name in enumerate(bit_order)
    }
    return {
        "path": path,
        "sha256": sha256_bytes(payload),
        "format": "png_uint8_semantic_bits",
        "coordinate_space": "final_output_pixels",
        "width": width,
        "height": height,
        "bit_mapping": {name: bit for bit, name in enumerate(bit_order)},
        "positive_pixel_count_by_type": counts,
    }


def binary_mask_record(
    path: str,
    payload: bytes,
    mask: np.ndarray,
) -> dict[str, Any]:
    values = np.asarray(mask) > 0
    height, width = values.shape
    return {
        "path": path,
        "sha256": sha256_bytes(payload),
        "format": "png_uint8_binary_0_255",
        "coordinate_space": "final_output_pixels",
        "width": width,
        "height": height,
        "positive_pixel_count": int(values.sum()),
    }
