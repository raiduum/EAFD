from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .errors import InputContractError


@dataclass(frozen=True)
class DecodedMask:
    binary: np.ndarray
    width: int
    height: int
    mode: str
    ambiguous_pixel_count: int


def decode_binary_mask(
    path: str | Path,
    *,
    expected_size: tuple[int, int] | None,
    config: dict[str, Any],
) -> DecodedMask:
    source = Path(path)
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            mode = image.mode
            if config["require_rgb_masks"] and mode != "RGB":
                raise InputContractError(
                    f"NON_RGB_MASK: {source.name} has mode {mode}, expected RGB"
                )
            if "A" in mode:
                alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
                if np.any(alpha != 255):
                    raise InputContractError(
                        f"ALPHA_NOT_OPAQUE: {source.name} contains transparency"
                    )
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except InputContractError:
        raise
    except Exception as exc:
        raise InputContractError(f"DECODE_FAILED: {source}: {exc}") from exc

    height, width = rgb.shape[:2]
    if expected_size is not None and (width, height) != expected_size:
        raise InputContractError(
            f"DIMENSION_MISMATCH: {source.name} is {width}x{height}, "
            f"expected {expected_size[0]}x{expected_size[1]}"
        )
    if config["strict_binary"]:
        black = np.all(rgb == 0, axis=2)
        white = np.all(rgb == 255, axis=2)
    else:
        black = np.all(rgb <= int(config["black_max"]), axis=2)
        white = np.all(rgb >= int(config["white_min"]), axis=2)
    ambiguous = ~(black | white)
    ambiguous_count = int(np.count_nonzero(ambiguous))
    allowed = int(float(config["max_ambiguous_fraction"]) * height * width)
    if ambiguous_count > allowed:
        raise InputContractError(
            f"NON_BINARY_MASK: {source.name} contains {ambiguous_count} "
            "non-black/non-white pixels"
        )
    if ambiguous_count:
        gray = rgb.mean(axis=2)
        black = black | (ambiguous & (gray < 128.0))
    return DecodedMask(
        binary=np.ascontiguousarray(black, dtype=bool),
        width=width,
        height=height,
        mode=mode,
        ambiguous_pixel_count=ambiguous_count,
    )


def save_binary_mask(
    path: str | Path,
    mask: np.ndarray,
    *,
    polarity: str = "black_foreground",
) -> None:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("binary mask output must be two-dimensional")
    if polarity == "black_foreground":
        values = np.where(binary, 0, 255).astype(np.uint8)
    elif polarity == "white_foreground":
        values = np.where(binary, 255, 0).astype(np.uint8)
    else:
        raise ValueError(f"unsupported polarity: {polarity}")
    rgb = np.repeat(values[:, :, None], 3, axis=2)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(destination, format="PNG")

