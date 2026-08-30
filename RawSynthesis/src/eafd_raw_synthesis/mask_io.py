from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .errors import InputContractError
from .records import MaskRecord
from .utils import sha256_file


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


def load_logical_mask(
    raw_root: str | Path,
    record: MaskRecord,
    *,
    expected_size: tuple[int, int],
    config: dict[str, Any],
) -> np.ndarray:
    """Load an emitted mask or materialize a manifest-proven omission as zero."""
    if record.is_emitted:
        if not record.path:
            raise InputContractError(
                f"EMITTED_MASK_WITHOUT_PATH: {record.factor}"
            )
        mask_path = Path(raw_root) / record.path
        if not mask_path.is_file():
            raise InputContractError(f"EMITTED_MASK_MISSING: {record.path}")
        if not record.sha256 or sha256_file(mask_path) != record.sha256:
            raise InputContractError(
                f"MASK_HASH_MISMATCH_AFTER_INDEX: {record.path}"
            )
        return decode_binary_mask(
            mask_path,
            expected_size=expected_size,
            config=config,
        ).binary
    if record.status != "omitted_below_0.25" or record.score >= 0.25:
        raise InputContractError(
            f"UNPROVEN_MASK_OMISSION: {record.factor} score={record.score} "
            f"status={record.status}"
        )
    return np.zeros((expected_size[1], expected_size[0]), dtype=bool)


def load_specimen_roi(
    path: str | Path,
    *,
    expected_size: tuple[int, int],
    expected_sha256: str | None = None,
) -> np.ndarray:
    source = Path(path)
    if not source.is_file():
        raise InputContractError(f"SPECIMEN_ROI_MISSING: {source}")
    if expected_sha256 is not None and sha256_file(source) != expected_sha256:
        raise InputContractError(
            f"SPECIMEN_ROI_HASH_MISMATCH_AFTER_INDEX: {source}"
        )
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("L")
            values = np.asarray(image, dtype=np.uint8)
    except Exception as exc:
        raise InputContractError(f"SPECIMEN_ROI_DECODE_FAILED: {source}: {exc}") from exc
    height, width = values.shape
    if (width, height) != expected_size:
        raise InputContractError(
            f"SPECIMEN_ROI_DIMENSION_MISMATCH: {source.name} is {width}x{height}, "
            f"expected {expected_size[0]}x{expected_size[1]}"
        )
    if not np.all((values == 0) | (values == 255)):
        raise InputContractError(
            f"NON_BINARY_SPECIMEN_ROI: {source.name} must contain only 0 and 255"
        )
    binary = values == 255
    if not binary.any():
        raise InputContractError(f"EMPTY_SPECIMEN_ROI: {source.name}")
    return np.ascontiguousarray(binary, dtype=bool)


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
