from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.constants import FACTORS, OVERALL_MASK


def write_rgb(path: Path, width: int = 96, height: int = 96) -> None:
    yy, xx = np.mgrid[:height, :width]
    base = 150 + ((xx + yy) % 21)
    rgb = np.stack((base, base, base), axis=2).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def write_mask(path: Path, binary: np.ndarray) -> None:
    values = np.where(binary, 0, 255).astype(np.uint8)
    Image.fromarray(np.repeat(values[:, :, None], 3, axis=2), mode="RGB").save(path)


def write_complete_sample(
    root: Path,
    sample_id: str,
    *,
    copy_index: int | None = None,
    factor_masks: dict[str, np.ndarray] | None = None,
    confirmed: bool = False,
    width: int = 96,
    height: int = 96,
) -> None:
    suffix = "" if copy_index is None else f"({copy_index})"
    write_rgb(root / f"{sample_id}{suffix}.png", width=width, height=height)
    empty = np.zeros((height, width), dtype=bool)
    supplied = factor_masks or {}
    for factor in FACTORS:
        write_mask(
            root / f"{sample_id}_{factor}_Medium.png",
            supplied.get(factor, empty),
        )
    overall = np.logical_or.reduce(
        [supplied.get(factor, empty) for factor in FACTORS]
    )
    confirmation = "Confirmed" if confirmed else "Not_Confirmed"
    write_mask(
        root / f"{sample_id}_{OVERALL_MASK}_Medium_{confirmation}.png",
        overall,
    )

