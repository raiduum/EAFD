from __future__ import annotations

import numpy as np


LINEAR_RGB_LUMINANCE = np.asarray(
    [0.2126, 0.7152, 0.0722], dtype=np.float32
)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float32)
    value = value / 255.0 if value.max(initial=0.0) > 1.0 else value
    return np.where(
        value <= 0.04045,
        value / 12.92,
        ((value + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * np.power(value, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def linear_luminance(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float32)
    if value.ndim < 1 or value.shape[-1] != 3:
        raise ValueError("linear RGB arrays must have a final dimension of three")
    return np.sum(value * LINEAR_RGB_LUMINANCE, axis=-1, dtype=np.float32)


def extract_relative_log_appearance(
    damaged_linear: np.ndarray,
    healthy_linear: np.ndarray,
    support: np.ndarray,
    *,
    epsilon: float,
    shadow_chroma_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode damage relative to its donor healthy surface.

    Absolute donor brightness, white balance, and saturation are intentionally
    discarded. The returned fields contain a log luminance ratio and a
    luminance-normalized log-chroma change only inside ``support``.
    """

    damaged = np.clip(np.asarray(damaged_linear, dtype=np.float32), 0.0, 1.0)
    healthy = np.clip(np.asarray(healthy_linear, dtype=np.float32), 0.0, 1.0)
    region = np.asarray(support, dtype=bool)
    if damaged.shape != healthy.shape or damaged.shape[-1] != 3:
        raise ValueError("damaged and healthy linear RGB arrays must match")
    if region.shape != damaged.shape[:-1]:
        raise ValueError("support must match the RGB spatial dimensions")
    eps = float(epsilon)
    shadow_floor = float(shadow_chroma_floor)
    if eps <= 0.0 or shadow_floor <= 0.0:
        raise ValueError("epsilon and shadow_chroma_floor must be positive")

    damaged_luminance = linear_luminance(damaged)
    healthy_luminance = linear_luminance(healthy)
    log_luminance_ratio = np.log(
        (damaged_luminance + eps) / (healthy_luminance + eps)
    )
    damaged_log_chroma = np.log(
        (damaged + eps) / (damaged_luminance[..., None] + eps)
    )
    healthy_log_chroma = np.log(
        (healthy + eps) / (healthy_luminance[..., None] + eps)
    )
    chroma_reliability = np.clip(
        np.minimum(damaged_luminance, healthy_luminance) / shadow_floor,
        0.0,
        1.0,
    )
    log_chroma_ratio = (
        damaged_log_chroma - healthy_log_chroma
    ) * chroma_reliability[..., None]

    log_luminance_ratio = np.where(region, log_luminance_ratio, 0.0)
    log_chroma_ratio = np.where(region[..., None], log_chroma_ratio, 0.0)
    if not (
        np.isfinite(log_luminance_ratio).all()
        and np.isfinite(log_chroma_ratio).all()
    ):
        raise ValueError("relative appearance encoding produced non-finite values")
    return (
        np.ascontiguousarray(log_luminance_ratio, dtype=np.float32),
        np.ascontiguousarray(log_chroma_ratio, dtype=np.float32),
    )


def _compress_chroma_to_gamut(
    normalized_chroma: np.ndarray,
    luminance: np.ndarray,
    *,
    epsilon: float,
) -> np.ndarray:
    """Reduce chroma toward neutral while preserving linear luminance."""

    chroma = np.asarray(normalized_chroma, dtype=np.float32)
    y = np.clip(np.asarray(luminance, dtype=np.float32), 0.0, 1.0)
    delta = chroma - 1.0
    positive = delta > 0.0
    available = (1.0 - y) / np.maximum(y, float(epsilon))
    limits = np.where(
        positive,
        available[..., None] / np.maximum(delta, float(epsilon)),
        1.0,
    )
    scale = np.clip(np.min(limits, axis=-1), 0.0, 1.0)
    compressed = 1.0 + scale[..., None] * delta
    return np.clip(y[..., None] * compressed, 0.0, 1.0).astype(np.float32)


def apply_relative_log_appearance(
    target_linear: np.ndarray,
    log_luminance_ratio: np.ndarray,
    log_chroma_ratio: np.ndarray,
    alpha: np.ndarray,
    *,
    residual_strength: float,
    epsilon: float,
    luminance_log_ratio_clip: tuple[float, float],
    chroma_log_ratio_clip: tuple[float, float],
    chroma_strength: float,
) -> np.ndarray:
    """Apply relative damage appearance on a target-owned color baseline.

    Pixels with zero alpha or zero relative effect are copied from ``target``
    exactly. This NumPy implementation is also the CPU reference for the Torch
    ROI compositor.
    """

    target = np.clip(np.asarray(target_linear, dtype=np.float32), 0.0, 1.0)
    luminance_ratio = np.asarray(log_luminance_ratio, dtype=np.float32)
    chroma_ratio = np.asarray(log_chroma_ratio, dtype=np.float32)
    blend = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if target.shape[-1] != 3:
        raise ValueError("target_linear must be a linear RGB array")
    if luminance_ratio.shape != target.shape[:-1]:
        raise ValueError("log_luminance_ratio must match target spatial dimensions")
    if chroma_ratio.shape != target.shape or blend.shape != target.shape[:-1]:
        raise ValueError("chroma ratio or alpha shape does not match target")

    effect = blend * max(0.0, float(residual_strength))
    target_luminance = linear_luminance(target)
    target_log_chroma = np.log(
        (target + float(epsilon))
        / (target_luminance[..., None] + float(epsilon))
    )
    luminance_effect = np.clip(
        luminance_ratio,
        float(luminance_log_ratio_clip[0]),
        float(luminance_log_ratio_clip[1]),
    ) * effect
    chroma_effect = np.clip(
        chroma_ratio,
        float(chroma_log_ratio_clip[0]),
        float(chroma_log_ratio_clip[1]),
    ) * (effect * float(chroma_strength))[..., None]

    output_luminance = np.clip(
        target_luminance * np.exp(luminance_effect), 0.0, 1.0
    )
    normalized_chroma = np.exp(target_log_chroma + chroma_effect)
    chroma_luminance = np.maximum(
        linear_luminance(normalized_chroma), float(epsilon)
    )
    normalized_chroma /= chroma_luminance[..., None]
    candidate = _compress_chroma_to_gamut(
        normalized_chroma, output_luminance, epsilon=float(epsilon)
    )
    active = (effect > 0.0) & (
        (np.abs(luminance_ratio) > 0.0)
        | np.any(np.abs(chroma_ratio) > 0.0, axis=-1)
    )
    result = np.where(active[..., None], candidate, target)
    return np.ascontiguousarray(np.clip(result, 0.0, 1.0), dtype=np.float32)
