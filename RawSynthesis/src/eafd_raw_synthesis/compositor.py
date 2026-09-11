from __future__ import annotations

import hashlib
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from scipy import ndimage

from .assets import (
    SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
    SURFACE_ATLAS_NATIVE_C_APPEARANCE_SUPPORT_TOLERANCE_PIXELS,
    SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID,
    SURFACE_ATLAS_NATIVE_C_MAXIMUM_SUPPORT_CLIP_FRACTION,
    SURFACE_ATLAS_NATIVE_C_RESIZE_COVERAGE_THRESHOLD,
    SURFACE_ATLAS_NATIVE_C_ROTATION_COVERAGE_THRESHOLD,
    _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction,
    _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction,
    native_atlas_appearance_attestation,
)
from .constants import FACTORS
from .evidence import evaluate_connected_microcrack
from .errors import BackendUnavailableError, InputContractError
from .recipe import SampleRecipe, derive_seed
from .records import AssetRecord
from .surface_geometry import (
    binary_surface_primitive_metrics,
    binary_surface_shape_metrics,
)
from .utils import sha256_file, stable_digest


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailableError(
            "PyTorch is required for synthesis; install the matching CUDA build"
        ) from exc
    return torch


def resolve_device(config: dict[str, Any]) -> Any:
    torch = _torch()
    requested = str(config["synthesis"]["device"])
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if bool(config["synthesis"]["require_cuda"]):
            raise BackendUnavailableError(
                "CUDA was required but torch.cuda.is_available() is false"
            )
        requested = "cpu"
    return torch.device(requested)


def _gated_c_contributor_score(
    visible_mask: np.ndarray,
    source_score: float,
    *,
    policy: dict[str, Any],
    reference_shape: tuple[int, int],
) -> float:
    geometry = evaluate_connected_microcrack(
        visible_mask,
        policy,
        reference_shape=reference_shape,
    )
    return float(source_score) if geometry["passed"] else 0.0


def _srgb_to_linear_torch(value: Any) -> Any:
    torch = _torch()
    return torch.where(
        value <= 0.04045,
        value / 12.92,
        torch.pow((value + 0.055) / 1.055, 2.4),
    )


def _linear_to_srgb_torch(value: Any) -> Any:
    torch = _torch()
    value = value.clamp(0.0, 1.0)
    return torch.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * torch.pow(value, 1.0 / 2.4) - 0.055,
    )


def _recipient_surface_inner_feather(
    surface_mask: np.ndarray,
    *,
    width_pixels: float,
) -> np.ndarray:
    """Return a cosine ramp inside the sealed recipient specimen boundary.

    The sealed ROI is the score denominator, but it can conservatively sit a
    few pixels inside a visibly irregular physical specimen edge.  A hard
    appearance clip at that smooth ROI can therefore draw an artificial
    horizontal or vertical seam on the concrete.  This weight keeps the label
    and denominator unchanged while bringing only the RGB residual smoothly
    to zero before it reaches the sealed boundary.
    """

    surface = np.asarray(surface_mask, dtype=bool)
    if surface.ndim != 2:
        raise ValueError("recipient surface mask must be two-dimensional")
    if not np.isfinite(width_pixels) or width_pixels <= 0.0:
        raise ValueError("recipient surface feather width must be positive")
    if not surface.any():
        return np.zeros(surface.shape, dtype=np.float32)
    # A full-frame ROI has no visible in-frame specimen/background boundary.
    # Leaving it at one also keeps small synthetic unit fixtures well-defined.
    if surface.all():
        return np.ones(surface.shape, dtype=np.float32)
    # OpenCV's precise Euclidean transform is numerically equivalent to the
    # SciPy EDT here but avoids about 1 hour of repeated CPU work in a 100k,
    # 1024 px run. The uint8 input is strictly binary by construction.
    distance = cv2.distanceTransform(
        surface.astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    phase = np.clip((distance - 0.5) / float(width_pixels), 0.0, 1.0)
    weight = 0.5 - 0.5 * np.cos(np.pi * phase)
    weight[~surface] = 0.0
    return np.ascontiguousarray(weight, dtype=np.float32)


_CIE_EPSILON = 216.0 / 24389.0
_CIE_KAPPA = 24389.0 / 27.0
RETAINED_EAFD_APPEARANCE_CLIP_POLICY_ID = (
    "clip_injected_appearance_outside_retained_eafd_v1"
)
# OpenCV contour primitives can vary by a few ulps between macOS and Linux
# builds.  The attestation remains strict enough to detect material mutation,
# while allowing a prepared bank to be moved across the supported platforms.
_SHAPE_ATTESTATION_RELATIVE_TOLERANCE = 1e-6
_SHAPE_ATTESTATION_ABSOLUTE_TOLERANCE = 1e-6
_LOSSLESS_ROTATION_GUARD_PIXELS = 1
_SEMANTIC_COVERAGE_THRESHOLD = 0.10
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _lossless_rotation_canvas_size(
    nominal_size: int,
    *,
    guard_pixels: int = _LOSSLESS_ROTATION_GUARD_PIXELS,
) -> int:
    """Return a centered square that contains every rotation of a nominal ROI.

    Matching the nominal canvas parity is important: it keeps the nominal and
    padded pixel centers coincident.  Consequently, the unrotated nominal ROI
    maps to exactly the same global pixels as it did before padding.
    """

    size = int(nominal_size)
    guard = int(guard_pixels)
    if size <= 0:
        raise ValueError("nominal_size must be positive")
    if guard < 0:
        raise ValueError("guard_pixels must be nonnegative")
    padded = int(math.ceil(math.hypot(size, size))) + 2 * guard
    if padded % 2 != size % 2:
        padded += 1
    return padded


def _nearest_resized_interval(
    low: int,
    high: int,
    *,
    source_size: int,
    target_size: int,
) -> tuple[int, int]:
    """Map one half-open source interval through Torch nearest resize.

    ``torch.nn.functional.interpolate(..., mode="nearest")`` selects source
    index ``floor(output_index * source_size / target_size)``. Integer ceiling
    division therefore places the native C content in the same destination
    frame as the normalized atlas, without rasterizing C onto that 512 px
    frame first.
    """

    if not 0 <= low < high <= source_size:
        raise ValueError("source interval is outside the normalized canvas")
    start = (low * target_size + source_size - 1) // source_size
    stop = (high * target_size + source_size - 1) // source_size
    start = min(max(int(start), 0), target_size)
    stop = min(max(int(stop), start + 1), target_size)
    return start, stop


def _centered_canvas_axis_placement(
    center_fraction: float,
    output_extent: int,
    canvas_size: int,
) -> tuple[int, float, float]:
    """Resolve an integer paste origin and its true geometric center.

    An even canvas has a half-integer pixel center. Resolving its integer
    origin directly avoids the one-pixel shift that can occur when the
    requested center is rounded before subtracting ``canvas_size // 2``.
    """

    fraction = float(center_fraction)
    extent = int(output_extent)
    size = int(canvas_size)
    if not np.isfinite(fraction):
        raise ValueError("center_fraction must be finite")
    if extent <= 0:
        raise ValueError("output_extent must be positive")
    if size <= 0:
        raise ValueError("canvas_size must be positive")
    requested_center = fraction * float(extent - 1)
    half_extent = 0.5 * float(size - 1)
    origin = int(round(requested_center - half_extent))
    realized_center = float(origin) + half_extent
    return origin, realized_center, requested_center


def _linear_luminance_to_lstar_torch(value: Any) -> Any:
    """Convert normalized linear luminance Y to CIE L* with Yn=1."""

    torch = _torch()
    luminance = value.clamp(0.0, 1.0)
    return torch.where(
        luminance <= _CIE_EPSILON,
        luminance * _CIE_KAPPA,
        116.0 * torch.pow(luminance, 1.0 / 3.0) - 16.0,
    )


def _lstar_to_linear_luminance_torch(value: Any) -> Any:
    """Convert CIE L* with Yn=1 to normalized linear luminance Y."""

    torch = _torch()
    lstar = value.clamp(0.0, 100.0)
    return torch.where(
        lstar <= 8.0,
        lstar / _CIE_KAPPA,
        torch.pow((lstar + 16.0) / 116.0, 3.0),
    ).clamp(0.0, 1.0)


def _linear_rgb_to_lab_torch(value: Any) -> Any:
    """Convert D65 linear RGB to CIE Lab without an sRGB transfer pass."""

    torch = _torch()
    if value.ndim < 3 or int(value.shape[-3]) != 3:
        raise ValueError("linear RGB input must have a three-channel axis")
    red, green, blue = value.clamp(0.0, 1.0).unbind(dim=-3)
    x = (
        0.4124564 * red
        + 0.3575761 * green
        + 0.1804375 * blue
    ) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (
        0.0193339 * red
        + 0.1191920 * green
        + 0.9503041 * blue
    ) / 1.08883

    def pivot(component: Any) -> Any:
        return torch.where(
            component > _CIE_EPSILON,
            torch.pow(component.clamp_min(0.0), 1.0 / 3.0),
            (_CIE_KAPPA * component + 16.0) / 116.0,
        )

    fx = pivot(x)
    fy = pivot(y)
    fz = pivot(z)
    return torch.stack(
        (
            116.0 * fy - 16.0,
            500.0 * (fx - fy),
            200.0 * (fy - fz),
        ),
        dim=-3,
    )


def _count_meets_fraction_floor(
    supported_count: int,
    total_count: int,
    minimum_fraction: float,
) -> bool:
    """Compare an integer support ratio without float boundary ambiguity."""

    if total_count <= 0:
        return False
    floor = Fraction(str(float(minimum_fraction)))
    return supported_count * floor.denominator >= total_count * floor.numerator


class AssetTensorStore:
    def __init__(
        self,
        asset_root: str | Path,
        assets: Iterable[AssetRecord],
        *,
        cache_items: int,
        asset_roots_by_id: dict[str, str | Path] | None = None,
        native_appearance_cache_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.root = Path(asset_root).resolve()
        records = tuple(assets)
        self.assets = {asset.asset_id: asset for asset in records}
        if len(self.assets) != len(records):
            raise InputContractError("DUPLICATE_ASSET_ID")
        supplied_roots = asset_roots_by_id or {}
        unknown_roots = set(supplied_roots).difference(self.assets)
        if unknown_roots:
            raise InputContractError("ASSET_ROOT_WITHOUT_RECORD")
        self.roots = {
            record.asset_id: Path(
                supplied_roots.get(record.asset_id, self.root)
            ).resolve()
            for record in records
        }
        self.paths: dict[str, Path] = {}
        self.physical_keys: dict[str, tuple[str, str]] = {}
        for record in records:
            record_root = self.roots[record.asset_id]
            resolved = (record_root / record.path).resolve()
            if Path(record.path).is_absolute() or not resolved.is_relative_to(
                record_root
            ):
                raise InputContractError(f"UNSAFE_ASSET_PATH: {record.path}")
            asset_sha256 = str(record.sha256 or "")
            if (
                len(asset_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in asset_sha256
                )
            ):
                raise InputContractError(f"INVALID_ASSET_SHA256: {record.asset_id}")
            if record.source_image_sha256 is not None and (
                len(record.source_image_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in record.source_image_sha256
                )
            ):
                raise InputContractError(
                    f"INVALID_ASSET_SOURCE_IMAGE_SHA256: {record.asset_id}"
                )
            if (
                record.primary_factor not in FACTORS
                or record.primary_factor not in record.semantic_factors
                or not set(record.semantic_factors).issubset(FACTORS)
            ):
                raise InputContractError(
                    f"INVALID_ASSET_FACTOR_CONTRACT: {record.asset_id}"
                )
            native_c_digest = str(record.native_c_geometry_sha256 or "")
            if len(native_c_digest) != 64 or any(
                character not in "0123456789abcdef"
                for character in native_c_digest
            ):
                raise InputContractError(
                    f"INVALID_ASSET_NATIVE_C_SHA256: {record.asset_id}"
                )
            if record.asset_kind == "surface_atlas":
                x0, y0, x1, y1 = record.source_bbox_xyxy
                expected_native_shape = (y1 - y0, x1 - x0)
                if (
                    record.native_c_geometry_policy_id
                    != SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID
                    or tuple(record.native_c_geometry_shape_hw)
                    != expected_native_shape
                    or expected_native_shape[0] <= 0
                    or expected_native_shape[1] <= 0
                    or int(record.native_c_geometry_pixel_count)
                    != int(record.semantic_pixel_counts.get("C", 0))
                    or (
                        int(record.native_c_geometry_pixel_count) > 0
                    )
                    != ("C" in record.semantic_factors)
                ):
                    raise InputContractError(
                        "INVALID_ASSET_NATIVE_C_CONTRACT: "
                        f"{record.asset_id}"
                    )
            elif (
                record.native_c_geometry_policy_id != "not_applicable"
                or tuple(record.native_c_geometry_shape_hw) != (0, 0)
                or int(record.native_c_geometry_pixel_count) != 0
                or native_c_digest != _EMPTY_SHA256
            ):
                raise InputContractError(
                    "INVALID_NON_ATLAS_NATIVE_C_CONTRACT: "
                    f"{record.asset_id}"
                )
            appearance_hash_fields = (
                "native_relative_log_luminance_sha256",
                "native_relative_log_chroma_sha256",
                "native_appearance_support_sha256",
                "native_appearance_sha256",
            )
            if any(
                not isinstance(digest := getattr(record, field), str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for field in appearance_hash_fields
            ):
                raise InputContractError(
                    f"INVALID_ASSET_NATIVE_APPEARANCE_SHA256: {record.asset_id}"
                )
            if record.asset_kind == "surface_atlas":
                if (
                    record.native_appearance_policy_id
                    != SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID
                    or tuple(record.native_appearance_shape_hw) != expected_native_shape
                    or not 0 < record.native_appearance_support_pixel_count
                    <= expected_native_shape[0] * expected_native_shape[1]
                ):
                    raise InputContractError(
                        "INVALID_ASSET_NATIVE_APPEARANCE_CONTRACT: "
                        f"{record.asset_id}; rebuild donors with prepare-donors"
                    )
            elif (
                record.native_appearance_policy_id != "not_applicable"
                or tuple(record.native_appearance_shape_hw) != (0, 0)
                or record.native_appearance_support_pixel_count != 0
                or any(getattr(record, field) != _EMPTY_SHA256 for field in appearance_hash_fields)
            ):
                raise InputContractError(
                    f"INVALID_NON_ATLAS_NATIVE_APPEARANCE_CONTRACT: {record.asset_id}"
                )
            self.paths[record.asset_id] = resolved
            # Surface-atlas F/G/D aliases intentionally point at the same NPZ.
            # The resolved path prevents spelling differences from producing
            # duplicate cache entries, while the digest keeps different
            # immutable file revisions distinct.
            self.physical_keys[record.asset_id] = (
                str(resolved),
                asset_sha256,
            )
        self.cache_items = max(1, int(cache_items))
        self.cache: OrderedDict[
            tuple[str, str],
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ],
        ] = OrderedDict()
        self.native_c_geometry_cache: dict[
            tuple[str, str], tuple[np.ndarray, tuple[int, int, int, int]]
        ] = {}
        # Native appearance is substantially larger than a 512 px preview.
        # Keep float16 CPU arrays, share aliases, and apply a byte budget as
        # well as the existing physical-item LRU. A single oversized source
        # is allowed so a valid image can still be processed without thrash.
        self.native_appearance_cache_bytes = max(1, int(native_appearance_cache_bytes))
        self.native_appearance_cache: dict[
            tuple[str, str],
            tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]],
        ] = {}
        self.validated_asset_ids: set[str] = set()

    def _load(
        self,
        asset_id: str,
        *,
        physical_value: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        record = self.assets[asset_id]
        native_appearance_raw = None
        if physical_value is None:
            asset_path = self.paths[asset_id]
            if not asset_path.is_file():
                raise InputContractError(f"ASSET_FILE_MISSING: {record.path}")
            if sha256_file(asset_path) != record.sha256:
                raise InputContractError(f"ASSET_HASH_MISMATCH: {record.path}")
            with np.load(asset_path, allow_pickle=False) as payload:
                required = {
                    "relative_log_luminance",
                    "relative_log_chroma",
                    "soft_alpha",
                    "semantic_masks",
                }
                missing = required.difference(payload.files)
                if missing:
                    raise InputContractError(
                        "factor asset bank predates relative color harmonization; "
                        "rebuild it with build-assets (missing: "
                        + ", ".join(sorted(missing))
                        + ")"
                    )
                luminance = np.asarray(
                    payload["relative_log_luminance"], dtype=np.float32
                )
                chroma = np.asarray(
                    payload["relative_log_chroma"], dtype=np.float32
                )
                alpha = np.asarray(payload["soft_alpha"], dtype=np.float32)
                semantic_raw = np.asarray(payload["semantic_masks"])
                semantic = np.asarray(semantic_raw, dtype=np.uint8)
                if record.asset_kind == "surface_atlas":
                    surface_required = {
                        "specimen_roi",
                        "content_box_xyxy",
                        "native_c_geometry_mask",
                    }
                    surface_missing = surface_required.difference(payload.files)
                    if surface_missing:
                        raise InputContractError(
                            "ASSET_SURFACE_ATLAS_V12_PAYLOAD_MISSING: "
                            f"{record.path}/"
                            + ",".join(sorted(surface_missing))
                        )
                    appearance_fields = (
                        "native_relative_log_luminance",
                        "native_relative_log_chroma",
                        "native_appearance_support",
                    )
                    appearance_missing = set(appearance_fields).difference(payload.files)
                    if appearance_missing:
                        raise InputContractError(
                            "ASSET_SURFACE_ATLAS_V12_PAYLOAD_MISSING: "
                            f"{record.path}/" + ",".join(sorted(appearance_missing))
                            + "; rebuild donors with prepare-donors"
                        )
                    native_appearance_raw = tuple(
                        np.asarray(payload[field]) for field in appearance_fields
                    )
                    specimen_domain_raw = np.asarray(payload["specimen_roi"])
                    content_box_raw = np.asarray(payload["content_box_xyxy"])
                    # C-empty atlases still carry an attested zero plane in
                    # the immutable v11 payload, but materializing a native
                    # specimen-sized zero array for every F/G/D-only donor
                    # would add gigabytes to the CPU cache.  The NPZ file hash
                    # and record metadata attest that plane; only C-bearing
                    # atlases need its raster at generation time.
                    native_c_raw = (
                        np.asarray(payload["native_c_geometry_mask"])
                        if "C" in record.semantic_factors
                        else None
                    )
                else:
                    specimen_domain_raw = None
                    content_box_raw = None
                    native_c_raw = None
        else:
            # The physical NPZ was already read and hash-verified through a
            # sibling alias.  Reconstruct its persisted layouts so every alias
            # still runs the complete record-specific metadata validation.
            luminance = np.asarray(physical_value[0][0], dtype=np.float32)
            chroma = np.asarray(
                physical_value[1].transpose(1, 2, 0), dtype=np.float32
            )
            alpha = np.asarray(physical_value[2][0], dtype=np.float32)
            semantic_raw = np.asarray(physical_value[3])
            semantic = np.asarray(semantic_raw, dtype=np.uint8)
            # Physical cache entries store the validated normalized source
            # specimen domain. The configured safe erosion is applied later,
            # immediately before the exact placement transform.
            specimen_domain_raw = None
            specimen_domain = np.asarray(
                physical_value[4][0], dtype=np.uint8
            )
            native_c_cached = self.native_c_geometry_cache.get(
                self.physical_keys[asset_id]
            )
            if record.asset_kind == "surface_atlas":
                appearance_cached = self.native_appearance_cache.get(
                    self.physical_keys[asset_id]
                )
                if appearance_cached is None:  # pragma: no cover - cache invariant
                    raise InputContractError(
                        f"ASSET_NATIVE_APPEARANCE_CACHE_MISSING: {record.asset_id}"
                    )
                native_appearance_raw = appearance_cached[:3]
            if (
                record.asset_kind == "surface_atlas"
                and "C" in record.semantic_factors
            ):
                if native_c_cached is None:  # pragma: no cover - cache invariant
                    raise InputContractError(
                        "ASSET_NATIVE_C_CACHE_MISSING: "
                        f"{record.asset_id}"
                    )
                native_c_raw = np.asarray(native_c_cached[0], dtype=np.uint8)
                content_box_raw = np.asarray(
                    native_c_cached[1], dtype=np.int32
                )
            else:
                native_c_raw = None
                if record.asset_kind == "surface_atlas":
                    if native_c_cached is None:  # pragma: no cover - cache invariant
                        raise InputContractError(
                            "ASSET_SURFACE_ATLAS_FRAME_CACHE_MISSING: "
                            f"{record.asset_id}"
                        )
                    content_box_raw = np.asarray(
                        native_c_cached[1], dtype=np.int32
                    )
                else:
                    content_box_raw = None
        size = int(record.normalized_size)
        expected_shapes = {
            "relative_log_luminance": ((size, size), luminance.shape),
            "relative_log_chroma": ((size, size, 3), chroma.shape),
            "soft_alpha": ((size, size), alpha.shape),
            "semantic_masks": ((len(FACTORS), size, size), semantic.shape),
        }
        for name, (expected, actual) in expected_shapes.items():
            if actual != expected:
                raise InputContractError(
                    f"ASSET_SHAPE_MISMATCH: {record.path}/{name}: "
                    f"{actual} != {expected}"
                )
        if physical_value is None:
            if record.asset_kind == "surface_atlas":
                if specimen_domain_raw is None:  # pragma: no cover
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_SPECIMEN_ROI_MISSING: "
                        f"{record.path}"
                    )
                if specimen_domain_raw.shape != (size, size):
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_SPECIMEN_ROI_SHAPE_MISMATCH: "
                        f"{record.path}/{specimen_domain_raw.shape} != "
                        f"{(size, size)}"
                    )
                if not np.all(
                    (specimen_domain_raw == 0) | (specimen_domain_raw == 1)
                ):
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_SPECIMEN_ROI_NONBINARY: "
                        f"{record.path}"
                    )
                specimen_domain = np.asarray(
                    specimen_domain_raw, dtype=bool
                ).astype(np.uint8)
            else:
                specimen_domain = np.zeros(
                    (size, size), dtype=np.uint8
                )
        if specimen_domain.shape != (size, size):
            raise InputContractError(
                "ASSET_SURFACE_ATLAS_SPECIMEN_DOMAIN_SHAPE_MISMATCH: "
                f"{record.path}/{specimen_domain.shape} != {(size, size)}"
            )
        if not np.all(
            (specimen_domain == 0) | (specimen_domain == 1)
        ):
            raise InputContractError(
                f"ASSET_SURFACE_ATLAS_SPECIMEN_DOMAIN_NONBINARY: {record.path}"
            )
        if record.asset_kind == "surface_atlas" and not np.any(
            specimen_domain
        ):
            raise InputContractError(
                f"ASSET_SURFACE_ATLAS_SPECIMEN_DOMAIN_EMPTY: {record.path}"
            )
        native_c_geometry: np.ndarray | None = None
        native_c_content_box: tuple[int, int, int, int] | None = None
        if record.asset_kind == "surface_atlas":
            if content_box_raw is None:  # pragma: no cover
                raise InputContractError(
                    f"ASSET_SURFACE_ATLAS_CONTENT_BOX_MISSING: {record.path}"
                )
            if (
                content_box_raw.shape != (4,)
                or not np.issubdtype(content_box_raw.dtype, np.integer)
            ):
                raise InputContractError(
                    "ASSET_SURFACE_ATLAS_CONTENT_BOX_INVALID: "
                    f"{record.path}"
                )
            parsed_content_box = tuple(
                int(value) for value in content_box_raw.tolist()
            )
            cx0, cy0, cx1, cy1 = parsed_content_box
            if not (
                0 <= cx0 < cx1 <= size
                and 0 <= cy0 < cy1 <= size
            ):
                raise InputContractError(
                    "ASSET_SURFACE_ATLAS_CONTENT_BOX_OUT_OF_BOUNDS: "
                    f"{record.path}"
                )
            expected_native_shape = tuple(record.native_c_geometry_shape_hw)
            native_height, native_width = expected_native_shape
            inner = max(8, size - 8)
            native_scale = min(
                inner / float(max(native_width, 1)),
                inner / float(max(native_height, 1)),
            )
            content_width = max(
                1,
                min(size, int(round(native_width * native_scale))),
            )
            content_height = max(
                1,
                min(size, int(round(native_height * native_scale))),
            )
            expected_content_box = (
                (size - content_width) // 2,
                (size - content_height) // 2,
                (size - content_width) // 2 + content_width,
                (size - content_height) // 2 + content_height,
            )
            if parsed_content_box != expected_content_box:
                raise InputContractError(
                    "ASSET_SURFACE_ATLAS_NATIVE_C_FRAME_MISMATCH: "
                    f"{record.path}"
                )
            native_c_content_box = parsed_content_box
            if native_appearance_raw is None:  # pragma: no cover - required payload
                raise InputContractError(
                    f"ASSET_NATIVE_APPEARANCE_MISSING: {record.path}"
                )
            measured_appearance = native_atlas_appearance_attestation(
                *native_appearance_raw
            )
            for field, measured in measured_appearance.items():
                if getattr(record, field) != measured:
                    raise InputContractError(
                        "ASSET_NATIVE_APPEARANCE_ATTESTATION_MISMATCH: "
                        f"{record.path}/{field}"
                    )
            if "C" in record.semantic_factors:
                if native_c_raw is None:  # pragma: no cover
                    raise InputContractError(
                        f"ASSET_SURFACE_ATLAS_NATIVE_C_MISSING: {record.path}"
                    )
                if native_c_raw.shape != expected_native_shape:
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_NATIVE_C_SHAPE_MISMATCH: "
                        f"{record.path}/{native_c_raw.shape} != "
                        f"{expected_native_shape}"
                    )
                if not np.all((native_c_raw == 0) | (native_c_raw == 1)):
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_NATIVE_C_NONBINARY: "
                        f"{record.path}"
                    )
                native_c_geometry = np.ascontiguousarray(
                    native_c_raw,
                    dtype=np.uint8,
                )
                actual_native_count = int(np.count_nonzero(native_c_geometry))
                if actual_native_count != int(
                    record.native_c_geometry_pixel_count
                ):
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_NATIVE_C_COUNT_MISMATCH: "
                        f"{record.path}"
                    )
                actual_native_sha256 = hashlib.sha256(
                    native_c_geometry.tobytes()
                ).hexdigest()
                if actual_native_sha256 != record.native_c_geometry_sha256:
                    raise InputContractError(
                        "ASSET_SURFACE_ATLAS_NATIVE_C_HASH_MISMATCH: "
                        f"{record.path}"
                    )
                if np.any(native_c_geometry.astype(bool) & ~native_appearance_raw[2].astype(bool)):
                    raise InputContractError(
                        f"ASSET_NATIVE_C_OUTSIDE_NATIVE_APPEARANCE_SUPPORT: {record.path}"
                    )
        if not (
            np.isfinite(luminance).all()
            and np.isfinite(chroma).all()
            and np.isfinite(alpha).all()
        ):
            raise InputContractError(f"ASSET_NONFINITE_VALUES: {record.path}")
        if not np.all((semantic_raw == 0) | (semantic_raw == 1)):
            raise InputContractError(f"ASSET_NONBINARY_SEMANTIC_MASK: {record.path}")
        normalized_counts = {
            factor: int(np.count_nonzero(semantic[index]))
            for index, factor in enumerate(FACTORS)
            if semantic[index].any()
        }
        if normalized_counts != record.normalized_semantic_pixel_counts:
            raise InputContractError(
                f"ASSET_NORMALIZED_SEMANTIC_COUNT_MISMATCH: {record.path}"
            )
        union = np.any(semantic > 0, axis=0)
        if int(np.count_nonzero(union)) != int(
            record.normalized_semantic_union_pixel_count
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_UNION_COUNT_MISMATCH: {record.path}"
            )
        if record.asset_kind == "surface_atlas" and np.any(
            union & ~np.asarray(specimen_domain, dtype=bool)
        ):
            raise InputContractError(
                "ASSET_SURFACE_ATLAS_SEMANTIC_OUTSIDE_SPECIMEN_DOMAIN: "
                f"{record.path}"
            )
        if np.any(np.asarray(alpha[~union], dtype=np.float32) != 0.0):
            raise InputContractError(
                f"ASSET_ALPHA_OUTSIDE_SEMANTIC_UNION: {record.path}"
            )
        if np.any(np.asarray(luminance[~union], dtype=np.float32) != 0.0) or np.any(
            np.asarray(chroma[~union], dtype=np.float32) != 0.0
        ):
            raise InputContractError(
                f"ASSET_APPEARANCE_OUTSIDE_SEMANTIC_UNION: {record.path}"
            )
        boundary_run_metadata = (
            record.normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction
        )
        try:
            union_boundary_run = float(boundary_run_metadata)
        except (TypeError, ValueError):
            union_boundary_run = float("nan")
        if (
            isinstance(boundary_run_metadata, bool)
            or not math.isfinite(union_boundary_run)
            or not 0.0 <= union_boundary_run <= 1.0
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_UNION_BOUNDARY_RUN_INVALID: {record.path}"
            )
        actual_union_boundary_run = (
            _normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction(
                union
            )
        )
        if not math.isclose(
            union_boundary_run,
            actual_union_boundary_run,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_UNION_BOUNDARY_RUN_MISMATCH: {record.path}"
            )
        straight_boundary_metadata = (
            record.normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction
        )
        try:
            straight_boundary = float(straight_boundary_metadata)
        except (TypeError, ValueError):
            straight_boundary = float("nan")
        if (
            isinstance(straight_boundary_metadata, bool)
            or not math.isfinite(straight_boundary)
            or not 0.0 <= straight_boundary <= math.sqrt(2.0)
        ):
            raise InputContractError(
                "ASSET_NORMALIZED_UNION_STRAIGHT_BOUNDARY_INVALID: "
                f"{record.path}"
            )
        actual_straight_boundary = (
            _normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction(
                union
            )
        )
        if not math.isclose(
            straight_boundary,
            actual_straight_boundary,
            rel_tol=_SHAPE_ATTESTATION_RELATIVE_TOLERANCE,
            abs_tol=_SHAPE_ATTESTATION_ABSOLUTE_TOLERANCE,
        ):
            raise InputContractError(
                "ASSET_NORMALIZED_UNION_STRAIGHT_BOUNDARY_MISMATCH: "
                f"{record.path}"
            )
        union_shape = binary_surface_shape_metrics(union)
        for label, metadata, measured in (
            (
                "COMPACTNESS",
                record.normalized_semantic_union_compactness,
                union_shape["largest_component_compactness"],
            ),
            (
                "FERET_OVER_MEAN_INTERIOR_THICKNESS",
                record.normalized_semantic_union_feret_over_mean_interior_thickness,
                union_shape[
                    "largest_component_feret_over_mean_interior_thickness"
                ],
            ),
        ):
            try:
                numeric_metadata = float(metadata)
            except (TypeError, ValueError):
                numeric_metadata = float("nan")
            if (
                isinstance(metadata, bool)
                or not math.isfinite(numeric_metadata)
                or numeric_metadata <= 0.0
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_INVALID: {record.path}"
                )
            if not math.isclose(
                numeric_metadata,
                float(measured),
                rel_tol=_SHAPE_ATTESTATION_RELATIVE_TOLERANCE,
                abs_tol=_SHAPE_ATTESTATION_ABSOLUTE_TOLERANCE,
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_MISMATCH: {record.path}"
                )
        union_primitives = binary_surface_primitive_metrics(union)
        for label, metadata, measured in (
            (
                "ROBUST_STRAIGHT_BOUNDARY_FRACTION",
                record.normalized_semantic_union_robust_straight_boundary_fraction,
                union_primitives["robust_straight_boundary_fraction"],
            ),
            (
                "ORIENTED_ASPECT_RATIO",
                record.normalized_semantic_union_oriented_aspect_ratio,
                union_primitives["oriented_aspect_ratio"],
            ),
            (
                "SOLIDITY",
                record.normalized_semantic_union_solidity,
                union_primitives["solidity"],
            ),
            (
                "CONVEXITY",
                record.normalized_semantic_union_convexity,
                union_primitives["convexity"],
            ),
            (
                "MAXIMUM_CONVEXITY_DEFECT_DEPTH_OVER_FERET",
                record.normalized_semantic_union_maximum_convexity_defect_depth_over_feret,
                union_primitives[
                    "maximum_convexity_defect_depth_over_feret"
                ],
            ),
        ):
            try:
                numeric_metadata = float(metadata)
            except (TypeError, ValueError):
                numeric_metadata = float("nan")
            if (
                isinstance(metadata, bool)
                or not math.isfinite(numeric_metadata)
                or numeric_metadata < 0.0
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_INVALID: {record.path}"
                )
            if not math.isclose(
                numeric_metadata,
                float(measured),
                rel_tol=_SHAPE_ATTESTATION_RELATIVE_TOLERANCE,
                abs_tol=_SHAPE_ATTESTATION_ABSOLUTE_TOLERANCE,
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_MISMATCH: {record.path}"
                )
        primary = semantic[FACTORS.index(record.primary_factor)] > 0
        frame_run = max(
            self._longest_true_run(primary[0]) / max(size, 1),
            self._longest_true_run(primary[-1]) / max(size, 1),
            self._longest_true_run(primary[:, 0]) / max(size, 1),
            self._longest_true_run(primary[:, -1]) / max(size, 1),
        )
        if not math.isclose(
            float(record.primary_normalized_frame_maximum_run_fraction),
            float(frame_run),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_FRAME_RUN_MISMATCH: {record.path}"
            )
        geometry_sha256 = stable_digest(
            {
                "policy_id": record.transfer_geometry_policy_id,
                "crop_xyxy": list(record.transfer_crop_xyxy),
                "zoom_factor": record.transfer_zoom_factor,
                "normalized_semantic_geometry_sha256": hashlib.sha256(
                    np.ascontiguousarray(semantic, dtype=np.uint8).tobytes()
                ).hexdigest(),
            }
        )
        if geometry_sha256 != record.transfer_geometry_sha256:
            raise InputContractError(
                f"ASSET_TRANSFER_GEOMETRY_HASH_MISMATCH: {record.path}"
            )
        if (
            record.asset_kind == "surface_atlas"
            and native_c_content_box is not None
        ):
            if native_c_geometry is None:
                native_c_geometry = np.empty((0, 0), dtype=np.uint8)
            native_c_geometry.setflags(write=False)
            self.native_c_geometry_cache[self.physical_keys[asset_id]] = (
                native_c_geometry,
                native_c_content_box,
            )
            native_appearance = tuple(
                np.ascontiguousarray(array, dtype=dtype)
                for array, dtype in zip(native_appearance_raw, (np.float16, np.float16, np.uint8))
            )
            for array in native_appearance:
                array.setflags(write=False)
            self.native_appearance_cache[self.physical_keys[asset_id]] = (
                *native_appearance, native_c_content_box
            )
        return (
            np.ascontiguousarray(luminance[None]),
            np.ascontiguousarray(chroma.transpose(2, 0, 1)),
            np.ascontiguousarray(alpha[None]),
            np.ascontiguousarray(semantic),
            np.ascontiguousarray(specimen_domain[None]),
        )

    @staticmethod
    def _longest_true_run(values: np.ndarray) -> int:
        line = np.asarray(values, dtype=bool).reshape(-1)
        if not line.any():
            return 0
        padded = np.pad(line.astype(np.int8), (1, 1))
        transitions = np.diff(padded)
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        return int(np.max(stops - starts, initial=0))

    def get(
        self, asset_id: str
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        physical_key = self.physical_keys[asset_id]
        if physical_key in self.cache:
            value = self.cache.pop(physical_key)
            self.cache[physical_key] = value
            if asset_id not in self.validated_asset_ids:
                self._load(asset_id, physical_value=value)
                self.validated_asset_ids.add(asset_id)
            return value
        value = self._load(asset_id)
        self.validated_asset_ids.add(asset_id)
        self.cache[physical_key] = value
        while len(self.cache) > self.cache_items or (
            len(self.cache) > 1
            and sum(
                sum(array.nbytes for array in item[:3])
                for item in self.native_appearance_cache.values()
            ) > self.native_appearance_cache_bytes
        ):
            evicted_key, _ = self.cache.popitem(last=False)
            self.native_c_geometry_cache.pop(evicted_key, None)
            self.native_appearance_cache.pop(evicted_key, None)
        return value

    def native_appearance_batch(
        self, asset_ids: list[str]
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None]:
        """Return verified immutable native relative appearance, never RGB.

        A batch may exceed the persistent LRU budget while in use; returned
        references remain valid across eviction. Local factor patches retain
        their normalized renderer and return None. An atlas cannot silently
        fall back to its low-resolution preview.
        """
        output = []
        for asset_id in asset_ids:
            self.get(asset_id)
            if self.assets[asset_id].asset_kind != "surface_atlas":
                output.append(None)
                continue
            value = self.native_appearance_cache.get(self.physical_keys[asset_id])
            if value is None:  # pragma: no cover - guarded by _load
                raise InputContractError(
                    f"ASSET_NATIVE_APPEARANCE_CACHE_MISSING: {asset_id}"
                )
            output.append(value)
        return output

    def native_c_geometry_batch(
        self,
        asset_ids: list[str],
    ) -> list[
        tuple[np.ndarray, tuple[int, int, int, int]] | None
    ]:
        """Return immutable native C geometry for surface-atlas records.

        Calling ``get`` first keeps hash verification, alias validation, and
        cache eviction identical to the normalized tensor path.  Local C
        factor patches intentionally return ``None`` and retain their existing
        normalized transform.
        """

        output: list[
            tuple[np.ndarray, tuple[int, int, int, int]] | None
        ] = []
        for asset_id in asset_ids:
            self.get(asset_id)
            record = self.assets[asset_id]
            if (
                record.asset_kind != "surface_atlas"
                or "C" not in record.semantic_factors
            ):
                output.append(None)
                continue
            value = self.native_c_geometry_cache.get(
                self.physical_keys[asset_id]
            )
            if value is None:  # pragma: no cover - guarded by _load
                raise InputContractError(
                    f"ASSET_NATIVE_C_CACHE_MISSING: {record.asset_id}"
                )
            output.append(value)
        return output

    def batch(
        self, asset_ids: list[str], device: Any
    ) -> tuple[Any, Any, Any, Any, Any]:
        torch = _torch()
        values = [self.get(asset_id) for asset_id in asset_ids]
        luminance = torch.from_numpy(np.stack([value[0] for value in values]))
        chroma = torch.from_numpy(np.stack([value[1] for value in values]))
        alpha = torch.from_numpy(np.stack([value[2] for value in values]))
        semantic = torch.from_numpy(np.stack([value[3] for value in values]))
        specimen_domain = torch.from_numpy(
            np.stack([value[4] for value in values])
        )
        if device.type == "cuda":
            luminance = luminance.pin_memory()
            chroma = chroma.pin_memory()
            alpha = alpha.pin_memory()
            semantic = semantic.pin_memory()
            specimen_domain = specimen_domain.pin_memory()
        return (
            luminance.to(device=device, non_blocking=True),
            chroma.to(device=device, non_blocking=True),
            alpha.to(device=device, non_blocking=True),
            semantic.to(device=device, non_blocking=True),
            specimen_domain.to(device=device, non_blocking=True),
        )


@dataclass
class CompositeBatch:
    recipes: tuple[SampleRecipe, ...]
    rgb_linear: Any
    background_linear: Any
    raw_factor_visible: Any
    injected_factor_visible: Any
    injected_factor_strength: Any
    combined_factor_masks: Any
    raw_total_visible: Any
    candidate_total_mask: Any
    surface_mask: Any
    occlusion_mask: Any
    verified_clean: Any
    source_factor_scores: Any
    visible_source_factor_scores: Any
    transformed_source_specimen_domains: Any | None = None
    transformed_source_specimen_domain_present: Any | None = None
    native_c_geometry_support_by_placement: (
        tuple[tuple[dict[str, Any], ...], ...] | None
    ) = None

    def cpu_numpy(self) -> dict[str, Any]:
        outputs = {
            "raw_factor_visible": self.raw_factor_visible.detach().cpu().numpy(),
            "injected_factor_visible": (
                self.injected_factor_visible.detach().cpu().numpy()
            ),
            "combined_factor_masks": self.combined_factor_masks.detach().cpu().numpy(),
            "raw_total_visible": self.raw_total_visible.detach().cpu().numpy(),
            "candidate_total_mask": self.candidate_total_mask.detach().cpu().numpy(),
            "surface_mask": self.surface_mask.detach().cpu().numpy(),
            "occlusion_mask": self.occlusion_mask.detach().cpu().numpy(),
            "verified_clean": self.verified_clean.detach().cpu().numpy(),
            "source_factor_scores": self.source_factor_scores.detach().cpu().numpy(),
            "visible_source_factor_scores": self.visible_source_factor_scores.detach().cpu().numpy(),
        }
        if self.transformed_source_specimen_domains is not None:
            outputs["transformed_source_specimen_domains"] = (
                self.transformed_source_specimen_domains.detach().cpu().numpy()
            )
        if self.transformed_source_specimen_domain_present is not None:
            outputs["transformed_source_specimen_domain_present"] = (
                self.transformed_source_specimen_domain_present.detach()
                .cpu()
                .numpy()
            )
        if self.native_c_geometry_support_by_placement is not None:
            outputs["native_c_geometry_support_by_placement"] = (
                self.native_c_geometry_support_by_placement
            )
        return outputs


class BatchCompositor:
    """ROI-bucketed, device-agnostic Torch compositor with no hidden RNG."""

    def __init__(
        self,
        asset_store: AssetTensorStore,
        *,
        config: dict[str, Any],
        device: Any | None = None,
    ) -> None:
        self.torch = _torch()
        self.functional = __import__("torch.nn.functional", fromlist=["functional"])
        self.asset_store = asset_store
        self.config = config
        self.device = resolve_device(config) if device is None else device
        self._background_c_score_cache: dict[str, float] = {}

    def _native_appearance_nominal_batch(
        self,
        asset_ids: list[str],
        *,
        roi_size: int,
        normalized_source_size: int,
    ) -> tuple[Any | None, Any | None, tuple[bool, ...]]:
        """Resize native donor residuals directly to the C nominal frame.

        The normalized content box supplies coordinates only: no native
        appearance is ever rasterized onto the 512 px preview. CPU resizing
        keeps variable-size source arrays out of the GPU cache. Downscales
        are antialiased bilinear; the existing rotation, alpha, semantic and
        recipient-ROI rules remain shared and unchanged.
        """
        getter = getattr(self.asset_store, "native_appearance_batch", None)
        if not callable(getter):
            # Small legacy test adapters have no native payload. Production
            # AssetTensorStore always implements this API and validates v12.
            return None, None, tuple(False for _ in asset_ids)
        items = getter(asset_ids)
        if len(items) != len(asset_ids):
            raise InputContractError("ASSET_NATIVE_APPEARANCE_BATCH_LENGTH_MISMATCH")
        records = getattr(self.asset_store, "assets", {})
        authoritative = tuple(item is not None for item in items)
        for asset_id, is_native in zip(asset_ids, authoritative):
            record = records.get(asset_id)
            if record is not None and (record.asset_kind == "surface_atlas") != is_native:
                raise InputContractError(
                    f"ASSET_NATIVE_APPEARANCE_BATCH_CONTRACT_MISMATCH: {asset_id}"
                )
        if not any(authoritative):
            return None, None, authoritative
        torch = self.torch
        F = self.functional
        nominal = torch.zeros((len(asset_ids), 4, roi_size, roi_size), dtype=torch.float32)
        for index, item in enumerate(items):
            if item is None:
                continue
            luminance, chroma, support, content_box = item
            cx0, cy0, cx1, cy1 = content_box
            tx0, tx1 = _nearest_resized_interval(
                cx0, cx1, source_size=normalized_source_size, target_size=roi_size
            )
            ty0, ty1 = _nearest_resized_interval(
                cy0, cy1, source_size=normalized_source_size, target_size=roi_size
            )
            # Copy the attested float16 fields into one transient float32
            # tensor; do not mutate the shared read-only CPU cache.
            source = torch.from_numpy(np.concatenate(
                (np.asarray(luminance)[None], np.asarray(chroma).transpose(2, 0, 1)),
                axis=0,
            ).astype(np.float32))[None]
            target_shape = (ty1 - ty0, tx1 - tx0)
            downscale = target_shape[0] < source.shape[-2] or target_shape[1] < source.shape[-1]
            resized = F.interpolate(
                source, size=target_shape, mode="bilinear", align_corners=False,
                antialias=downscale,
            )
            nominal[index, :, ty0:ty1, tx0:tx1] = resized[0]
        nominal = nominal.to(device=self.device, non_blocking=True)
        return nominal[:, :1], nominal[:, 1:], authoritative

    def _native_c_nominal_batch(
        self,
        asset_ids: list[str],
        *,
        roi_size: int,
        normalized_source_size: int,
    ) -> tuple[Any | None, tuple[bool, ...], tuple[bool, ...]]:
        """Rasterize native atlas C masks once into the nominal ROI frame.

        C label geometry is independent of continuous relative appearance.
        Both native paths use the same content-box destination interval.
        F/G/D semantics retain their established normalized atlas transform.
        """

        getter = getattr(self.asset_store, "native_c_geometry_batch", None)
        if not callable(getter):
            # Lightweight test stores and non-production adapters predate the
            # v11 native geometry API. They retain the normalized test path.
            return None, tuple(False for _ in asset_ids), tuple(False for _ in asset_ids)
        native_items = getter(asset_ids)
        if len(native_items) != len(asset_ids):
            raise InputContractError("ASSET_NATIVE_C_BATCH_LENGTH_MISMATCH")
        authoritative = tuple(item is not None for item in native_items)
        source_nonempty = tuple(
            bool(item is not None and np.asarray(item[0]).any())
            for item in native_items
        )
        if not any(authoritative):
            return None, authoritative, source_nonempty

        torch = self.torch
        F = self.functional
        nominal = torch.zeros(
            (len(asset_ids), 1, roi_size, roi_size),
            dtype=torch.uint8,
        )
        for index, item in enumerate(native_items):
            if item is None:
                continue
            native_mask, content_box = item
            cx0, cy0, cx1, cy1 = content_box
            target_x0, target_x1 = _nearest_resized_interval(
                cx0,
                cx1,
                source_size=normalized_source_size,
                target_size=roi_size,
            )
            target_y0, target_y1 = _nearest_resized_interval(
                cy0,
                cy1,
                source_size=normalized_source_size,
                target_size=roi_size,
            )
            target_width = target_x1 - target_x0
            target_height = target_y1 - target_y0
            native = torch.tensor(
                np.asarray(native_mask, dtype=np.uint8),
                dtype=torch.float32,
            )[None, None]
            if (
                target_height < int(native.shape[-2])
                or target_width < int(native.shape[-1])
            ):
                resized = F.interpolate(
                    native,
                    size=(target_height, target_width),
                    mode="area",
                ) >= SURFACE_ATLAS_NATIVE_C_RESIZE_COVERAGE_THRESHOLD
            else:
                resized = F.interpolate(
                    native,
                    size=(target_height, target_width),
                    mode="nearest",
                ) > 0.5
            nominal[
                index,
                0,
                target_y0:target_y1,
                target_x0:target_x1,
            ] = resized[0, 0].to(dtype=torch.uint8)
        return (
            nominal.to(device=self.device, non_blocking=True),
            authoritative,
            source_nonempty,
        )

    def _rotate_bucket(
        self,
        asset_ids: list[str],
        angles_degrees: list[float],
        roi_size: int,
    ) -> tuple[Any, Any, Any, Any, Any, int, tuple[dict[str, Any], ...]]:
        torch = self.torch
        F = self.functional
        transform_policy = getattr(self, "config", {}).get(
            "synthesis", {}
        ).get("placement_transform", {})
        guard_pixels = int(
            transform_policy.get(
                "canvas_guard_pixels", _LOSSLESS_ROTATION_GUARD_PIXELS
            )
        )
        semantic_threshold = float(
            transform_policy.get(
                "semantic_coverage_threshold", _SEMANTIC_COVERAGE_THRESHOLD
            )
        )
        source_domain_erosion_pixels = int(
            transform_policy.get(
                "surface_atlas_source_domain_erosion_pixels", 2
            )
        )
        source_domain_coverage_threshold = float(
            transform_policy.get(
                "surface_atlas_source_domain_coverage_threshold",
                1.0 - 1e-6,
            )
        )
        luminance, chroma, alpha, semantic, specimen_domain = (
            self.asset_store.batch(
                asset_ids, self.device
            )
        )
        asset_records = getattr(self.asset_store, "assets", {})
        c_factor_patch_rows = tuple(
            bool(
                (record := asset_records.get(asset_id)) is not None
                and record.asset_kind == "factor_patch"
                and record.primary_factor == "C"
            )
            for asset_id in asset_ids
        )
        c_factor_patch_row_mask = torch.tensor(
            c_factor_patch_rows,
            dtype=torch.bool,
            device=self.device,
        )[:, None, None]
        local_c_geometry_policy = transform_policy.get(
            "local_c_factor_patch_geometry"
        )
        if any(c_factor_patch_rows):
            if not isinstance(local_c_geometry_policy, dict):
                raise InputContractError(
                    "LOCAL_C_FACTOR_PATCH_GEOMETRY_POLICY_MISSING"
                )
            local_c_downscale_threshold = float(
                local_c_geometry_policy["downscale_coverage_threshold"]
            )
            local_c_rotation_threshold = float(
                local_c_geometry_policy["rotation_coverage_threshold"]
            )
        else:
            # These values are not consumed when no row is a local C patch.
            local_c_downscale_threshold = semantic_threshold
            local_c_rotation_threshold = semantic_threshold
        c_index = FACTORS.index("C")
        source_size = int(semantic.shape[-1])
        if int(semantic.shape[-2]) != source_size:
            raise ValueError("factor assets must use square semantic canvases")
        native_c_nominal, native_c_authoritative, native_c_source_nonempty = (
            self._native_c_nominal_batch(
                asset_ids,
                roi_size=roi_size,
                normalized_source_size=source_size,
            )
        )
        native_c_geometry_support: list[dict[str, Any]] = [
            {
                "policy_id": "not_applicable",
                "applicable": False,
                "accepted": True,
                "failure_reasons": [],
            }
            for _ in asset_ids
        ]
        luminance = F.interpolate(
            luminance,
            size=(roi_size, roi_size),
            mode="bilinear",
            align_corners=False,
        )
        chroma = F.interpolate(
            chroma, size=(roi_size, roi_size), mode="bilinear", align_corners=False
        )
        alpha = F.interpolate(
            alpha, size=(roi_size, roi_size), mode="bilinear", align_corners=False
        )
        native_luminance, native_chroma, native_appearance_rows = (
            self._native_appearance_nominal_batch(
                asset_ids, roi_size=roi_size, normalized_source_size=source_size
            )
        )
        if native_luminance is not None:
            native_rows = torch.tensor(
                native_appearance_rows, dtype=torch.bool, device=self.device
            )[:, None, None, None]
            luminance = torch.where(native_rows, native_luminance, luminance)
            chroma = torch.where(native_rows, native_chroma, chroma)
        specimen_domain = specimen_domain.float()
        if source_domain_erosion_pixels > 0:
            erosion = source_domain_erosion_pixels
            specimen_domain = -F.max_pool2d(
                -F.pad(
                    specimen_domain,
                    (erosion, erosion, erosion, erosion),
                    mode="constant",
                    value=0.0,
                ),
                kernel_size=2 * erosion + 1,
                stride=1,
            )
        specimen_domain = F.interpolate(
            specimen_domain,
            size=(roi_size, roi_size),
            mode="bilinear",
            align_corners=False,
        )
        if roi_size < source_size:
            # Area resampling preserves small annotated supports during a
            # downscale without turning every interpolation trace into a label.
            # PyTorch/MPS does not implement adaptive area pooling for every
            # non-divisible input/output pair.  Keep the exact same area
            # kernel and threshold, but execute this small label-only resize
            # on CPU before returning the result to the configured device.
            semantic_source = semantic.float()
            if semantic_source.device.type == "mps":
                semantic_source = semantic_source.cpu()
            semantic_coverage = F.interpolate(
                semantic_source, size=(roi_size, roi_size), mode="area"
            ).to(device=self.device)
            semantic = semantic_coverage > semantic_threshold
            semantic[:, c_index] = torch.where(
                c_factor_patch_row_mask,
                semantic_coverage[:, c_index]
                >= local_c_downscale_threshold,
                semantic[:, c_index],
            )
        else:
            semantic = F.interpolate(
                semantic.float(), size=(roi_size, roi_size), mode="nearest"
            ) > 0.5

        f_index = FACTORS.index("F")
        d_index = FACTORS.index("D")
        semantic[:, f_index] |= semantic[:, d_index]

        canvas_size = _lossless_rotation_canvas_size(
            roi_size, guard_pixels=guard_pixels
        )
        symmetric_pad = (canvas_size - roi_size) // 2
        padding = (symmetric_pad, symmetric_pad, symmetric_pad, symmetric_pad)
        luminance = F.pad(luminance, padding, mode="constant", value=0.0)
        chroma = F.pad(chroma, padding, mode="constant", value=0.0)
        alpha = F.pad(alpha, padding, mode="constant", value=0.0)
        semantic = F.pad(
            semantic.float(), padding, mode="constant", value=0.0
        )
        specimen_domain = F.pad(
            specimen_domain, padding, mode="constant", value=0.0
        )
        radians = torch.tensor(
            [math.radians(value) for value in angles_degrees],
            dtype=torch.float32,
            device=self.device,
        )
        cosine, sine = torch.cos(radians), torch.sin(radians)
        theta = torch.zeros((len(asset_ids), 2, 3), device=self.device)
        theta[:, 0, 0] = cosine
        theta[:, 0, 1] = -sine
        theta[:, 1, 0] = sine
        theta[:, 1, 1] = cosine
        grid = F.affine_grid(
            theta,
            size=(len(asset_ids), 1, canvas_size, canvas_size),
            align_corners=False,
        )
        rotated_luminance = F.grid_sample(
            luminance,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        rotated_chroma = F.grid_sample(
            chroma,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        rotated_alpha = F.grid_sample(
            alpha,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).clamp(0.0, 1.0)
        rotated_semantic_coverage = F.grid_sample(
            semantic,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        rotated_semantic = rotated_semantic_coverage > semantic_threshold
        rotated_semantic[:, c_index] = torch.where(
            c_factor_patch_row_mask,
            rotated_semantic_coverage[:, c_index]
            >= local_c_rotation_threshold,
            rotated_semantic[:, c_index],
        )
        if native_c_nominal is not None:
            native_c_padded = F.pad(
                native_c_nominal.float(),
                padding,
                mode="constant",
                value=0.0,
            )
            rotated_native_c = F.grid_sample(
                native_c_padded,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ) >= SURFACE_ATLAS_NATIVE_C_ROTATION_COVERAGE_THRESHOLD
            normalized_c_envelope = rotated_semantic[
                :, c_index : c_index + 1
            ]
            tolerance = int(
                SURFACE_ATLAS_NATIVE_C_APPEARANCE_SUPPORT_TOLERANCE_PIXELS
            )
            if tolerance > 0:
                safe_c_support = F.max_pool2d(
                    normalized_c_envelope.float(),
                    kernel_size=2 * tolerance + 1,
                    stride=1,
                    padding=tolerance,
                ) > 0.0
            else:
                safe_c_support = normalized_c_envelope
            authoritative = torch.tensor(
                native_c_authoritative,
                dtype=torch.bool,
                device=self.device,
            )[:, None, None, None]
            outside_support = rotated_native_c & ~safe_c_support & authoritative
            counts = torch.stack(
                (
                    rotated_native_c.flatten(1).float().sum(dim=1),
                    outside_support.flatten(1).float().sum(dim=1),
                ),
                dim=1,
            ).detach().cpu().tolist()
            geometry_valid = list(native_c_authoritative)
            for index, is_authoritative in enumerate(native_c_authoritative):
                if not is_authoritative:
                    continue
                before, outside = (int(value) for value in counts[index])
                clipped_fraction = outside / float(max(before, 1))
                if (
                    native_c_source_nonempty[index]
                    and before == 0
                ) or clipped_fraction > (
                    SURFACE_ATLAS_NATIVE_C_MAXIMUM_SUPPORT_CLIP_FRACTION
                ):
                    # A candidate-level mismatch must not abort a long run.
                    # Clearing only this C plane makes the required-factor
                    # contract reject and resample the candidate, while never
                    # falling back to the widened normalized C geometry.
                    geometry_valid[index] = False
            geometry_valid_tensor = torch.tensor(
                geometry_valid,
                dtype=torch.bool,
                device=self.device,
            )[:, None, None, None]
            clipped_native_c = (
                rotated_native_c & safe_c_support & geometry_valid_tensor
            )
            resulting_counts = (
                clipped_native_c.flatten(1).float().sum(dim=1)
                .detach()
                .cpu()
                .tolist()
            )
            for index, is_authoritative in enumerate(native_c_authoritative):
                if not is_authoritative:
                    continue
                before, outside = (int(value) for value in counts[index])
                outside_fraction = outside / float(max(before, 1))
                accepted = bool(geometry_valid[index])
                native_c_geometry_support[index] = {
                    "policy_id": SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID,
                    "applicable": True,
                    "appearance_support_tolerance_pixels": tolerance,
                    "maximum_appearance_support_clip_fraction": float(
                        SURFACE_ATLAS_NATIVE_C_MAXIMUM_SUPPORT_CLIP_FRACTION
                    ),
                    "source_nonempty": bool(native_c_source_nonempty[index]),
                    "transformed_pixel_count_before_support_clip": before,
                    "outside_support_pixel_count": outside,
                    "outside_support_fraction": float(outside_fraction),
                    "support_clipped_pixel_count": outside,
                    "resulting_pixel_count": int(resulting_counts[index]),
                    "support_clip_applied": bool(outside > 0 and accepted),
                    "cleared_pixel_count": before if not accepted else 0,
                    "cleared_for_retry": not accepted,
                    "accepted": accepted,
                    "failure_reasons": (
                        []
                        if accepted
                        else ["native_c_geometry_support_mismatch"]
                    ),
                }
            rotated_semantic[:, c_index : c_index + 1] = torch.where(
                authoritative,
                clipped_native_c,
                normalized_c_envelope,
            )
        rotated_specimen_domain = F.grid_sample(
            specimen_domain,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ) >= source_domain_coverage_threshold
        rotated_semantic[:, f_index] |= rotated_semantic[:, d_index]
        semantic_union = rotated_semantic.any(dim=1, keepdim=True)
        rotated_luminance *= semantic_union.to(dtype=rotated_luminance.dtype)
        rotated_chroma *= semantic_union.to(dtype=rotated_chroma.dtype)
        rotated_alpha *= semantic_union.to(dtype=rotated_alpha.dtype)
        return (
            rotated_luminance,
            rotated_chroma,
            rotated_alpha,
            rotated_semantic,
            rotated_specimen_domain,
            canvas_size,
            tuple(native_c_geometry_support),
        )

    def _apply_c_factor_patch_visibility_floor(
        self,
        asset_id: str,
        log_luminance_ratio: Any,
        alpha: Any,
        semantic: Any,
        *,
        residual_strength: float,
    ) -> tuple[Any, Any]:
        """Keep local C labels minimally visible after resampling.

        C factor patches are thin, so bilinear rotation can retain semantic
        coverage while reducing alpha at their edge.  Real connected cracks
        still require visible RGB contrast; this bounded floor guarantees only
        a modest effective darkening and does not affect specimen-scale
        F/G/D atlases or the stochastic regional luminance auxiliary.
        """

        record = getattr(self.asset_store, "assets", {}).get(asset_id)
        if (
            record is None
            or record.asset_kind != "factor_patch"
            or record.primary_factor != "C"
        ):
            return log_luminance_ratio, alpha
        c_mask = semantic[FACTORS.index("C") : FACTORS.index("C") + 1]
        if not bool(c_mask.any()):
            return log_luminance_ratio, alpha
        policy = self.config["harmonization"][
            "c_factor_patch_visibility_floor"
        ]
        minimum_alpha = float(policy["minimum_alpha_on_semantic"])
        maximum_effective_log_ratio = float(
            policy["maximum_effective_log_luminance_ratio"]
        )
        adjusted_alpha = self.torch.where(
            c_mask,
            self.torch.maximum(
                alpha,
                alpha.new_full((), minimum_alpha),
            ),
            alpha,
        )
        effective_strength = (
            adjusted_alpha * float(residual_strength)
        ).clamp_min(float(self.config["harmonization"]["epsilon"]))
        required_raw_ratio = maximum_effective_log_ratio / effective_strength
        adjusted_luminance = self.torch.where(
            c_mask,
            self.torch.minimum(log_luminance_ratio, required_raw_ratio),
            log_luminance_ratio,
        )
        return adjusted_luminance, adjusted_alpha

    def _apply_relative_appearance(
        self,
        target_linear: Any,
        log_luminance_ratio: Any,
        log_chroma_ratio: Any,
        effect_strength: Any,
    ) -> Any:
        """Anchor donor damage changes to the target's own luminance and color."""

        torch = self.torch
        policy = self.config["harmonization"]
        epsilon = float(policy["epsilon"])
        luminance_low, luminance_high = map(
            float, policy["luminance_log_ratio_clip"]
        )
        chroma_low, chroma_high = map(
            float, policy["chroma_log_ratio_clip"]
        )
        chroma_strength = float(policy["chroma_strength"])
        weights = target_linear.new_tensor([0.2126, 0.7152, 0.0722])[
            :, None, None
        ]
        target_luminance = (target_linear * weights).sum(
            dim=0, keepdim=True
        )
        target_log_chroma = torch.log(
            (target_linear + epsilon) / (target_luminance + epsilon)
        )
        luminance_effect = log_luminance_ratio.clamp(
            luminance_low, luminance_high
        ) * effect_strength
        chroma_effect = log_chroma_ratio.clamp(
            chroma_low, chroma_high
        ) * (effect_strength * chroma_strength)
        output_luminance = (
            target_luminance * torch.exp(luminance_effect)
        ).clamp(0.0, 1.0)
        normalized_chroma = torch.exp(target_log_chroma + chroma_effect)
        chroma_luminance = (normalized_chroma * weights).sum(
            dim=0, keepdim=True
        ).clamp_min(epsilon)
        normalized_chroma = normalized_chroma / chroma_luminance

        # Preserve luminance while reducing only excess chroma into RGB gamut.
        chroma_delta = normalized_chroma - 1.0
        available = (1.0 - output_luminance) / output_luminance.clamp_min(
            epsilon
        )
        limits = torch.where(
            chroma_delta > 0.0,
            available / chroma_delta.clamp_min(epsilon),
            torch.ones_like(chroma_delta),
        )
        gamut_scale = limits.amin(dim=0, keepdim=True).clamp(0.0, 1.0)
        candidate = output_luminance * (
            1.0 + gamut_scale * chroma_delta
        )
        active = (effect_strength > 0.0) & (
            (log_luminance_ratio.abs() > 0.0)
            | (log_chroma_ratio.abs().amax(dim=0, keepdim=True) > 0.0)
        )
        return torch.where(active, candidate.clamp(0.0, 1.0), target_linear)

    def _apply_observation(self, rgb_linear: Any, recipes: tuple[SampleRecipe, ...]) -> Any:
        torch = self.torch
        F = self.functional
        rgb = _linear_to_srgb_torch(rgb_linear)
        brightness = torch.tensor(
            [recipe.observation["brightness"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        contrast = torch.tensor(
            [recipe.observation["contrast"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        gamma = torch.tensor(
            [recipe.observation["gamma"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        white_balance = torch.tensor(
            [
                [
                    recipe.observation["white_balance_r"],
                    recipe.observation["white_balance_g"],
                    recipe.observation["white_balance_b"],
                ]
                for recipe in recipes
            ],
            device=self.device,
            dtype=torch.float32,
        )[:, :, None, None]
        mean = rgb.mean(dim=(2, 3), keepdim=True)
        rgb = ((rgb - mean) * contrast + mean) * brightness * white_balance
        rgb = rgb.clamp(0.0, 1.0).pow(gamma)
        blurred = F.avg_pool2d(rgb, kernel_size=3, stride=1, padding=1)
        blur_selector = torch.tensor(
            [bool(recipe.observation["apply_blur"]) for recipe in recipes],
            device=self.device,
            dtype=torch.bool,
        )[:, None, None, None]
        rgb = torch.where(blur_selector, blurred, rgb)
        for index, recipe in enumerate(recipes):
            noise_std = float(recipe.observation["noise_std"])
            if noise_std <= 0:
                continue
            generator = torch.Generator(device=self.device)
            noise_seed = int(recipe.observation_noise_seed)
            if noise_seed == 0:
                # Backward-compatible fallback for hand-authored recipes. The
                # recipe seed is composition-sampling stable, unlike the full
                # output identity, so appearance-only policy toggles cannot
                # change the realized observation noise.
                noise_seed = derive_seed(
                    int(self.config["seed"]),
                    str(recipe.recipe_seed),
                    "observation_noise",
                    int(recipe.attempt),
                )
            generator.manual_seed(
                noise_seed % (2**63 - 1)
            )
            noise = torch.randn(
                rgb[index].shape,
                generator=generator,
                device=self.device,
                dtype=rgb.dtype,
            )
            rgb[index] = (rgb[index] + noise * noise_std).clamp(0.0, 1.0)
        return rgb.clamp(0.0, 1.0)

    def _apply_local_luminance_auxiliary(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Apply one bounded L* auxiliary pass on final retained injected damage.

        The scoring results are read-only eligibility inputs. This operation
        never feeds back into masks or scores, and it runs exactly once after
        all donor appearances have been accumulated.
        """

        torch = self.torch
        recipes = composite.recipes
        if len(scoring_results) != len(recipes):
            raise ValueError("scoring and composite batch sizes differ")
        policy = self.config["harmonization"]["local_luminance_auxiliary"]
        output = composite.rgb_linear.clone()
        weights = output.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        enabled = bool(policy["enabled"])
        headroom_limit = float(
            policy["total_darkening_headroom_delta_lstar"]
        )
        gamma_low, gamma_high = map(float, policy["local_severity_gamma"])
        metadata: list[dict[str, Any]] = []

        for index, (recipe, scoring) in enumerate(
            zip(recipes, scoring_results, strict=True)
        ):
            level = scoring["eafd_level"]
            probability = (
                float(policy["reinforce_probability_by_level"][level])
                if level in {"L", "M", "H"}
                else 0.0
            )
            magnitude_unit = float(recipe.local_luminance_magnitude_unit)
            gamma_unit = float(recipe.local_luminance_gamma_unit)
            severity_gamma = gamma_low + gamma_unit * (gamma_high - gamma_low)
            retained = torch.from_numpy(
                np.asarray(scoring["retained_factor_masks"], dtype=bool)
            ).to(device=self.device, dtype=torch.bool)
            retained_eafd = torch.from_numpy(
                np.asarray(scoring["eafd_mask"], dtype=bool)
            ).to(device=self.device, dtype=torch.bool)
            retained = retained & retained_eafd[None]
            retained_strength = (
                composite.injected_factor_strength[index] * retained
            )
            factor_scores = output.new_tensor(
                [float(scoring["factor_scores"][factor]) for factor in FACTORS]
            )[:, None, None]
            factor_evidence = (retained_strength * factor_scores).clamp(0.0, 1.0)
            # D is a required subset of F, not an independent overlap signal.
            # Merge those two planes before combining explicit factor evidence
            # so every D pixel is not structurally counted twice.
            f_or_d = torch.maximum(factor_evidence[1], factor_evidence[3])
            independent_evidence = torch.stack(
                (factor_evidence[0], f_or_d, factor_evidence[2]), dim=0
            )
            severity = (
                1.0
                - torch.prod(
                    1.0 - independent_evidence, dim=0, keepdim=True
                )
            ).clamp(0.0, 1.0)
            severity = severity.pow(severity_gamma)
            support = severity[0] > 0.0
            support_pixels = int(support.count_nonzero().item())

            if not enabled:
                reason = "policy_disabled"
            elif recipe.synthesis_mode != "inject":
                reason = "no_injection"
            elif level not in {"L", "M", "H"}:
                reason = "eafd_omitted_below_0.25"
            elif support_pixels == 0:
                reason = "no_retained_injected_support"
            elif float(recipe.local_luminance_selector_unit) >= probability:
                reason = "stochastic_preserve"
            else:
                reason = "reinforce"
            selected_for_reinforcement = reason == "reinforce"

            requested_cap = 0.0
            realized_max = 0.0
            realized_mean = 0.0
            headroom_limited_pixels = 0
            active_pixels = 0
            if selected_for_reinforcement:
                delta_low, delta_high = map(
                    float,
                    policy["reinforce_delta_lstar_by_level"][level],
                )
                requested_cap = delta_low + magnitude_unit * (
                    delta_high - delta_low
                )
                current = output[index]
                background = composite.background_linear[index]
                current_y = (current * weights).sum(dim=0, keepdim=True)
                background_y = (background * weights).sum(dim=0, keepdim=True)
                current_lstar = _linear_luminance_to_lstar_torch(current_y)
                background_lstar = _linear_luminance_to_lstar_torch(
                    background_y
                )
                existing_darkening = (
                    background_lstar - current_lstar
                ).clamp_min(0.0)
                requested = severity * requested_cap
                available_headroom = (
                    headroom_limit - existing_darkening
                ).clamp_min(0.0)
                available_delta = torch.minimum(
                    available_headroom, current_lstar
                )
                added = torch.minimum(requested, available_delta)
                headroom_limited_pixels = int(
                    ((requested > available_delta) & support[None])
                    .count_nonzero()
                    .item()
                )
                output_lstar = (current_lstar - added).clamp(0.0, 100.0)
                output_y = _lstar_to_linear_luminance_torch(output_lstar)
                positive = current_y > 0.0
                safe_y = torch.where(
                    positive, current_y, torch.ones_like(current_y)
                )
                scale = (output_y / safe_y).clamp(0.0, 1.0)
                active = (added > 0.0) & positive
                active_pixels = int(active.count_nonzero().item())
                candidate = current * scale
                output[index] = torch.where(
                    active.expand_as(current), candidate, current
                )
                realized = torch.where(active, added, torch.zeros_like(added))
                if support_pixels:
                    realized_max = float(realized.max().item())
                    realized_mean = float(realized[0][support].mean().item())
            effect_applied = active_pixels > 0
            if selected_for_reinforcement:
                reason = (
                    "reinforce_applied"
                    if effect_applied
                    else "reinforce_headroom_exhausted"
                )

            metadata.append(
                {
                    "policy_id": str(policy["policy_id"]),
                    "eligible": bool(
                        enabled
                        and recipe.synthesis_mode == "inject"
                        and level in {"L", "M", "H"}
                        and support_pixels > 0
                    ),
                    "selected_for_reinforcement": selected_for_reinforcement,
                    "effect_applied": effect_applied,
                    "resolved_mode": (
                        "reinforce" if effect_applied else "preserve"
                    ),
                    "resolution_reason": reason,
                    "eafd_level": level,
                    "selector_unit": float(
                        recipe.local_luminance_selector_unit
                    ),
                    "application_probability": probability if enabled else 0.0,
                    "magnitude_unit": magnitude_unit,
                    "gamma_unit": gamma_unit,
                    "local_severity_gamma": severity_gamma,
                    "requested_delta_lstar_cap": requested_cap,
                    "total_darkening_headroom_delta_lstar": headroom_limit,
                    "realized_added_delta_lstar_max": realized_max,
                    "realized_added_delta_lstar_mean": realized_mean,
                    "headroom_limited_pixel_count": headroom_limited_pixels,
                    "active_pixel_count": active_pixels,
                    "support_pixel_count": support_pixels,
                }
            )
        return output, tuple(metadata)

    def _clip_unretained_injected_appearance(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Restore the untouched background outside the final retained EAFD.

        ``rgb_linear`` differs from ``background_linear`` only through donor
        injection at this stage. Restoring those differences before appearance
        augmentation prevents a subthreshold semantic plane (or a resampling
        halo around it) from surviving without final EAFD supervision.
        """

        torch = self.torch
        if len(scoring_results) != len(composite.recipes):
            raise ValueError("scoring and composite batch sizes differ")
        output = composite.rgb_linear.clone()
        metadata: list[dict[str, Any]] = []
        expected_shape = tuple(int(value) for value in output.shape[-2:])
        for index, scoring in enumerate(scoring_results):
            retained_eafd_values = np.asarray(scoring["eafd_mask"], dtype=bool)
            if retained_eafd_values.shape != expected_shape:
                raise ValueError("retained EAFD and composite dimensions differ")
            retained_eafd = torch.from_numpy(retained_eafd_values).to(
                device=self.device,
                dtype=torch.bool,
            )
            background = composite.background_linear[index]
            preclip_changed = torch.any(output[index] != background, dim=0)
            clipped = preclip_changed & ~retained_eafd
            output[index] = torch.where(
                retained_eafd[None],
                output[index],
                background,
            )
            postclip_outside = torch.any(
                output[index] != background,
                dim=0,
            ) & ~retained_eafd
            metadata.append(
                {
                    "policy_id": RETAINED_EAFD_APPEARANCE_CLIP_POLICY_ID,
                    "preclip_injected_appearance_pixel_count": int(
                        preclip_changed.count_nonzero().item()
                    ),
                    "clipped_pixel_count": int(clipped.count_nonzero().item()),
                    "postclip_outside_retained_eafd_pixel_count": int(
                        postclip_outside.count_nonzero().item()
                    ),
                }
            )
        return output, tuple(metadata)

    def measure_preobservation_appearance_support(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[dict[str, Any], ...]:
        """Audit whether retained injected labels have visible donor support.

        Measurements are taken before the stochastic local-luminance auxiliary
        and before global observation.  Only retained pixels that came from an
        injected semantic plane enter a denominator, so legacy annotated
        background damage cannot make an otherwise valid injection fail.
        """

        if len(scoring_results) != len(composite.recipes):
            raise ValueError("scoring and composite batch sizes differ")
        policy = self.config["synthesis"]["label_consistency"][
            "preobservation_appearance_support"
        ]
        delta_e_threshold = float(policy["delta_e_threshold"])
        minimum_delta_e_support = float(
            policy["minimum_eafd_delta_e_support_fraction"]
        )
        minimum_factor_delta_e_support = float(
            policy["minimum_factor_delta_e_support_fraction"]
        )
        strength_thresholds = {
            factor: float(policy["factor_strength_thresholds"][factor])
            for factor in FACTORS
        }
        minimum_strength_support = float(
            policy["minimum_factor_strength_support_fraction"]
        )

        with self.torch.inference_mode():
            candidate_lab = _linear_rgb_to_lab_torch(composite.rgb_linear)
            background_lab = _linear_rgb_to_lab_torch(
                composite.background_linear
            )
            delta_e = self.torch.sqrt(
                self.torch.sum(
                    self.torch.square(candidate_lab - background_lab),
                    dim=1,
                ).clamp_min(0.0)
            )
            metadata: list[dict[str, Any]] = []
            expected_shape = tuple(
                int(value) for value in composite.rgb_linear.shape[-2:]
            )
            for sample_index, scoring in enumerate(scoring_results):
                retained_values = np.asarray(
                    scoring["retained_factor_masks"], dtype=bool
                )
                if retained_values.shape != (len(FACTORS), *expected_shape):
                    raise ValueError(
                        "retained factor masks and composite dimensions differ"
                    )
                retained = self.torch.from_numpy(retained_values).to(
                    device=self.device,
                    dtype=self.torch.bool,
                )
                retained_injected = (
                    retained & composite.injected_factor_visible[sample_index]
                )
                retained_injected_eafd = retained_injected.any(dim=0)
                retained_eafd_pixels = int(
                    retained_injected_eafd.count_nonzero().item()
                )
                delta_e_values = delta_e[sample_index]
                delta_e_supported_pixels = int(
                    (
                        retained_injected_eafd
                        & (delta_e_values >= delta_e_threshold)
                    )
                    .count_nonzero()
                    .item()
                )
                delta_e_accepted = _count_meets_fraction_floor(
                    delta_e_supported_pixels,
                    retained_eafd_pixels,
                    minimum_delta_e_support,
                )
                if retained_eafd_pixels:
                    retained_delta_e = (
                        delta_e_values[retained_injected_eafd]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64, copy=False)
                    )
                    delta_e_quantiles = {
                        "p10": float(np.quantile(retained_delta_e, 0.10)),
                        "p50": float(np.quantile(retained_delta_e, 0.50)),
                        "p90": float(np.quantile(retained_delta_e, 0.90)),
                    }
                else:
                    delta_e_quantiles = {
                        "p10": None,
                        "p50": None,
                        "p90": None,
                    }

                strength_factors: dict[str, dict[str, Any]] = {}
                delta_e_factors: dict[str, dict[str, Any]] = {}
                failing_strength_factors: list[str] = []
                failing_delta_e_factors: list[str] = []
                for factor_index, factor in enumerate(FACTORS):
                    factor_support = retained_injected[factor_index]
                    factor_pixels = int(factor_support.count_nonzero().item())
                    factor_delta_e_supported_pixels = int(
                        (
                            factor_support
                            & (delta_e_values >= delta_e_threshold)
                        )
                        .count_nonzero()
                        .item()
                    )
                    factor_delta_e_accepted = (
                        True
                        if factor_pixels == 0
                        else _count_meets_fraction_floor(
                            factor_delta_e_supported_pixels,
                            factor_pixels,
                            minimum_factor_delta_e_support,
                        )
                    )
                    factor_strength = composite.injected_factor_strength[
                        sample_index, factor_index
                    ]
                    strength_threshold = strength_thresholds[factor]
                    strength_supported_pixels = int(
                        (
                            factor_support
                            & (factor_strength >= strength_threshold)
                        )
                        .count_nonzero()
                        .item()
                    )
                    factor_strength_accepted = (
                        True
                        if factor_pixels == 0
                        else _count_meets_fraction_floor(
                            strength_supported_pixels,
                            factor_pixels,
                            minimum_strength_support,
                        )
                    )
                    if factor_pixels:
                        strength_values = (
                            factor_strength[factor_support]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64, copy=False)
                        )
                        strength_statistics = {
                            "mean": float(np.mean(strength_values)),
                            "p10": float(np.quantile(strength_values, 0.10)),
                            "p50": float(np.quantile(strength_values, 0.50)),
                        }
                    else:
                        strength_statistics = {
                            "mean": None,
                            "p10": None,
                            "p50": None,
                        }
                    if not factor_strength_accepted:
                        failing_strength_factors.append(factor)
                    if not factor_delta_e_accepted:
                        failing_delta_e_factors.append(factor)
                    strength_factors[factor] = {
                        "strength_threshold": strength_threshold,
                        "minimum_support_fraction": minimum_strength_support,
                        "retained_injected_pixel_count": factor_pixels,
                        "supported_pixel_count": strength_supported_pixels,
                        "unsupported_pixel_count": (
                            factor_pixels - strength_supported_pixels
                        ),
                        "support_fraction": (
                            strength_supported_pixels / factor_pixels
                            if factor_pixels
                            else None
                        ),
                        **strength_statistics,
                        "accepted": factor_strength_accepted,
                    }
                    delta_e_factors[factor] = {
                        "threshold": delta_e_threshold,
                        "minimum_support_fraction": (
                            minimum_factor_delta_e_support
                        ),
                        "retained_injected_pixel_count": factor_pixels,
                        "supported_pixel_count": (
                            factor_delta_e_supported_pixels
                        ),
                        "unsupported_pixel_count": (
                            factor_pixels - factor_delta_e_supported_pixels
                        ),
                        "support_fraction": (
                            factor_delta_e_supported_pixels / factor_pixels
                            if factor_pixels
                            else None
                        ),
                        "accepted": factor_delta_e_accepted,
                    }

                factor_blend_accepted = not failing_strength_factors
                factor_delta_e_accepted = not failing_delta_e_factors
                failure_reasons: list[str] = []
                if not delta_e_accepted:
                    failure_reasons.append(
                        "eafd_change_support_below_floor"
                    )
                if not factor_blend_accepted:
                    failure_reasons.append(
                        "factor_blend_support_below_floor"
                    )
                if not factor_delta_e_accepted:
                    failure_reasons.append(
                        "factor_delta_e_support_below_floor"
                    )
                metadata.append(
                    {
                        "policy_id": policy["policy_id"],
                        "reference": (
                            "retained_injected_clipped_composed_linear_vs_"
                            "clean_background_linear"
                        ),
                        "observation_included": False,
                        "local_luminance_included": False,
                        "delta_e": {
                            "color_space": "CIE_Lab_D65",
                            "metric": "delta_e_76",
                            "threshold": delta_e_threshold,
                            "minimum_support_fraction": (
                                minimum_delta_e_support
                            ),
                            "retained_injected_eafd_pixel_count": (
                                retained_eafd_pixels
                            ),
                            "supported_pixel_count": (
                                delta_e_supported_pixels
                            ),
                            "unsupported_pixel_count": (
                                retained_eafd_pixels
                                - delta_e_supported_pixels
                            ),
                            "support_fraction": (
                                delta_e_supported_pixels
                                / retained_eafd_pixels
                                if retained_eafd_pixels
                                else None
                            ),
                            **delta_e_quantiles,
                            "accepted": delta_e_accepted,
                        },
                        "factor_blend_support": {
                            "strength_definition": (
                                "max_over_placements(semantic_x_clamp("
                                "rotated_soft_alpha_x_residual_strength,0,1))"
                            ),
                            "factors": strength_factors,
                            "failing_factors": failing_strength_factors,
                            "accepted": factor_blend_accepted,
                        },
                        "factor_delta_e_support": {
                            "color_space": "CIE_Lab_D65",
                            "metric": "delta_e_76",
                            "threshold": delta_e_threshold,
                            "minimum_support_fraction": (
                                minimum_factor_delta_e_support
                            ),
                            "factors": delta_e_factors,
                            "failing_factors": failing_delta_e_factors,
                            "accepted": factor_delta_e_accepted,
                        },
                        "failure_reasons": failure_reasons,
                        "accepted": bool(
                            delta_e_accepted
                            and factor_blend_accepted
                            and factor_delta_e_accepted
                        ),
                    }
                )
        return tuple(metadata)

    def finalize(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Clip unretained injection and seal the label after observation.

        Observation effects such as contrast (global mean) and blur can carry
        an otherwise clipped injection across the retained EAFD boundary.  We
        therefore observe the augmented composite and its untouched background
        with the same deterministic recipe.  The residual remains exactly zero
        outside the retained EAFD union and is cosine-feathered only where that
        union reaches the sealed recipient specimen boundary, preventing the
        conservative score denominator from becoming a visible RGB seam.
        """

        with self.torch.inference_mode():
            clipped, clip_metadata = self._clip_unretained_injected_appearance(
                composite,
                scoring_results,
            )
            clipped_composite = replace(composite, rgb_linear=clipped)
            augmented, luminance_metadata = self._apply_local_luminance_auxiliary(
                clipped_composite,
                scoring_results,
            )
            observed_candidate = self._apply_observation(
                augmented,
                composite.recipes,
            )
            observed_background = self._apply_observation(
                composite.background_linear,
                composite.recipes,
            )
            observed = observed_candidate.clone()
            observation_clip_metadata: list[dict[str, Any]] = []
            recipient_feather_policy = self.config["synthesis"][
                "label_consistency"
            ]["recipient_surface_appearance_feather"]
            recipient_feather_width_fraction = float(
                recipient_feather_policy[
                    "width_fraction_of_min_output_dimension"
                ]
            )
            recipient_feather_width = max(
                1.0,
                min(composite.surface_mask.shape[-2:])
                * recipient_feather_width_fraction,
            )
            postseal_delta_e_threshold = float(
                recipient_feather_policy["delta_e_threshold"]
            )
            postseal_minimum_eafd_support = float(
                recipient_feather_policy[
                    "minimum_eafd_delta_e_support_fraction"
                ]
            )
            postseal_minimum_factor_support = float(
                recipient_feather_policy[
                    "minimum_factor_delta_e_support_fraction"
                ]
            )
            for index, scoring in enumerate(scoring_results):
                retained_values = np.asarray(scoring["eafd_mask"], dtype=bool)
                retained = self.torch.from_numpy(retained_values).to(
                    device=self.device,
                    dtype=self.torch.bool,
                )
                recipient_feather_values = _recipient_surface_inner_feather(
                    composite.surface_mask[index].detach().cpu().numpy(),
                    width_pixels=recipient_feather_width,
                )
                recipient_feather = self.torch.from_numpy(
                    recipient_feather_values
                ).to(device=self.device, dtype=observed.dtype)
                retained_feather = (
                    retained.to(dtype=observed.dtype) * recipient_feather
                )
                difference = self.torch.any(
                    observed_candidate[index] != observed_background[index],
                    dim=0,
                )
                outside_before = difference & ~retained
                blended = (
                    observed_background[index]
                    + retained_feather[None]
                    * (
                        observed_candidate[index]
                        - observed_background[index]
                    )
                ).clamp(0.0, 1.0)
                observed[index] = self.torch.where(
                    retained[None], blended, observed_background[index]
                )
                outside_after = self.torch.any(
                    observed[index] != observed_background[index],
                    dim=0,
                ) & ~retained
                visibility_core = recipient_feather == 1.0
                feathered = retained & ~visibility_core
                # Measure the exact 8-bit-visible result that will be written,
                # not the stronger pre-observation tensor used by the retry
                # gate above.  Small rim-touching C patches therefore cannot
                # silently keep a positive label after boundary feathering has
                # made them visually disappear.
                quantized_observed = (
                    self.torch.round(observed[index] * 255.0) / 255.0
                )
                quantized_background = (
                    self.torch.round(observed_background[index] * 255.0)
                    / 255.0
                )
                observed_lab = _linear_rgb_to_lab_torch(
                    _srgb_to_linear_torch(quantized_observed)
                )
                background_lab = _linear_rgb_to_lab_torch(
                    _srgb_to_linear_torch(quantized_background)
                )
                postseal_delta_e = self.torch.linalg.vector_norm(
                    observed_lab - background_lab,
                    dim=0,
                )
                retained_factor_values = np.asarray(
                    scoring["retained_factor_masks"], dtype=bool
                )
                retained_factors = self.torch.from_numpy(
                    retained_factor_values
                ).to(device=self.device, dtype=self.torch.bool)
                retained_injected = (
                    retained_factors
                    & composite.injected_factor_visible[index]
                )
                retained_injected_union = retained_injected.any(dim=0)
                # Pixels inside the recipient boundary feather are
                # intentionally attenuated, in some cases almost to zero, to
                # avoid drawing a synthetic seam at the specimen edge.  They
                # must remain in the semantic masks, but must not be counted
                # against the post-seal visibility floor for whole-specimen
                # F/G/D.  C remains fully accountable below because a crack
                # that exists only in the faded rim must still be rejected.
                retained_injected_union_core = (
                    retained_injected[0]
                    | (retained_injected[1:].any(dim=0) & visibility_core)
                )
                union_pixels = int(
                    retained_injected_union.count_nonzero().item()
                )
                union_full_supported = int(
                    (
                        retained_injected_union
                        & (postseal_delta_e >= postseal_delta_e_threshold)
                    ).count_nonzero().item()
                )
                union_evaluated = int(
                    retained_injected_union_core.count_nonzero().item()
                )
                union_visibility_fraction = (
                    union_evaluated / union_pixels if union_pixels else None
                )
                union_visibility_domain_accepted = (
                    True
                    if union_pixels == 0
                    else _count_meets_fraction_floor(
                        union_evaluated,
                        union_pixels,
                        postseal_minimum_eafd_support,
                    )
                )
                union_supported = int(
                    (
                        retained_injected_union_core
                        & (postseal_delta_e >= postseal_delta_e_threshold)
                    ).count_nonzero().item()
                )
                union_delta_e_accepted = (
                    True
                    if union_pixels == 0
                    else union_evaluated > 0
                    and _count_meets_fraction_floor(
                        union_supported,
                        union_evaluated,
                        postseal_minimum_eafd_support,
                    )
                )
                union_accepted = bool(
                    union_visibility_domain_accepted
                    and union_delta_e_accepted
                )
                factor_support: dict[str, dict[str, Any]] = {}
                failing_factors: list[str] = []
                visibility_domain_failing_factors: list[str] = []
                delta_e_failing_factors: list[str] = []
                for factor_index, factor in enumerate(FACTORS):
                    factor_mask = retained_injected[factor_index]
                    # C is a thin local signal and remains fully accountable:
                    # a crack that the boundary feather makes invisible must
                    # be retried.  Whole-specimen F/G/D, on the other hand,
                    # are audited only where the renderer deliberately leaves
                    # their appearance at full strength.
                    factor_core = (
                        factor_mask
                        if factor == "C"
                        else factor_mask & visibility_core
                    )
                    factor_pixels = int(factor_mask.count_nonzero().item())
                    full_supported = int(
                        (
                            factor_mask
                            & (postseal_delta_e >= postseal_delta_e_threshold)
                        ).count_nonzero().item()
                    )
                    evaluated = int(factor_core.count_nonzero().item())
                    visibility_fraction = (
                        evaluated / factor_pixels if factor_pixels else None
                    )
                    visibility_domain_accepted = (
                        True
                        if factor_pixels == 0
                        else _count_meets_fraction_floor(
                            evaluated,
                            factor_pixels,
                            postseal_minimum_factor_support,
                        )
                    )
                    supported = int(
                        (
                            factor_core
                            & (postseal_delta_e >= postseal_delta_e_threshold)
                        ).count_nonzero().item()
                    )
                    delta_e_accepted = (
                        True
                        if factor_pixels == 0
                        else evaluated > 0
                        and _count_meets_fraction_floor(
                            supported,
                            evaluated,
                            postseal_minimum_factor_support,
                        )
                    )
                    factor_accepted = bool(
                        visibility_domain_accepted and delta_e_accepted
                    )
                    if not factor_accepted:
                        failing_factors.append(factor)
                    if not visibility_domain_accepted:
                        visibility_domain_failing_factors.append(factor)
                    if not delta_e_accepted:
                        delta_e_failing_factors.append(factor)
                    factor_support[factor] = {
                        "retained_injected_pixel_count": factor_pixels,
                        "full_supported_pixel_count": full_supported,
                        "full_unsupported_pixel_count": (
                            factor_pixels - full_supported
                        ),
                        "full_support_fraction": (
                            full_supported / factor_pixels
                            if factor_pixels
                            else None
                        ),
                        "visibility_evaluated_pixel_count": evaluated,
                        "visibility_evaluated_fraction": visibility_fraction,
                        "visibility_domain_accepted": (
                            visibility_domain_accepted
                        ),
                        "visibility_support_domain": (
                            "full_retained_injected_factor"
                            if factor == "C"
                            else "unfeathered_retained_injected_core"
                        ),
                        "supported_pixel_count": supported,
                        "unsupported_pixel_count": evaluated - supported,
                        "support_fraction": (
                            supported / evaluated if evaluated else None
                        ),
                        "delta_e_accepted": delta_e_accepted,
                        "feathered_pixel_count": int(
                            (
                                factor_mask & ~visibility_core
                            ).count_nonzero().item()
                        ),
                        "accepted": factor_accepted,
                    }
                postseal_failure_reasons: list[str] = []
                if not union_visibility_domain_accepted:
                    postseal_failure_reasons.append(
                        "postseal_eafd_visibility_domain_below_floor"
                    )
                if not union_delta_e_accepted:
                    postseal_failure_reasons.append(
                        "postseal_eafd_delta_e_support_below_floor"
                    )
                if visibility_domain_failing_factors:
                    postseal_failure_reasons.append(
                        "postseal_factor_visibility_domain_below_floor"
                    )
                if delta_e_failing_factors:
                    postseal_failure_reasons.append(
                        "postseal_factor_delta_e_support_below_floor"
                    )
                observation_clip_metadata.append(
                    {
                        "post_observation_preseal_outside_retained_eafd_pixel_count": int(
                            outside_before.count_nonzero().item()
                        ),
                        "post_observation_postseal_outside_retained_eafd_pixel_count": int(
                            outside_after.count_nonzero().item()
                        ),
                        "recipient_surface_boundary_feather": {
                            "policy_id": str(
                                recipient_feather_policy["policy_id"]
                            ),
                            "width_pixels": recipient_feather_width,
                            "width_fraction_of_min_output_dimension": (
                                recipient_feather_width_fraction
                            ),
                            "retained_eafd_feathered_pixel_count": int(
                                feathered.count_nonzero().item()
                            ),
                            "minimum_retained_weight": (
                                float(recipient_feather[retained].min().item())
                                if bool(retained.any())
                                else None
                            ),
                            "maximum_retained_weight": (
                                float(recipient_feather[retained].max().item())
                                if bool(retained.any())
                                else None
                            ),
                            "postseal_8bit_delta_e": {
                                "color_space": "CIE_Lab_D65",
                                "metric": "delta_e_76",
                                "threshold": postseal_delta_e_threshold,
                                "minimum_eafd_support_fraction": (
                                    postseal_minimum_eafd_support
                                ),
                                "minimum_factor_support_fraction": (
                                    postseal_minimum_factor_support
                                ),
                                "retained_injected_eafd_pixel_count": (
                                    union_pixels
                                ),
                                "full_supported_pixel_count": (
                                    union_full_supported
                                ),
                                "full_unsupported_pixel_count": (
                                    union_pixels - union_full_supported
                                ),
                                "full_support_fraction": (
                                    union_full_supported / union_pixels
                                    if union_pixels
                                    else None
                                ),
                                "visibility_support_domain": (
                                    "full_c_plus_unfeathered_surface_core"
                                ),
                                "visibility_evaluated_pixel_count": (
                                    union_evaluated
                                ),
                                "visibility_evaluated_fraction": (
                                    union_visibility_fraction
                                ),
                                "visibility_domain_accepted": (
                                    union_visibility_domain_accepted
                                ),
                                "delta_e_accepted": (
                                    union_delta_e_accepted
                                ),
                                "supported_pixel_count": union_supported,
                                "unsupported_pixel_count": (
                                    union_evaluated - union_supported
                                ),
                                "support_fraction": (
                                    union_supported / union_evaluated
                                    if union_evaluated
                                    else None
                                ),
                                "factors": factor_support,
                                "visibility_domain_failing_factors": (
                                    visibility_domain_failing_factors
                                ),
                                "delta_e_failing_factors": (
                                    delta_e_failing_factors
                                ),
                                "failing_factors": failing_factors,
                                "accepted": bool(
                                    union_accepted and not failing_factors
                                ),
                            },
                            "failure_reasons": postseal_failure_reasons,
                            "accepted": bool(
                                union_accepted and not failing_factors
                            ),
                        },
                    }
                )
            metadata = tuple(
                {
                    **luminance,
                    "unretained_injected_pixel_count_clipped": clip[
                        "clipped_pixel_count"
                    ],
                    "retained_eafd_appearance_clip": {
                        **clip,
                        **observation_clip,
                    },
                }
                for luminance, clip, observation_clip in zip(
                    luminance_metadata,
                    clip_metadata,
                    observation_clip_metadata,
                    strict=True,
                )
            )
        return observed, metadata

    def compose(
        self,
        backgrounds: dict[str, Any],
        recipes: Iterable[SampleRecipe],
    ) -> CompositeBatch:
        torch = self.torch
        recipes_tuple = tuple(recipes)
        if len(recipes_tuple) != len(backgrounds["sample_ids"]):
            raise ValueError("recipe and background batch sizes differ")
        with torch.inference_mode():
            rgb = torch.from_numpy(backgrounds["rgb"]).to(
                device=self.device, dtype=torch.float32
            )
            rgb = rgb.permute(0, 3, 1, 2).contiguous() / 255.0
            background_linear = _srgb_to_linear_torch(rgb)
            rgb_linear = background_linear.clone()
            raw_factor = torch.from_numpy(backgrounds["factor_masks"]).to(
                device=self.device, dtype=torch.bool
            )
            raw_total = torch.from_numpy(backgrounds["overall_mask"]).to(
                device=self.device, dtype=torch.bool
            )
            surface = torch.from_numpy(backgrounds["surface_mask"]).to(
                device=self.device, dtype=torch.bool
            )
            verified_clean = torch.from_numpy(backgrounds["verified_clean"]).to(
                device=self.device, dtype=torch.bool
            )
            # Factor scores are four scalar provenance values per background;
            # they never participate in image-tensor math.  Keep them on CPU
            # in float64 so Apple MPS (which has no float64 tensor support)
            # can run the compositor without reducing score precision.
            source_factor_scores = torch.from_numpy(
                backgrounds["factor_scores"]
            ).to(dtype=torch.float64)
            visible_source_factor_scores = source_factor_scores.clone()
            raw_factor &= surface[:, None]
            raw_total &= surface
            injected = torch.zeros_like(raw_factor)
            injected_factor_strength = torch.zeros_like(
                raw_factor, dtype=torch.float32
            )
            occlusion = torch.zeros_like(raw_total)
            height, width = rgb_linear.shape[-2:]
            c_geometry_policy = self.config["scoring"]["c_geometry"]
            output_reference_shape = (height, width)
            for batch_index, sample_id in enumerate(backgrounds["sample_ids"]):
                if sample_id not in self._background_c_score_cache:
                    background_c = raw_factor[batch_index, 0]
                    gated_background_c_score = _gated_c_contributor_score(
                        background_c.detach().cpu().numpy(),
                        float(source_factor_scores[batch_index, 0].item()),
                        policy=c_geometry_policy,
                        reference_shape=output_reference_shape,
                    )
                    self._background_c_score_cache[
                        sample_id
                    ] = gated_background_c_score
                visible_source_factor_scores[batch_index, 0] = (
                    self._background_c_score_cache[sample_id]
                )
            maximum_slots = max(
                (len(recipe.placements) for recipe in recipes_tuple), default=0
            )
            transformed_source_specimen_domains = torch.zeros(
                (
                    len(recipes_tuple),
                    maximum_slots,
                    height,
                    width,
                ),
                dtype=torch.bool,
                device=self.device,
            )
            transformed_source_specimen_domain_present = torch.zeros(
                (len(recipes_tuple), maximum_slots),
                dtype=torch.bool,
                device=self.device,
            )
            native_c_geometry_support_by_placement: list[list[dict[str, Any]]] = [
                [
                    {
                        "z_order": int(placement.z_order),
                        "asset_id": placement.asset_id,
                        "policy_id": "not_applicable",
                        "applicable": False,
                        "accepted": True,
                        "failure_reasons": [],
                    }
                    for placement in recipe.placements
                ]
                for recipe in recipes_tuple
            ]
            threshold = float(
                self.config["synthesis"]["occlusion_alpha_threshold"]
            )
            for slot in range(maximum_slots):
                grouped: dict[int, list[tuple[int, Any]]] = defaultdict(list)
                for batch_index, recipe in enumerate(recipes_tuple):
                    if slot < len(recipe.placements):
                        placement = recipe.placements[slot]
                        grouped[int(placement.roi_size)].append((batch_index, placement))
                for roi_size, entries in grouped.items():
                    (
                        luminance,
                        chroma,
                        alpha,
                        semantic,
                        specimen_domain,
                        canvas_size,
                        native_c_geometry_support,
                    ) = self._rotate_bucket(
                        [entry[1].asset_id for entry in entries],
                        [entry[1].rotation_degrees for entry in entries],
                        roi_size,
                    )
                    for local_index, (batch_index, placement) in enumerate(entries):
                        native_c_geometry_support_by_placement[batch_index][slot] = {
                            "z_order": int(placement.z_order),
                            "asset_id": placement.asset_id,
                            **native_c_geometry_support[local_index],
                        }
                        is_surface_atlas = placement.asset_kind == "surface_atlas"
                        if is_surface_atlas:
                            transformed_source_specimen_domain_present[
                                batch_index, slot
                            ] = True
                        x0, _, _ = _centered_canvas_axis_placement(
                            placement.center_x_fraction,
                            width,
                            canvas_size,
                        )
                        y0, _, _ = _centered_canvas_axis_placement(
                            placement.center_y_fraction,
                            height,
                            canvas_size,
                        )
                        x1, y1 = x0 + canvas_size, y0 + canvas_size
                        source_x0, source_y0 = max(0, -x0), max(0, -y0)
                        source_x1 = canvas_size - max(0, x1 - width)
                        source_y1 = canvas_size - max(0, y1 - height)
                        target_x0, target_y0 = max(0, x0), max(0, y0)
                        target_x1, target_y1 = min(width, x1), min(height, y1)
                        if target_x0 >= target_x1 or target_y0 >= target_y1:
                            continue
                        if is_surface_atlas:
                            transformed_source_specimen_domains[
                                batch_index,
                                slot,
                                target_y0:target_y1,
                                target_x0:target_x1,
                            ] = specimen_domain[
                                local_index,
                                0,
                                source_y0:source_y1,
                                source_x0:source_x1,
                            ]
                        target_surface = surface[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ]
                        local_alpha = alpha[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ] * target_surface[None]
                        local_semantic = semantic[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ] & target_surface[None]
                        for factor_index, factor in enumerate(FACTORS):
                            if bool(local_semantic[factor_index].any()):
                                source_score = float(
                                    placement.semantic_factor_scores.get(factor, 0.0)
                                )
                                if factor == "C":
                                    source_score = _gated_c_contributor_score(
                                        local_semantic[factor_index]
                                        .detach()
                                        .cpu()
                                        .numpy(),
                                        source_score,
                                        policy=c_geometry_policy,
                                        reference_shape=output_reference_shape,
                                    )
                                    if source_score == 0.0:
                                        continue
                                visible_source_factor_scores[
                                    batch_index, factor_index
                                ] = torch.maximum(
                                    visible_source_factor_scores[
                                        batch_index, factor_index
                                    ],
                                    visible_source_factor_scores.new_tensor(source_score),
                                )
                        opaque = (
                            local_alpha[0] >= threshold
                        ) & local_semantic.any(dim=0)
                        existing_raw = raw_factor[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ].any(dim=0)
                        existing_injected = injected[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ].any(dim=0)
                        existing_damage = (
                            raw_total[
                                batch_index,
                                target_y0:target_y1,
                                target_x0:target_x1,
                            ]
                            | existing_raw
                            | existing_injected
                        )
                        occlusion[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ] |= opaque & existing_damage
                        current = rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ]
                        target_base = background_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ]
                        local_luminance = luminance[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ]
                        local_chroma = chroma[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ]
                        local_luminance, local_alpha = (
                            self._apply_c_factor_patch_visibility_floor(
                                placement.asset_id,
                                local_luminance,
                                local_alpha,
                                local_semantic,
                                residual_strength=float(
                                    placement.residual_strength
                                ),
                            )
                        )
                        harmonized = self._apply_relative_appearance(
                            target_base,
                            local_luminance,
                            local_chroma,
                            local_alpha * float(placement.residual_strength),
                        )
                        local_effect = harmonized - target_base
                        rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] = (current + local_effect).clamp(0.0, 1.0)
                        local_strength = (
                            local_alpha[0] * float(placement.residual_strength)
                        ).clamp(0.0, 1.0)
                        strength_region = injected_factor_strength[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ]
                        strength_region.copy_(
                            torch.maximum(
                                strength_region,
                                local_semantic.to(dtype=torch.float32)
                                * local_strength[None],
                            )
                        )
                        injected[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] |= local_semantic

            combined = raw_factor | injected
            # This is the pre-threshold candidate union. The scoring stage builds
            # the final EAFD mask from retained factor planes only.
            candidate_total = combined.any(dim=1)
            return CompositeBatch(
                recipes=recipes_tuple,
                rgb_linear=rgb_linear,
                background_linear=background_linear,
                raw_factor_visible=raw_factor,
                injected_factor_visible=injected,
                injected_factor_strength=injected_factor_strength,
                combined_factor_masks=combined,
                raw_total_visible=raw_total,
                candidate_total_mask=candidate_total,
                surface_mask=surface,
                occlusion_mask=occlusion,
                verified_clean=verified_clean,
                source_factor_scores=source_factor_scores,
                visible_source_factor_scores=visible_source_factor_scores,
                transformed_source_specimen_domains=(
                    transformed_source_specimen_domains
                ),
                transformed_source_specimen_domain_present=(
                    transformed_source_specimen_domain_present
                ),
                native_c_geometry_support_by_placement=tuple(
                    tuple(entries)
                    for entries in native_c_geometry_support_by_placement
                ),
            )
