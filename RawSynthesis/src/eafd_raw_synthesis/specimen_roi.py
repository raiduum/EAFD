from __future__ import annotations

import hashlib
import platform
import struct
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.ndimage import median_filter

from .constants import SPECIMEN_ROI_POLICY
from .errors import InputContractError
from .mask_io import load_specimen_roi


PRODUCTION_ROI_RUNTIME_KEYS: tuple[str, ...] = (
    "system",
    "machine",
    "python_implementation",
    "python_version",
    "opencv_version",
    "numpy_version",
    "scipy_version",
)


def production_roi_runtime() -> dict[str, str]:
    """Return the runtime fields that can affect producer-side ROI geometry."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }


def _resize_for_model(image_bgr: np.ndarray) -> np.ndarray:
    """Match the production annotation model's deterministic resize."""
    height, width = image_bgr.shape[:2]
    maximum_side = int(SPECIMEN_ROI_POLICY["max_side"])
    scale = min(1.0, maximum_side / max(height, width))
    if scale == 1.0:
        return image_bgr.copy()
    return cv2.resize(
        image_bgr,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def production_specimen_roi(image_bgr: np.ndarray) -> np.ndarray:
    """Return the exact production nominal specimen ROI as a boolean array.

    This is the fixed geometry used by the annotation pipeline: locate the
    radial boundary on the 512-pixel working image, fit its smooth ellipse,
    fill the ellipse, and resize it to the source dimensions with nearest-
    neighbour interpolation.
    """
    expected_opencv_version = str(SPECIMEN_ROI_POLICY["opencv_version"])
    if cv2.__version__ != expected_opencv_version:
        raise InputContractError(
            "SPECIMEN_ROI_OPENCV_VERSION_MISMATCH: "
            f"{cv2.__version__} != {expected_opencv_version}"
        )

    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise InputContractError("SPECIMEN_ROI_SOURCE_MUST_BE_BGR")
    raw_height, raw_width = image.shape[:2]
    work = _resize_for_model(np.ascontiguousarray(image, dtype=np.uint8))
    height, width = work.shape[:2]
    diameter = min(height, width)
    if diameter < 8:
        raise InputContractError("SPECIMEN_ROI_SOURCE_TOO_SMALL")

    center_x = float(SPECIMEN_ROI_POLICY["center_x_fraction"]) * width
    center_y = float(SPECIMEN_ROI_POLICY["center_y_fraction"]) * height
    gray = cv2.GaussianBlur(
        cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32),
        (0, 0),
        sigmaX=float(SPECIMEN_ROI_POLICY["gaussian_sigma"]),
    )
    angle_count = int(SPECIMEN_ROI_POLICY["angle_count"])
    radial_count = int(SPECIMEN_ROI_POLICY["radial_count"])
    angles = np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False)
    radii = np.linspace(
        float(SPECIMEN_ROI_POLICY["minimum_radius_fraction"]) * diameter,
        float(SPECIMEN_ROI_POLICY["maximum_radius_fraction"]) * diameter,
        radial_count,
    )
    map_x = center_x + np.cos(angles)[:, None] * radii[None, :]
    map_y = center_y + np.sin(angles)[:, None] * radii[None, :]
    profile = cv2.remap(
        gray,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    outward_gradient = profile[:, 2:] - profile[:, :-2]
    expected_radius_penalty = (
        float(SPECIMEN_ROI_POLICY["radius_penalty_weight"])
        * np.abs(
            radii[1:-1]
            - float(SPECIMEN_ROI_POLICY["expected_radius_fraction"]) * diameter
        )[None, :]
        / (
            float(SPECIMEN_ROI_POLICY["radius_penalty_scale_fraction"])
            * diameter
        )
    )
    radial_score = outward_gradient - expected_radius_penalty
    actual_radius = radii[np.argmax(radial_score, axis=1) + 1]
    wrapped = np.concatenate((actual_radius, actual_radius, actual_radius))
    actual_radius = median_filter(
        wrapped,
        size=int(SPECIMEN_ROI_POLICY["median_filter_size"]),
    )[angle_count : 2 * angle_count]
    points = np.column_stack(
        (
            center_x + np.cos(angles) * actual_radius,
            center_y + np.sin(angles) * actual_radius,
        )
    ).astype(np.float32)
    fitted_ellipse = cv2.fitEllipse(points.reshape(-1, 1, 2))
    nominal = np.zeros((height, width), np.uint8)
    cv2.ellipse(nominal, fitted_ellipse, 255, -1)
    if (width, height) != (raw_width, raw_height):
        nominal = cv2.resize(
            nominal,
            (raw_width, raw_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return np.ascontiguousarray(nominal > 0, dtype=bool)


def load_production_specimen_roi(
    image_path: str | Path,
    *,
    expected_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Capture one source byte sequence and regenerate its production ROI."""
    path = Path(image_path)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise InputContractError(f"SPECIMEN_ROI_SOURCE_READ_FAILED: {path}") from exc
    return load_production_specimen_roi_bytes(
        payload,
        expected_size=expected_size,
        source_label=path.as_posix(),
    )


def load_production_specimen_roi_bytes(
    payload: bytes,
    *,
    expected_size: tuple[int, int] | None = None,
    source_label: str = "<captured-bytes>",
) -> np.ndarray:
    """Decode the exact bytes used for source hashing and derive their ROI."""
    encoded = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None:
        raise InputContractError(
            f"SPECIMEN_ROI_SOURCE_DECODE_FAILED: {source_label}"
        )
    if expected_size is not None and (image.shape[1], image.shape[0]) != expected_size:
        raise InputContractError(
            f"SPECIMEN_ROI_SOURCE_SIZE_MISMATCH: {source_label}: "
            f"{(image.shape[1], image.shape[0])} != {expected_size}"
        )
    return production_specimen_roi(image)


def load_sealed_production_specimen_roi(
    raw_root: str | Path,
    relative_path: str,
    *,
    expected_size: tuple[int, int],
    expected_file_sha256: str,
    expected_canonical_sha256: str,
    expected_pixel_count: int,
    expected_policy_id: str,
) -> np.ndarray:
    """Load an immutable production ROI artifact without regenerating it.

    The artifact is the cross-platform geometry authority.  Re-running the
    ellipse fit is intentionally forbidden here because floating-point and
    rasterization details may differ across CPU architectures even when the
    OpenCV version is identical.
    """
    if expected_policy_id != str(SPECIMEN_ROI_POLICY["policy_id"]):
        raise InputContractError(
            "SPECIMEN_ROI_POLICY_MISMATCH: "
            f"{expected_policy_id} != {SPECIMEN_ROI_POLICY['policy_id']}"
        )
    root = Path(raw_root).resolve()
    artifact = (root / relative_path).resolve()
    if not artifact.is_relative_to(root):
        raise InputContractError(
            f"SPECIMEN_ROI_PATH_OUTSIDE_RAW_ROOT: {relative_path}"
        )
    binary = load_specimen_roi(
        artifact,
        expected_size=expected_size,
        expected_sha256=expected_file_sha256,
    )
    actual_count = int(np.count_nonzero(binary))
    if actual_count != expected_pixel_count:
        raise InputContractError(
            "SPECIMEN_ROI_AREA_CHANGED_AFTER_INDEX: "
            f"{actual_count} != {expected_pixel_count}"
        )
    actual_canonical_sha256 = specimen_roi_sha256(binary)
    if actual_canonical_sha256 != expected_canonical_sha256:
        raise InputContractError(
            "SPECIMEN_ROI_CANONICAL_HASH_CHANGED_AFTER_INDEX: "
            f"{actual_canonical_sha256} != {expected_canonical_sha256}"
        )
    return binary


def specimen_roi_sha256(mask: np.ndarray) -> str:
    """Hash a canonical ROI representation, including policy and dimensions."""
    binary = np.ascontiguousarray(np.asarray(mask, dtype=bool))
    if binary.ndim != 2:
        raise InputContractError("SPECIMEN_ROI_MUST_BE_2D")
    digest = hashlib.sha256()
    digest.update(str(SPECIMEN_ROI_POLICY["policy_id"]).encode("utf-8"))
    digest.update(struct.pack(">II", binary.shape[0], binary.shape[1]))
    digest.update(np.packbits(binary, bitorder="big").tobytes())
    return digest.hexdigest()
