from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageOps

from .constants import FACTORS, IMAGE_EXTENSIONS, OVERALL_MASK, SPECIMEN_ROI_POLICY
from .errors import InputContractError
from .mask_io import load_specimen_roi
from .specimen_roi import (
    load_production_specimen_roi_bytes,
    load_sealed_production_specimen_roi,
    production_roi_runtime,
    specimen_roi_sha256,
)
from .utils import read_json, sha256_file, stable_digest, write_json_new_atomic


BACKGROUND_MANIFEST_SCHEMA = "eafd.background_manifest.v1"
BACKGROUND_MANIFEST_FILENAME = "background_manifest.json"
BACKGROUND_ARTIFACT_DIRECTORY = "background_artifacts"
BACKGROUND_ROOT_LOCATOR_CONTRACT = "manifest_relative_v1"

_DERIVED_DIRECTORY_TOKENS = frozenset(
    {
        "annotation",
        "annotations",
        "artifact",
        "artifacts",
        "derived",
        "generated",
        "label",
        "labels",
        "mask",
        "masks",
        "output",
        "outputs",
        "roi",
        "rois",
        "segmentation",
        "synthetic",
    }
)
_DERIVED_FILE_TOKENS = _DERIVED_DIRECTORY_TOKENS | frozenset(
    {"masked", "specimenroi", "surfacemask"}
)
_MASK_LEVEL_SUFFIX = re.compile(
    r"(?:^|[_. -])(?:c|f|g|d|eafd)[_. -](?:h|m|l)$",
    flags=re.IGNORECASE,
)
_TOKEN_SPLIT = re.compile(r"[^0-9A-Za-z]+")


def _clean_zero_semantics() -> dict[str, Any]:
    return {
        "contract": "declared_normal_background_only",
        "factor_scores": {factor: 0.0 for factor in FACTORS},
        "factor_mask_paths": {factor: None for factor in FACTORS},
        "overall_factor": OVERALL_MASK,
        "overall_score": 0.0,
        "overall_mask_path": None,
    }


def _collision_key(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _path_sort_key(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root).as_posix()
    return relative.casefold(), relative


def _tokens(value: str) -> set[str]:
    return {
        token.casefold()
        for token in _TOKEN_SPLIT.split(value)
        if token
    }


def _looks_derived_or_mask_like(relative_path: Path) -> bool:
    directory_parts = relative_path.parts[:-1]
    if any(_tokens(part) & _DERIVED_DIRECTORY_TOKENS for part in directory_parts):
        return True
    stem = relative_path.stem
    if _tokens(stem) & _DERIVED_FILE_TOKENS:
        return True
    return _MASK_LEVEL_SUFFIX.search(stem) is not None


def _resolved_excluded_root(
    raw_root: Path, excluded_root: str | Path | None
) -> Path | None:
    if excluded_root is None:
        return None
    candidate = Path(excluded_root).resolve()
    return candidate if candidate.is_relative_to(raw_root) else None


def discover_background_sources(
    raw_dir: str | Path,
    *,
    excluded_root: str | Path | None = None,
) -> tuple[Path, ...]:
    """Discover source images deterministically without treating masks as sources.

    Discovery is recursive, does not follow directory symlinks, ignores hidden
    entries, and excludes conventional derived/mask/ROI names. Sample identity
    is the complete filename stem. Case-folded, Unicode-normalized duplicate
    stems are rejected so a manifest remains portable across filesystems.
    """
    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise InputContractError(f"BACKGROUND_RAW_ROOT_NOT_DIRECTORY: {root}")
    excluded = _resolved_excluded_root(root, excluded_root)
    sources: list[Path] = []

    for current_name, directory_names, file_names in os.walk(
        root, followlinks=False
    ):
        current = Path(current_name)
        kept_directories: list[str] = []
        for name in sorted(directory_names, key=lambda value: (value.casefold(), value)):
            candidate = current / name
            if name.startswith(".") or candidate.is_symlink():
                continue
            resolved_candidate = candidate.resolve()
            if excluded is not None and (
                resolved_candidate == excluded
                or resolved_candidate.is_relative_to(excluded)
            ):
                continue
            relative = candidate.relative_to(root)
            if _looks_derived_or_mask_like(relative / "placeholder.png"):
                continue
            kept_directories.append(name)
        directory_names[:] = kept_directories

        for name in sorted(file_names, key=lambda value: (value.casefold(), value)):
            if name.startswith("."):
                continue
            source = current / name
            if source.suffix.casefold() not in IMAGE_EXTENSIONS:
                continue
            if source.is_symlink():
                raise InputContractError(
                    f"BACKGROUND_SOURCE_SYMLINK_NOT_ALLOWED: "
                    f"{source.relative_to(root).as_posix()}"
                )
            relative = source.relative_to(root)
            if _looks_derived_or_mask_like(relative):
                continue
            sources.append(source)

    sources.sort(key=lambda path: _path_sort_key(path, root))
    if not sources:
        raise InputContractError(f"NO_BACKGROUND_SOURCE_IMAGES: {root}")

    by_sample_id: dict[str, tuple[str, Path]] = {}
    for source in sources:
        sample_id = source.stem
        if not sample_id or sample_id != sample_id.strip() or sample_id in {".", ".."}:
            raise InputContractError(
                f"INVALID_BACKGROUND_SAMPLE_ID: "
                f"{source.relative_to(root).as_posix()}"
            )
        key = _collision_key(sample_id)
        if key in by_sample_id:
            previous_id, previous_path = by_sample_id[key]
            raise InputContractError(
                "DUPLICATE_BACKGROUND_SAMPLE_ID: "
                f"{previous_id!r} ({previous_path.relative_to(root).as_posix()}) "
                f"and {sample_id!r} ({source.relative_to(root).as_posix()})"
            )
        by_sample_id[key] = (sample_id, source)
    return tuple(sources)


def _decode_rgb_bytes(
    payload: bytes, *, source_label: str
) -> tuple[np.ndarray, str]:
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            source_mode = opened.mode
            image = ImageOps.exif_transpose(opened)
            if "A" in image.mode:
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(white, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
            rgb = np.asarray(image, dtype=np.uint8)
    except Exception as exc:
        raise InputContractError(
            f"BACKGROUND_SOURCE_DECODE_FAILED: {source_label}: {exc}"
        ) from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise InputContractError(f"BACKGROUND_SOURCE_MUST_DECODE_RGB: {source_label}")
    return np.ascontiguousarray(rgb, dtype=np.uint8), source_mode


def _safe_relative_member(root: Path, relative_value: Any, field: str) -> Path:
    value = str(relative_value or "")
    pure = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or pure.is_absolute()
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise InputContractError(f"UNSAFE_{field.upper()}: {value!r}")
    candidate = root.joinpath(*pure.parts).resolve()
    if not candidate.is_relative_to(root):
        raise InputContractError(f"{field.upper()}_OUTSIDE_ROOT: {value}")
    return candidate


def _write_roi_png(path: Path, binary: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".png", dir=path.parent
    )
    temporary = Path(temporary_name)
    os.close(descriptor)
    try:
        values = np.asarray(binary, dtype=np.uint8) * 255
        Image.fromarray(values).save(temporary, format="PNG", compress_level=9)
        os.chmod(temporary, 0o644)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)


def _artifact_filename(index: int, sample_id: str) -> str:
    identity = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    return f"{index:06d}-{identity}.png"


def _dataset_fingerprint(samples: Sequence[dict[str, Any]]) -> str:
    clean_policy = _clean_zero_semantics()
    rows = [
        {
            "sample_id": str(sample["sample_id"]),
            "image_path": str(sample["image_path"]),
            "image_sha256": str(sample["image_sha256"]),
            "width": int(sample["width"]),
            "height": int(sample["height"]),
            "specimen_roi_sha256": str(sample["specimen_roi_sha256"]),
            "specimen_pixel_count": int(sample["specimen_pixel_count"]),
        }
        for sample in samples
    ]
    rows.sort(key=lambda row: (row["image_path"].casefold(), row["image_path"]))
    return stable_digest(
        {
            "schema_version": BACKGROUND_MANIFEST_SCHEMA,
            "samples": rows,
            "specimen_roi_policy": SPECIMEN_ROI_POLICY,
            "clean_zero_semantics": clean_policy,
        }
    )


@contextmanager
def _exclusive_prepare_lock(work_root: Path) -> Iterator[None]:
    lock_path = work_root / ".background_prepare.lock"
    try:
        descriptor = os.open(
            lock_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError as exc:
        raise InputContractError(f"BACKGROUND_PREPARE_LOCKED: {lock_path}") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


def _manifest_destination(
    work_root: Path, manifest_path: str | Path | None
) -> Path:
    if manifest_path is None:
        requested = work_root / BACKGROUND_MANIFEST_FILENAME
    else:
        requested = Path(manifest_path)
        if not requested.is_absolute():
            requested = work_root / requested
    if requested.suffix.casefold() != ".json":
        raise InputContractError("BACKGROUND_MANIFEST_MUST_BE_JSON")
    destination = requested.resolve()
    if not destination.is_relative_to(work_root):
        raise InputContractError(
            f"BACKGROUND_MANIFEST_OUTSIDE_WORK_ROOT: {destination}"
        )
    return destination


def _root_locator(target: Path, manifest_parent: Path) -> str:
    return Path(os.path.relpath(target, manifest_parent)).as_posix()


def resolve_background_manifest_roots(
    manifest: dict[str, Any], manifest_path: str | Path
) -> tuple[Path, Path]:
    """Resolve portable roots relative to a relocated manifest path."""
    path = Path(manifest_path).resolve()
    locator = manifest.get("root_locator")
    if not isinstance(locator, dict) or locator.get("contract") != (
        BACKGROUND_ROOT_LOCATOR_CONTRACT
    ):
        raise InputContractError("BACKGROUND_ROOT_LOCATOR_CONTRACT_MISMATCH")

    resolved: list[Path] = []
    for field in ("raw_root", "artifact_root"):
        value = str(locator.get(f"{field}_relative_to_manifest", ""))
        pure = PurePosixPath(value)
        if not value or "\\" in value or pure.is_absolute():
            raise InputContractError(
                f"BACKGROUND_ROOT_LOCATOR_INVALID: {field}={value!r}"
            )
        candidate = path.parent.joinpath(*pure.parts).resolve()
        resolved.append(candidate)
    return resolved[0], resolved[1]


def _validate_zero_semantics(sample: dict[str, Any]) -> None:
    expected = _clean_zero_semantics()
    for key in (
        "factor_scores",
        "factor_mask_paths",
        "overall_score",
        "overall_mask_path",
    ):
        if sample.get(key) != expected[key]:
            raise InputContractError(
                f"BACKGROUND_NOT_CLEAN_ZERO_FACTOR: {sample.get('sample_id', '')}/{key}"
            )
    if sample.get("source_role") != "clean" or sample.get("clean_provenance") != (
        expected["contract"]
    ):
        raise InputContractError(
            f"BACKGROUND_NOT_DECLARED_CLEAN: {sample.get('sample_id', '')}"
        )


def _validate_manifest_structure(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if manifest.get("schema_version") != BACKGROUND_MANIFEST_SCHEMA:
        raise InputContractError("BACKGROUND_MANIFEST_SCHEMA_MISMATCH")
    if manifest.get("role") != "clean_backgrounds":
        raise InputContractError("BACKGROUND_MANIFEST_ROLE_MISMATCH")
    if manifest.get("specimen_roi_policy") != SPECIMEN_ROI_POLICY:
        raise InputContractError("BACKGROUND_SPECIMEN_ROI_POLICY_MISMATCH")
    if manifest.get("specimen_roi_policy_fingerprint") != stable_digest(
        SPECIMEN_ROI_POLICY
    ):
        raise InputContractError("BACKGROUND_SPECIMEN_ROI_POLICY_FINGERPRINT_MISMATCH")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict) or manifest.get("runtime_fingerprint") != stable_digest(
        runtime
    ):
        raise InputContractError("BACKGROUND_RUNTIME_FINGERPRINT_MISMATCH")
    if manifest.get("clean_zero_semantics") != _clean_zero_semantics():
        raise InputContractError("BACKGROUND_CLEAN_ZERO_POLICY_MISMATCH")
    locator = manifest.get("root_locator")
    if not isinstance(locator, dict) or locator.get("contract") != (
        BACKGROUND_ROOT_LOCATOR_CONTRACT
    ):
        raise InputContractError("BACKGROUND_ROOT_LOCATOR_CONTRACT_MISMATCH")
    for field in ("raw_root", "artifact_root"):
        value = str(locator.get(f"{field}_relative_to_manifest", ""))
        pure = PurePosixPath(value)
        if not value or "\\" in value or pure.is_absolute():
            raise InputContractError(
                f"BACKGROUND_ROOT_LOCATOR_INVALID: {field}={value!r}"
            )
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise InputContractError("BACKGROUND_MANIFEST_SAMPLES_MUST_BE_NONEMPTY_ARRAY")
    if not all(isinstance(sample, dict) for sample in samples):
        raise InputContractError("BACKGROUND_MANIFEST_SAMPLE_MUST_BE_OBJECT")
    if manifest.get("dataset_fingerprint") != _dataset_fingerprint(samples):
        raise InputContractError("BACKGROUND_DATASET_FINGERPRINT_MISMATCH")

    identities: set[str] = set()
    paths: list[str] = []
    for sample in samples:
        sample_id = str(sample.get("sample_id", ""))
        identity = _collision_key(sample_id)
        if not sample_id or identity in identities:
            raise InputContractError(
                f"DUPLICATE_BACKGROUND_SAMPLE_ID: {sample_id!r}"
            )
        identities.add(identity)
        paths.append(str(sample.get("image_path", "")))
        _validate_zero_semantics(sample)
    if paths != sorted(paths, key=lambda value: (value.casefold(), value)):
        raise InputContractError("BACKGROUND_SAMPLES_NOT_DETERMINISTICALLY_SORTED")
    return samples


def validate_background_manifest(
    manifest: dict[str, Any],
    *,
    raw_root: str | Path | None = None,
    artifact_root: str | Path | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate a parsed background manifest and, optionally, its files.

    Optional root overrides allow the manifest and its two trees to be relocated.
    They do not alter the relocation-stable dataset fingerprint.
    """
    if not isinstance(manifest, dict):
        raise InputContractError("BACKGROUND_MANIFEST_MUST_BE_OBJECT")
    samples = _validate_manifest_structure(manifest)
    if not verify_files:
        return manifest

    source_root = Path(raw_root or str(manifest.get("raw_root", ""))).resolve()
    sealed_root = Path(
        artifact_root or str(manifest.get("artifact_root", ""))
    ).resolve()
    if not source_root.is_dir():
        raise InputContractError(f"BACKGROUND_RAW_ROOT_NOT_DIRECTORY: {source_root}")
    if not sealed_root.is_dir():
        raise InputContractError(
            f"BACKGROUND_ARTIFACT_ROOT_NOT_DIRECTORY: {sealed_root}"
        )

    for sample in samples:
        sample_id = str(sample["sample_id"])
        source = _safe_relative_member(
            source_root, sample.get("image_path"), "background_image_path"
        )
        if not source.is_file():
            raise InputContractError(f"BACKGROUND_SOURCE_MISSING: {sample_id}")
        expected_source_hash = str(sample.get("image_sha256", ""))
        try:
            payload = source.read_bytes()
        except OSError as exc:
            raise InputContractError(
                f"BACKGROUND_SOURCE_READ_FAILED: {sample_id}"
            ) from exc
        if (
            len(expected_source_hash) != 64
            or str(sample.get("source_sha256", "")) != expected_source_hash
            or hashlib.sha256(payload).hexdigest() != expected_source_hash
        ):
            raise InputContractError(f"BACKGROUND_SOURCE_HASH_MISMATCH: {sample_id}")
        rgb, _ = _decode_rgb_bytes(payload, source_label=sample_id)
        width = int(sample.get("width", 0))
        height = int(sample.get("height", 0))
        if (
            (rgb.shape[1], rgb.shape[0]) != (width, height)
            or int(sample.get("image_width", 0)) != width
            or int(sample.get("image_height", 0)) != height
            or sample.get("image_mode") != "RGB"
        ):
            raise InputContractError(
                f"BACKGROUND_SOURCE_DIMENSION_OR_MODE_MISMATCH: {sample_id}"
            )
        if sample.get("specimen_roi_source_sha256") != expected_source_hash:
            raise InputContractError(
                f"BACKGROUND_ROI_SOURCE_HASH_MISMATCH: {sample_id}"
            )
        roi_path = _safe_relative_member(
            sealed_root,
            sample.get("specimen_roi_path"),
            "background_specimen_roi_path",
        )
        relative_roi = roi_path.relative_to(sealed_root).as_posix()
        load_sealed_production_specimen_roi(
            sealed_root,
            relative_roi,
            expected_size=(width, height),
            expected_file_sha256=str(sample.get("specimen_roi_file_sha256", "")),
            expected_canonical_sha256=str(sample.get("specimen_roi_sha256", "")),
            expected_pixel_count=int(sample.get("specimen_pixel_count", 0)),
            expected_policy_id=str(sample.get("specimen_roi_policy_id", "")),
        )
    return manifest


def validate_background_manifest_value(
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Validate only the in-memory v1 structure and relocation-stable digest."""
    return validate_background_manifest(manifest, verify_files=False)


def load_background_manifest(
    manifest_path: str | Path,
    *,
    raw_root: str | Path | None = None,
    artifact_root: str | Path | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Load a background-only manifest and validate its sealed contract."""
    path = Path(manifest_path).resolve()
    try:
        value = read_json(path)
    except (OSError, ValueError) as exc:
        raise InputContractError(f"BACKGROUND_MANIFEST_READ_FAILED: {path}") from exc
    if not isinstance(value, dict):
        raise InputContractError("BACKGROUND_MANIFEST_MUST_BE_OBJECT")
    effective_raw_root, effective_artifact_root = resolve_background_manifest_roots(
        value, path
    )
    selected_raw_root = (
        Path(raw_root).resolve() if raw_root is not None else effective_raw_root
    )
    selected_artifact_root = (
        Path(artifact_root).resolve()
        if artifact_root is not None
        else effective_artifact_root
    )
    validated = validate_background_manifest(
        value,
        raw_root=selected_raw_root,
        artifact_root=selected_artifact_root,
        verify_files=verify_files,
    )
    runtime_manifest = dict(validated)
    runtime_manifest["raw_root"] = selected_raw_root.as_posix()
    runtime_manifest["artifact_root"] = selected_artifact_root.as_posix()
    return runtime_manifest


def prepare_background_manifest(
    raw_dir: str | Path,
    work_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare a source-only Normal dataset as clean synthesis backgrounds.

    Source files are never modified. A sealed specimen ROI tree and a v1
    manifest are published under ``work_dir``. Existing output paths are a
    hard error; this function never replaces a prior manifest or ROI artifact.
    """
    raw_root = Path(raw_dir).resolve()
    if not raw_root.is_dir():
        raise InputContractError(f"BACKGROUND_RAW_ROOT_NOT_DIRECTORY: {raw_root}")
    requested_work = Path(work_dir)
    requested_work.mkdir(parents=True, exist_ok=True)
    work_root = requested_work.resolve()
    if not work_root.is_dir():
        raise InputContractError(f"BACKGROUND_WORK_ROOT_NOT_DIRECTORY: {work_root}")
    if work_root == raw_root:
        raise InputContractError("BACKGROUND_WORK_ROOT_MUST_DIFFER_FROM_RAW_ROOT")

    destination = _manifest_destination(work_root, manifest_path)
    artifact_root = (work_root / BACKGROUND_ARTIFACT_DIRECTORY).resolve()
    if not artifact_root.is_relative_to(work_root):
        raise InputContractError("BACKGROUND_ARTIFACT_ROOT_OUTSIDE_WORK_ROOT")

    with _exclusive_prepare_lock(work_root):
        if destination.exists() or destination.is_symlink():
            raise InputContractError(
                f"BACKGROUND_MANIFEST_ALREADY_EXISTS: {destination}"
            )
        if artifact_root.exists() or artifact_root.is_symlink():
            raise InputContractError(
                f"BACKGROUND_ARTIFACT_ROOT_ALREADY_EXISTS: {artifact_root}"
            )

        sources = discover_background_sources(raw_root, excluded_root=work_root)
        staging = Path(
            tempfile.mkdtemp(prefix=".background-artifacts.tmp-", dir=work_root)
        )
        artifact_root_created = False
        manifest_publish_attempted = False
        manifest_published = False
        committed = False
        manifest_for_publish: dict[str, Any] | None = None
        validated_manifest: dict[str, Any] | None = None
        samples: list[dict[str, Any]] = []
        captured_hashes: list[tuple[Path, str]] = []
        try:
            for index, source in enumerate(sources):
                relative_image = source.relative_to(raw_root).as_posix()
                sample_id = source.stem
                try:
                    payload = source.read_bytes()
                except OSError as exc:
                    raise InputContractError(
                        f"BACKGROUND_SOURCE_READ_FAILED: {relative_image}"
                    ) from exc
                source_hash = hashlib.sha256(payload).hexdigest()
                rgb, source_mode = _decode_rgb_bytes(
                    payload, source_label=relative_image
                )
                height, width = rgb.shape[:2]
                roi = load_production_specimen_roi_bytes(
                    payload,
                    expected_size=(width, height),
                    source_label=relative_image,
                )
                pixel_count = int(np.count_nonzero(roi))
                if pixel_count <= 0:
                    raise InputContractError(
                        f"BACKGROUND_SPECIMEN_ROI_EMPTY: {relative_image}"
                    )
                relative_roi = (
                    Path("specimen_rois") / _artifact_filename(index, sample_id)
                ).as_posix()
                staged_roi = staging / relative_roi
                _write_roi_png(staged_roi, roi)
                file_hash = sha256_file(staged_roi)
                canonical_hash = specimen_roi_sha256(roi)
                sealed = load_specimen_roi(
                    staged_roi,
                    expected_size=(width, height),
                    expected_sha256=file_hash,
                )
                if (
                    int(np.count_nonzero(sealed)) != pixel_count
                    or specimen_roi_sha256(sealed) != canonical_hash
                ):
                    raise InputContractError(
                        f"BACKGROUND_SPECIMEN_ROI_SEAL_MISMATCH: {relative_image}"
                    )

                zero = _clean_zero_semantics()
                samples.append(
                    {
                        "sample_id": sample_id,
                        "image_path": relative_image,
                        "image_sha256": source_hash,
                        "source_sha256": source_hash,
                        "width": width,
                        "height": height,
                        "image_width": width,
                        "image_height": height,
                        "image_mode": "RGB",
                        "source_mode": source_mode,
                        "source_role": "clean",
                        "clean_provenance": zero["contract"],
                        "factor_scores": dict(zero["factor_scores"]),
                        "factor_mask_paths": dict(zero["factor_mask_paths"]),
                        "overall_score": zero["overall_score"],
                        "overall_mask_path": zero["overall_mask_path"],
                        "specimen_roi_path": relative_roi,
                        "specimen_roi_file_sha256": file_hash,
                        "specimen_roi_sha256": canonical_hash,
                        "specimen_pixel_count": pixel_count,
                        "specimen_roi_policy_id": str(
                            SPECIMEN_ROI_POLICY["policy_id"]
                        ),
                        "specimen_roi_source_sha256": source_hash,
                    }
                )
                captured_hashes.append((source, source_hash))

            # Refuse to publish an ROI derived from bytes that changed during
            # the preparation transaction.
            for source, expected_hash in captured_hashes:
                if sha256_file(source) != expected_hash:
                    raise InputContractError(
                        "BACKGROUND_SOURCE_CHANGED_DURING_PREPARE: "
                        f"{source.relative_to(raw_root).as_posix()}"
                    )

            samples.sort(
                key=lambda sample: (
                    str(sample["image_path"]).casefold(),
                    str(sample["image_path"]),
                )
            )
            runtime = production_roi_runtime()
            manifest = {
                "schema_version": BACKGROUND_MANIFEST_SCHEMA,
                "role": "clean_backgrounds",
                "raw_root": raw_root.as_posix(),
                "artifact_root": artifact_root.as_posix(),
                "root_locator": {
                    "contract": BACKGROUND_ROOT_LOCATOR_CONTRACT,
                    "raw_root_relative_to_manifest": _root_locator(
                        raw_root, destination.parent
                    ),
                    "artifact_root_relative_to_manifest": _root_locator(
                        artifact_root, destination.parent
                    ),
                },
                "dataset_fingerprint": _dataset_fingerprint(samples),
                "specimen_roi_policy": dict(SPECIMEN_ROI_POLICY),
                "specimen_roi_policy_fingerprint": stable_digest(
                    SPECIMEN_ROI_POLICY
                ),
                "runtime": runtime,
                "runtime_fingerprint": stable_digest(runtime),
                "clean_zero_semantics": _clean_zero_semantics(),
                "summary": {
                    "sample_count": len(samples),
                    "clean_background_count": len(samples),
                    "factor_mask_count": 0,
                },
                "samples": samples,
            }
            manifest_for_publish = manifest
            _validate_manifest_structure(manifest)

            # Create the final root exclusively, then publish its complete ROI
            # directory. The JSON manifest is linked into place last.
            artifact_root.mkdir(mode=0o755, exist_ok=False)
            artifact_root_created = True
            (staging / "specimen_rois").rename(artifact_root / "specimen_rois")
            try:
                manifest_publish_attempted = True
                write_json_new_atomic(destination, manifest)
            except FileExistsError as exc:
                raise InputContractError(
                    f"BACKGROUND_MANIFEST_ALREADY_EXISTS: {destination}"
                ) from exc
            manifest_published = True
            validated_manifest = load_background_manifest(destination)
            committed = True
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if not committed:
                if manifest_published:
                    destination.unlink(missing_ok=True)
                elif manifest_publish_attempted and destination.is_file():
                    # ``write_json_new_atomic`` normally cannot fail after its
                    # hard-link publication. If the filesystem reports a late
                    # error, remove only a byte-for-byte parse-equivalent file
                    # produced by this transaction.
                    try:
                        published_value = read_json(destination)
                    except (OSError, ValueError):
                        published_value = None
                    if published_value == manifest_for_publish:
                        destination.unlink(missing_ok=True)
                if artifact_root_created:
                    shutil.rmtree(artifact_root, ignore_errors=True)

        if validated_manifest is None:
            raise InputContractError("BACKGROUND_ARTIFACT_PUBLISH_FAILED")
        return validated_manifest
