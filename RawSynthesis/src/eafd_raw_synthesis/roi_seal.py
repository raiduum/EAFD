from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image

from .constants import (
    ALL_MASK_TYPES,
    SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256,
    SPECIMEN_ROI_DINO_EXCEPTION_CANONICAL_SHA256,
    SPECIMEN_ROI_POLICY,
)
from .errors import InputContractError
from .mask_io import load_specimen_roi
from .specimen_roi import (
    PRODUCTION_ROI_RUNTIME_KEYS,
    load_production_specimen_roi_bytes,
    production_roi_runtime,
    specimen_roi_sha256,
)
from .utils import (
    read_json,
    relative_posix,
    sha256_file,
    stable_digest,
    write_json_new_atomic,
)


def _manifest_specimen_pixel_count(rows: list[dict[str, Any]]) -> int | None:
    estimates: list[int] = []
    for row in rows:
        for count_key, ratio_key in (
            ("emitted_black_pixel_count", "emitted_black_pixel_ratio_specimen"),
            ("candidate_black_pixel_count", "candidate_black_pixel_ratio_specimen"),
        ):
            count = int(row.get(count_key, 0) or 0)
            ratio = float(row.get(ratio_key, 0.0) or 0.0)
            if count > 0 and ratio > 0.0:
                estimates.append(int(round(count / ratio)))
    if not estimates:
        return None
    if max(estimates) - min(estimates) > 1:
        raise InputContractError("INCONSISTENT_SPECIMEN_DENOMINATOR")
    return int(round(sum(estimates) / len(estimates)))


def _exclusive_flags() -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return flags


def _open_new_regular_file(path: Path, *, mode: int = 0o600) -> int:
    try:
        descriptor = os.open(path, _exclusive_flags(), mode)
    except OSError as exc:
        raise InputContractError(f"PRODUCTION_ROI_EXCLUSIVE_CREATE_FAILED: {path}") from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        path.unlink(missing_ok=True)
        raise InputContractError(f"PRODUCTION_ROI_OUTPUT_NOT_REGULAR: {path}")
    return descriptor


def _write_new_roi(path: Path, binary: np.ndarray) -> None:
    """Write a new staged ROI without following or replacing any path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = _open_new_regular_file(path)
    values = np.asarray(binary, dtype=np.uint8) * 255
    try:
        with os.fdopen(descriptor, "wb") as handle:
            Image.fromarray(values, mode="L").save(handle, format="PNG")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _validated_source_runtime(
    dependency: dict[str, Any],
    raw_filename: str,
) -> dict[str, str]:
    try:
        declared = dependency["pipeline"]["runtime"]
    except (KeyError, TypeError) as exc:
        raise InputContractError(
            f"PRODUCTION_ROI_SOURCE_RUNTIME_MISSING: {raw_filename}"
        ) from exc
    if not isinstance(declared, dict):
        raise InputContractError(
            f"PRODUCTION_ROI_SOURCE_RUNTIME_INVALID: {raw_filename}"
        )
    current = production_roi_runtime()
    normalized = {
        key: str(declared.get(key, "")) for key in PRODUCTION_ROI_RUNTIME_KEYS
    }
    if normalized != current:
        raise InputContractError(
            f"PRODUCTION_ROI_PRODUCER_RUNTIME_MISMATCH: {raw_filename}: "
            f"declared={stable_digest(normalized)}, current={stable_digest(current)}"
        )
    return current


def _validated_generator_source(
    dependency: dict[str, Any],
    raw_filename: str,
) -> str:
    try:
        source_sha256 = str(
            dependency["pipeline"]["artifacts"]["specimen_roi"]["sha256"]
        )
    except (KeyError, TypeError) as exc:
        raise InputContractError(
            f"PRODUCTION_ROI_GENERATOR_SOURCE_MISSING: {raw_filename}"
        ) from exc
    if source_sha256 != SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256:
        raise InputContractError(
            f"PRODUCTION_ROI_GENERATOR_SOURCE_MISMATCH: {raw_filename}"
        )
    return source_sha256


def _resolve_dependency_artifact(root: Path, attested_path: str) -> Path:
    candidate = Path(attested_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    portable_parts = PurePosixPath(attested_path.replace("\\", "/")).parts
    if (
        not candidate.is_file()
        or not candidate.resolve().is_relative_to(root)
    ) and ".eafd_batch" in portable_parts:
        index = portable_parts.index(".eafd_batch")
        candidate = root.joinpath(*portable_parts[index:])
    if not candidate.is_file() or not candidate.resolve().is_relative_to(root):
        raise InputContractError(
            f"PRODUCTION_ROI_GEOMETRY_AUTHORITY_MISSING: {attested_path}"
        )
    return candidate.resolve()


def _validate_independent_geometry_authority(
    root: Path,
    dependency: dict[str, Any],
    binary: np.ndarray,
    *,
    raw_filename: str,
    raw_sha256: str,
    expected_size: tuple[int, int],
) -> None:
    """Reject same-area geometry drift using an independent sealed authority."""
    try:
        dino = dependency["dino"]
        dino_path = str(dino["specimen_roi_path"])
        dino_sha256 = str(dino["specimen_roi_sha256"])
        if (
            str(dino["raw_sha256"]) != raw_sha256
            or int(dino["width"]) != expected_size[0]
            or int(dino["height"]) != expected_size[1]
        ):
            raise InputContractError(
                f"PRODUCTION_ROI_GEOMETRY_AUTHORITY_MISMATCH: {raw_filename}"
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise InputContractError(
            f"PRODUCTION_ROI_GEOMETRY_AUTHORITY_MISSING: {raw_filename}"
        ) from exc
    authority_path = _resolve_dependency_artifact(root, dino_path)
    authority = load_specimen_roi(
        authority_path,
        expected_size=expected_size,
        expected_sha256=dino_sha256,
    )
    if np.array_equal(binary, authority):
        return
    canonical_sha256 = specimen_roi_sha256(binary)
    if (
        SPECIMEN_ROI_DINO_EXCEPTION_CANONICAL_SHA256.get(raw_sha256)
        != canonical_sha256
    ):
        raise InputContractError(
            f"PRODUCTION_ROI_GEOMETRY_NOT_INDEPENDENTLY_ATTESTED: {raw_filename}"
        )


def seal_production_rois(
    raw_root: str | Path,
    annotation_manifest_path: str | Path,
    output_manifest_path: str | Path,
    *,
    artifact_directory: str | Path = ".eafd_batch/production_nominal_roi_v1",
) -> dict[str, Any]:
    """Persist producer-side ROI geometry and add immutable attestations.

    Sealing is a one-time migration in the original annotation runtime.  All
    artifacts are written to an isolated staging directory and published only
    after every sample validates.  Existing seals and artifact directories are
    deliberately refused so another architecture cannot silently replace the
    geometry authority.
    """
    root = Path(raw_root).resolve()
    source_manifest = Path(annotation_manifest_path).resolve()
    requested_destination_manifest = Path(output_manifest_path)
    if requested_destination_manifest.is_symlink():
        raise InputContractError("ROI_SEAL_OUTPUT_MANIFEST_MUST_NOT_BE_SYMLINK")
    destination_manifest = requested_destination_manifest.resolve()
    if not root.is_dir():
        raise InputContractError("RAW_ROOT_MUST_BE_DIRECTORY")
    if not source_manifest.is_file():
        raise InputContractError("ANNOTATION_MANIFEST_MISSING")
    if source_manifest == destination_manifest:
        raise InputContractError("ROI_SEAL_OUTPUT_MANIFEST_MUST_DIFFER_FROM_INPUT")
    if destination_manifest.suffix.casefold() != ".json":
        raise InputContractError("ROI_SEAL_OUTPUT_MANIFEST_MUST_BE_JSON")
    if destination_manifest.exists() or destination_manifest.is_symlink():
        raise InputContractError("ROI_SEAL_OUTPUT_MANIFEST_ALREADY_EXISTS")

    requested_artifact_root = Path(artifact_directory)
    if not requested_artifact_root.is_absolute():
        requested_artifact_root = root / requested_artifact_root
    if requested_artifact_root.is_symlink():
        raise InputContractError("PRODUCTION_ROI_ARTIFACT_DIR_MUST_NOT_BE_SYMLINK")
    artifact_root = requested_artifact_root.resolve()
    requested_batch_root = root / ".eafd_batch"
    if requested_batch_root.is_symlink():
        raise InputContractError("PRODUCTION_ROI_BATCH_DIR_MUST_NOT_BE_SYMLINK")
    batch_root = requested_batch_root.resolve()
    if (
        batch_root == root
        or not batch_root.is_relative_to(root)
        or artifact_root == batch_root
        or not artifact_root.is_relative_to(batch_root)
        or requested_artifact_root.parent.resolve() != batch_root
    ):
        raise InputContractError(
            "PRODUCTION_ROI_ARTIFACT_DIR_MUST_BE_DEDICATED_BATCH_SUBDIR"
        )
    if destination_manifest.is_relative_to(batch_root):
        raise InputContractError(
            "ROI_SEAL_OUTPUT_MANIFEST_MUST_NOT_USE_BATCH_INTERNAL_PATH"
        )
    if _paths_overlap(artifact_root, source_manifest) or _paths_overlap(
        artifact_root, destination_manifest
    ):
        raise InputContractError("PRODUCTION_ROI_ARTIFACT_PATH_COLLISION")
    if artifact_root.exists() or artifact_root.is_symlink():
        raise InputContractError("PRODUCTION_ROI_ARTIFACT_DIR_ALREADY_EXISTS")

    rows = read_json(source_manifest)
    if not isinstance(rows, list) or not rows:
        raise InputContractError("ANNOTATION_MANIFEST_MUST_BE_NONEMPTY_LIST")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    copied_rows: list[dict[str, Any]] = []
    for source_row in rows:
        if not isinstance(source_row, dict):
            raise InputContractError("ANNOTATION_ROW_MUST_BE_OBJECT")
        row = dict(source_row)
        raw_filename = str(row.get("raw_filename", ""))
        if (
            not raw_filename
            or Path(raw_filename).name != raw_filename
            or "/" in raw_filename
            or "\\" in raw_filename
        ):
            raise InputContractError(
                f"ROI_SEAL_REQUIRES_FLAT_RAW_FILENAME: {raw_filename}"
            )
        copied_rows.append(row)
        grouped[raw_filename].append(row)

    artifact_names: set[str] = set()
    for raw_filename in grouped:
        artifact_name = f"{Path(raw_filename).stem}.png"
        if artifact_name.casefold() in artifact_names:
            raise InputContractError(
                f"PRODUCTION_ROI_ARTIFACT_NAME_COLLISION: {artifact_name}"
            )
        artifact_names.add(artifact_name.casefold())

    artifact_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = artifact_root.with_name(f".{artifact_root.name}.seal.lock")
    lock_descriptor = _open_new_regular_file(lock_path)
    staging_root: Path | None = None
    published = False
    try:
        if artifact_root.exists() or artifact_root.is_symlink():
            raise InputContractError("PRODUCTION_ROI_ARTIFACT_DIR_ALREADY_EXISTS")
        staging_root = Path(
            tempfile.mkdtemp(
                prefix=f".{artifact_root.name}.staging-",
                dir=artifact_root.parent,
            )
        ).resolve()

        total_bytes = 0
        artifact_count = 0
        policy_fingerprint = stable_digest(SPECIMEN_ROI_POLICY)
        for raw_filename in sorted(grouped, key=str.casefold):
            sample_rows = grouped[raw_filename]
            factors = {str(row.get("factor", "")) for row in sample_rows}
            if len(sample_rows) != len(ALL_MASK_TYPES) or factors != set(ALL_MASK_TYPES):
                raise InputContractError(
                    f"INCOMPLETE_ANNOTATION_ROWS_FOR_ROI_SEAL: {raw_filename}"
                )
            image_path = (root / raw_filename).resolve()
            if not image_path.is_file() or not image_path.is_relative_to(root):
                raise InputContractError(f"MISSING_SOURCE_FOR_ROI_SEAL: {raw_filename}")
            if _paths_overlap(image_path, artifact_root):
                raise InputContractError(
                    f"PRODUCTION_ROI_SOURCE_ARTIFACT_COLLISION: {raw_filename}"
                )
            raw_hashes = {str(row.get("raw_source_sha256", "")) for row in sample_rows}
            widths = {int(row.get("raw_width", -1)) for row in sample_rows}
            heights = {int(row.get("raw_height", -1)) for row in sample_rows}
            if len(raw_hashes) != 1 or len(widths) != 1 or len(heights) != 1:
                raise InputContractError(
                    f"NON_UNIFORM_SOURCE_ATTESTATION_FOR_ROI_SEAL: {raw_filename}"
                )
            raw_sha256 = next(iter(raw_hashes))
            width = next(iter(widths))
            height = next(iter(heights))
            try:
                source_bytes = image_path.read_bytes()
            except OSError as exc:
                raise InputContractError(
                    f"SOURCE_READ_FAILED_FOR_ROI_SEAL: {raw_filename}"
                ) from exc
            if hashlib.sha256(source_bytes).hexdigest() != raw_sha256:
                raise InputContractError(
                    f"RAW_HASH_MISMATCH_FOR_ROI_SEAL: {raw_filename}"
                )

            dependencies: list[dict[str, Any]] = []
            for row in sample_rows:
                try:
                    dependency = json.loads(str(row["dependency_attestation_json"]))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise InputContractError(
                        f"DEPENDENCY_ATTESTATION_MISSING_FOR_ROI_SEAL: {raw_filename}"
                    ) from exc
                if not isinstance(dependency, dict):
                    raise InputContractError(
                        f"DEPENDENCY_ATTESTATION_INVALID_FOR_ROI_SEAL: {raw_filename}"
                    )
                if "production_roi" in dependency:
                    raise InputContractError(
                        f"PRODUCTION_ROI_ALREADY_SEALED: {raw_filename}"
                    )
                dependencies.append(dependency)
            if len({stable_digest(value) for value in dependencies}) != 1:
                raise InputContractError(
                    f"NON_UNIFORM_DEPENDENCY_FOR_ROI_SEAL: {raw_filename}"
                )
            producer_runtime = _validated_source_runtime(
                dependencies[0], raw_filename
            )
            generator_source_sha256 = _validated_generator_source(
                dependencies[0], raw_filename
            )

            binary = load_production_specimen_roi_bytes(
                source_bytes,
                expected_size=(width, height),
                source_label=raw_filename,
            )
            pixel_count = int(np.count_nonzero(binary))
            denominator = _manifest_specimen_pixel_count(sample_rows)
            if denominator is not None and pixel_count != denominator:
                raise InputContractError(
                    f"SPECIMEN_DENOMINATOR_ROI_MISMATCH: {raw_filename}: "
                    f"manifest={denominator}, producer_roi={pixel_count}"
                )
            _validate_independent_geometry_authority(
                root,
                dependencies[0],
                binary,
                raw_filename=raw_filename,
                raw_sha256=raw_sha256,
                expected_size=(width, height),
            )

            artifact_name = f"{Path(raw_filename).stem}.png"
            staged_path = staging_root / artifact_name
            final_path = artifact_root / artifact_name
            _write_new_roi(staged_path, binary)
            file_sha256 = sha256_file(staged_path)
            canonical_sha256 = specimen_roi_sha256(binary)
            attestation = {
                "policy_id": str(SPECIMEN_ROI_POLICY["policy_id"]),
                "generator_policy_fingerprint": policy_fingerprint,
                "generator_source_sha256": generator_source_sha256,
                "producer_runtime": producer_runtime,
                "producer_runtime_fingerprint": stable_digest(producer_runtime),
                "producer_runtime_authority": "annotation_pipeline_runtime",
                "path": relative_posix(final_path, root),
                "file_sha256": file_sha256,
                "canonical_sha256": canonical_sha256,
                "pixel_count": pixel_count,
                "raw_sha256": raw_sha256,
                "width": width,
                "height": height,
            }
            for row, dependency in zip(sample_rows, dependencies, strict=True):
                dependency["production_roi"] = attestation
                row["dependency_attestation_json"] = json.dumps(
                    dependency,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            artifact_count += 1
            total_bytes += staged_path.stat().st_size

        if artifact_root.exists() or artifact_root.is_symlink():
            raise InputContractError("PRODUCTION_ROI_ARTIFACT_DIR_ALREADY_EXISTS")
        staging_root.rename(artifact_root)
        staging_root = None
        published = True
        try:
            write_json_new_atomic(destination_manifest, copied_rows)
        except BaseException as exc:
            published = False
            shutil.rmtree(artifact_root)
            if isinstance(exc, FileExistsError):
                raise InputContractError(
                    "ROI_SEAL_OUTPUT_MANIFEST_ALREADY_EXISTS"
                ) from exc
            raise
    finally:
        if staging_root is not None and staging_root.is_dir():
            shutil.rmtree(staging_root)
        os.close(lock_descriptor)
        lock_path.unlink(missing_ok=True)

    if not published:
        raise InputContractError("PRODUCTION_ROI_PUBLICATION_FAILED")
    return {
        "schema_version": "eafd.production_roi_seal_summary.v2",
        "raw_root": root.as_posix(),
        "source_manifest": source_manifest.as_posix(),
        "output_manifest": destination_manifest.as_posix(),
        "output_manifest_sha256": sha256_file(destination_manifest),
        "artifact_directory": relative_posix(artifact_root, root),
        "artifact_count": artifact_count,
        "artifact_bytes": total_bytes,
        "policy": dict(SPECIMEN_ROI_POLICY),
        "generator_policy_fingerprint": stable_digest(SPECIMEN_ROI_POLICY),
        "generator_source_sha256": SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256,
        "producer_runtime": production_roi_runtime(),
        "producer_runtime_fingerprint": stable_digest(production_roi_runtime()),
    }
