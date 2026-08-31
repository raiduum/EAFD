from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .constants import ALL_MASK_TYPES, SPECIMEN_ROI_POLICY
from .errors import InputContractError
from .specimen_roi import (
    load_production_specimen_roi,
    specimen_roi_sha256,
)
from .utils import read_json, relative_posix, sha256_file, stable_digest, write_json_atomic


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


def _write_roi_atomic(path: Path, binary: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    values = np.asarray(binary, dtype=np.uint8) * 255
    with temporary.open("wb") as handle:
        Image.fromarray(values, mode="L").save(handle, format="PNG")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def seal_production_rois(
    raw_root: str | Path,
    annotation_manifest_path: str | Path,
    output_manifest_path: str | Path,
    *,
    artifact_directory: str | Path = ".eafd_batch/production_nominal_roi_v1",
) -> dict[str, Any]:
    """Persist producer-side ROI geometry and add immutable attestations.

    The output manifest is written only after every source ROI reproduces the
    existing integer specimen denominator.  The input manifest is never
    overwritten implicitly.
    """
    root = Path(raw_root).resolve()
    source_manifest = Path(annotation_manifest_path).resolve()
    destination_manifest = Path(output_manifest_path).resolve()
    rows = read_json(source_manifest)
    if not isinstance(rows, list) or not rows:
        raise InputContractError("ANNOTATION_MANIFEST_MUST_BE_NONEMPTY_LIST")

    artifact_root = Path(artifact_directory)
    if not artifact_root.is_absolute():
        artifact_root = root / artifact_root
    artifact_root = artifact_root.resolve()
    if not artifact_root.is_relative_to(root):
        raise InputContractError("PRODUCTION_ROI_ARTIFACT_DIR_OUTSIDE_RAW_ROOT")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    copied_rows: list[dict[str, Any]] = []
    for source_row in rows:
        if not isinstance(source_row, dict):
            raise InputContractError("ANNOTATION_ROW_MUST_BE_OBJECT")
        row = dict(source_row)
        copied_rows.append(row)
        grouped[str(row.get("raw_filename", ""))].append(row)

    total_bytes = 0
    artifact_count = 0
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
        if sha256_file(image_path) != raw_sha256:
            raise InputContractError(f"RAW_HASH_MISMATCH_FOR_ROI_SEAL: {raw_filename}")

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
            dependencies.append(dependency)
        if len({stable_digest(value) for value in dependencies}) != 1:
            raise InputContractError(
                f"NON_UNIFORM_DEPENDENCY_FOR_ROI_SEAL: {raw_filename}"
            )

        binary = load_production_specimen_roi(
            image_path,
            expected_size=(width, height),
        )
        pixel_count = int(np.count_nonzero(binary))
        denominator = _manifest_specimen_pixel_count(sample_rows)
        if denominator is not None and pixel_count != denominator:
            raise InputContractError(
                f"SPECIMEN_DENOMINATOR_ROI_MISMATCH: {raw_filename}: "
                f"manifest={denominator}, producer_roi={pixel_count}"
            )
        artifact_path = artifact_root / f"{Path(raw_filename).stem}.png"
        _write_roi_atomic(artifact_path, binary)
        file_sha256 = sha256_file(artifact_path)
        canonical_sha256 = specimen_roi_sha256(binary)
        relative_path = relative_posix(artifact_path, root)
        attestation = {
            "policy_id": str(SPECIMEN_ROI_POLICY["policy_id"]),
            "path": relative_path,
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
        total_bytes += artifact_path.stat().st_size

    write_json_atomic(destination_manifest, copied_rows)
    return {
        "schema_version": "eafd.production_roi_seal_summary.v1",
        "raw_root": root.as_posix(),
        "source_manifest": source_manifest.as_posix(),
        "output_manifest": destination_manifest.as_posix(),
        "output_manifest_sha256": sha256_file(destination_manifest),
        "artifact_directory": relative_posix(artifact_root, root),
        "artifact_count": artifact_count,
        "artifact_bytes": total_bytes,
        "policy": dict(SPECIMEN_ROI_POLICY),
    }
