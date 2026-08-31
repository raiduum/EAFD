from __future__ import annotations

import math
import json
import re
from collections import defaultdict
from pathlib import Path, PurePath, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .constants import (
    ALL_MASK_TYPES,
    FACTORS,
    IMAGE_EXTENSIONS,
    OVERALL_MASK,
    SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256,
    SPECIMEN_ROI_POLICY,
)
from .errors import InputContractError
from .evidence import (
    aggregate_score,
    area_score,
    evaluate_connected_microcrack,
    score_level,
)
from .mask_io import decode_binary_mask, load_specimen_roi
from .records import MaskRecord, ParsedName, RawSampleRecord
from .specimen_roi import (
    PRODUCTION_ROI_RUNTIME_KEYS,
    load_sealed_production_specimen_roi,
)
from .utils import read_json, relative_posix, sha256_file, stable_digest, write_json_atomic


_SAMPLE = r"(?P<sample>-?\d+_\d+_\d+)"
_FACTOR = "|".join(ALL_MASK_TYPES)
_MASK_RE = re.compile(
    rf"^{_SAMPLE}_(?P<factor>{_FACTOR})_(?P<level>H|M|L)$"
)
_ORIGINAL_RE = re.compile(rf"^{_SAMPLE}$")
_COPY_RE = re.compile(r"^(?P<base>.*)\((?P<copy>\d+)\)$")
_LEGACY_TOKENS = (
    "paste_film_continuity_loss",
    "plate_layer_delamination",
    "granulation_powdering",
    "connected_microcracks",
    "irregular_surface_loss",
    "early_frost_damage_area",
)
_UNIFORM_PROVENANCE_KEYS = (
    "run_id",
    "method",
    "algorithm_version",
    "label_provenance_policy",
    "pipeline_contract_sha256",
    "model_policy_sha256",
)


def parse_flat_filename(path: str | Path) -> ParsedName:
    source = Path(path)
    if source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise InputContractError(f"UNSUPPORTED_EXTENSION: {source.name}")
    logical_stem = source.stem
    mask_match = _MASK_RE.fullmatch(logical_stem)
    if mask_match:
        sample_id = mask_match.group("sample")
        temperature, condition, specimen = (int(part) for part in sample_id.split("_"))
        return ParsedName(
            role="mask",
            sample_id=sample_id,
            temperature_c=temperature,
            condition_token=condition,
            specimen_token=specimen,
            factor=mask_match.group("factor"),
            level=mask_match.group("level"),
        )

    copy_index: int | None = None
    copy_match = _COPY_RE.fullmatch(logical_stem)
    if copy_match:
        logical_stem = copy_match.group("base")
        copy_index = int(copy_match.group("copy"))
    original_match = _ORIGINAL_RE.fullmatch(logical_stem)
    if original_match:
        sample_id = original_match.group("sample")
        temperature, condition, specimen = (int(part) for part in sample_id.split("_"))
        return ParsedName(
            role="original",
            sample_id=sample_id,
            temperature_c=temperature,
            condition_token=condition,
            specimen_token=specimen,
            copy_index=copy_index,
        )
    raise InputContractError(f"UNRECOGNIZED_FILENAME: {source.name}")


def _safe_filename(value: Any, field: str) -> str:
    name = str(value or "")
    if not name or PurePath(name).name != name or "/" in name or "\\" in name:
        raise InputContractError(f"UNSAFE_{field.upper()}: {name!r}")
    return name


def _image_metadata(path: Path) -> tuple[int, int, str]:
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            width, height = image.size
            mode = image.mode
    except Exception as exc:
        raise InputContractError(f"DECODE_FAILED: {path}: {exc}") from exc
    return width, height, mode


def _manifest_path(
    root: Path, config: dict[str, Any], annotation_manifest_path: str | Path | None
) -> Path:
    if annotation_manifest_path is not None:
        path = Path(annotation_manifest_path).resolve()
    else:
        path = root / str(
            config["index"].get(
                "annotation_manifest_filename", "EAFD_all_mask_manifest.json"
            )
        )
        if not path.is_file():
            alternatives = sorted(root.glob("EAFD_*_mask_manifest.json"))
            if len(alternatives) == 1:
                path = alternatives[0]
            elif len(alternatives) > 1:
                raise InputContractError(
                    "AMBIGUOUS_ANNOTATION_MANIFEST: pass --annotation-manifest"
                )
    if not path.is_file():
        raise InputContractError(
            "ANNOTATION_MANIFEST_REQUIRED: pass --annotation-manifest or place "
            f"EAFD_all_mask_manifest.json in {root}"
        )
    return path


def _expected_level(score: float) -> str | None:
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise InputContractError(f"INVALID_SCORE: {score!r}")
    return score_level(score)


def _specimen_pixel_count(rows: list[dict[str, Any]]) -> int | None:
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


def _resolve_dependency_path(root: Path, attested_path: str) -> Path:
    """Resolve a sealed artifact after a whole raw directory is relocated."""
    candidate = Path(attested_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    portable_parts = PurePosixPath(attested_path.replace("\\", "/")).parts
    if (
        not candidate.is_file()
        or not candidate.resolve().is_relative_to(root.resolve())
    ) and ".eafd_batch" in portable_parts:
        index = portable_parts.index(".eafd_batch")
        candidate = root.joinpath(*portable_parts[index:])
    if (
        not candidate.is_file()
        or not candidate.resolve().is_relative_to(root.resolve())
    ):
        raise InputContractError(
            f"SEALED_DEPENDENCY_MISSING_OR_OUTSIDE_RAW_ROOT: {attested_path}"
        )
    return candidate


def _validate_attested_dino_roi(
    root: Path,
    rows: list[dict[str, Any]],
    *,
    expected_size: tuple[int, int],
    expected_raw_sha256: str,
) -> tuple[str, str]:
    """Validate the DINO QA artifact without using it as production geometry."""
    paths: set[str] = set()
    hashes: set[str] = set()
    for row in rows:
        try:
            dependency = json.loads(str(row["dependency_attestation_json"]))
            dino = dependency["dino"]
            paths.add(str(dino["specimen_roi_path"]))
            hashes.add(str(dino["specimen_roi_sha256"]))
            if (
                str(dino["raw_sha256"]) != expected_raw_sha256
                or int(dino["width"]) != expected_size[0]
                or int(dino["height"]) != expected_size[1]
            ):
                raise InputContractError("DINO_DEPENDENCY_ATTESTATION_MISMATCH")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise InputContractError(
                f"DINO_DEPENDENCY_ATTESTATION_MISSING: "
                f"{row.get('raw_filename', '')}"
            ) from exc
    if len(paths) != 1 or len(hashes) != 1:
        raise InputContractError("NON_UNIFORM_SPECIMEN_ROI_ATTESTATION")
    attested_path = next(iter(paths))
    try:
        roi_path = _resolve_dependency_path(root, attested_path)
    except InputContractError as exc:
        raise InputContractError(
            f"DINO_QA_SPECIMEN_ROI_MISSING: {attested_path}"
        ) from exc
    expected_hash = next(iter(hashes))
    actual_hash = sha256_file(roi_path)
    if actual_hash != expected_hash:
        raise InputContractError(f"DINO_QA_SPECIMEN_ROI_HASH_MISMATCH: {roi_path}")
    # Decode strictly to prove the sealed dependency artifact is still valid.
    # Its pixels are QA-only and must never define or clip synthesis geometry.
    load_specimen_roi(roi_path, expected_size=expected_size)
    path_value = (
        relative_posix(roi_path, root)
        if roi_path.resolve().is_relative_to(root.resolve())
        else roi_path.resolve().as_posix()
    )
    return path_value, actual_hash


def _validate_attested_production_roi(
    root: Path,
    dependency_attestation: dict[str, Any],
    *,
    expected_size: tuple[int, int],
    expected_raw_sha256: str,
    expected_pixel_count: int | None,
) -> tuple[str, str, str, np.ndarray]:
    """Load the immutable, cross-platform production ROI geometry seal."""
    try:
        attestation = dependency_attestation["production_roi"]
        policy_id = str(attestation["policy_id"])
        attested_path = str(attestation["path"])
        file_sha256 = str(attestation["file_sha256"])
        canonical_sha256 = str(attestation["canonical_sha256"])
        pixel_count = int(attestation["pixel_count"])
        raw_sha256 = str(attestation["raw_sha256"])
        width = int(attestation["width"])
        height = int(attestation["height"])
        generator_policy_fingerprint = str(
            attestation["generator_policy_fingerprint"]
        )
        producer_runtime = attestation["producer_runtime"]
        producer_runtime_fingerprint = str(
            attestation["producer_runtime_fingerprint"]
        )
        producer_runtime_authority = str(
            attestation["producer_runtime_authority"]
        )
        generator_source_sha256 = str(
            attestation["generator_source_sha256"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise InputContractError("PRODUCTION_ROI_ATTESTATION_MISSING") from exc
    if not isinstance(producer_runtime, dict):
        raise InputContractError("PRODUCTION_ROI_ATTESTATION_MISMATCH")
    normalized_runtime = {
        key: str(producer_runtime.get(key, ""))
        for key in PRODUCTION_ROI_RUNTIME_KEYS
    }
    pipeline_runtime = dependency_attestation.get("pipeline", {}).get("runtime")
    normalized_pipeline_runtime = (
        {
            key: str(pipeline_runtime.get(key, ""))
            for key in PRODUCTION_ROI_RUNTIME_KEYS
        }
        if isinstance(pipeline_runtime, dict)
        else None
    )
    if (
        policy_id != str(SPECIMEN_ROI_POLICY["policy_id"])
        or generator_policy_fingerprint != stable_digest(SPECIMEN_ROI_POLICY)
        or set(producer_runtime) != set(PRODUCTION_ROI_RUNTIME_KEYS)
        or producer_runtime != normalized_runtime
        or not all(normalized_runtime.values())
        or producer_runtime_fingerprint != stable_digest(normalized_runtime)
        or generator_source_sha256 != SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256
        or producer_runtime_authority not in {
            "annotation_pipeline_runtime",
            "verified_legacy_seal_runtime",
        }
        or (
            producer_runtime_authority == "annotation_pipeline_runtime"
            and normalized_pipeline_runtime != normalized_runtime
        )
        or (
            producer_runtime_authority == "verified_legacy_seal_runtime"
            and normalized_pipeline_runtime is not None
        )
        or raw_sha256 != expected_raw_sha256
        or (width, height) != expected_size
        or pixel_count <= 0
        or len(file_sha256) != 64
        or len(canonical_sha256) != 64
    ):
        raise InputContractError("PRODUCTION_ROI_ATTESTATION_MISMATCH")
    if expected_pixel_count is not None and pixel_count != expected_pixel_count:
        raise InputContractError(
            "SPECIMEN_DENOMINATOR_ROI_MISMATCH: "
            f"manifest={expected_pixel_count}, sealed_roi={pixel_count}"
        )
    roi_path = _resolve_dependency_path(root, attested_path)
    path_value = relative_posix(roi_path, root)
    binary = load_sealed_production_specimen_roi(
        root,
        path_value,
        expected_size=expected_size,
        expected_file_sha256=file_sha256,
        expected_canonical_sha256=canonical_sha256,
        expected_pixel_count=pixel_count,
        expected_policy_id=policy_id,
    )
    return path_value, file_sha256, canonical_sha256, binary


def _uniform_dependency_attestation(
    rows: list[dict[str, Any]], raw_filename: str
) -> dict[str, Any]:
    attestations: list[dict[str, Any]] = []
    for row in rows:
        try:
            parsed = json.loads(str(row["dependency_attestation_json"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise InputContractError(
                f"DEPENDENCY_ATTESTATION_MISSING: {raw_filename}"
            ) from exc
        if not isinstance(parsed, dict):
            raise InputContractError(
                f"DEPENDENCY_ATTESTATION_INVALID: {raw_filename}"
            )
        attestations.append(parsed)
    digests = {stable_digest(attestation) for attestation in attestations}
    if len(digests) != 1:
        raise InputContractError(
            f"NON_UNIFORM_DEPENDENCY_ATTESTATION: {raw_filename}"
        )
    return attestations[0]


def _validate_uniform_provenance(rows: list[dict[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key in _UNIFORM_PROVENANCE_KEYS:
        values = {str(row.get(key, "")) for row in rows}
        if len(values) != 1:
            raise InputContractError(f"NON_UNIFORM_PROVENANCE: {key}")
        result[key] = next(iter(values))
    for required in ("run_id", "method", "algorithm_version", "model_policy_sha256"):
        if not result[required]:
            raise InputContractError(f"MISSING_PROVENANCE: {required}")
    if not result["method"].startswith("automatic"):
        raise InputContractError("NON_AUTOMATIC_PROVENANCE")
    policy = result["label_provenance_policy"]
    if policy and policy != "uniform_automatic_no_reviewed_output_override":
        raise InputContractError(
            f"UNSUPPORTED_LABEL_PROVENANCE_POLICY: {policy}"
        )
    if any(str(row.get("reference_source_sha256", "")) for row in rows):
        raise InputContractError("REVIEWED_OVERRIDE_NOT_ALLOWED")
    return result


def index_raw_folder(
    raw_root: str | Path,
    *,
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
    annotation_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise InputContractError(f"raw root is not a directory: {root}")
    annotation_path = _manifest_path(root, config, annotation_manifest_path)
    rows = read_json(annotation_path)
    if not isinstance(rows, list) or not rows:
        raise InputContractError("ANNOTATION_MANIFEST_MUST_BE_NONEMPTY_ARRAY")
    if not all(isinstance(row, dict) for row in rows):
        raise InputContractError("ANNOTATION_MANIFEST_ROWS_MUST_BE_OBJECTS")
    provenance = _validate_uniform_provenance(rows)

    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        raw_filename = _safe_filename(row.get("raw_filename"), "raw_filename")
        factor = str(row.get("factor", ""))
        if factor not in ALL_MASK_TYPES:
            raise InputContractError(f"INVALID_FACTOR: {raw_filename}: {factor!r}")
        if factor in grouped[raw_filename]:
            raise InputContractError(f"DUPLICATE_ANNOTATION_ROW: {raw_filename}/{factor}")
        grouped[raw_filename][factor] = row

    expected_files: set[str] = set(grouped)
    expected_masks: set[str] = set()
    samples: list[RawSampleRecord] = []
    sample_ids: set[str] = set()
    fingerprint_rows: list[dict[str, str]] = [
        {
            "path": relative_posix(annotation_path, root)
            if annotation_path.is_relative_to(root)
            else annotation_path.as_posix(),
            "sha256": sha256_file(annotation_path),
        }
    ]
    for raw_filename in sorted(grouped, key=str.casefold):
        factor_rows = grouped[raw_filename]
        if set(factor_rows) != set(ALL_MASK_TYPES):
            missing = sorted(set(ALL_MASK_TYPES) - set(factor_rows))
            extra = sorted(set(factor_rows) - set(ALL_MASK_TYPES))
            raise InputContractError(
                f"INCOMPLETE_ANNOTATION_ROWS: {raw_filename}: missing={missing}, extra={extra}"
            )
        image_path = root / raw_filename
        if not image_path.is_file():
            raise InputContractError(f"MISSING_SOURCE: {raw_filename}")
        parsed_image = parse_flat_filename(image_path)
        if parsed_image.role != "original":
            raise InputContractError(f"RAW_FILENAME_IS_NOT_ORIGINAL: {raw_filename}")
        if parsed_image.sample_id in sample_ids:
            raise InputContractError(
                f"DUPLICATE_SOURCE: {parsed_image.sample_id}"
            )
        sample_ids.add(parsed_image.sample_id)
        image_width, image_height, image_mode = _image_metadata(image_path)
        image_hash = sha256_file(image_path)
        fingerprint_rows.append({"path": raw_filename, "sha256": image_hash})
        sample_rows = list(factor_rows.values())
        dependency_attestation = _uniform_dependency_attestation(
            sample_rows, raw_filename
        )
        try:
            deepcrack = dependency_attestation["deepcrack"]
            attested_c_score = float(deepcrack["score"])
            attested_c_raw_sha256 = str(deepcrack["raw_sha256"])
            attested_c_width = int(deepcrack["width"])
            attested_c_height = int(deepcrack["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InputContractError(
                f"C_DEPENDENCY_ATTESTATION_INVALID: {raw_filename}"
            ) from exc
        if (
            not math.isfinite(attested_c_score)
            or not 0.0 <= attested_c_score <= 1.0
            or attested_c_raw_sha256 != image_hash
            or attested_c_width != image_width
            or attested_c_height != image_height
        ):
            raise InputContractError(
                f"C_DEPENDENCY_ATTESTATION_MISMATCH: {raw_filename}"
            )
        dino_roi_path, dino_roi_hash = _validate_attested_dino_roi(
            root,
            sample_rows,
            expected_size=(image_width, image_height),
            expected_raw_sha256=image_hash,
        )
        inferred_pixels = _specimen_pixel_count(sample_rows)
        (
            specimen_roi_path,
            specimen_roi_file_hash,
            specimen_roi_hash,
            specimen_roi,
        ) = _validate_attested_production_roi(
            root,
            dependency_attestation,
            expected_size=(image_width, image_height),
            expected_raw_sha256=image_hash,
            expected_pixel_count=inferred_pixels,
        )
        specimen_pixels = int(np.count_nonzero(specimen_roi))
        if specimen_pixels <= 0:
            raise InputContractError(
                f"PRODUCTION_SPECIMEN_ROI_EMPTY: {raw_filename}"
            )
        fingerprint_rows.append(
            {"path": f"dino_qa:{dino_roi_path}", "sha256": dino_roi_hash}
        )
        fingerprint_rows.append(
            {
                "path": f"production_roi:{specimen_roi_path}",
                "sha256": specimen_roi_file_hash,
            }
        )
        decoded: dict[str, np.ndarray] = {}
        mask_records: dict[str, MaskRecord] = {}
        candidate_specimen_fractions: dict[str, float] = {}

        for factor in ALL_MASK_TYPES:
            row = factor_rows[factor]
            score = float(row.get("score"))
            if factor == "C" and not math.isclose(
                score, attested_c_score, rel_tol=0.0, abs_tol=1e-12
            ):
                raise InputContractError(
                    f"C_SCORE_ATTESTATION_MISMATCH: {raw_filename}"
                )
            expected_level = _expected_level(score)
            level_value = str(row.get("level", "") or "")
            level = level_value or None
            status = str(row.get("status", ""))
            for key, expected in (
                ("raw_width", image_width),
                ("raw_height", image_height),
            ):
                if int(row.get(key, -1)) != expected:
                    raise InputContractError(
                        f"MANIFEST_DIMENSION_MISMATCH: {raw_filename}/{factor}/{key}"
                    )
            if str(row.get("raw_source_sha256", "")) != image_hash:
                raise InputContractError(
                    f"RAW_HASH_MISMATCH: {raw_filename}/{factor}"
                )

            is_emitted = expected_level is not None
            mask_name = str(row.get("mask_filename", "") or "")
            mask_hash = str(row.get("mask_sha256", "") or "")
            candidate_count = int(row.get("candidate_black_pixel_count", 0) or 0)
            candidate_fraction = float(
                row.get("candidate_black_pixel_ratio_specimen", 0.0) or 0.0
            )
            if (
                candidate_count < 0
                or not math.isfinite(candidate_fraction)
                or not 0.0 <= candidate_fraction <= 1.0
                or not math.isclose(
                    candidate_fraction,
                    candidate_count / float(specimen_pixels),
                    rel_tol=0.0,
                    abs_tol=1.0 / specimen_pixels,
                )
            ):
                raise InputContractError(
                    f"CANDIDATE_SPECIMEN_RATIO_MISMATCH: {raw_filename}/{factor}"
                )
            # The integer count and production specimen ROI define the physical
            # area ratio. The manifest float is retained only as a consistency
            # check so rounding cannot move a sample across H/M/L boundaries.
            candidate_specimen_fractions[factor] = (
                candidate_count / float(specimen_pixels)
            )
            if is_emitted:
                if level != expected_level:
                    raise InputContractError(
                        f"LEVEL_SCORE_MISMATCH: {raw_filename}/{factor}: {score} -> {level!r}"
                    )
                if status != "staged":
                    raise InputContractError(
                        f"INVALID_RETAINED_STATUS: {raw_filename}/{factor}: {status!r}"
                    )
                expected_name = f"{parsed_image.sample_id}_{factor}_{level}.png"
                if _safe_filename(mask_name, "mask_filename") != expected_name:
                    raise InputContractError(
                        f"MASK_FILENAME_MISMATCH: {raw_filename}/{factor}: {mask_name!r}"
                    )
                mask_path = root / mask_name
                if not mask_path.is_file():
                    raise InputContractError(f"MISSING_RETAINED_MASK: {mask_name}")
                expected_masks.add(mask_name)
                decoded_mask = decode_binary_mask(
                    mask_path,
                    expected_size=(image_width, image_height),
                    config=config["index"],
                )
                binary = decoded_mask.binary
                actual_hash = sha256_file(mask_path)
                if actual_hash != mask_hash:
                    raise InputContractError(f"MASK_HASH_MISMATCH: {mask_name}")
                black_count = int(np.count_nonzero(binary))
                if black_count == 0:
                    raise InputContractError(f"RETAINED_MASK_EMPTY: {mask_name}")
                if black_count != int(row.get("emitted_black_pixel_count", -1)):
                    raise InputContractError(f"MASK_PIXEL_COUNT_MISMATCH: {mask_name}")
                if black_count != candidate_count:
                    raise InputContractError(
                        f"CANDIDATE_EMITTED_COUNT_MISMATCH: {raw_filename}/{factor}"
                    )
                path_value: str | None = mask_name
                sha_value: str | None = actual_hash
                mode: str | None = decoded_mask.mode
                ambiguous = decoded_mask.ambiguous_pixel_count
                fingerprint_rows.append({"path": mask_name, "sha256": actual_hash})
            else:
                if level is not None or status != "omitted_below_0.25":
                    raise InputContractError(
                        f"OMISSION_CONTRACT_MISMATCH: {raw_filename}/{factor}"
                    )
                if mask_name or mask_hash:
                    raise InputContractError(
                        f"OMITTED_MASK_HAS_FILE_METADATA: {raw_filename}/{factor}"
                    )
                if (
                    int(row.get("emitted_black_pixel_count", 0) or 0) != 0
                    or float(
                        row.get("emitted_black_pixel_ratio_specimen", 0.0) or 0.0
                    )
                    != 0.0
                ):
                    raise InputContractError(
                        f"OMITTED_MASK_HAS_EMITTED_PIXELS: {raw_filename}/{factor}"
                    )
                for candidate_level in ("H", "M", "L"):
                    stale = root / (
                        f"{parsed_image.sample_id}_{factor}_{candidate_level}.png"
                    )
                    if stale.exists():
                        raise InputContractError(f"OMITTED_MASK_FILE_EXISTS: {stale.name}")
                binary = np.zeros((image_height, image_width), dtype=bool)
                black_count = 0
                path_value = None
                sha_value = None
                mode = None
                ambiguous = 0

            decoded[factor] = binary
            if black_count:
                _, component_count = ndimage.label(
                    binary, structure=np.ones((3, 3), dtype=np.uint8)
                )
                component_count = int(component_count)
            else:
                component_count = 0
            declared_components = int(
                row.get("emitted_connected_component_count", 0) or 0
            )
            if component_count != declared_components:
                raise InputContractError(
                    f"MASK_COMPONENT_COUNT_MISMATCH: {raw_filename}/{factor}"
                )
            if factor == "C" and black_count:
                crack_geometry = evaluate_connected_microcrack(
                    binary, config["scoring"]["c_geometry"]
                )
                valid_component_count = int(
                    crack_geometry["qualifying_component_count"]
                )
                if not crack_geometry["passed"]:
                    raise InputContractError(
                        f"C_GEOMETRY_INVALID: {raw_filename}"
                    )
            else:
                valid_component_count = component_count
            declared_specimen_fraction = float(
                row.get("emitted_black_pixel_ratio_specimen", 0.0) or 0.0
            )
            if not math.isfinite(declared_specimen_fraction) or not math.isclose(
                declared_specimen_fraction,
                black_count / float(specimen_pixels),
                rel_tol=0.0,
                abs_tol=1.0 / specimen_pixels,
            ):
                raise InputContractError(
                    f"SPECIMEN_RATIO_MISMATCH: {raw_filename}/{factor}"
                )
            within_specimen_count = int(np.count_nonzero(binary & specimen_roi))
            outside_specimen_count = black_count - within_specimen_count
            if outside_specimen_count:
                raise InputContractError(
                    f"MASK_OUTSIDE_PRODUCTION_SPECIMEN_ROI: "
                    f"{raw_filename}/{factor}: {outside_specimen_count}"
                )
            mask_records[factor] = MaskRecord(
                factor=factor,
                path=path_value,
                sha256=sha_value,
                width=image_width,
                height=image_height,
                mode=mode,
                score=score,
                level=level,
                status=status,
                is_emitted=is_emitted,
                black_pixel_count=black_count,
                black_pixel_count_within_specimen=within_specimen_count,
                outside_specimen_pixel_count=outside_specimen_count,
                black_fraction_image=black_count / float(image_width * image_height),
                black_fraction_specimen=declared_specimen_fraction,
                ambiguous_pixel_count=ambiguous,
                connected_component_count=component_count,
                valid_component_count=valid_component_count,
                is_empty=black_count == 0,
                state="valid" if black_count else "omitted_below_0.25",
            )

        for factor in ("F", "G", "D"):
            expected_score = area_score(candidate_specimen_fractions[factor], factor)
            promoted_f_for_d = (
                factor == "F"
                and mask_records["D"].is_emitted
                and expected_score < 0.25
                and math.isclose(mask_records["F"].score, 0.25, abs_tol=1e-12)
            )
            if not promoted_f_for_d and not math.isclose(
                mask_records[factor].score,
                expected_score,
                rel_tol=0.0,
                abs_tol=float(config["index"]["area_score_validation_tolerance"]),
            ):
                raise InputContractError(
                    f"FACTOR_AREA_SCORE_MISMATCH: {raw_filename}/{factor}"
                )
            if (
                not promoted_f_for_d
                and score_level(expected_score) != mask_records[factor].level
            ):
                raise InputContractError(
                    f"FACTOR_AREA_LEVEL_MISMATCH: {raw_filename}/{factor}: "
                    f"area_score={expected_score} -> "
                    f"{score_level(expected_score)!r}, declared="
                    f"{mask_records[factor].level!r}"
                )
        expected_eafd_score = aggregate_score(
            {factor: mask_records[factor].score for factor in FACTORS}
        )
        if not math.isclose(
            mask_records[OVERALL_MASK].score,
            expected_eafd_score,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise InputContractError(f"EAFD_SCORE_MISMATCH: {raw_filename}")
        factor_union = np.logical_or.reduce([decoded[factor] for factor in FACTORS])
        if not np.array_equal(factor_union, decoded[OVERALL_MASK]):
            raise InputContractError(f"EAFD_NOT_EXACT_FACTOR_UNION: {raw_filename}")
        if np.any(decoded["D"] & ~decoded["F"]):
            raise InputContractError(f"D_NOT_SUBSET_OF_F: {raw_filename}")
        source_role = (
            "damaged" if mask_records[OVERALL_MASK].is_emitted else "clean"
        )
        samples.append(
            RawSampleRecord(
                sample_id=parsed_image.sample_id,
                temperature_c=parsed_image.temperature_c,
                condition_token=parsed_image.condition_token,
                specimen_token=parsed_image.specimen_token,
                image_path=raw_filename,
                image_sha256=image_hash,
                image_width=image_width,
                image_height=image_height,
                image_mode=image_mode,
                specimen_roi_policy_id=str(SPECIMEN_ROI_POLICY["policy_id"]),
                specimen_roi_path=specimen_roi_path,
                specimen_roi_file_sha256=specimen_roi_file_hash,
                specimen_roi_sha256=specimen_roi_hash,
                specimen_pixel_count=specimen_pixels,
                source_copy_index=parsed_image.copy_index,
                masks=mask_records,
                source_role=source_role,
                annotation_complete=True,
                warnings=(),
            )
        )

    physical_images = {
        path.name
        for path in root.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    legacy = sorted(
        name for name in physical_images if any(token in name for token in _LEGACY_TOKENS)
    )
    if legacy:
        raise InputContractError("LEGACY_MASK_FILES_PRESENT: " + ", ".join(legacy))
    unindexed = sorted(physical_images - expected_files - expected_masks)
    for name in unindexed:
        try:
            parsed = parse_flat_filename(name)
        except InputContractError:
            continue
        if parsed.role == "original":
            raise InputContractError(f"UNMANIFESTED_SOURCE: {name}")
        raise InputContractError(f"UNINDEXED_MASK_FILE: {name}")

    scoring_policy = dict(config["scoring"])
    manifest = {
        "schema_version": "eafd.raw_manifest.v3",
        "dataset_fingerprint": stable_digest(
            {
                "files": sorted(fingerprint_rows, key=lambda item: item["path"]),
                "factor_order": list(FACTORS),
                "scoring_policy": scoring_policy,
                "specimen_roi_policy": SPECIMEN_ROI_POLICY,
            }
        ),
        "index_config_fingerprint": stable_digest(config["index"]),
        "scoring_policy": scoring_policy,
        "scoring_policy_fingerprint": stable_digest(scoring_policy),
        "specimen_roi_policy": dict(SPECIMEN_ROI_POLICY),
        "specimen_roi_policy_fingerprint": stable_digest(SPECIMEN_ROI_POLICY),
        "raw_root": root.as_posix(),
        "annotation_manifest_path": annotation_path.as_posix(),
        "annotation_manifest_sha256": sha256_file(annotation_path),
        "annotation_provenance": provenance,
        "factor_order": list(FACTORS),
        "overall_mask": OVERALL_MASK,
        "samples": [sample.to_dict() for sample in samples],
        "summary": {
            "sample_count": len(samples),
            "clean_background_count": sum(sample.source_role == "clean" for sample in samples),
            "damaged_background_count": sum(sample.source_role == "damaged" for sample in samples),
            "emitted_mask_count": sum(
                record.is_emitted for sample in samples for record in sample.masks.values()
            ),
            "omitted_mask_count": sum(
                not record.is_emitted for sample in samples for record in sample.masks.values()
            ),
            "unindexed_image_files": unindexed,
            "donor_asset_factor_counts": {
                factor: sum(sample.masks[factor].is_emitted for sample in samples)
                for factor in FACTORS
            },
        },
    }
    if manifest_path is not None:
        write_json_atomic(manifest_path, manifest)
    return manifest
