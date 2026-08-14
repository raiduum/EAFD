from __future__ import annotations

import io
import json
import os
import platform
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from . import __version__
from .config import (
    DAMAGE_TYPES,
    dump_resolved_yaml,
    load_config,
    refresh_config_hashes,
    validate_config,
)
from .execution import ordered_bounded_process_map, resolve_worker_count
from .evidence import evaluate_connected_microcrack
from .exceptions import MappingError, OutputExistsError
from .indexing import build_source_index, scan_images
from .metadata import load_metadata
from .masks import (
    DAMAGE_FACTOR_OUTPUT_KEYS,
    HARD_NEGATIVE_FACTOR_OUTPUT_KEYS,
    binary_mask_record,
    decode_mask_png,
    encode_mask_png,
    pack_semantic_bits,
    semantic_mask_record,
    union_binary_masks,
)
from .morphology import GENERATOR_VERSION as MORPHOLOGY_GENERATOR_VERSION
from .morphology import build_morphology_scenario
from .quality import (
    DistributionAuditAccumulator,
    compute_effect_change_masks,
    derive_quality_outcome,
    evaluate_quality,
)
from .schema_validation import load_packaged_schema, schema_errors
from .randomization import (
    build_scenario,
    decode_bytes,
    encode_output,
    estimate_surface_mask,
    load_source_image,
    randomize_image,
)
from .utils import (
    atomic_write_bytes,
    atomic_write_text,
    canonical_json,
    iter_jsonl,
    sha256_bytes,
    sha256_file,
    stable_hash,
    stable_id,
    utc_now,
    write_csv,
    write_json,
    write_jsonl,
    write_jsonl_and_csv_stream,
)


CURRENT_GENERATION_SCHEMA_VERSION = "3.0"


class _IssueCollector:
    def __init__(self, example_limit: int = 1000) -> None:
        self.example_limit = example_limit
        self.examples: list[dict[str, Any]] = []
        self.counts: Counter[str] = Counter()
        self.total_count = 0
        self.error_count = 0

    def append(self, issue: dict[str, Any]) -> None:
        self.total_count += 1
        self.counts[str(issue.get("code"))] += 1
        if issue.get("severity") == "error":
            self.error_count += 1
        if len(self.examples) < self.example_limit:
            self.examples.append(issue)


def _read_json_object_for_validation(
    path: Path,
    issues: _IssueCollector,
    code: str,
) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        issues.append(
            {
                "severity": "error",
                "code": code,
                "path": str(path),
                "detail": str(error),
            }
        )
        return None
    if not isinstance(value, dict):
        issues.append(
            {
                "severity": "error",
                "code": code,
                "path": str(path),
                "detail": "JSON root must be an object",
            }
        )
        return None
    return value


def _read_jsonl_for_validation(
    path: Path,
    issues: _IssueCollector,
    code: str,
) -> list[Any]:
    records: list[Any] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as error:
                    issues.append(
                        {
                            "severity": "error",
                            "code": code,
                            "path": str(path),
                            "line": line_number,
                            "detail": str(error),
                        }
                    )
    except (OSError, UnicodeError) as error:
        issues.append(
            {
                "severity": "error",
                "code": code,
                "path": str(path),
                "detail": str(error),
            }
        )
    return records


def _runtime_versions() -> dict[str, str | None]:
    packages: dict[str, str | None] = {}
    for package in ("numpy", "openpyxl", "Pillow", "PyYAML", "threadpoolctl"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"python": platform.python_version(), **packages}


def discover_metadata(input_root: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit.resolve()
    matches = sorted(
        [
            path
            for path in input_root.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".csv", ".tsv", ".xlsx", ".xlsm"}
        ]
    )
    if len(matches) != 1:
        raise MappingError(
            f"Expected exactly one metadata file under {input_root}; found {len(matches)}. "
            "Pass --metadata explicitly."
        )
    return matches[0].resolve()


def inspect_inputs(
    input_root: Path,
    metadata_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    metadata = load_metadata(metadata_path, config)
    images = scan_images(input_root, config)
    return {
        "input_root": str(input_root.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "metadata": metadata.summary,
        "metadata_issue_counts": dict(
            Counter(str(item.get("code")) for item in metadata.issues)
        ),
        "images": {
            "count": len(images),
            "filename_parse_counts": dict(Counter(item.parse_status for item in images)),
            "decode_counts": dict(Counter(item.decode_status for item in images)),
            "extensions": dict(Counter(item.extension for item in images)),
        },
    }


def _prepare_run_directory(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise OutputExistsError(
            f"Output directory is not empty: {output}. Use --overwrite or a new run directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    for relative in ("manifests", "mapping", "qc", "images", "logs"):
        _output_path(output, relative).mkdir(parents=True, exist_ok=True)


def _metadata_rows(metadata: Any) -> list[dict[str, Any]]:
    rows = []
    for record in metadata.records:
        row = record.as_dict()
        y = row.pop("brightness_y_raw")
        for index in range(6):
            row[f"brightness_y{index + 1}_raw"] = y[index] if index < len(y) else None
        rows.append(row)
    return rows


def index_dataset(
    input_root: Path,
    metadata_path: Path,
    output: Path,
    config: dict[str, Any],
    allow_unmatched: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    validate_config(config)
    refresh_config_hashes(config)
    _prepare_run_directory(output, overwrite=overwrite)
    metadata = load_metadata(metadata_path, config)
    sources, reports, source_summary = build_source_index(input_root, metadata, config)
    sources.sort(key=lambda item: (item["source_uid"], item["source_path"]))

    write_jsonl(output / "manifests" / "source.jsonl", sources, overwrite=True)
    write_csv(output / "manifests" / "source.csv", sources, overwrite=True)
    write_csv(
        output / "manifests" / "metadata_normalized.csv",
        _metadata_rows(metadata),
        overwrite=True,
    )
    for name, items in reports.items():
        write_csv(output / "mapping" / f"{name}.csv", items, overwrite=True)
    write_json(
        output / "mapping" / "metadata_issues.json",
        {"summary": metadata.summary, "issues": metadata.issues},
        overwrite=True,
    )
    atomic_write_text(
        output / "config.resolved.yaml", dump_resolved_yaml(config), overwrite=True
    )
    run = {
        "schema_version": "1.0",
        "run_id": stable_id(
            "run", str(input_root.resolve()), metadata.summary.get("source_sha256"), config["_config_sha256"]
        ),
        "stage": "Dataset",
        "status": "indexed",
        "protocol": config["run"]["protocol"],
        "created_at": utc_now(),
        "code_version": __version__,
        "runtime_versions": _runtime_versions(),
        "config_sha256": config["_config_sha256"],
        "source_root": str(input_root.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "metadata_summary": metadata.summary,
        "source_summary": source_summary,
    }
    write_json(output / "run.json", run, overwrite=True)

    strict_failures = (
        len(reports["ambiguous"])
        + len(reports["unmatched"])
        + len(reports["invalid"])
        + len(reports["missing_primary_surface"])
        + len(reports["duplicate_primary_surface"])
    )
    if config["metadata"].get("strict", True) and strict_failures and not allow_unmatched:
        raise MappingError(
            f"Index was written, but strict mapping found {strict_failures} unresolved image records. "
            f"Review {output / 'mapping'} or rerun with --allow-unmatched."
        )
    return run


def _load_run(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_path(source_root: Path, record: dict[str, Any]) -> Path:
    path = (source_root / record["source_path"]).resolve()
    root = source_root.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Source path escapes root: {record['source_path']}")
    return path


def _output_path(output: Path, relative: str | Path) -> Path:
    """Resolve a run artifact path and reject traversal outside the run root."""
    path = (output / relative).resolve()
    root = output.resolve()
    if path == root or root not in path.parents:
        raise ValueError(f"Output path escapes run root: {relative}")
    return path


_GENERATION_WORKER_CONTEXT: dict[str, Any] | None = None
_THREADPOOL_LIMIT_CONTEXT: Any = None


def _generation_worker_initializer(context: dict[str, Any]) -> None:
    global _GENERATION_WORKER_CONTEXT, _THREADPOOL_LIMIT_CONTEXT
    _GENERATION_WORKER_CONTEXT = context
    thread_limit = int(context["config"]["execution"]["blas_threads_per_worker"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(thread_limit)
    try:
        from threadpoolctl import threadpool_limits

        if _THREADPOOL_LIMIT_CONTEXT is not None:
            _THREADPOOL_LIMIT_CONTEXT.__exit__(None, None, None)
        _THREADPOOL_LIMIT_CONTEXT = threadpool_limits(limits=thread_limit)
        _THREADPOOL_LIMIT_CONTEXT.__enter__()
    except ImportError:
        _THREADPOOL_LIMIT_CONTEXT = None


def _publish_payload(
    path: Path,
    payload: bytes,
    *,
    resume: bool,
    overwrite: bool,
) -> bytes:
    if path.exists() and resume:
        existing = path.read_bytes()
        if existing != payload:
            raise OutputExistsError(
                "Resume refused because an existing artifact differs from its "
                f"deterministic bytes: {path}"
            )
        return existing
    atomic_write_bytes(path, payload, overwrite=overwrite)
    return payload


def _sample_kind(damage_masks: dict[str, Any], hard_masks: dict[str, Any]) -> str:
    damage = any(bool((mask > 0).any()) for mask in damage_masks.values())
    hard = any(bool((mask > 0).any()) for mask in hard_masks.values())
    if damage and hard:
        return "damage_with_hard_negative"
    if damage:
        return "damage_only"
    if hard:
        return "hard_negative_only"
    return "observation_only"


def _damage_classification(
    source: dict[str, Any],
    *,
    requested_early_freeze_evidence_level: str,
    visible_damage_masks: dict[str, np.ndarray],
    evidence_policy: dict[str, Any],
) -> tuple[int | None, str, str, str, str, dict[str, Any]]:
    """Derive image-level early-freeze evidence from final drawable masks.

    A positive classification requires a qualifying connected component in the
    final visible microcrack plane.  Other injected factors remain useful for
    factor segmentation, but only support a ``possible`` evidence level.
    """
    crack_evidence = evaluate_connected_microcrack(
        visible_damage_masks.get("crack", np.zeros((1, 1), dtype=np.uint8)),
        evidence_policy,
    )
    noncrack_visible = any(
        bool(np.any(mask))
        for name, mask in visible_damage_masks.items()
        if name != "crack"
    )
    any_visible = any(bool(np.any(mask)) for mask in visible_damage_masks.values())
    if crack_evidence["passed"]:
        return (
            1,
            "damage",
            "valid_connected_microcrack_component",
            "definite",
            "valid_connected_microcrack_component",
            crack_evidence,
        )
    if requested_early_freeze_evidence_level == "definite":
        return (
            None,
            "unknown",
            "requested_definite_microcrack_missing_or_invalid",
            "unknown",
            "requested_definite_microcrack_missing_or_invalid",
            crack_evidence,
        )
    if any_visible and not noncrack_visible:
        return (
            None,
            "unknown",
            "requested_definite_microcrack_missing_or_invalid",
            "unknown",
            "requested_definite_microcrack_missing_or_invalid",
            crack_evidence,
        )
    if noncrack_visible:
        return (
            None,
            "unknown",
            "noncrack_factor_evidence_only",
            "possible",
            "noncrack_factor_evidence_only",
            crack_evidence,
        )
    source_target = source.get("source_damage_target")
    if _is_known_negative_source_target(source_target):
        return (
            0,
            "no_damage",
            "source_damage_target",
            "none",
            "known_negative_source_without_visible_damage",
            crack_evidence,
        )
    if source.get("source_damage_annotation_status") == "verified_absent":
        return (
            0,
            "no_damage",
            "verified_absent_source",
            "none",
            "known_negative_source_without_visible_damage",
            crack_evidence,
        )
    return (
        None,
        "unknown",
        "unverified_source_without_injected_damage",
        "unknown",
        "unverified_source_without_visible_damage",
        crack_evidence,
    )


def _is_known_negative_source_target(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 0


def _expected_source_label_fields(
    source: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(source.get("metadata_ref"), dict):
        return {
            "exposure_class": None,
            "exposure_target": None,
            "label_basis": None,
            "source_damage_target": None,
            "source_damage_target_basis": None,
        }
    temperature = source.get("exposure_temperature_c")
    temperature_key = None
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        temperature_key = (
            str(int(temperature))
            if float(temperature).is_integer()
            else str(float(temperature))
        )
    labels = config["labels"]
    exposure_class = labels["temperature_to_class"].get(temperature_key)
    exposure_target = labels["class_to_target"].get(exposure_class)
    source_target = labels["source_damage_target_by_exposure_class"].get(
        exposure_class
    )
    source_basis = labels[
        "source_damage_target_basis_by_exposure_class"
    ].get(exposure_class)
    return {
        "exposure_class": exposure_class,
        "exposure_target": exposure_target,
        "label_basis": labels["label_basis"] if exposure_target is not None else None,
        "source_damage_target": source_target,
        "source_damage_target_basis": source_basis if source_target is not None else None,
    }


def _source_label_contract_issues(
    source: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    required = {
        "exposure_temperature_c",
        "exposure_class",
        "exposure_target",
        "label_basis",
        "metadata_ref",
        "source_damage_target",
        "source_damage_target_basis",
    }
    issues: list[str] = []
    missing = sorted(required - set(source))
    if source.get("schema_version") != "2.0":
        issues.append("source schema_version must be 2.0 for v3 generation")
    if missing:
        issues.append("missing required source label fields: " + ", ".join(missing))
        return issues
    if source.get("eligible_for_synthesis") and not isinstance(
        source.get("metadata_ref"), dict
    ):
        issues.append("an eligible source requires matched metadata provenance")
    target = source["source_damage_target"]
    basis = source["source_damage_target_basis"]
    if target is not None and not _is_known_negative_source_target(target):
        issues.append("source_damage_target must be 0 or null until source masks are ingested")
    if target is None:
        if basis is not None:
            issues.append("null source_damage_target requires a null basis")
    elif not isinstance(basis, str) or not basis.strip():
        issues.append("source_damage_target 0 requires a non-empty basis")
    expected = _expected_source_label_fields(source, config)
    differing = sorted(
        name for name, value in expected.items() if source.get(name) != value
    )
    if differing:
        issues.append(
            "source label provenance disagrees with resolved config: "
            + ", ".join(differing)
        )
    return issues


def _artifact_is_valid(output: Path, artifact: dict[str, Any]) -> bool:
    try:
        path = (output / str(artifact["path"])).resolve()
        root = output.resolve()
        if path != root and root not in path.parents:
            return False
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            return False
        if artifact.get("coordinate_space") != "final_output_pixels":
            return False
        if artifact.get("format") not in {
            "png_uint8_semantic_bits",
            "png_uint8_binary_0_255",
        }:
            return False
        values = decode_mask_png(path.read_bytes(), strict=True)
        if values.shape != (int(artifact["height"]), int(artifact["width"])):
            return False
        return True
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _checkpoint_digest_path(shard_path: Path) -> Path:
    return Path(f"{shard_path}.sha256")


def _load_checkpoint_shard(
    shard_path: Path,
    output: Path,
    source: dict[str, Any],
    variant_count: int,
    scenarios: list[dict[str, Any]],
    config: dict[str, Any],
    extension: str,
) -> list[dict[str, Any]]:
    digest_path = _checkpoint_digest_path(shard_path)
    if not digest_path.is_file():
        raise OutputExistsError(f"Checkpoint commit digest is missing: {shard_path}")
    recorded_digest = digest_path.read_text(encoding="utf-8").strip()
    if recorded_digest != sha256_file(shard_path):
        raise OutputExistsError(f"Checkpoint shard digest changed: {shard_path}")
    records = list(iter_jsonl(shard_path))
    if len(records) != variant_count:
        raise OutputExistsError(f"Checkpoint has the wrong record count: {shard_path}")
    for expected_variant, record in enumerate(records):
        observation = scenarios[expected_variant]["observation"]
        morphology = scenarios[expected_variant]["morphology"]
        expected_scenario_id = stable_id(
            "scenario",
            observation["observation_scenario_id"],
            morphology["morphology_scenario_id"],
        )
        expected_hard_negative_id = stable_id(
            "hardneg",
            morphology["hard_negative_scenario_id"],
            observation["observation_scenario_id"],
        )
        expected_uid = stable_id(
            "synthetic",
            source["source_uid"],
            expected_scenario_id,
            config["_generation_recipe_sha256"],
            __version__,
        )
        expected_values = {
            "schema_version": CURRENT_GENERATION_SCHEMA_VERSION,
            "synthetic_uid": expected_uid,
            "source_uid": source["source_uid"],
            "source_asset_sha256": source["source_asset_sha256"],
            "variant_index": expected_variant,
            "scenario_id": expected_scenario_id,
            "observation_scenario_id": observation["observation_scenario_id"],
            "damage_scenario_id": morphology["damage_scenario_id"],
            "hard_negative_scenario_id": expected_hard_negative_id,
            "procedural_hard_negative_scenario_id": morphology[
                "hard_negative_scenario_id"
            ],
            "generation_recipe_sha256": config["_generation_recipe_sha256"],
            "source_damage_annotation_status": source.get(
                "source_damage_annotation_status", "unknown"
            ),
            "source_damage_target": source.get("source_damage_target"),
            "source_damage_target_basis": source.get(
                "source_damage_target_basis"
            ),
            "output_path": (
                Path("images")
                / source["source_uid"]
                / f"{expected_uid}.{extension}"
            ).as_posix(),
        }
        if any(record.get(name) != value for name, value in expected_values.items()):
            raise OutputExistsError(f"Checkpoint ordering or source differs: {shard_path}")
        contract_errors = schema_errors(
            record,
            load_packaged_schema("synthetic_manifest.schema.json"),
        )
        if contract_errors:
            raise OutputExistsError(
                f"Checkpoint record violates the synthetic schema: {shard_path}: "
                + "; ".join(contract_errors[:3])
            )
        image_path = (output / record["output_path"]).resolve()
        if not image_path.is_file() or sha256_file(image_path) != record["output_sha256"]:
            raise OutputExistsError(
                f"Checkpoint output is missing or changed: {record['output_path']}"
            )
        for artifact in record.get("mask_outputs", {}).values():
            if not _artifact_is_valid(output, artifact):
                raise OutputExistsError(
                    f"Checkpoint mask is missing or changed: {artifact.get('path')}"
                )
    return records


def _generation_worker(task: tuple[int, dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    if _GENERATION_WORKER_CONTEXT is None:
        raise RuntimeError("Generation worker was not initialized")
    ordinal, source = task
    context = _GENERATION_WORKER_CONTEXT
    config = context["config"]
    source_root = Path(context["source_root"])
    output = Path(context["output"])
    variant_count = int(context["variant_count"])
    extension = str(context["extension"])
    source_path = _source_path(source_root, source)
    if sha256_file(source_path) != source["source_asset_sha256"]:
        raise ValueError(f"Source hash changed after indexing: {source['source_path']}")
    source_image = load_source_image(source_path, config)
    source_surface = estimate_surface_mask(source_image)
    view = str(source["view_type"]).upper()
    scenarios = context["scenario_bank"][view]
    records: list[dict[str, Any]] = []

    for variant_index in range(variant_count):
        observation = scenarios[variant_index]["observation"]
        morphology = scenarios[variant_index]["morphology"]
        scenario_id = stable_id(
            "scenario",
            observation["observation_scenario_id"],
            morphology["morphology_scenario_id"],
        )
        composite_hard_negative_scenario_id = stable_id(
            "hardneg",
            morphology["hard_negative_scenario_id"],
            observation["observation_scenario_id"],
        )
        synthetic_uid = stable_id(
            "synthetic",
            source["source_uid"],
            scenario_id,
            config["_generation_recipe_sha256"],
            __version__,
        )
        relative_output = (
            Path("images") / source["source_uid"] / f"{synthetic_uid}.{extension}"
        )
        randomized = randomize_image(
            source_image,
            source["source_uid"],
            observation,
            morphology,
            config,
            source_surface,
        )
        payload = encode_output(randomized.image, observation, extension)
        payload = _publish_payload(
            _output_path(output, relative_output),
            payload,
            resume=bool(context["resume"]),
            overwrite=bool(context["overwrite"]),
        )
        decoded = decode_bytes(payload)

        damage_order = list(config["masks"]["damage_bit_order"])
        hard_order = list(config["masks"]["hard_negative_bit_order"])
        damage_bits = pack_semantic_bits(randomized.damage_masks, damage_order)
        hard_bits = pack_semantic_bits(randomized.hard_negative_masks, hard_order)
        visible_training_area = np.logical_and(
            np.asarray(randomized.valid_surface_mask) > 0,
            np.asarray(randomized.occlusion_mask) == 0,
        )
        visible_damage_masks = {
            name: np.logical_and(
                np.asarray(randomized.damage_masks[name]) > 0,
                visible_training_area,
            ).astype(np.uint8)
            for name in damage_order
        }
        visible_hard_masks = {
            name: np.logical_and(
                np.asarray(randomized.hard_negative_masks[name]) > 0,
                visible_training_area,
            ).astype(np.uint8)
            for name in hard_order
        }
        damage_total = union_binary_masks(visible_damage_masks, damage_order)
        hard_negative_total = union_binary_masks(visible_hard_masks, hard_order)
        source_negative_is_known = (
            _is_known_negative_source_target(
                source.get("source_damage_target")
            )
            or source.get("source_damage_annotation_status") == "verified_absent"
        )
        damage_supervision_valid = (
            visible_training_area.astype(np.uint8)
            if source_negative_is_known
            else damage_total.copy()
        )
        damage_render_change, hard_render_change = compute_effect_change_masks(
            randomized.base_geometry_reference,
            randomized.hard_negative_reference,
            randomized.geometry_reference,
            decoded.size,
        )
        procedural_hard_support = np.zeros(damage_bits.shape, dtype=np.uint8)
        for support_mask in randomized.procedural_hard_negative_masks.values():
            procedural_hard_support |= (
                np.asarray(support_mask, dtype=np.uint8) > 0
            ).astype(np.uint8)
        mask_root = Path("masks") / source["source_uid"] / synthetic_uid
        mask_payloads = {
            "injected_damage_semantic_bits": (
                mask_root / "injected_damage_semantic_bits.png",
                encode_mask_png(damage_bits),
                "semantic",
                damage_bits,
                damage_order,
            ),
            "hard_negative_semantic_bits": (
                mask_root / "hard_negative_semantic_bits.png",
                encode_mask_png(hard_bits),
                "semantic",
                hard_bits,
                hard_order,
            ),
            "valid_surface": (
                mask_root / "valid_surface.png",
                encode_mask_png(randomized.valid_surface_mask, binary=True),
                "binary",
                randomized.valid_surface_mask,
                None,
            ),
            "occlusion": (
                mask_root / "occlusion.png",
                encode_mask_png(randomized.occlusion_mask, binary=True),
                "binary",
                randomized.occlusion_mask,
                None,
            ),
            "damage_render_change": (
                mask_root / "damage_render_change.png",
                encode_mask_png(damage_render_change, binary=True),
                "binary",
                damage_render_change,
                None,
            ),
            "procedural_hard_negative_render_change": (
                mask_root / "procedural_hard_negative_render_change.png",
                encode_mask_png(hard_render_change, binary=True),
                "binary",
                hard_render_change,
                None,
            ),
            "procedural_hard_negative_support": (
                mask_root / "procedural_hard_negative_support.png",
                encode_mask_png(procedural_hard_support, binary=True),
                "binary",
                procedural_hard_support,
                None,
            ),
        }
        binary_training_masks = {
            "damage_total": damage_total,
            "hard_negative_total": hard_negative_total,
            "damage_supervision_valid": damage_supervision_valid,
            **{
                output_key: visible_damage_masks[damage_type]
                for damage_type, output_key in DAMAGE_FACTOR_OUTPUT_KEYS.items()
            },
            **{
                output_key: visible_hard_masks[hard_type]
                for hard_type, output_key in HARD_NEGATIVE_FACTOR_OUTPUT_KEYS.items()
            },
        }
        for output_key, values in binary_training_masks.items():
            relative_mask = mask_root / f"{output_key}.png"
            mask_payloads[output_key] = (
                relative_mask,
                encode_mask_png(values, binary=True),
                "binary",
                values,
                None,
            )
        mask_outputs: dict[str, dict[str, Any]] = {}
        for name, (relative_mask, mask_payload, kind, values, order) in mask_payloads.items():
            mask_payload = _publish_payload(
                _output_path(output, relative_mask),
                mask_payload,
                resume=bool(context["resume"]),
                overwrite=bool(context["overwrite"]),
            )
            if kind == "semantic":
                assert order is not None
                mask_outputs[name] = semantic_mask_record(
                    relative_mask.as_posix(), mask_payload, values, order
                )
            else:
                mask_outputs[name] = binary_mask_record(
                    relative_mask.as_posix(), mask_payload, values
                )

        sample_kind = _sample_kind(
            randomized.damage_masks, randomized.hard_negative_masks
        )
        metrics, qc_status, qc_reasons, observability = evaluate_quality(
            randomized.geometry_reference,
            decoded,
            randomized.visible_surface_ratio,
            config,
            pre_encode_reference=randomized.image,
            base_geometry_reference=randomized.base_geometry_reference,
            hard_negative_reference=randomized.hard_negative_reference,
            damage_masks=randomized.damage_masks,
            hard_negative_masks=randomized.hard_negative_masks,
            hard_negative_effect_masks=randomized.procedural_hard_negative_masks,
            valid_surface_mask=randomized.valid_surface_mask,
            occlusion_mask=randomized.occlusion_mask,
            damage_instances=randomized.damage_instances,
            sample_role=morphology["sample_role"],
            requested_early_freeze_evidence_level=morphology[
                "requested_early_freeze_evidence_level"
            ],
            constraint_status=randomized.constraint_status,
        )
        injected_types = [
            name for name in damage_order if bool((randomized.damage_masks[name] > 0).any())
        ]
        hard_types = [
            name
            for name in hard_order
            if bool((randomized.hard_negative_masks[name] > 0).any())
        ]
        observation_confounder_types = [
            name
            for name in ("wetness", "contamination")
            if bool((randomized.observation_confounder_masks[name] > 0).any())
        ]
        damage_vector = {
            name: round(
                float(morphology.get("damage_parameters", {}).get(name, {}).get("intensity_control_0_1", 0.0)),
                6,
            )
            for name in damage_order
        }
        source_annotation = str(
            source.get("source_damage_annotation_status", "unknown")
        )
        has_damage = bool(injected_types)
        (
            damage_classification_target,
            damage_classification_label,
            damage_classification_basis,
            early_freeze_evidence_level,
            early_freeze_evidence_basis,
            connected_microcrack_evidence,
        ) = _damage_classification(
            source,
            requested_early_freeze_evidence_level=morphology[
                "requested_early_freeze_evidence_level"
            ],
            visible_damage_masks=visible_damage_masks,
            evidence_policy=config["damage"]["evidence_policy"],
        )
        usable = qc_status == "pass" and observability == "gradable"
        record = {
            "schema_version": CURRENT_GENERATION_SCHEMA_VERSION,
            "synthetic_uid": synthetic_uid,
            "source_uid": source["source_uid"],
            "source_asset_sha256": source["source_asset_sha256"],
            "lineage_group_id": source["specimen_group_id"],
            "capture_id": source["capture_id"],
            "split_group_id": source["split_group_id"],
            "fold_id": source["fold_id"],
            "variant_index": variant_index,
            "scenario_id": scenario_id,
            "scenario_profile": observation["profile"],
            "scenario_severity": observation["severity"],
            "observation_scenario_id": observation["observation_scenario_id"],
            "observation_profile": observation["profile"],
            "observation_severity": observation["severity"],
            "observation_seed": observation["observation_seed"],
            "damage_scenario_id": morphology["damage_scenario_id"],
            "damage_recipe_id": morphology["damage_recipe_id"],
            "damage_asset_index": morphology["asset_index"],
            "damage_seed": morphology["damage_seed"],
            "hard_negative_scenario_id": composite_hard_negative_scenario_id,
            "procedural_hard_negative_scenario_id": morphology[
                "hard_negative_scenario_id"
            ],
            "hard_negative_recipe_id": morphology["hard_negative_recipe_id"],
            "hard_negative_seed": morphology["hard_negative_seed"],
            "sample_seed": randomized.scenario["sample_seed"],
            "morphology_sample_seed": (
                randomized.damage_instances[0]["instance_seed"]
                if randomized.damage_instances
                else (
                    randomized.hard_negative_instances[0]["instance_seed"]
                    if randomized.hard_negative_instances
                    else None
                )
            ),
            "seed_chain": {
                "master_seed": int(config["run"]["seed"]),
                "observation_seed": observation["observation_seed"],
                "damage_seed": morphology["damage_seed"],
                "hard_negative_seed": morphology["hard_negative_seed"],
                "sample_seed": randomized.scenario["sample_seed"],
            },
            "output_path": relative_output.as_posix(),
            "output_sha256": sha256_bytes(payload),
            "output_width": decoded.width,
            "output_height": decoded.height,
            "mask_outputs": mask_outputs,
            "pipeline_id": "eafd_exposed_surface_classification_domain_randomization_v3",
            "pipeline_version": __version__,
            # Per-sample identity excludes execution tuning so worker-count
            # changes cannot alter the canonical manifest.
            "config_sha256": config["_generation_recipe_sha256"],
            "generation_recipe_sha256": config["_generation_recipe_sha256"],
            "observation_config_sha256": config["_observation_config_sha256"],
            "damage_config_sha256": config["_damage_config_sha256"],
            "hard_negative_config_sha256": config["_hard_negative_config_sha256"],
            "constraint_config_sha256": config["_constraint_config_sha256"],
            "sample_kind": sample_kind,
            "surface_signal_policy": "source_morphology_preserved_with_labeled_injected_overlays",
            "source_damage_annotation_status": source_annotation,
            "source_damage_target": source.get("source_damage_target"),
            "source_damage_target_basis": source.get(
                "source_damage_target_basis"
            ),
            "damage_classification_target": damage_classification_target,
            "damage_classification_label": damage_classification_label,
            "damage_classification_basis": damage_classification_basis,
            "requested_early_freeze_evidence_level": morphology[
                "requested_early_freeze_evidence_level"
            ],
            "early_freeze_evidence_level": early_freeze_evidence_level,
            "early_freeze_evidence_basis": early_freeze_evidence_basis,
            "connected_microcrack_evidence": connected_microcrack_evidence,
            "supervision_scope": (
                "complete_surface_annotation"
                if source_annotation == "verified_absent"
                else (
                    "complete_surface_reference"
                    if _is_known_negative_source_target(
                        source.get("source_damage_target")
                    )
                    else "injected_pixels_only_outside_unknown"
                )
            ),
            "negative_claim_scope": (
                "not_applicable_positive_injection"
                if has_damage
                else (
                    "known_negative_source_and_no_injected_damage"
                    if source_negative_is_known
                    else "injected_target_absent_only"
                )
            ),
            "requested_damage_types": morphology["damage_types"],
            "injected_damage_types": injected_types,
            "hard_negative_types": hard_types,
            "observation_confounder_types": observation_confounder_types,
            "damage_vector": damage_vector,
            "damage_instances": randomized.damage_instances,
            "hard_negative_instances": randomized.hard_negative_instances,
            "damage_evidence_status": (
                "exact_injected_damage_mask" if has_damage else "no_injected_damage"
            ),
            "transform_trace": randomized.transform_trace,
            "constraint_trace": randomized.constraint_trace,
            "constraint_status": randomized.constraint_status,
            "generation_attempt_count": randomized.generation_attempt_count,
            "visible_surface_ratio": randomized.visible_surface_ratio,
            "exposure_class": source.get("exposure_class"),
            "exposure_target": source.get("exposure_target"),
            "label_basis": source.get("label_basis"),
            "generic_observability": observability,
            "observability_basis": (
                "injected_damage_mask_visibility"
                if has_damage
                else "generic_surface_visibility"
            ),
            "usable_for_observation_training": usable,
            "usable_for_injected_region_training": usable
            and (has_damage or bool(hard_types)),
            "usable_for_full_surface_segmentation": usable
            and source_negative_is_known,
            "usable_for_classification": usable
            and damage_classification_target is not None,
            "qc_status": qc_status,
            "qc_reasons": qc_reasons,
            "qc_metrics": metrics,
        }
        records.append(record)

    shard_path = Path(context["shard_paths"][str(ordinal)])
    write_jsonl(
        shard_path,
        records,
        overwrite=bool(context["overwrite"] or context["resume"]),
    )
    atomic_write_text(
        _checkpoint_digest_path(shard_path),
        f"{sha256_file(shard_path)}\n",
        overwrite=bool(context["overwrite"] or context["resume"]),
    )
    return ordinal, records


def generate_dataset(
    source_manifest: Path,
    source_root: Path,
    output: Path,
    config: dict[str, Any],
    variants: int | None = None,
    exclude_fold: int | None = None,
    resume: bool = False,
    overwrite: bool = False,
    workers: int | None = None,
    max_in_flight: int | None = None,
) -> dict[str, Any]:
    validate_config(config)
    refresh_config_hashes(config)
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if not config.get("masks", {}).get("save", False):
        raise ValueError("Dataset v3 requires masks.save=true")
    source_manifest = source_manifest.resolve()
    source_root = source_root.resolve()
    source_manifest_sha256 = sha256_file(source_manifest)
    sources = list(iter_jsonl(source_manifest))
    source_snapshot_sha256 = sha256_bytes(
        "".join(canonical_json(record) + "\n" for record in sources).encode(
            "utf-8"
        )
    )
    source_schema = load_packaged_schema("source_manifest.schema.json")
    source_contract_issues: list[str] = []
    source_uids: set[str] = set()
    for index, source in enumerate(sources, start=1):
        contract_errors = schema_errors(source, source_schema)
        if contract_errors:
            source_contract_issues.append(
                f"record {index}: " + "; ".join(contract_errors[:3])
            )
            continue
        label_contract_issues = _source_label_contract_issues(source, config)
        if label_contract_issues:
            source_contract_issues.append(
                f"record {index}: " + "; ".join(label_contract_issues[:3])
            )
        source_uid = str(source["source_uid"])
        if source_uid in source_uids:
            source_contract_issues.append(
                f"record {index}: duplicate source_uid {source_uid}"
            )
        source_uids.add(source_uid)
    if source_contract_issues:
        raise MappingError(
            "Source manifest violates source_manifest.schema.json: "
            + " | ".join(source_contract_issues[:10])
        )
    include_views = {
        str(value).upper() for value in config["synthesis"]["include_views"]
    }
    eligible = [
        record
        for record in sources
        if record.get("eligible_for_synthesis")
        and str(record.get("view_type", "")).upper() in include_views
        and (exclude_fold is None or int(record["fold_id"]) != int(exclude_fold))
    ]
    eligible.sort(key=lambda item: item["source_uid"])
    if not eligible:
        raise MappingError("No eligible synthesis sources remain after view and fold filtering")
    for source in eligible:
        source_path = _source_path(source_root, source)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        if sha256_file(source_path) != source["source_asset_sha256"]:
            raise MappingError(
                f"Source hash changed after indexing: {source['source_path']}"
            )
    variant_count = int(
        config["synthesis"]["variants_per_source"] if variants is None else variants
    )
    if variant_count < 1:
        raise ValueError("variants must be >= 1")

    output.mkdir(parents=True, exist_ok=True)
    for relative in ("images", "masks", "manifests", "qc", ".generation/shards"):
        _output_path(output, relative).mkdir(parents=True, exist_ok=True)
    synthetic_manifest = _output_path(output, "manifests/synthetic.jsonl")
    synthetic_csv = _output_path(output, "manifests/synthetic.csv")
    if (synthetic_manifest.exists() or synthetic_csv.exists()) and not (resume or overwrite):
        raise OutputExistsError(
            f"Synthetic manifest already exists under {output}; use --resume or --overwrite"
        )

    extension = str(config["synthesis"]["output_format"]).casefold().lstrip(".")
    if extension == "jpeg":
        extension = "jpg"
    observations_per_asset = int(config["damage"]["observations_per_asset"])
    scenario_bank: dict[str, list[dict[str, Any]]] = {}
    for view in sorted({str(item["view_type"]).upper() for item in eligible}):
        scenario_bank[view] = [
            {
                "observation": build_scenario(index, view, config),
                "morphology": build_morphology_scenario(
                    index // observations_per_asset, view, config
                ),
            }
            for index in range(variant_count)
        ]

    runtime_versions = _runtime_versions()
    generation_fingerprint = stable_hash(
        "eafd-generation-v3",
        source_snapshot_sha256,
        [
            (item["source_uid"], item["source_asset_sha256"], item["fold_id"])
            for item in eligible
        ],
        variant_count,
        exclude_fold,
        config["_generation_recipe_sha256"],
        __version__,
        runtime_versions,
    )
    plan_path = _output_path(output, ".generation/plan.json")
    plan = {
        "schema_version": CURRENT_GENERATION_SCHEMA_VERSION,
        "generation_fingerprint": generation_fingerprint,
        "source_manifest_sha256": source_snapshot_sha256,
        "input_source_manifest_sha256": source_manifest_sha256,
        "eligible_source_count": len(eligible),
        "variants_per_source": variant_count,
        "excluded_fold": exclude_fold,
        "generation_recipe_sha256": config["_generation_recipe_sha256"],
        "pipeline_version": __version__,
        "runtime_versions": runtime_versions,
    }
    if resume:
        if not plan_path.is_file():
            raise OutputExistsError(
                "Resume requires a v3 generation plan; use --overwrite for an older run"
            )
        existing_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing_plan.get("generation_fingerprint") != generation_fingerprint:
            raise OutputExistsError(
                "Resume refused because the generation fingerprint changed"
            )
    else:
        write_json(plan_path, plan, overwrite=overwrite)

    # Resume compatibility is now established.  Only after that read-only
    # preflight may run-owned metadata be replaced.
    source_snapshot = _output_path(output, "manifests/source.jsonl")
    metadata_overwrite = resume or overwrite
    if source_snapshot.resolve() != source_manifest:
        write_jsonl(source_snapshot, sources, overwrite=metadata_overwrite)
        write_csv(
            _output_path(output, "manifests/source.csv"),
            sources,
            overwrite=metadata_overwrite,
        )
    write_jsonl(
        _output_path(output, "manifests/generation_sources.jsonl"),
        eligible,
        overwrite=metadata_overwrite,
    )
    write_csv(
        _output_path(output, "manifests/generation_sources.csv"),
        eligible,
        overwrite=metadata_overwrite,
    )

    shard_paths = {
        str(ordinal): str(
            _output_path(
                output,
                Path(".generation")
                / "shards"
                / f"{ordinal:08d}-{source['source_uid']}.jsonl",
            )
        )
        for ordinal, source in enumerate(eligible)
    }
    preloaded: dict[int, Path] = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for ordinal, source in enumerate(eligible):
        shard_path = Path(shard_paths[str(ordinal)])
        if (
            resume
            and shard_path.is_file()
            and _checkpoint_digest_path(shard_path).is_file()
        ):
            preloaded[ordinal] = shard_path
        else:
            pending.append((ordinal, source))

    requested_workers = int(
        config["execution"]["workers"] if workers is None else workers
    )
    requested_in_flight = int(
        config["execution"]["max_in_flight"]
        if max_in_flight is None
        else max_in_flight
    )
    actual_workers = resolve_worker_count(requested_workers, max(1, len(pending)))
    execution_runtime_sha256 = stable_hash(
        {
            **config["execution"],
            "workers": requested_workers,
            "max_in_flight": requested_in_flight,
        }
    )
    context = {
        "config": config,
        "source_root": str(source_root),
        "output": str(output.resolve()),
        "variant_count": variant_count,
        "extension": extension,
        "scenario_bank": scenario_bank,
        "resume": resume,
        "overwrite": overwrite,
        "shard_paths": shard_paths,
    }
    generated_batches = iter(
        ordered_bounded_process_map(
            _generation_worker,
            pending,
            workers=actual_workers,
            max_in_flight=requested_in_flight,
            start_method=str(config["execution"]["start_method"]),
            initializer=_generation_worker_initializer,
            initargs=(context,),
            max_tasks_per_child=(
                None
                if str(config["execution"]["start_method"]) == "fork"
                else int(config["execution"]["max_tasks_per_child"])
            ),
        )
    )
    generation_audit = DistributionAuditAccumulator()

    def generated_records() -> Iterator[dict[str, Any]]:
        next_generated: tuple[int, list[dict[str, Any]]] | None = None
        for ordinal in range(len(eligible)):
            if ordinal in preloaded:
                source = eligible[ordinal]
                view = str(source["view_type"]).upper()
                records = _load_checkpoint_shard(
                    preloaded[ordinal],
                    output,
                    source,
                    variant_count,
                    scenario_bank[view],
                    config,
                    extension,
                )
            else:
                if next_generated is None:
                    next_generated = next(generated_batches)
                generated_ordinal, records = next_generated
                if generated_ordinal != ordinal:
                    raise RuntimeError("Parallel reducer received an out-of-order source batch")
                next_generated = None
            for record in records:
                generation_audit.update(record)
                yield record

    run_path = _output_path(output, "run.json")
    try:
        written_count = write_jsonl_and_csv_stream(
            synthetic_manifest,
            synthetic_csv,
            generated_records(),
            overwrite=metadata_overwrite,
        )
    except BaseException as error:
        if run_path.exists():
            run = _load_run(run_path)
            run.update(
                {
                    "status": "generation_failed",
                    "generation_failed_at": utc_now(),
                    "generation_error_type": type(error).__name__,
                }
            )
            write_json(run_path, run, overwrite=True)
        raise

    audit = generation_audit.finalize()
    if written_count != audit["record_count"]:
        raise RuntimeError("Synthetic manifest count differs from the generation audit")
    audit.update(
        {
            "eligible_source_count": len(eligible),
            "variants_per_source": variant_count,
            "excluded_fold": exclude_fold,
            "config_sha256": config["_config_sha256"],
            "generation_recipe_sha256": config["_generation_recipe_sha256"],
            "execution_config_sha256": config["_execution_config_sha256"],
            "execution_runtime_sha256": execution_runtime_sha256,
            "generation_fingerprint": generation_fingerprint,
            "execution_backend": "cpu_process_pool",
            "workers_requested": requested_workers,
            "workers_used": actual_workers,
            "max_in_flight": requested_in_flight,
            "checkpoint_sources_reused": len(preloaded),
        }
    )
    write_json(
        _output_path(output, "qc/generation_summary.json"),
        audit,
        overwrite=True,
    )
    atomic_write_text(
        _output_path(output, "config.generation.resolved.yaml"),
        dump_resolved_yaml(config),
        overwrite=metadata_overwrite,
    )
    if run_path.exists():
        run = _load_run(run_path)
    else:
        run = {
            "schema_version": CURRENT_GENERATION_SCHEMA_VERSION,
            "run_id": stable_id(
                "run",
                source_snapshot_sha256,
                str(source_root),
                config["_generation_recipe_sha256"],
                exclude_fold,
            ),
            "stage": "Dataset",
            "created_at": utc_now(),
            "protocol": config["run"]["protocol"],
            "code_version": __version__,
            "runtime_versions": runtime_versions,
            "config_sha256": config["_config_sha256"],
            "source_root": str(source_root),
        }
    run.update(
        {
            "schema_version": CURRENT_GENERATION_SCHEMA_VERSION,
            "status": "generated",
            "generated_at": utc_now(),
            "source_manifest": str(source_manifest),
            "source_manifest_sha256": source_snapshot_sha256,
            "input_source_manifest_sha256": source_manifest_sha256,
            "generation_config_sha256": config["_config_sha256"],
            "generation_recipe_sha256": config["_generation_recipe_sha256"],
            "execution_config_sha256": config["_execution_config_sha256"],
            "execution_runtime_sha256": execution_runtime_sha256,
            "generation_fingerprint": generation_fingerprint,
            "generation_summary": audit,
        }
    )
    write_json(run_path, run, overwrite=True)
    return audit


def validate_run(output: Path) -> dict[str, Any]:
    source_manifest = output / "manifests" / "source.jsonl"
    generation_source_manifest = output / "manifests" / "generation_sources.jsonl"
    synthetic_manifest = output / "manifests" / "synthetic.jsonl"
    run_path = output / "run.json"
    plan_path = output / ".generation" / "plan.json"
    generation_summary_path = output / "qc" / "generation_summary.json"
    resolved_config_path = output / "config.generation.resolved.yaml"
    issues = _IssueCollector()
    owned_relatives = (
        "manifests",
        "qc",
        ".generation",
        ".generation/shards",
        "images",
        "masks",
        "run.json",
        "config.generation.resolved.yaml",
        "manifests/source.jsonl",
        "manifests/generation_sources.jsonl",
        "manifests/synthetic.jsonl",
        ".generation/plan.json",
        "qc/generation_summary.json",
    )
    owned_path_is_contained: dict[str, bool] = {}
    for relative in owned_relatives:
        try:
            _output_path(output, relative)
        except ValueError:
            owned_path_is_contained[relative] = False
            issues.append(
                {
                    "severity": "error",
                    "code": "run_owned_path_escapes_output",
                    "path": relative,
                }
            )
        else:
            owned_path_is_contained[relative] = True
    source_schema = load_packaged_schema("source_manifest.schema.json")
    legacy_source_schema = load_packaged_schema(
        "source_manifest_v1.schema.json"
    )
    synthetic_schema = load_packaged_schema("synthetic_manifest.schema.json")

    run_metadata = (
        _read_json_object_for_validation(run_path, issues, "run_json_invalid")
        if owned_path_is_contained["run.json"] and run_path.exists()
        else None
    )
    plan = (
        _read_json_object_for_validation(
            plan_path, issues, "generation_plan_invalid"
        )
        if owned_path_is_contained[".generation/plan.json"]
        and plan_path.exists()
        else None
    )
    generation_summary = (
        _read_json_object_for_validation(
            generation_summary_path, issues, "generation_summary_invalid"
        )
        if owned_path_is_contained["qc/generation_summary.json"]
        and generation_summary_path.exists()
        else None
    )
    run_version = (
        str(run_metadata.get("schema_version"))
        if run_metadata is not None
        else None
    )
    run_declares_generated_current = bool(
        run_metadata is not None
        and run_version == CURRENT_GENERATION_SCHEMA_VERSION
        and (
            "generation_recipe_sha256" in run_metadata
            or run_metadata.get("status")
            in {"generated", "validated", "validation_failed"}
        )
    )
    summary_declares_current = bool(
        generation_summary is not None
        and "generation_recipe_sha256" in generation_summary
    )
    current_run_expected = bool(
        (
            owned_path_is_contained[".generation/plan.json"]
            and plan_path.exists()
        )
        or run_declares_generated_current
        or summary_declares_current
    )
    legacy_v1_expected = run_version == "1.0" and not current_run_expected
    if run_metadata is None and not run_path.exists():
        issues.append({"severity": "error", "code": "missing_run_metadata"})
    elif run_version not in {"1.0", CURRENT_GENERATION_SCHEMA_VERSION}:
        issues.append(
            {
                "severity": "error",
                "code": "run_schema_version_unsupported",
                "schema_version": run_version,
            }
        )
    if not current_run_expected and not legacy_v1_expected:
        issues.append(
            {"severity": "error", "code": "run_schema_contract_missing"}
        )
    if current_run_expected and not (
        owned_path_is_contained[".generation/plan.json"]
        and plan_path.is_file()
    ):
        issues.append(
            {"severity": "error", "code": "generation_plan_missing"}
        )
    if current_run_expected and not (
        owned_path_is_contained["qc/generation_summary.json"]
        and generation_summary_path.is_file()
    ):
        issues.append(
            {"severity": "error", "code": "generation_summary_missing"}
        )

    generation_config: dict[str, Any] | None = None
    if current_run_expected:
        if not (
            owned_path_is_contained["config.generation.resolved.yaml"]
            and resolved_config_path.is_file()
        ):
            issues.append(
                {"severity": "error", "code": "generation_config_missing"}
            )
        else:
            try:
                generation_config = load_config(resolved_config_path)
            except Exception as error:
                issues.append(
                    {
                        "severity": "error",
                        "code": "generation_config_invalid",
                        "detail": str(error),
                    }
                )
    if current_run_expected and plan is not None:
        required_plan_fields = {
            "schema_version",
            "generation_fingerprint",
            "source_manifest_sha256",
            "eligible_source_count",
            "variants_per_source",
            "generation_recipe_sha256",
            "pipeline_version",
            "runtime_versions",
        }
        missing_plan_fields = sorted(required_plan_fields - set(plan))
        fingerprint = plan.get("generation_fingerprint")
        plan_contract_valid = bool(
            not missing_plan_fields
            and plan.get("schema_version") == CURRENT_GENERATION_SCHEMA_VERSION
            and isinstance(fingerprint, str)
            and len(fingerprint) == 64
            and all(character in "0123456789abcdef" for character in fingerprint)
            and isinstance(plan.get("eligible_source_count"), int)
            and not isinstance(plan.get("eligible_source_count"), bool)
            and int(plan.get("eligible_source_count", -1)) >= 0
            and isinstance(plan.get("variants_per_source"), int)
            and not isinstance(plan.get("variants_per_source"), bool)
            and int(plan.get("variants_per_source", 0)) >= 1
            and isinstance(plan.get("runtime_versions"), dict)
            and isinstance(plan.get("pipeline_version"), str)
        )
        if not plan_contract_valid:
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_plan_contract_invalid",
                    "fields": missing_plan_fields,
                }
            )
        if run_metadata is not None:
            for field in (
                "generation_fingerprint",
                "generation_recipe_sha256",
            ):
                if run_metadata.get(field) != plan.get(field):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "run_generation_plan_disagreement",
                            "field": field,
                        }
                    )
        if generation_summary is not None:
            for field in (
                "generation_fingerprint",
                "generation_recipe_sha256",
            ):
                if generation_summary.get(field) != plan.get(field):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "summary_generation_plan_disagreement",
                            "field": field,
                        }
                    )
    source_manifest_available = bool(
        owned_path_is_contained["manifests/source.jsonl"]
        and source_manifest.exists()
    )
    generation_source_manifest_available = bool(
        owned_path_is_contained["manifests/generation_sources.jsonl"]
        and generation_source_manifest.exists()
    )
    synthetic_manifest_available = bool(
        owned_path_is_contained["manifests/synthetic.jsonl"]
        and synthetic_manifest.exists()
    )
    if not source_manifest_available:
        issues.append({"severity": "error", "code": "missing_source_manifest"})
    if not synthetic_manifest_available:
        issues.append({"severity": "error", "code": "missing_synthetic_manifest"})
    if not generation_source_manifest_available:
        issues.append({"severity": "error", "code": "missing_generation_source_manifest"})
    sources = (
        _read_jsonl_for_validation(
            source_manifest, issues, "source_manifest_json_invalid"
        )
        if source_manifest_available
        else []
    )
    generation_sources = (
        _read_jsonl_for_validation(
            generation_source_manifest,
            issues,
            "generation_source_manifest_json_invalid",
        )
        if generation_source_manifest_available
        else []
    )
    folds_by_group: dict[str, set[int]] = defaultdict(set)
    source_ids: set[str] = set()
    sources_by_id: dict[str, dict[str, Any]] = {}
    for source in sources:
        if not isinstance(source, dict):
            issues.append(
                {"severity": "error", "code": "source_record_not_object"}
            )
            continue
        record_source_schema = (
            legacy_source_schema
            if source.get("schema_version") == "1.0"
            else source_schema
        )
        contract_errors = schema_errors(source, record_source_schema)
        if contract_errors:
            issues.append(
                {
                    "severity": "error",
                    "code": "source_schema_violation",
                    "source_uid": source.get("source_uid"),
                    "details": contract_errors,
                }
            )
            continue
        required = {
            "schema_version",
            "source_uid",
            "source_asset_sha256",
            "source_path",
            "specimen_no",
            "view_type",
            "view_role",
            "capture_id",
            "specimen_group_id",
            "split_group_id",
            "fold_id",
            "metadata_match_status",
            "eligible_for_synthesis",
        }
        if current_run_expected:
            required |= {
                "exposure_temperature_c",
                "exposure_class",
                "exposure_target",
                "label_basis",
                "metadata_ref",
                "source_damage_target",
                "source_damage_target_basis",
            }
        missing = sorted(required - set(source))
        if missing:
            issues.append(
                {"severity": "error", "code": "source_required_fields_missing", "fields": missing}
            )
            continue
        if current_run_expected and generation_config is not None:
            label_contract_issues = _source_label_contract_issues(
                source, generation_config
            )
            if label_contract_issues:
                issues.append(
                    {
                        "severity": "error",
                        "code": "source_label_contract_invalid",
                        "source_uid": source.get("source_uid"),
                        "details": label_contract_issues,
                    }
                )
        if source["source_uid"] in source_ids:
            issues.append(
                {"severity": "error", "code": "duplicate_source_uid", "source_uid": source["source_uid"]}
            )
        source_ids.add(source["source_uid"])
        sources_by_id.setdefault(source["source_uid"], source)
        folds_by_group[str(source["split_group_id"])].add(int(source["fold_id"]))
    for group, folds in folds_by_group.items():
        if len(folds) > 1:
            issues.append(
                {"severity": "error", "code": "split_group_crosses_folds", "group": group, "folds": sorted(folds)}
            )
    generation_source_ids: set[str] = set()
    valid_generation_sources: list[dict[str, Any]] = []
    for source in generation_sources:
        if not isinstance(source, dict):
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_source_record_not_object",
                }
            )
            continue
        record_source_schema = (
            legacy_source_schema
            if source.get("schema_version") == "1.0"
            else source_schema
        )
        contract_errors = schema_errors(source, record_source_schema)
        if contract_errors:
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_source_schema_violation",
                    "source_uid": source.get("source_uid"),
                    "details": contract_errors,
                }
            )
            continue
        valid_generation_sources.append(source)
        source_uid = source.get("source_uid")
        if not isinstance(source_uid, str) or not source_uid:
            issues.append(
                {"severity": "error", "code": "generation_source_uid_missing"}
            )
            continue
        if source_uid in generation_source_ids:
            issues.append(
                {
                    "severity": "error",
                    "code": "duplicate_generation_source_uid",
                    "source_uid": source_uid,
                }
            )
        generation_source_ids.add(source_uid)
        if source_uid not in source_ids:
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_source_not_in_snapshot",
                    "source_uid": source_uid,
                }
            )
        elif source != sources_by_id[source_uid]:
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_source_differs_from_snapshot",
                    "source_uid": source_uid,
                }
            )
        if not source.get("eligible_for_synthesis"):
            issues.append(
                {
                    "severity": "error",
                    "code": "ineligible_generation_source",
                    "source_uid": source_uid,
                }
            )
        if generation_config is not None:
            primary_surface_view = str(
                generation_config["input"]["primary_surface_view"]
            ).upper()
            if str(source.get("view_type", "")).upper() != primary_surface_view:
                issues.append(
                    {
                        "severity": "error",
                        "code": "non_primary_surface_generation_source",
                        "source_uid": source_uid,
                        "view_type": source.get("view_type"),
                        "expected": primary_surface_view,
                    }
                )

    excluded_fold = None
    if generation_summary is not None:
        excluded_fold = generation_summary.get("excluded_fold")
        if excluded_fold is not None and not isinstance(excluded_fold, int):
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_summary_excluded_fold_invalid",
                }
            )
            excluded_fold = None
    if excluded_fold is not None:
        for source in valid_generation_sources:
            if source["fold_id"] == excluded_fold:
                issues.append(
                    {
                        "severity": "error",
                        "code": "excluded_fold_in_generation_sources",
                        "source_uid": source.get("source_uid"),
                        "fold_id": source.get("fold_id"),
                    }
                )
    seen_outputs: set[str] = set()
    seen_mask_outputs: set[str] = set()
    seen_synthetic_ids: set[str] = set()
    seen_source_variants: set[tuple[str, int]] = set()
    scenario_descriptors: dict[str, tuple[Any, Any]] = {}
    synthetic_record_count = 0
    validation_audit = DistributionAuditAccumulator()
    synthetic_records = (
        _read_jsonl_for_validation(
            synthetic_manifest, issues, "synthetic_manifest_json_invalid"
        )
        if synthetic_manifest_available
        else []
    )
    for record in synthetic_records:
        synthetic_record_count += 1
        if not isinstance(record, dict):
            issues.append(
                {"severity": "error", "code": "synthetic_record_not_object"}
            )
            continue
        record_version = str(record.get("schema_version"))
        record_is_current = (
            current_run_expected
            or record_version == CURRENT_GENERATION_SCHEMA_VERSION
        )
        if legacy_v1_expected and record_version != "1.0":
            issues.append(
                {
                    "severity": "error",
                    "code": "synthetic_run_schema_version_disagreement",
                    "schema_version": record_version,
                }
            )
            continue
        if not record_is_current and not legacy_v1_expected:
            issues.append(
                {
                    "severity": "error",
                    "code": "synthetic_schema_version_unsupported",
                    "schema_version": record_version,
                }
            )
            continue
        if record_is_current:
            contract_errors = schema_errors(record, synthetic_schema)
            if contract_errors:
                issues.append(
                    {
                        "severity": "error",
                        "code": "synthetic_schema_violation",
                        "synthetic_uid": record.get("synthetic_uid"),
                        "details": contract_errors,
                    }
                )
                continue
        validation_audit.update(record)
        required = {
            "schema_version",
            "synthetic_uid",
            "source_uid",
            "scenario_id",
            "scenario_profile",
            "scenario_severity",
            "output_path",
            "output_sha256",
            "surface_signal_policy",
            "transform_trace",
            "generic_observability",
            "observability_basis",
            "damage_evidence_status",
            "qc_status",
        }
        if record_is_current:
            required |= {
                "source_asset_sha256",
                "lineage_group_id",
                "capture_id",
                "split_group_id",
                "fold_id",
                "variant_index",
                "observation_scenario_id",
                "observation_seed",
                "damage_scenario_id",
                "damage_seed",
                "hard_negative_scenario_id",
                "hard_negative_seed",
                "procedural_hard_negative_scenario_id",
                "observation_confounder_types",
                "sample_seed",
                "sample_kind",
                "seed_chain",
                "mask_outputs",
                "source_damage_annotation_status",
                "exposure_class",
                "exposure_target",
                "label_basis",
                "source_damage_target",
                "source_damage_target_basis",
                "damage_classification_target",
                "damage_classification_label",
                "damage_classification_basis",
                "requested_early_freeze_evidence_level",
                "early_freeze_evidence_level",
                "early_freeze_evidence_basis",
                "connected_microcrack_evidence",
                "supervision_scope",
                "negative_claim_scope",
                "injected_damage_types",
                "hard_negative_types",
                "damage_vector",
                "damage_instances",
                "constraint_trace",
                "constraint_status",
                "qc_metrics",
                "pipeline_id",
                "pipeline_version",
                "config_sha256",
                "generation_recipe_sha256",
                "observation_config_sha256",
                "damage_config_sha256",
                "hard_negative_config_sha256",
                "constraint_config_sha256",
            }
        missing = sorted(required - set(record))
        if missing:
            issues.append(
                {"severity": "error", "code": "synthetic_required_fields_missing", "fields": missing}
            )
            continue
        if record["synthetic_uid"] in seen_synthetic_ids:
            issues.append(
                {"severity": "error", "code": "duplicate_synthetic_uid", "synthetic_uid": record["synthetic_uid"]}
            )
        seen_synthetic_ids.add(record["synthetic_uid"])
        if record["source_uid"] not in source_ids:
            issues.append(
                {"severity": "error", "code": "unknown_source_uid", "source_uid": record["source_uid"]}
            )
        if generation_source_manifest_available and record["source_uid"] not in generation_source_ids:
            issues.append(
                {
                    "severity": "error",
                    "code": "source_not_selected_for_generation",
                    "source_uid": record["source_uid"],
                }
            )
        if record_is_current:
            source_variant = (record["source_uid"], int(record["variant_index"]))
            if source_variant in seen_source_variants:
                issues.append(
                    {
                        "severity": "error",
                        "code": "duplicate_source_variant",
                        "source_uid": record["source_uid"],
                        "variant_index": record["variant_index"],
                    }
                )
            seen_source_variants.add(source_variant)

            source_record = sources_by_id.get(record["source_uid"])
            if source_record is not None:
                expected_provenance = {
                    "source_asset_sha256": source_record["source_asset_sha256"],
                    "lineage_group_id": source_record["specimen_group_id"],
                    "capture_id": source_record["capture_id"],
                    "split_group_id": source_record["split_group_id"],
                    "fold_id": source_record["fold_id"],
                    "exposure_class": source_record.get("exposure_class"),
                    "exposure_target": source_record.get("exposure_target"),
                    "label_basis": source_record.get("label_basis"),
                    "source_damage_target": source_record.get(
                        "source_damage_target"
                    ),
                    "source_damage_target_basis": source_record.get(
                        "source_damage_target_basis"
                    ),
                }
                differing_fields = sorted(
                    name
                    for name, expected in expected_provenance.items()
                    if record.get(name) != expected
                )
                if differing_fields:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "synthetic_source_provenance_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                            "fields": differing_fields,
                        }
                    )

            seed_chain = record["seed_chain"]
            seed_disagreements = sorted(
                field
                for field in (
                    "observation_seed",
                    "damage_seed",
                    "hard_negative_seed",
                    "sample_seed",
                )
                if seed_chain.get(field) != record.get(field)
            )
            if seed_disagreements:
                issues.append(
                    {
                        "severity": "error",
                        "code": "seed_chain_top_level_disagreement",
                        "synthetic_uid": record["synthetic_uid"],
                        "fields": seed_disagreements,
                    }
                )

            if record["config_sha256"] != record["generation_recipe_sha256"]:
                issues.append(
                    {
                        "severity": "error",
                        "code": "sample_config_recipe_hash_disagreement",
                        "synthetic_uid": record["synthetic_uid"],
                    }
                )
            if plan is not None:
                for field in ("generation_recipe_sha256", "pipeline_version"):
                    if record.get(field) != plan.get(field):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "sample_generation_plan_disagreement",
                                "synthetic_uid": record["synthetic_uid"],
                                "field": field,
                            }
                        )

            planned_variants = plan.get("variants_per_source") if plan else None
            variant_in_range = bool(
                isinstance(planned_variants, int)
                and not isinstance(planned_variants, bool)
                and 0 <= int(record["variant_index"]) < planned_variants
            )
            if plan is not None and not variant_in_range:
                issues.append(
                    {
                        "severity": "error",
                        "code": "variant_index_outside_generation_plan",
                        "synthetic_uid": record["synthetic_uid"],
                        "variant_index": record["variant_index"],
                    }
                )

            if (
                generation_config is not None
                and source_record is not None
                and (plan is None or variant_in_range)
            ):
                variant_index = int(record["variant_index"])
                view = str(source_record["view_type"]).upper()
                observation = build_scenario(variant_index, view, generation_config)
                observations_per_asset = int(
                    generation_config["damage"]["observations_per_asset"]
                )
                morphology = build_morphology_scenario(
                    variant_index // observations_per_asset,
                    view,
                    generation_config,
                )
                expected_scenario_id = stable_id(
                    "scenario",
                    observation["observation_scenario_id"],
                    morphology["morphology_scenario_id"],
                )
                expected_hard_id = stable_id(
                    "hardneg",
                    morphology["hard_negative_scenario_id"],
                    observation["observation_scenario_id"],
                )
                expected_sample_seed = int(
                    stable_hash(
                        observation["scenario_seed"],
                        record["source_uid"],
                        "spatial",
                    )[:16],
                    16,
                )
                expected_recipe_hash = generation_config[
                    "_generation_recipe_sha256"
                ]
                producer_version = (
                    str(plan["pipeline_version"])
                    if plan is not None and "pipeline_version" in plan
                    else str(record["pipeline_version"])
                )
                expected_uid = stable_id(
                    "synthetic",
                    record["source_uid"],
                    expected_scenario_id,
                    expected_recipe_hash,
                    producer_version,
                )
                extension = str(
                    generation_config["synthesis"]["output_format"]
                ).casefold().lstrip(".")
                if extension == "jpeg":
                    extension = "jpg"
                expected_damage_vector = {
                    name: round(
                        float(
                            morphology.get("damage_parameters", {})
                            .get(name, {})
                            .get("intensity_control_0_1", 0.0)
                        ),
                        6,
                    )
                    for name in DAMAGE_TYPES
                }
                expected_values = {
                    "synthetic_uid": expected_uid,
                    "scenario_id": expected_scenario_id,
                    "scenario_profile": observation["profile"],
                    "scenario_severity": observation["severity"],
                    "observation_scenario_id": observation[
                        "observation_scenario_id"
                    ],
                    "observation_seed": observation["observation_seed"],
                    "damage_scenario_id": morphology["damage_scenario_id"],
                    "damage_seed": morphology["damage_seed"],
                    "procedural_hard_negative_scenario_id": morphology[
                        "hard_negative_scenario_id"
                    ],
                    "hard_negative_scenario_id": expected_hard_id,
                    "hard_negative_seed": morphology["hard_negative_seed"],
                    "sample_seed": expected_sample_seed,
                    "damage_recipe_id": morphology["damage_recipe_id"],
                    "requested_early_freeze_evidence_level": morphology[
                        "requested_early_freeze_evidence_level"
                    ],
                    "hard_negative_recipe_id": morphology[
                        "hard_negative_recipe_id"
                    ],
                    "damage_asset_index": morphology["asset_index"],
                    "requested_damage_types": morphology["damage_types"],
                    "damage_vector": expected_damage_vector,
                    "generation_recipe_sha256": expected_recipe_hash,
                    "config_sha256": expected_recipe_hash,
                    "observation_config_sha256": generation_config[
                        "_observation_config_sha256"
                    ],
                    "damage_config_sha256": generation_config[
                        "_damage_config_sha256"
                    ],
                    "hard_negative_config_sha256": generation_config[
                        "_hard_negative_config_sha256"
                    ],
                    "constraint_config_sha256": generation_config[
                        "_constraint_config_sha256"
                    ],
                    "output_path": (
                        Path("images")
                        / record["source_uid"]
                        / f"{expected_uid}.{extension}"
                    ).as_posix(),
                }
                deterministic_differences = sorted(
                    name
                    for name, expected in expected_values.items()
                    if record.get(name) != expected
                )
                if seed_chain.get("master_seed") != int(
                    generation_config["run"]["seed"]
                ):
                    deterministic_differences.append("seed_chain.master_seed")
                morphology_trace = next(
                    (
                        item
                        for item in record["transform_trace"]
                        if isinstance(item, dict)
                        and item.get("name") == "morphology_compositor"
                    ),
                    None,
                )
                if (
                    morphology_trace is None
                    or morphology_trace.get("morphology_scenario_id")
                    != morphology["morphology_scenario_id"]
                ):
                    deterministic_differences.append(
                        "transform_trace.morphology_scenario_id"
                    )
                elif (
                    morphology_trace.get("sample_role")
                    != morphology["sample_role"]
                    or morphology_trace.get("damage_recipe_id")
                    != morphology["damage_recipe_id"]
                    or morphology_trace.get("hard_negative_recipe_id")
                    != morphology["hard_negative_recipe_id"]
                    or morphology_trace.get("generation_attempt_count")
                    != record["generation_attempt_count"]
                ):
                    deterministic_differences.append(
                        "transform_trace.morphology_descriptor"
                    )
                expected_parameters = morphology.get("damage_parameters", {})
                attempt_index = int(record["generation_attempt_count"]) - 1
                expected_damage_instance_seed = int(
                    stable_hash(
                        morphology["damage_scenario_id"],
                        record["source_uid"],
                        "damage-spatial",
                        attempt_index,
                    )[:16],
                    16,
                )
                expected_hard_instance_seed = int(
                    stable_hash(
                        morphology["hard_negative_scenario_id"],
                        record["source_uid"],
                        "hard-negative-spatial",
                        attempt_index,
                    )[:16],
                    16,
                )
                instance_damage_types = [
                    instance.get("damage_type")
                    for instance in record["damage_instances"]
                ]
                if instance_damage_types != list(morphology["damage_types"]):
                    deterministic_differences.append(
                        "damage_instances.damage_types"
                    )
                for instance in record["damage_instances"]:
                    damage_type = instance.get("damage_type")
                    if not isinstance(damage_type, str):
                        deterministic_differences.append(
                            "damage_instances.damage_type"
                        )
                        continue
                    parameters = expected_parameters.get(damage_type)
                    if parameters is None:
                        deterministic_differences.append(
                            "damage_instances.damage_type"
                        )
                        continue
                    if instance.get("requested_parameters") != parameters:
                        deterministic_differences.append(
                            f"damage_instances.{damage_type}.requested_parameters"
                        )
                    severity = instance.get("severity", {})
                    if not isinstance(severity, dict) or severity.get(
                        "score_0_1"
                    ) != parameters["intensity_control_0_1"]:
                        deterministic_differences.append(
                            f"damage_instances.{damage_type}.severity"
                        )
                    expected_damage_instance_values = {
                        "instance_uid": stable_id(
                            "damageinst",
                            morphology["damage_scenario_id"],
                            record["source_uid"],
                            damage_type,
                        ),
                        "asset_uid": stable_id(
                            "asset",
                            morphology["damage_scenario_id"],
                            damage_type,
                            parameters,
                        ),
                        "asset_origin": "procedural_parametric",
                        "asset_review_status": morphology[
                            "damage_recipe_review_status"
                        ],
                        "generator_version": MORPHOLOGY_GENERATOR_VERSION,
                        "instance_seed": expected_damage_instance_seed,
                    }
                    if any(
                        instance.get(name) != expected
                        for name, expected in expected_damage_instance_values.items()
                    ):
                        deterministic_differences.append(
                            f"damage_instances.{damage_type}.identity"
                        )
                expected_hard_parameters = morphology.get(
                    "hard_negative_parameters", {}
                )
                instance_hard_types = [
                    instance.get("type")
                    for instance in record["hard_negative_instances"]
                ]
                if instance_hard_types != list(
                    morphology["hard_negative_types"]
                ):
                    deterministic_differences.append(
                        "hard_negative_instances.types"
                    )
                for instance in record["hard_negative_instances"]:
                    hard_type = instance.get("type")
                    if not isinstance(hard_type, str):
                        deterministic_differences.append(
                            "hard_negative_instances.type"
                        )
                        continue
                    parameters = expected_hard_parameters.get(hard_type)
                    if parameters is None:
                        deterministic_differences.append(
                            "hard_negative_instances.type"
                        )
                        continue
                    expected_hard_instance_values = {
                        "instance_uid": stable_id(
                            "hardinst",
                            morphology["hard_negative_scenario_id"],
                            record["source_uid"],
                            hard_type,
                        ),
                        "type": hard_type,
                        "origin": "procedural_parametric",
                        "generator_version": MORPHOLOGY_GENERATOR_VERSION,
                        "instance_seed": expected_hard_instance_seed,
                        "requested_parameters": parameters,
                    }
                    if any(
                        instance.get(name) != expected
                        for name, expected in expected_hard_instance_values.items()
                    ):
                        deterministic_differences.append(
                            f"hard_negative_instances.{hard_type}"
                        )
                if deterministic_differences:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "synthetic_deterministic_lineage_invalid",
                            "synthetic_uid": record["synthetic_uid"],
                            "fields": sorted(set(deterministic_differences)),
                        }
                    )
        descriptor = (record["scenario_profile"], record["scenario_severity"])
        existing_descriptor = scenario_descriptors.setdefault(record["scenario_id"], descriptor)
        if existing_descriptor != descriptor:
            issues.append(
                {"severity": "error", "code": "scenario_descriptor_changed", "scenario_id": record["scenario_id"]}
            )
        path = (output / record["output_path"]).resolve()
        output_root = output.resolve()
        if path != output_root and output_root not in path.parents:
            issues.append(
                {"severity": "error", "code": "output_path_escapes_run", "path": record["output_path"]}
            )
            continue
        if not path.is_file():
            issues.append({"severity": "error", "code": "missing_output", "path": record["output_path"]})
            continue
        if record["output_path"] in seen_outputs:
            issues.append({"severity": "error", "code": "duplicate_output_path", "path": record["output_path"]})
        seen_outputs.add(record["output_path"])
        actual_hash = sha256_file(path)
        if actual_hash != record["output_sha256"]:
            issues.append({"severity": "error", "code": "output_hash_mismatch", "path": record["output_path"]})
        output_derived_qc_metrics: dict[str, Any] = {}
        try:
            with Image.open(path) as opened:
                actual_output_size = opened.size
                decoded_output = opened.convert("RGB")
                decoded_output.load()
            output_array = np.asarray(decoded_output, dtype=np.float32) / 255.0
            output_gray = np.sum(
                output_array * np.asarray([0.2126, 0.7152, 0.0722]),
                axis=2,
            )
            low, high = np.quantile(output_gray, [0.05, 0.95])
            output_derived_qc_metrics = {
                "dynamic_range_5_95": round(float((high - low) * 255.0), 6),
                "dark_clipping_ratio": round(
                    float(np.mean(output_gray <= 5.0 / 255.0)), 6
                ),
                "bright_clipping_ratio": round(
                    float(np.mean(output_gray >= 250.0 / 255.0)), 6
                ),
                "mean_luminance": round(float(np.mean(output_gray)), 6),
                "std_luminance": round(float(np.std(output_gray)), 6),
            }
        except (OSError, ValueError) as error:
            issues.append(
                {
                    "severity": "error",
                    "code": "output_decode_failed",
                    "path": record["output_path"],
                    "detail": str(error),
                }
            )
            actual_output_size = None
        if actual_output_size is not None and actual_output_size != (
            int(record.get("output_width", -1)),
            int(record.get("output_height", -1)),
        ):
            issues.append(
                {
                    "severity": "error",
                    "code": "output_dimension_mismatch",
                    "path": record["output_path"],
                    "actual": list(actual_output_size),
                }
            )
        if record_is_current:
            expected_composite_hard_id = stable_id(
                "hardneg",
                record.get("procedural_hard_negative_scenario_id"),
                record.get("observation_scenario_id"),
            )
            if record.get("hard_negative_scenario_id") != expected_composite_hard_id:
                issues.append(
                    {
                        "severity": "error",
                        "code": "hard_negative_composite_id_invalid",
                        "synthetic_uid": record.get("synthetic_uid"),
                    }
                )
            expected_mask_names = {
                "injected_damage_semantic_bits",
                "hard_negative_semantic_bits",
                "damage_total",
                "hard_negative_total",
                "damage_supervision_valid",
                *DAMAGE_FACTOR_OUTPUT_KEYS.values(),
                *HARD_NEGATIVE_FACTOR_OUTPUT_KEYS.values(),
                "valid_surface",
                "occlusion",
                "damage_render_change",
                "procedural_hard_negative_render_change",
                "procedural_hard_negative_support",
            }
            binary_mask_names = {
                "damage_total",
                "hard_negative_total",
                "damage_supervision_valid",
                *DAMAGE_FACTOR_OUTPUT_KEYS.values(),
                *HARD_NEGATIVE_FACTOR_OUTPUT_KEYS.values(),
                "valid_surface",
                "occlusion",
                "damage_render_change",
                "procedural_hard_negative_render_change",
                "procedural_hard_negative_support",
            }
            mask_outputs = record.get("mask_outputs", {})
            if set(mask_outputs) != expected_mask_names:
                issues.append(
                    {
                        "severity": "error",
                        "code": "mask_output_set_invalid",
                        "synthetic_uid": record["synthetic_uid"],
                    }
                )
                continue
            decoded_masks: dict[str, np.ndarray] = {}
            mask_failed = False
            for mask_name, artifact in mask_outputs.items():
                if not isinstance(artifact, dict):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_artifact_record_invalid",
                            "synthetic_uid": record["synthetic_uid"],
                            "mask_name": mask_name,
                        }
                    )
                    mask_failed = True
                    continue
                relative_mask = str(artifact.get("path", ""))
                expected_relative_mask = (
                    Path("masks")
                    / record["source_uid"]
                    / record["synthetic_uid"]
                    / f"{mask_name}.png"
                ).as_posix()
                if relative_mask != expected_relative_mask:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_output_path_invalid",
                            "path": relative_mask,
                            "expected": expected_relative_mask,
                        }
                    )
                    mask_failed = True
                mask_path = (output / relative_mask).resolve()
                if mask_path != output_root and output_root not in mask_path.parents:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_path_escapes_run",
                            "path": relative_mask,
                        }
                    )
                    mask_failed = True
                    continue
                if relative_mask in seen_mask_outputs:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "duplicate_mask_output_path",
                            "path": relative_mask,
                        }
                    )
                seen_mask_outputs.add(relative_mask)
                if not mask_path.is_file():
                    issues.append(
                        {"severity": "error", "code": "missing_mask", "path": relative_mask}
                    )
                    mask_failed = True
                    continue
                if sha256_file(mask_path) != artifact.get("sha256"):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_hash_mismatch",
                            "path": relative_mask,
                        }
                    )
                    mask_failed = True
                    continue
                expected_artifact_format = (
                    "png_uint8_binary_0_255"
                    if mask_name in binary_mask_names
                    else "png_uint8_semantic_bits"
                )
                if (
                    artifact.get("format") != expected_artifact_format
                    or artifact.get("coordinate_space") != "final_output_pixels"
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_artifact_contract_invalid",
                            "path": relative_mask,
                        }
                    )
                    mask_failed = True
                try:
                    values = decode_mask_png(mask_path.read_bytes(), strict=True)
                except (OSError, TypeError, ValueError) as error:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_decode_failed",
                            "path": relative_mask,
                            "detail": str(error),
                        }
                    )
                    mask_failed = True
                    continue
                decoded_masks[mask_name] = values
                expected_shape = (
                    int(record.get("output_height", -1)),
                    int(record.get("output_width", -1)),
                )
                if values.shape != expected_shape or values.shape != (
                    int(artifact.get("height", -1)),
                    int(artifact.get("width", -1)),
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "mask_dimension_mismatch",
                            "path": relative_mask,
                        }
                    )
                    mask_failed = True
                if mask_name in binary_mask_names:
                    if not set(np.unique(values)).issubset({0, 255}):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "binary_mask_value_invalid",
                                "path": relative_mask,
                            }
                        )
                    actual_count = int(np.count_nonzero(values))
                    try:
                        recorded_count = int(
                            artifact.get("positive_pixel_count", -1)
                        )
                    except (TypeError, ValueError):
                        recorded_count = -1
                    if actual_count != recorded_count:
                        issues.append(
                            {
                                "severity": "error",
                                "code": "binary_mask_count_mismatch",
                                "path": relative_mask,
                            }
                        )
                else:
                    mapping = artifact.get("bit_mapping", {})
                    expected_mapping = (
                        {name: index for index, name in enumerate(DAMAGE_TYPES)}
                        if mask_name == "injected_damage_semantic_bits"
                        else {
                            name: index
                            for index, name in enumerate(
                                ("wetness", "contamination", "rough_finish")
                            )
                        }
                    )
                    if mapping != expected_mapping:
                        issues.append(
                            {
                                "severity": "error",
                                "code": "semantic_mask_bit_mapping_invalid",
                                "path": relative_mask,
                            }
                        )
                    allowed_bits = sum(1 << bit for bit in expected_mapping.values())
                    if np.any(np.bitwise_and(values, np.uint8(~allowed_bits & 0xFF))):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "semantic_mask_bit_invalid",
                                "path": relative_mask,
                            }
                        )
                    recorded_counts = artifact.get(
                        "positive_pixel_count_by_type", {}
                    )
                    if not isinstance(recorded_counts, dict):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "semantic_mask_counts_invalid",
                                "path": relative_mask,
                            }
                        )
                        recorded_counts = {}
                    for type_name, bit in expected_mapping.items():
                        actual_count = int(np.count_nonzero((values >> int(bit)) & 1))
                        try:
                            recorded_count = int(recorded_counts.get(type_name, -1))
                        except (TypeError, ValueError):
                            recorded_count = -1
                        if actual_count != recorded_count:
                            issues.append(
                                {
                                    "severity": "error",
                                    "code": "semantic_mask_count_mismatch",
                                    "path": relative_mask,
                                    "type": type_name,
                                }
                            )
            if not mask_failed and expected_mask_names.issubset(decoded_masks):
                damage_artifact = mask_outputs["injected_damage_semantic_bits"]
                hard_artifact = mask_outputs["hard_negative_semantic_bits"]
                damage_values = decoded_masks["injected_damage_semantic_bits"]
                hard_values = decoded_masks["hard_negative_semantic_bits"]
                actual_damage_types = sorted(
                    name
                    for bit, name in enumerate(DAMAGE_TYPES)
                    if bool(np.any((damage_values >> bit) & 1))
                )
                actual_hard_types = sorted(
                    name
                    for bit, name in enumerate(
                        ("wetness", "contamination", "rough_finish")
                    )
                    if bool(np.any((hard_values >> bit) & 1))
                )
                if actual_damage_types != sorted(record.get("injected_damage_types", [])):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_type_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                if actual_hard_types != sorted(record.get("hard_negative_types", [])):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "hard_negative_type_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                trace_by_name = {
                    item.get("name"): item
                    for item in record.get("transform_trace", [])
                    if isinstance(item, dict) and item.get("name")
                }
                damage_planes = {
                    name: ((damage_values >> bit) & 1).astype(bool)
                    for bit, name in enumerate(DAMAGE_TYPES)
                }
                hard_planes = {
                    name: ((hard_values >> bit) & 1).astype(bool)
                    for bit, name in enumerate(
                        ("wetness", "contamination", "rough_finish")
                    )
                }
                damage_union = damage_values > 0
                hard_union = hard_values > 0
                valid_surface = decoded_masks["valid_surface"] > 0
                occlusion = decoded_masks["occlusion"] > 0
                visible_training_area = np.logical_and(valid_surface, ~occlusion)
                visible_damage_planes = {
                    name: np.logical_and(plane, visible_training_area).astype(
                        np.uint8
                    )
                    for name, plane in damage_planes.items()
                }
                evidence_policy = (
                    generation_config["damage"]["evidence_policy"]
                    if generation_config is not None
                    else {
                        "policy_id": "connected_microcrack_gate_v1",
                        "connectivity": 8,
                        "min_components": 1,
                        "min_component_pixels_at_1024": 24,
                        "min_component_pixels_floor": 8,
                        "min_component_span_fraction_diagonal": 0.025,
                    }
                )
                expected_crack_evidence = evaluate_connected_microcrack(
                    visible_damage_planes["crack"], evidence_policy
                )
                expected_visible_damage_union = np.logical_and(
                    damage_union, visible_training_area
                )
                expected_visible_hard_union = np.logical_and(
                    hard_union, visible_training_area
                )
                for damage_type, output_key in DAMAGE_FACTOR_OUTPUT_KEYS.items():
                    expected_plane = np.logical_and(
                        damage_planes[damage_type], visible_training_area
                    )
                    if not np.array_equal(
                        decoded_masks[output_key] > 0,
                        expected_plane,
                    ):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "damage_factor_binary_projection_mismatch",
                                "synthetic_uid": record["synthetic_uid"],
                                "damage_type": damage_type,
                            }
                        )
                for hard_type, output_key in HARD_NEGATIVE_FACTOR_OUTPUT_KEYS.items():
                    expected_plane = np.logical_and(
                        hard_planes[hard_type], visible_training_area
                    )
                    if not np.array_equal(
                        decoded_masks[output_key] > 0,
                        expected_plane,
                    ):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "hard_negative_factor_binary_projection_mismatch",
                                "synthetic_uid": record["synthetic_uid"],
                                "hard_negative_type": hard_type,
                            }
                        )
                if not np.array_equal(
                    decoded_masks["damage_total"] > 0,
                    expected_visible_damage_union,
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_total_union_mismatch",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                if not np.array_equal(
                    decoded_masks["hard_negative_total"] > 0,
                    expected_visible_hard_union,
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "hard_negative_total_union_mismatch",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                known_negative_source = (
                    _is_known_negative_source_target(
                        record.get("source_damage_target")
                    )
                    or record.get("source_damage_annotation_status")
                    == "verified_absent"
                )
                expected_supervision_valid = (
                    visible_training_area
                    if known_negative_source
                    else expected_visible_damage_union
                )
                if not np.array_equal(
                    decoded_masks["damage_supervision_valid"] > 0,
                    expected_supervision_valid,
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_supervision_valid_mismatch",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                damage_render_change = (
                    decoded_masks["damage_render_change"] > 0
                )
                procedural_hard_render_change = (
                    decoded_masks[
                        "procedural_hard_negative_render_change"
                    ]
                    > 0
                )
                procedural_hard_support = (
                    decoded_masks["procedural_hard_negative_support"] > 0
                )
                damage_pixels = int(damage_union.sum())
                hard_pixels = int(hard_union.sum())
                surface_pixels = max(1, int(valid_surface.sum()))
                damage_containment = (
                    float(
                        np.logical_and(damage_union, valid_surface).sum()
                        / damage_pixels
                    )
                    if damage_pixels
                    else 1.0
                )
                damage_visible = (
                    float(
                        np.logical_and(damage_union, ~occlusion).sum()
                        / damage_pixels
                    )
                    if damage_pixels
                    else 1.0
                )
                active_damage_planes = [
                    plane for plane in damage_planes.values() if plane.any()
                ]
                maximum_overlap = 0.0
                for first_index, first in enumerate(active_damage_planes):
                    for second in active_damage_planes[first_index + 1 :]:
                        denominator = max(
                            1, min(int(first.sum()), int(second.sum()))
                        )
                        maximum_overlap = max(
                            maximum_overlap,
                            float(
                                np.logical_and(first, second).sum()
                                / denominator
                            ),
                        )
                requested_area_errors: list[float] = []
                for instance in record.get("damage_instances", []):
                    damage_type = instance.get("damage_type")
                    requested_parameters = instance.get(
                        "requested_parameters", {}
                    )
                    if (
                        isinstance(damage_type, str)
                        and damage_type in damage_planes
                        and isinstance(requested_parameters, dict)
                    ):
                        try:
                            requested_area = float(
                                requested_parameters[
                                    "requested_area_fraction_surface"
                                ]
                            )
                        except (KeyError, TypeError, ValueError):
                            continue
                        if requested_area > 0:
                            realized_area = float(
                                damage_planes[damage_type].sum()
                                / surface_pixels
                            )
                            requested_area_errors.append(
                                abs(realized_area - requested_area)
                                / requested_area
                            )
                dilation_pixels = (
                    int(
                        generation_config["constraints"].get(
                            "effect_support_dilation_pixels", 3
                        )
                    )
                    if generation_config is not None
                    else 3
                )

                def dilated_support(values: np.ndarray) -> np.ndarray:
                    return np.asarray(
                        Image.fromarray(
                            np.uint8(values) * 255, mode="L"
                        ).filter(
                            ImageFilter.MaxFilter(2 * dilation_pixels + 1)
                        ),
                        dtype=np.uint8,
                    ) > 0

                damage_effect_recall = (
                    float(
                        np.logical_and(
                            damage_render_change, damage_union
                        ).sum()
                        / damage_pixels
                    )
                    if damage_pixels
                    else 1.0
                )
                damage_changed_total = max(
                    1, int(damage_render_change.sum())
                )
                damage_effect_leakage = float(
                    np.logical_and(
                        damage_render_change,
                        ~dilated_support(damage_union),
                    ).sum()
                    / damage_changed_total
                )
                procedural_hard_pixels = int(
                    procedural_hard_support.sum()
                )
                hard_effect_recall = (
                    float(
                        np.logical_and(
                            procedural_hard_render_change,
                            procedural_hard_support,
                        ).sum()
                        / procedural_hard_pixels
                    )
                    if procedural_hard_pixels
                    else 1.0
                )
                hard_changed_total = max(
                    1, int(procedural_hard_render_change.sum())
                )
                hard_effect_leakage = float(
                    np.logical_and(
                        procedural_hard_render_change,
                        ~dilated_support(procedural_hard_support),
                    ).sum()
                    / hard_changed_total
                )
                artifact_qc_metrics = {
                    "mask_image_dimension_match": True,
                    "damage_nonzero_pixel_count": damage_pixels,
                    "hard_negative_nonzero_pixel_count": hard_pixels,
                    "damage_union_area_fraction_surface": round(
                        damage_pixels / surface_pixels, 6
                    ),
                    "hard_negative_union_area_fraction_surface": round(
                        hard_pixels / surface_pixels, 6
                    ),
                    "damage_surface_containment_ratio": round(
                        damage_containment, 6
                    ),
                    "damage_visible_fraction": round(damage_visible, 6),
                    "maximum_pairwise_damage_overlap_ratio": round(
                        maximum_overlap, 6
                    ),
                    "maximum_requested_area_relative_error": round(
                        max(requested_area_errors, default=0.0), 6
                    ),
                    "requested_definite_microcrack_required": (
                        record.get("requested_early_freeze_evidence_level")
                        == "definite"
                    ),
                    "final_connected_microcrack_evidence_passed": bool(
                        expected_crack_evidence["passed"]
                    ),
                    "damage_changed_pixel_recall_inside_mask": round(
                        damage_effect_recall, 6
                    ),
                    "damage_change_leakage_ratio_outside_mask": round(
                        damage_effect_leakage, 6
                    ),
                    "procedural_hard_negative_changed_pixel_recall_inside_mask": round(
                        hard_effect_recall, 6
                    ),
                    "procedural_hard_negative_change_leakage_ratio_outside_mask": round(
                        hard_effect_leakage, 6
                    ),
                }
                if np.any(np.logical_and(procedural_hard_support, ~hard_union)):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "procedural_hard_support_outside_semantic_mask",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                artifact_sample_role = str(
                    trace_by_name.get("morphology_compositor", {}).get(
                        "sample_role", "observation_only"
                    )
                )
                expected_observation_confounders = sorted(
                    [
                        name
                        for name, trace_name in (
                            ("wetness", "wetness"),
                            ("contamination", "dust"),
                        )
                        if bool(trace_by_name.get(trace_name, {}).get("applied"))
                    ]
                )
                if sorted(record.get("observation_confounder_types", [])) != (
                    expected_observation_confounders
                ) or not set(expected_observation_confounders).issubset(
                    actual_hard_types
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "observation_confounder_trace_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                expected_kind = (
                    "damage_with_hard_negative"
                    if actual_damage_types and actual_hard_types
                    else (
                        "damage_only"
                        if actual_damage_types
                        else (
                            "hard_negative_only"
                            if actual_hard_types
                            else "observation_only"
                        )
                    )
                )
                if record.get("sample_kind") != expected_kind:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "sample_kind_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                damage_mapping = damage_artifact.get("bit_mapping", {})
                if set(record.get("damage_vector", {})) != set(damage_mapping):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_vector_class_set_invalid",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                annotation = record.get("source_damage_annotation_status")
                if annotation not in {"unknown", "verified_absent", "annotated"}:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "source_damage_annotation_status_invalid",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                source_record = sources_by_id.get(record.get("source_uid"))
                source_annotation = (
                    source_record.get("source_damage_annotation_status", "unknown")
                    if source_record is not None
                    else None
                )
                if source_annotation is not None and annotation != source_annotation:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "source_annotation_synthetic_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                            "source_uid": record.get("source_uid"),
                        }
                    )
                source_damage_target = record.get("source_damage_target")
                known_negative_source = (
                    annotation == "verified_absent"
                    or _is_known_negative_source_target(source_damage_target)
                )
                expected_scope = (
                    "complete_surface_annotation"
                    if annotation == "verified_absent"
                    else (
                        "complete_surface_reference"
                        if _is_known_negative_source_target(source_damage_target)
                        else "injected_pixels_only_outside_unknown"
                    )
                )
                if record.get("supervision_scope") != expected_scope:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "supervision_scope_annotation_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                expected_negative_scope = (
                    "not_applicable_positive_injection"
                    if actual_damage_types
                    else (
                        "known_negative_source_and_no_injected_damage"
                        if known_negative_source
                        else "injected_target_absent_only"
                    )
                )
                if record.get("negative_claim_scope") != expected_negative_scope:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "negative_claim_scope_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                requested_evidence_level = record.get(
                    "requested_early_freeze_evidence_level"
                )
                (
                    expected_target,
                    expected_label,
                    expected_basis,
                    expected_early_freeze_level,
                    expected_early_freeze_basis,
                    expected_crack_evidence,
                ) = _damage_classification(
                    record,
                    requested_early_freeze_evidence_level=str(
                        requested_evidence_level
                    ),
                    visible_damage_masks=visible_damage_planes,
                    evidence_policy=evidence_policy,
                )
                expected_classification = (
                    expected_target,
                    expected_label,
                    expected_basis,
                )
                actual_classification = (
                    record.get("damage_classification_target"),
                    record.get("damage_classification_label"),
                    record.get("damage_classification_basis"),
                )
                if actual_classification != expected_classification:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_classification_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                            "expected": list(expected_classification),
                            "actual": list(actual_classification),
                        }
                    )
                actual_early_freeze = (
                    record.get("early_freeze_evidence_level"),
                    record.get("early_freeze_evidence_basis"),
                )
                expected_early_freeze = (
                    expected_early_freeze_level,
                    expected_early_freeze_basis,
                )
                if actual_early_freeze != expected_early_freeze:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "early_freeze_evidence_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                            "expected": list(expected_early_freeze),
                            "actual": list(actual_early_freeze),
                        }
                    )
                if record.get("connected_microcrack_evidence") != (
                    expected_crack_evidence
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "connected_microcrack_evidence_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                expected_damage_evidence = (
                    "exact_injected_damage_mask"
                    if actual_damage_types
                    else "no_injected_damage"
                )
                if record.get("damage_evidence_status") != expected_damage_evidence:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "damage_evidence_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                expected_observability_basis = (
                    "injected_damage_mask_visibility"
                    if actual_damage_types
                    else "generic_surface_visibility"
                )
                if record.get("observability_basis") != expected_observability_basis:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "observability_basis_mask_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                constraint_trace = record.get("constraint_trace", [])
                expected_constraint_status = "pass"
                if constraint_trace:
                    valid_constraint_rules = [
                        item
                        for item in constraint_trace
                        if isinstance(item, dict)
                        and isinstance(item.get("attempt"), int)
                        and not isinstance(item.get("attempt"), bool)
                        and isinstance(item.get("passed"), bool)
                    ]
                    if len(valid_constraint_rules) != len(constraint_trace):
                        issues.append(
                            {
                                "severity": "error",
                                "code": "constraint_trace_contract_invalid",
                                "synthetic_uid": record["synthetic_uid"],
                            }
                        )
                        expected_constraint_status = "review"
                    else:
                        final_attempt = max(
                            item["attempt"] for item in valid_constraint_rules
                        )
                        computed_rules: list[tuple[dict[str, Any], bool]] = []
                        trace_contract_invalid = final_attempt != (
                            int(record["generation_attempt_count"]) - 1
                        )
                        if generation_config is not None:
                            constraints = generation_config["constraints"]
                            expected_damage = artifact_sample_role in {
                                "injected_damage",
                                "injected_damage_with_hard_negative",
                            }
                            expected_hard = artifact_sample_role in {
                                "injected_hard_negative",
                                "injected_damage_with_hard_negative",
                            }
                            expected_rule_ids = {
                                "damage_expected_nonempty",
                                "hard_negative_expected_nonempty",
                                "definite_early_freeze_requires_connected_microcrack",
                                "damage_surface_containment",
                                "damage_union_area",
                                "damage_pairwise_overlap",
                                "requested_realized_area",
                            }
                            for rule in valid_constraint_rules:
                                rule_id = rule.get("rule_id")
                                try:
                                    if rule_id == "damage_expected_nonempty":
                                        expected_passed = (
                                            not expected_damage
                                            or bool(rule["observed"])
                                        )
                                        metadata_matches = (
                                            rule.get("required")
                                            is expected_damage
                                        )
                                    elif rule_id == "hard_negative_expected_nonempty":
                                        expected_passed = (
                                            not expected_hard
                                            or bool(rule["observed"])
                                        )
                                        metadata_matches = (
                                            rule.get("required") is expected_hard
                                        )
                                    elif rule_id == "definite_early_freeze_requires_connected_microcrack":
                                        requested_level = str(
                                            record.get(
                                                "requested_early_freeze_evidence_level",
                                                "none",
                                            )
                                        )
                                        required = requested_level == "definite" or (
                                            "crack"
                                            in record.get("requested_damage_types", [])
                                        )
                                        traced_evidence = rule.get(
                                            "connected_microcrack_evidence"
                                        )
                                        expected_passed = (not required) or bool(
                                            isinstance(traced_evidence, dict)
                                            and traced_evidence.get("passed") is True
                                        )
                                        metadata_matches = (
                                            rule.get("required") is required
                                            and rule.get(
                                                "requested_early_freeze_evidence_level"
                                            )
                                            == requested_level
                                            and isinstance(traced_evidence, dict)
                                            and traced_evidence.get("policy_id")
                                            == generation_config["damage"][
                                                "evidence_policy"
                                            ]["policy_id"]
                                        )
                                    elif rule_id == "damage_surface_containment":
                                        threshold = float(
                                            constraints[
                                                "minimum_surface_containment_ratio"
                                            ]
                                        )
                                        expected_passed = (
                                            float(rule["observed"]) >= threshold
                                        )
                                        metadata_matches = (
                                            rule.get("minimum") == threshold
                                        )
                                    elif rule_id == "damage_union_area":
                                        minimum = float(
                                            constraints[
                                                "minimum_realized_damage_area_fraction"
                                            ]
                                        )
                                        maximum = float(
                                            constraints["max_union_area_fraction"]
                                        )
                                        observed = float(rule["observed"])
                                        expected_passed = (
                                            not expected_damage
                                            or minimum <= observed <= maximum
                                        )
                                        metadata_matches = (
                                            rule.get("minimum") == minimum
                                            and rule.get("maximum") == maximum
                                        )
                                    elif rule_id == "damage_pairwise_overlap":
                                        maximum = float(
                                            constraints[
                                                "max_pairwise_overlap_ratio"
                                            ]
                                        )
                                        expected_passed = (
                                            float(rule["observed"]) <= maximum
                                        )
                                        metadata_matches = (
                                            rule.get("maximum") == maximum
                                        )
                                    elif rule_id == "requested_realized_area":
                                        maximum = float(
                                            constraints[
                                                "maximum_requested_area_relative_error"
                                            ]
                                        )
                                        expected_passed = (
                                            not expected_damage
                                            or float(
                                                rule[
                                                    "observed_max_relative_error"
                                                ]
                                            )
                                            <= maximum
                                        )
                                        metadata_matches = (
                                            rule.get("maximum") == maximum
                                        )
                                    else:
                                        raise KeyError("unknown constraint rule")
                                except (KeyError, TypeError, ValueError):
                                    trace_contract_invalid = True
                                    continue
                                if (
                                    not metadata_matches
                                    or rule.get("passed") is not expected_passed
                                ):
                                    trace_contract_invalid = True
                                computed_rules.append((rule, expected_passed))
                            final_rule_ids = {
                                rule.get("rule_id")
                                for rule in valid_constraint_rules
                                if rule["attempt"] == final_attempt
                            }
                            if final_rule_ids != expected_rule_ids:
                                trace_contract_invalid = True
                        else:
                            computed_rules = [
                                (rule, bool(rule["passed"]))
                                for rule in valid_constraint_rules
                            ]
                        final_expected_passes = [
                            expected_passed
                            for rule, expected_passed in computed_rules
                            if rule["attempt"] == final_attempt
                        ]
                        expected_constraint_status = (
                            "pass"
                            if final_expected_passes
                            and all(final_expected_passes)
                            else "review"
                        )
                        if trace_contract_invalid:
                            issues.append(
                                {
                                    "severity": "error",
                                    "code": "constraint_trace_artifact_disagreement",
                                    "synthetic_uid": record["synthetic_uid"],
                                }
                            )
                elif (
                    artifact_sample_role != "observation_only"
                    or record.get("generation_attempt_count") != 1
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "constraint_trace_artifact_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                    expected_constraint_status = "review"
                if record.get("constraint_status") != expected_constraint_status:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "constraint_status_trace_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )

                qc_metrics = record.get("qc_metrics", {})
                metric_contract = {
                    **artifact_qc_metrics,
                    **output_derived_qc_metrics,
                    "constraint_status": expected_constraint_status,
                }
                if any(
                    qc_metrics.get(name) != expected
                    for name, expected in metric_contract.items()
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "qc_metric_artifact_disagreement",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                if generation_config is not None:
                    trusted_qc_metrics = {
                        **qc_metrics,
                        **artifact_qc_metrics,
                        **output_derived_qc_metrics,
                        "constraint_status": expected_constraint_status,
                    }
                    try:
                        (
                            expected_qc_status,
                            expected_qc_reasons,
                            expected_observability,
                        ) = derive_quality_outcome(
                            trusted_qc_metrics,
                            generation_config,
                            sample_role=artifact_sample_role,
                            has_procedural_hard_negative=bool(
                                record.get("hard_negative_instances")
                            ),
                            constraint_status=expected_constraint_status,
                        )
                    except (KeyError, TypeError, ValueError) as error:
                        issues.append(
                            {
                                "severity": "error",
                                "code": "qc_metrics_contract_invalid",
                                "synthetic_uid": record["synthetic_uid"],
                                "detail": str(error),
                            }
                        )
                    else:
                        if (
                            record.get("qc_status") != expected_qc_status
                            or record.get("qc_reasons") != expected_qc_reasons
                            or record.get("generic_observability")
                            != expected_observability
                        ):
                            issues.append(
                                {
                                    "severity": "error",
                                    "code": "qc_outcome_metrics_disagreement",
                                    "synthetic_uid": record["synthetic_uid"],
                                }
                            )
                else:
                    expected_qc_status = (
                        "pass" if not record.get("qc_reasons", []) else "review"
                    )
                    if record.get("qc_status") != expected_qc_status:
                        issues.append(
                            {
                                "severity": "error",
                                "code": "qc_status_reason_disagreement",
                                "synthetic_uid": record["synthetic_uid"],
                            }
                        )
                base_usable = (
                    record.get("qc_status") == "pass"
                    and record.get("generic_observability") == "gradable"
                )
                expected_usable_flags = {
                    "usable_for_observation_training": base_usable,
                    "usable_for_injected_region_training": base_usable
                    and bool(actual_damage_types or actual_hard_types),
                    "usable_for_full_surface_segmentation": base_usable
                    and known_negative_source,
                    "usable_for_classification": base_usable
                    and expected_classification[0] is not None,
                }
                for flag, expected_value in expected_usable_flags.items():
                    if record.get(flag) is not expected_value:
                        issues.append(
                            {
                                "severity": "error",
                                "code": "training_usable_flag_disagreement",
                                "flag": flag,
                                "synthetic_uid": record["synthetic_uid"],
                            }
                        )
                if (
                    not known_negative_source
                    and record.get("usable_for_full_surface_segmentation")
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "unreviewed_source_marked_for_full_segmentation",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
                if (
                    expected_classification[0] is None
                    and record.get("usable_for_classification")
                ):
                    issues.append(
                        {
                            "severity": "error",
                            "code": "unverified_negative_marked_for_classification",
                            "synthetic_uid": record["synthetic_uid"],
                        }
                    )
    if current_run_expected and plan is not None:
        actual_source_manifest_sha256: str | None = None
        if source_manifest_available and source_manifest.is_file():
            try:
                actual_source_manifest_sha256 = sha256_file(source_manifest)
            except OSError as error:
                issues.append(
                    {
                        "severity": "error",
                        "code": "source_manifest_hash_failed",
                        "detail": str(error),
                    }
                )
            else:
                if plan.get("source_manifest_sha256") != actual_source_manifest_sha256:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "generation_plan_source_manifest_hash_mismatch",
                        }
                    )
        planned_source_count = plan.get("eligible_source_count")
        planned_variant_count = plan.get("variants_per_source")
        if (
            not isinstance(planned_source_count, int)
            or isinstance(planned_source_count, bool)
            or planned_source_count != len(generation_source_ids)
        ):
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_source_count_mismatch",
                    "planned": planned_source_count,
                    "actual": len(generation_source_ids),
                }
            )
        if (
            isinstance(planned_variant_count, int)
            and not isinstance(planned_variant_count, bool)
            and planned_variant_count >= 1
        ):
            expected_source_variants = {
                (source_uid, variant_index)
                for source_uid in generation_source_ids
                for variant_index in range(planned_variant_count)
            }
            missing_source_variants = sorted(
                expected_source_variants - seen_source_variants
            )
            unexpected_source_variants = sorted(
                seen_source_variants - expected_source_variants
            )
            if missing_source_variants:
                issues.append(
                    {
                        "severity": "error",
                        "code": "synthetic_source_variant_missing",
                        "count": len(missing_source_variants),
                        "examples": missing_source_variants[:20],
                    }
                )
            if unexpected_source_variants:
                issues.append(
                    {
                        "severity": "error",
                        "code": "synthetic_source_variant_unexpected",
                        "count": len(unexpected_source_variants),
                        "examples": unexpected_source_variants[:20],
                    }
                )
            expected_record_count = (
                planned_source_count * planned_variant_count
                if isinstance(planned_source_count, int)
                and not isinstance(planned_source_count, bool)
                else None
            )
            if (
                expected_record_count is None
                or synthetic_record_count != expected_record_count
            ):
                issues.append(
                    {
                        "severity": "error",
                        "code": "synthetic_record_count_mismatch",
                        "expected": expected_record_count,
                        "actual": synthetic_record_count,
                    }
                )
            if actual_source_manifest_sha256 is not None:
                expected_generation_fingerprint = stable_hash(
                    "eafd-generation-v3",
                    actual_source_manifest_sha256,
                    [
                        (
                            source["source_uid"],
                            source["source_asset_sha256"],
                            source["fold_id"],
                        )
                        for source in sorted(
                            valid_generation_sources,
                            key=lambda item: item["source_uid"],
                        )
                    ],
                    planned_variant_count,
                    plan.get("excluded_fold"),
                    plan.get("generation_recipe_sha256"),
                    plan.get("pipeline_version"),
                    plan.get("runtime_versions"),
                )
                if plan.get("generation_fingerprint") != expected_generation_fingerprint:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "generation_fingerprint_invalid",
                        }
                    )
            if (
                generation_summary is not None
                and generation_summary.get("record_count") != expected_record_count
            ):
                issues.append(
                    {
                        "severity": "error",
                        "code": "generation_summary_record_count_mismatch",
                    }
                )
        else:
            issues.append(
                {
                    "severity": "error",
                    "code": "generation_plan_variant_count_invalid",
                }
            )

    audit = validation_audit.finalize()
    if generation_summary is not None:
        for field in (
            "damage_classification_target_counts",
            "early_freeze_evidence_level_counts",
            "requested_early_freeze_evidence_level_counts",
        ):
            if generation_summary.get(field) != audit.get(field):
                issues.append(
                    {
                        "severity": "error",
                        "code": "generation_summary_evidence_distribution_mismatch",
                        "field": field,
                    }
                )
    if (
        len(audit["class_counts"]) > 1
        and not audit["scenario_frequency_balance_across_classes"]
    ):
        issues.append(
            {
                "severity": "error",
                "code": "scenario_distribution_imbalance",
                "maximum_delta": audit["maximum_scenario_frequency_delta"],
            }
        )
    if (
        len(audit["class_counts"]) > 1
        and not audit["damage_scenario_frequency_balance_across_classes"]
    ):
        issues.append(
            {
                "severity": "error",
                "code": "damage_scenario_distribution_imbalance",
                "maximum_delta": audit["maximum_damage_scenario_frequency_delta"],
            }
        )
    summary = {
        "valid": issues.error_count == 0,
        "source_record_count": len(sources),
        "generation_source_record_count": len(generation_sources),
        "synthetic_record_count": synthetic_record_count,
        "issue_counts": dict(issues.counts),
        "issue_total_count": issues.total_count,
        "issues_truncated_count": issues.total_count - len(issues.examples),
        "distribution": audit,
        "issues": issues.examples,
    }
    if owned_path_is_contained["qc"]:
        _output_path(output, "qc").mkdir(parents=True, exist_ok=True)
        write_json(
            _output_path(output, "qc/validation_summary.json"),
            summary,
            overwrite=True,
        )
    if run_metadata is not None and owned_path_is_contained["run.json"]:
        run = dict(run_metadata)
        run.update(
            {
                "status": "validated" if summary["valid"] else "validation_failed",
                "validated_at": utc_now(),
                "validation_summary": {
                    "valid": summary["valid"],
                    "source_record_count": summary["source_record_count"],
                    "synthetic_record_count": summary["synthetic_record_count"],
                    "issue_counts": summary["issue_counts"],
                },
            }
        )
        write_json(run_path, run, overwrite=True)
    return summary


def create_preview(
    output: Path,
    destination: Path,
    limit: int = 24,
    tile_size: int = 256,
) -> Path:
    records = list(islice(iter_jsonl(output / "manifests" / "synthetic.jsonl"), limit))
    if not records:
        raise ValueError("No synthetic records available for preview")
    columns = min(4, len(records))
    rows = (len(records) + columns - 1) // columns
    label_height = 60
    sheet = Image.new("RGB", (columns * tile_size, rows * (tile_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, record in enumerate(records):
        image_path = output / record["output_path"]
        with Image.open(image_path) as opened:
            tile = ImageOps.fit(opened.convert("RGB"), (tile_size, tile_size), method=Image.Resampling.LANCZOS)
        damage_artifact = record.get("mask_outputs", {}).get(
            "injected_damage_semantic_bits"
        )
        if damage_artifact:
            damage_values = decode_mask_png(
                (output / damage_artifact["path"]).read_bytes()
            )
            union = Image.fromarray(np.uint8(damage_values > 0) * 255, mode="L")
            boundary = np.asarray(
                union.filter(ImageFilter.MaxFilter(5)), dtype=np.int16
            ) - np.asarray(union.filter(ImageFilter.MinFilter(5)), dtype=np.int16)
            boundary_tile = ImageOps.fit(
                Image.fromarray(np.uint8(boundary > 0) * 255, mode="L"),
                (tile_size, tile_size),
                method=Image.Resampling.NEAREST,
            )
            red = Image.new("RGB", tile.size, (230, 32, 32))
            tile = Image.composite(red, tile, boundary_tile)
        x = (index % columns) * tile_size
        y = (index // columns) * (tile_size + label_height)
        sheet.paste(tile, (x, y))
        damage_label = ",".join(record.get("injected_damage_types", [])) or "no injected damage"
        label = (
            f"{record.get('sample_kind', record['scenario_profile'])} "
            f"obs={record['scenario_severity']:.2f}\n"
            f"{damage_label}\n"
            f"{record['generic_observability']} / {record['qc_status']}"
        )
        draw.multiline_text((x + 4, y + tile_size + 3), label, fill="black", font=font, spacing=2)
    stream = io.BytesIO()
    sheet.save(stream, format="PNG", optimize=True)
    atomic_write_bytes(destination, stream.getvalue(), overwrite=True)
    return destination
