from __future__ import annotations

import io
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import __version__
from .config import dump_resolved_yaml
from .exceptions import MappingError, OutputExistsError
from .indexing import build_source_index, scan_images
from .metadata import load_metadata
from .quality import DistributionAuditAccumulator, distribution_audit, evaluate_quality
from .randomization import (
    build_scenario,
    decode_bytes,
    encode_output,
    load_source_image,
    randomize_image,
)
from .utils import (
    atomic_write_bytes,
    atomic_write_text,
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


def _runtime_versions() -> dict[str, str | None]:
    packages: dict[str, str | None] = {}
    for package in ("numpy", "openpyxl", "Pillow", "PyYAML"):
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
        (output / relative).mkdir(parents=True, exist_ok=True)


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

    strict_failures = len(reports["ambiguous"]) + len(reports["unmatched"]) + len(reports["invalid"])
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


def generate_dataset(
    source_manifest: Path,
    source_root: Path,
    output: Path,
    config: dict[str, Any],
    variants: int | None = None,
    exclude_fold: int | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "manifests").mkdir(parents=True, exist_ok=True)
    (output / "qc").mkdir(parents=True, exist_ok=True)
    source_manifest = source_manifest.resolve()
    source_manifest_sha256 = sha256_file(source_manifest)
    sources = list(iter_jsonl(source_manifest))
    include_views = {str(value).upper() for value in config["synthesis"]["include_views"]}
    eligible = [
        record
        for record in sources
        if record.get("eligible_for_synthesis")
        and str(record.get("view_type", "")).upper() in include_views
        and (exclude_fold is None or int(record["fold_id"]) != int(exclude_fold))
    ]
    eligible.sort(key=lambda item: item["source_uid"])
    if not eligible:
        raise MappingError(
            "No eligible synthesis sources remain after view and fold filtering"
        )
    variant_count = int(
        config["synthesis"]["variants_per_source"] if variants is None else variants
    )
    if variant_count < 1:
        raise ValueError("variants must be >= 1")

    source_snapshot = output / "manifests" / "source.jsonl"
    if source_snapshot.resolve() != source_manifest:
        write_jsonl(source_snapshot, sources, overwrite=True)
        write_csv(output / "manifests" / "source.csv", sources, overwrite=True)
    write_jsonl(
        output / "manifests" / "generation_sources.jsonl", eligible, overwrite=True
    )
    write_csv(
        output / "manifests" / "generation_sources.csv", eligible, overwrite=True
    )
    extension = str(config["synthesis"]["output_format"]).casefold().lstrip(".")
    if extension == "jpeg":
        extension = "jpg"
    generation_audit = DistributionAuditAccumulator()

    def generated_records() -> Iterator[dict[str, Any]]:
        scenario_cache: dict[tuple[str, int], dict[str, Any]] = {}
        for source in eligible:
            source_path = _source_path(source_root, source)
            if sha256_file(source_path) != source["source_asset_sha256"]:
                raise ValueError(
                    f"Source hash changed after indexing: {source['source_path']}"
                )
            source_image = load_source_image(source_path, config)
            view = str(source["view_type"]).upper()
            for variant_index in range(variant_count):
                cache_key = (view, variant_index)
                if cache_key not in scenario_cache:
                    scenario_cache[cache_key] = build_scenario(
                        variant_index, view, config
                    )
                scenario = scenario_cache[cache_key]
                synthetic_uid = stable_id(
                    "synthetic",
                    source["source_uid"],
                    scenario["scenario_id"],
                    config["_config_sha256"],
                )
                relative_output = (
                    Path("images")
                    / source["source_uid"]
                    / f"{synthetic_uid}.{extension}"
                )
                output_path = output / relative_output
                randomized = randomize_image(
                    source_image, source["source_uid"], scenario
                )
                payload = encode_output(randomized.image, scenario, extension)
                if output_path.exists() and resume:
                    existing_payload = output_path.read_bytes()
                    if existing_payload != payload:
                        raise OutputExistsError(
                            "Resume refused because the existing output does not "
                            f"match the deterministic scenario: {output_path}. "
                            "Use --overwrite to replace it."
                        )
                    payload = existing_payload
                else:
                    atomic_write_bytes(output_path, payload, overwrite=overwrite)
                decoded = decode_bytes(payload)
                metrics, qc_status, qc_reasons, observability = evaluate_quality(
                    randomized.geometry_reference,
                    decoded,
                    randomized.visible_surface_ratio,
                    config,
                )
                record = {
                    "schema_version": "1.0",
                    "synthetic_uid": synthetic_uid,
                    "source_uid": source["source_uid"],
                    "source_asset_sha256": source["source_asset_sha256"],
                    "lineage_group_id": source["specimen_group_id"],
                    "capture_id": source["capture_id"],
                    "split_group_id": source["split_group_id"],
                    "fold_id": source["fold_id"],
                    "variant_index": variant_index,
                    "scenario_id": scenario["scenario_id"],
                    "scenario_profile": scenario["profile"],
                    "scenario_severity": scenario["severity"],
                    "scenario_seed": scenario["scenario_seed"],
                    "sample_seed": randomized.scenario["sample_seed"],
                    "output_path": relative_output.as_posix(),
                    "output_sha256": sha256_bytes(payload),
                    "output_width": decoded.width,
                    "output_height": decoded.height,
                    "pipeline_id": "eafd_observation_domain_randomization_v1",
                    "pipeline_version": __version__,
                    "config_sha256": config["_config_sha256"],
                    "surface_signal_policy": "source_morphology_not_synthesized",
                    "transform_trace": randomized.transform_trace,
                    "visible_surface_ratio": randomized.visible_surface_ratio,
                    "exposure_class": source.get("exposure_class"),
                    "exposure_target": source.get("exposure_target"),
                    "label_basis": source.get("label_basis"),
                    "generic_observability": observability,
                    "observability_basis": "generic_surface_visibility_without_damage_mask",
                    "damage_evidence_status": "unknown_without_damage_mask",
                    "usable_for_observation_training": (
                        qc_status == "pass" and observability == "gradable"
                    ),
                    "qc_status": qc_status,
                    "qc_reasons": qc_reasons,
                    "qc_metrics": metrics,
                }
                generation_audit.update(record)
                yield record

    synthetic_manifest = output / "manifests" / "synthetic.jsonl"
    synthetic_csv = output / "manifests" / "synthetic.csv"
    written_count = write_jsonl_and_csv_stream(
        synthetic_manifest,
        synthetic_csv,
        generated_records(),
        overwrite=True,
    )
    audit = generation_audit.finalize()
    if written_count != audit["record_count"]:
        raise RuntimeError("Synthetic manifest count differs from the generation audit")
    audit.update(
        {
            "eligible_source_count": len(eligible),
            "variants_per_source": variant_count,
            "excluded_fold": exclude_fold,
            "config_sha256": config["_config_sha256"],
        }
    )
    write_json(output / "qc" / "generation_summary.json", audit, overwrite=True)
    atomic_write_text(
        output / "config.generation.resolved.yaml",
        dump_resolved_yaml(config),
        overwrite=True,
    )
    run_path = output / "run.json"
    if run_path.exists():
        run = _load_run(run_path)
    else:
        run = {
            "schema_version": "1.0",
            "run_id": stable_id(
                "run",
                source_manifest_sha256,
                str(source_root.resolve()),
                config["_config_sha256"],
                exclude_fold,
            ),
            "stage": "Dataset",
            "created_at": utc_now(),
            "protocol": config["run"]["protocol"],
            "code_version": __version__,
            "runtime_versions": _runtime_versions(),
            "config_sha256": config["_config_sha256"],
            "source_root": str(source_root.resolve()),
        }
    run.update(
        {
            "status": "generated",
            "generated_at": utc_now(),
            "source_manifest": str(source_manifest),
            "source_manifest_sha256": source_manifest_sha256,
            "generation_config_sha256": config["_config_sha256"],
            "generation_summary": audit,
        }
    )
    write_json(run_path, run, overwrite=True)
    return audit


def validate_run(output: Path) -> dict[str, Any]:
    source_manifest = output / "manifests" / "source.jsonl"
    generation_source_manifest = output / "manifests" / "generation_sources.jsonl"
    synthetic_manifest = output / "manifests" / "synthetic.jsonl"
    issues = _IssueCollector()
    if not source_manifest.exists():
        issues.append({"severity": "error", "code": "missing_source_manifest"})
    if not synthetic_manifest.exists():
        issues.append({"severity": "error", "code": "missing_synthetic_manifest"})
    if not generation_source_manifest.exists():
        issues.append({"severity": "error", "code": "missing_generation_source_manifest"})
    sources = list(iter_jsonl(source_manifest)) if source_manifest.exists() else []
    generation_sources = (
        list(iter_jsonl(generation_source_manifest))
        if generation_source_manifest.exists()
        else []
    )
    folds_by_group: dict[str, set[int]] = defaultdict(set)
    source_ids: set[str] = set()
    sources_by_id: dict[str, dict[str, Any]] = {}
    for source in sources:
        required = {
            "schema_version",
            "source_uid",
            "source_asset_sha256",
            "source_path",
            "specimen_no",
            "view_type",
            "view_role",
            "specimen_group_id",
            "split_group_id",
            "fold_id",
            "metadata_match_status",
            "eligible_for_synthesis",
        }
        missing = sorted(required - set(source))
        if missing:
            issues.append(
                {"severity": "error", "code": "source_required_fields_missing", "fields": missing}
            )
            continue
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
    for source in generation_sources:
        source_uid = source.get("source_uid")
        if not source_uid:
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

    excluded_fold = None
    generation_summary_path = output / "qc" / "generation_summary.json"
    if generation_summary_path.exists():
        generation_summary = json.loads(generation_summary_path.read_text(encoding="utf-8"))
        excluded_fold = generation_summary.get("excluded_fold")
    if excluded_fold is not None:
        for source in generation_sources:
            if int(source.get("fold_id", -1)) == int(excluded_fold):
                issues.append(
                    {
                        "severity": "error",
                        "code": "excluded_fold_in_generation_sources",
                        "source_uid": source.get("source_uid"),
                        "fold_id": source.get("fold_id"),
                    }
                )
    seen_outputs: set[str] = set()
    seen_synthetic_ids: set[str] = set()
    scenario_descriptors: dict[str, tuple[Any, Any]] = {}
    synthetic_record_count = 0
    validation_audit = DistributionAuditAccumulator()
    synthetic_records = iter_jsonl(synthetic_manifest) if synthetic_manifest.exists() else ()
    for record in synthetic_records:
        synthetic_record_count += 1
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
        if generation_source_manifest.exists() and record["source_uid"] not in generation_source_ids:
            issues.append(
                {
                    "severity": "error",
                    "code": "source_not_selected_for_generation",
                    "source_uid": record["source_uid"],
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
    audit = validation_audit.finalize()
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
    (output / "qc").mkdir(parents=True, exist_ok=True)
    write_json(output / "qc" / "validation_summary.json", summary, overwrite=True)
    run_path = output / "run.json"
    if run_path.exists():
        run = _load_run(run_path)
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
    label_height = 42
    sheet = Image.new("RGB", (columns * tile_size, rows * (tile_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, record in enumerate(records):
        image_path = output / record["output_path"]
        with Image.open(image_path) as opened:
            tile = ImageOps.fit(opened.convert("RGB"), (tile_size, tile_size), method=Image.Resampling.LANCZOS)
        x = (index % columns) * tile_size
        y = (index // columns) * (tile_size + label_height)
        sheet.paste(tile, (x, y))
        label = f"{record['scenario_profile']} s={record['scenario_severity']:.2f}\n{record['generic_observability']} / {record['qc_status']}"
        draw.multiline_text((x + 4, y + tile_size + 3), label, fill="black", font=font, spacing=2)
    stream = io.BytesIO()
    sheet.save(stream, format="PNG", optimize=True)
    atomic_write_bytes(destination, stream.getvalue(), overwrite=True)
    return destination
