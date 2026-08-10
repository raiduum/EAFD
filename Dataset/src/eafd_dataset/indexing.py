from __future__ import annotations

import math
import mimetypes
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

from .metadata import parse_folder_condition
from .models import BrightnessRecord, MetadataLoadResult
from .utils import normalize_text, normalized_key, safe_relative, sha256_file, stable_hash, stable_id


@dataclass
class ImageCandidate:
    path: Path
    relative_path: str
    parent_candidates: list[str]
    specimen_no: int | None
    view: str | None
    extension: str
    parse_status: str
    asset_sha256: str | None = None
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    mode: str | None = None
    mime_type: str | None = None
    decode_status: str = "not_checked"
    decode_error: str | None = None


def _compile_filename_pattern(config: dict[str, Any]) -> re.Pattern[str]:
    return re.compile(config["input"]["filename_regex"], flags=re.IGNORECASE)


def _parse_filename(path: Path, pattern: re.Pattern[str]) -> tuple[int | None, str | None, str]:
    match = pattern.fullmatch(normalize_text(path.stem))
    if not match:
        return None, None, "filename_unparsed"
    try:
        specimen = int(match.group("specimen_no"))
    except (IndexError, TypeError, ValueError):
        return None, None, "filename_missing_specimen_no"
    try:
        view = normalize_text(match.group("view")).upper()
    except (IndexError, TypeError):
        return specimen, None, "filename_missing_view"
    if view == "YL":
        view = "Y-L"
    return specimen, view, "parsed"


def _parent_candidates(path: Path, root: Path) -> list[str]:
    values: list[str] = []
    current = path.parent
    root = root.resolve()
    while current.resolve() != root and root in current.resolve().parents:
        values.append(normalize_text(current.name))
        current = current.parent
    if path.parent.resolve() == root:
        values.append(normalize_text(root.name))
    return values


def _probe_image(candidate: ImageCandidate, apply_exif: bool) -> None:
    try:
        candidate.asset_sha256 = sha256_file(candidate.path)
        with Image.open(candidate.path) as opened:
            image = ImageOps.exif_transpose(opened) if apply_exif else opened
            image.load()
            candidate.width, candidate.height = image.size
            candidate.mode = image.mode
            candidate.channels = len(image.getbands())
            candidate.mime_type = Image.MIME.get(opened.format) or mimetypes.guess_type(candidate.path.name)[0]
            candidate.decode_status = "ok"
    except (OSError, UnidentifiedImageError, ValueError) as error:
        candidate.decode_status = "error"
        candidate.decode_error = str(error)


def scan_images(root: Path, config: dict[str, Any]) -> list[ImageCandidate]:
    root = root.resolve()
    extensions = {extension.casefold() for extension in config["input"]["image_extensions"]}
    pattern = _compile_filename_pattern(config)
    iterator: Iterable[Path] = root.rglob("*") if config["input"].get("recursive", True) else root.glob("*")
    candidates: list[ImageCandidate] = []
    for path in sorted(iterator, key=lambda item: normalize_text(item.as_posix())):
        if not path.is_file() or path.suffix.casefold() not in extensions:
            continue
        specimen, view, status = _parse_filename(path, pattern)
        candidate = ImageCandidate(
            path=path,
            relative_path=safe_relative(path, root),
            parent_candidates=_parent_candidates(path, root),
            specimen_no=specimen,
            view=view,
            extension=path.suffix.casefold(),
            parse_status=status,
        )
        _probe_image(candidate, bool(config["input"].get("apply_exif_orientation", True)))
        candidates.append(candidate)
    return candidates


class MetadataMatcher:
    def __init__(self, result: MetadataLoadResult):
        self.records = result.records
        self.by_exact: dict[tuple[str, int], list[BrightnessRecord]] = defaultdict(list)
        self.by_semantic: dict[tuple[str, float, float, int], list[BrightnessRecord]] = defaultdict(list)
        for record in self.records:
            self.by_exact[(record.folder_normalized, record.specimen_no)].append(record)
            elapsed = (
                record.elapsed_day_sheet
                if record.elapsed_day_sheet is not None
                else record.elapsed_day_folder
            )
            if record.series is not None and record.temperature_c is not None and elapsed is not None:
                key = (
                    normalized_key(record.series),
                    float(record.temperature_c),
                    float(elapsed),
                    record.specimen_no,
                )
                self.by_semantic[key].append(record)

    @staticmethod
    def _semantic_key(folder: str, specimen_no: int) -> tuple[str, float, float, int] | None:
        condition = parse_folder_condition(folder)
        if condition.series is None or condition.temperature_c is None or condition.elapsed_day is None:
            return None
        return (
            normalized_key(condition.series),
            float(condition.temperature_c),
            float(condition.elapsed_day),
            specimen_no,
        )

    def match(
        self,
        parent_candidates: list[str],
        specimen_no: int,
        semantic_fallback: bool,
    ) -> tuple[BrightnessRecord | None, str, list[BrightnessRecord], str | None]:
        for folder in parent_candidates:
            exact = self.by_exact.get((normalized_key(folder), specimen_no), [])
            if len(exact) == 1:
                return exact[0], "exact", exact, folder
            if len(exact) > 1:
                semantic_key = self._semantic_key(folder, specimen_no)
                if semantic_key is not None:
                    resolved = [
                        record
                        for record in exact
                        if (
                            normalized_key(record.series or ""),
                            float(record.temperature_c) if record.temperature_c is not None else math.nan,
                            float(record.elapsed_day_sheet)
                            if record.elapsed_day_sheet is not None
                            else float(record.elapsed_day_folder or math.nan),
                            record.specimen_no,
                        )
                        == semantic_key
                    ]
                    if len(resolved) == 1:
                        return resolved[0], "exact_resolved_by_sheet_elapsed", exact, folder
                return None, "ambiguous", exact, folder

        if semantic_fallback:
            for folder in parent_candidates:
                key = self._semantic_key(folder, specimen_no)
                if key is None:
                    continue
                semantic = self.by_semantic.get(key, [])
                if len(semantic) == 1:
                    return semantic[0], "semantic_condition", semantic, folder
                if len(semantic) > 1:
                    return None, "ambiguous", semantic, folder
        return None, "unmatched", [], None


def _preferred_roles(candidates: list[ImageCandidate], config: dict[str, Any]) -> dict[str, str]:
    auxiliary = {normalize_text(value).upper() for value in config["input"].get("auxiliary_views", [])}
    primary_surface_view = normalize_text(
        config["input"]["primary_surface_view"]
    ).upper()
    grouped: dict[tuple[str, int | None, str | None], list[ImageCandidate]] = defaultdict(list)
    for candidate in candidates:
        parent = normalized_key(candidate.parent_candidates[0] if candidate.parent_candidates else "")
        grouped[(parent, candidate.specimen_no, candidate.view)].append(candidate)
    roles: dict[str, str] = {}
    for group in grouped.values():
        if group[0].view != primary_surface_view:
            role = "auxiliary" if group[0].view in auxiliary else "excluded"
            for item in group:
                roles[item.relative_path] = role
            continue
        if len(group) > 1:
            for item in group:
                roles[item.relative_path] = "ambiguous_duplicate_key"
        else:
            roles[group[0].relative_path] = "source"
    return roles


def _fold_id(group_id: str, config: dict[str, Any]) -> int:
    count = int(config["identity"]["folds"])
    seed = int(config["identity"].get("fold_seed", 0))
    return int(stable_hash(seed, group_id)[:16], 16) % count


def _target_fields(record: BrightnessRecord | None, config: dict[str, Any]) -> dict[str, Any]:
    temperature = record.temperature_c if record else None
    temperature_key = None
    if temperature is not None:
        temperature_key = str(int(temperature)) if float(temperature).is_integer() else str(temperature)
    exposure_class = config["labels"].get("temperature_to_class", {}).get(temperature_key)
    target = config["labels"].get("class_to_target", {}).get(exposure_class)
    source_damage_target = config["labels"].get(
        "source_damage_target_by_exposure_class", {}
    ).get(exposure_class)
    source_damage_target_basis = config["labels"].get(
        "source_damage_target_basis_by_exposure_class", {}
    ).get(exposure_class)
    return {
        "exposure_class": exposure_class,
        "exposure_target": target,
        "label_basis": config["labels"].get("label_basis") if target is not None else None,
        "source_damage_target": source_damage_target,
        "source_damage_target_basis": (
            source_damage_target_basis
            if source_damage_target is not None
            else None
        ),
    }


def build_source_index(
    image_root: Path,
    metadata: MetadataLoadResult,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    candidates = scan_images(image_root, config)
    matcher = MetadataMatcher(metadata)
    roles = _preferred_roles(candidates, config)
    records: list[dict[str, Any]] = []
    reports: dict[str, list[dict[str, Any]]] = {
        "unmatched": [],
        "ambiguous": [],
        "excluded": [],
        "invalid": [],
        "missing_primary_surface": [],
        "duplicate_primary_surface": [],
    }
    used_metadata_rows: set[tuple[str, int]] = set()

    for candidate in candidates:
        match = None
        match_status = "not_attempted"
        alternatives: list[BrightnessRecord] = []
        matched_folder = None
        if candidate.parse_status == "parsed" and candidate.specimen_no is not None:
            match, match_status, alternatives, matched_folder = matcher.match(
                candidate.parent_candidates,
                candidate.specimen_no,
                bool(config["metadata"].get("semantic_fallback", True)),
            )
        elif candidate.parse_status != "parsed":
            match_status = candidate.parse_status

        if match is not None:
            used_metadata_rows.add((match.source_block, match.source_row))
        condition_folder = matched_folder or (
            candidate.parent_candidates[0] if candidate.parent_candidates else ""
        )
        condition = parse_folder_condition(condition_folder)
        series = match.series if match else condition.series
        temperature = match.temperature_c if match else condition.temperature_c
        elapsed = None
        if match:
            elapsed = match.elapsed_day_sheet if match.elapsed_day_sheet is not None else match.elapsed_day_folder
        elif condition.elapsed_day is not None:
            elapsed = condition.elapsed_day

        specimen_group_id = None
        if series is not None and temperature is not None and candidate.specimen_no is not None:
            specimen_group_id = stable_id(
                "specimen",
                normalized_key(series),
                float(temperature),
                candidate.specimen_no,
            )
        else:
            specimen_group_id = stable_id(
                "specimen_unresolved", candidate.relative_path, candidate.specimen_no
            )
        capture_id = stable_id(
            "capture", specimen_group_id, elapsed, candidate.view, candidate.asset_sha256
        )
        source_uid = stable_id(
            "source", candidate.relative_path, candidate.asset_sha256, candidate.width, candidate.height
        )
        role = roles.get(candidate.relative_path, "excluded")
        eligibility_reasons: list[str] = []
        if candidate.decode_status != "ok":
            eligibility_reasons.append("image_decode_error")
        if match_status in {"ambiguous", "unmatched"}:
            eligibility_reasons.append(f"metadata_{match_status}")
        if candidate.parse_status != "parsed":
            eligibility_reasons.append(candidate.parse_status)
        if role != "source":
            eligibility_reasons.append(f"view_role_{role}")

        brightness = None
        metadata_ref = None
        metadata_qc: list[str] = []
        supplementary: dict[str, Any] = {}
        if match:
            brightness = {
                "unit": config["metadata"].get("brightness_unit"),
                "unit_source": "config" if config["metadata"].get("brightness_unit") else None,
                "x_raw": match.brightness_x_raw,
                "y_raw": match.brightness_y_raw,
                "stored_mean_raw": match.brightness_mean_stored,
                "stored_mean_formula": match.brightness_mean_formula,
                "y_mean_recomputed": match.brightness_y_mean,
                "xy_mean_recomputed": match.brightness_xy_mean,
            }
            if candidate.view == "X":
                brightness["view_values"] = [match.brightness_x_raw]
                brightness["view_mean"] = match.brightness_x_raw
            elif candidate.view in {"Y", "Y-L"}:
                brightness["view_values"] = match.brightness_y_raw
                brightness["view_mean"] = match.brightness_y_mean
            metadata_ref = {
                "file": match.source_file,
                "file_sha256": metadata.summary.get("source_sha256"),
                "sheet": match.source_sheet,
                "block": match.source_block,
                "row": match.source_row,
                "folder_raw": match.folder_raw,
            }
            metadata_qc = list(match.qc_flags)
            supplementary = dict(match.supplementary)

        target_fields = _target_fields(match, config)
        record = {
            "schema_version": "2.0",
            "source_uid": source_uid,
            "capture_id": capture_id,
            "source_asset_sha256": candidate.asset_sha256,
            "source_path": candidate.relative_path,
            "source_filename_original": normalize_text(candidate.path.name),
            "width": candidate.width,
            "height": candidate.height,
            "channels": candidate.channels,
            "mode": candidate.mode,
            "mime_type": candidate.mime_type,
            "decode_status": candidate.decode_status,
            "specimen_no": candidate.specimen_no,
            "view_type": candidate.view,
            "view_role": role,
            "image_key_status": "ambiguous" if role == "ambiguous_duplicate_key" else "unique",
            "series": series,
            "exposure_temperature_c": temperature,
            "elapsed_day": elapsed,
            "specimen_group_id": specimen_group_id,
            "split_group_id": specimen_group_id,
            "fold_id": _fold_id(specimen_group_id, config),
            "metadata_match_status": match_status,
            "metadata_match_folder": matched_folder,
            "metadata_candidate_count": len(alternatives),
            "metadata_ref": metadata_ref,
            "metadata_qc_flags": metadata_qc,
            "source_damage_annotation_status": "unknown",
            "brightness": brightness,
            "supplementary_measurements": supplementary or None,
            **target_fields,
            "eligible_for_synthesis": not eligibility_reasons,
            "exclusion_reasons": eligibility_reasons,
        }
        records.append(record)

        report_item = {
            "source_path": candidate.relative_path,
            "specimen_no": candidate.specimen_no,
            "view_type": candidate.view,
            "status": match_status,
            "candidate_blocks": [item.source_block for item in alternatives],
            "reasons": eligibility_reasons,
        }
        if match_status == "unmatched":
            reports["unmatched"].append(report_item)
        elif match_status == "ambiguous":
            reports["ambiguous"].append(report_item)
        if role == "ambiguous_duplicate_key":
            reports["ambiguous"].append(
                {**report_item, "status": "duplicate_image_key"}
            )
        if candidate.parse_status != "parsed" or candidate.decode_status != "ok":
            reports["invalid"].append(report_item)
        if eligibility_reasons:
            reports["excluded"].append(report_item)

    metadata_unmatched = []
    primary_surface_view = normalize_text(
        config["input"]["primary_surface_view"]
    ).upper()
    primary_by_metadata: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        metadata_ref = record.get("metadata_ref")
        if (
            record.get("view_type") == primary_surface_view
            and isinstance(metadata_ref, dict)
            and metadata_ref.get("block") is not None
            and metadata_ref.get("row") is not None
        ):
            primary_by_metadata[
                (str(metadata_ref["block"]), int(metadata_ref["row"]))
            ].append(record)
    for metadata_key, primary_candidates in primary_by_metadata.items():
        if len(primary_candidates) <= 1:
            continue
        for record in primary_candidates:
            if "duplicate_primary_surface" not in record["exclusion_reasons"]:
                record["exclusion_reasons"].append("duplicate_primary_surface")
            record["view_role"] = "ambiguous_duplicate_key"
            record["image_key_status"] = "ambiguous"
            record["eligible_for_synthesis"] = False
            duplicate_item = {
                "source_path": record["source_path"],
                "specimen_no": record["specimen_no"],
                "view_type": record["view_type"],
                "status": "duplicate_primary_surface",
                "candidate_blocks": [metadata_key[0]],
                "reasons": list(record["exclusion_reasons"]),
            }
            if not any(
                item.get("source_path") == record["source_path"]
                and item.get("status") == "duplicate_primary_surface"
                for item in reports["ambiguous"]
            ):
                reports["ambiguous"].append(duplicate_item)
            if not any(
                item.get("source_path") == record["source_path"]
                for item in reports["excluded"]
            ):
                reports["excluded"].append(duplicate_item)
    for item in metadata.records:
        metadata_key = (item.source_block, item.source_row)
        if metadata_key not in used_metadata_rows:
            metadata_unmatched.append(
                {
                    "folder_raw": item.folder_raw,
                    "specimen_no": item.specimen_no,
                    "source_block": item.source_block,
                    "source_row": item.source_row,
                }
            )
        primary_candidates = primary_by_metadata.get(metadata_key, [])
        primary_report = {
            "folder_raw": item.folder_raw,
            "specimen_no": item.specimen_no,
            "source_block": item.source_block,
            "source_row": item.source_row,
            "primary_surface_view": primary_surface_view,
            "candidate_paths": [
                str(candidate["source_path"]) for candidate in primary_candidates
            ],
        }
        if not primary_candidates:
            reports["missing_primary_surface"].append(primary_report)
        elif len(primary_candidates) > 1:
            reports["duplicate_primary_surface"].append(primary_report)
    reports["metadata_unmatched"] = metadata_unmatched
    summary = {
        "image_count": len(candidates),
        "source_record_count": len(records),
        "eligible_source_count": sum(bool(item["eligible_for_synthesis"]) for item in records),
        "view_counts": dict(Counter(str(item["view_type"]) for item in records)),
        "role_counts": dict(Counter(str(item["view_role"]) for item in records)),
        "mapping_status_counts": dict(
            Counter(str(item["metadata_match_status"]) for item in records)
        ),
        "unmatched_metadata_record_count": len(metadata_unmatched),
        "missing_primary_surface_count": len(reports["missing_primary_surface"]),
        "duplicate_primary_surface_count": len(
            reports["duplicate_primary_surface"]
        ),
        "primary_surface_view": primary_surface_view,
    }
    return records, reports, summary
