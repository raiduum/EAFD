from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell
from openpyxl.utils.cell import column_index_from_string
from openpyxl.worksheet.worksheet import Worksheet

from .exceptions import EAFDDatasetError
from .models import BrightnessRecord, FolderCondition, MetadataLoadResult
from .utils import normalize_text, normalized_key, sha256_file


FOLDER_PATTERN = re.compile(
    r"^(?P<series>.+?)-\s*\(?(?P<temperature>[+-]?\d+(?:\.\d+)?)\)?\s*-\s*"
    r"(?P<elapsed>\d+(?:\.\d+)?)$"
)


def parse_folder_condition(value: Any) -> FolderCondition:
    raw = normalize_text(value)
    match = FOLDER_PATTERN.fullmatch(raw)
    if not match:
        return FolderCondition(raw=raw, series=None, temperature_c=None, elapsed_day=None)
    return FolderCondition(
        raw=raw,
        series=normalize_text(match.group("series")),
        temperature_c=float(match.group("temperature")),
        elapsed_day=float(match.group("elapsed")),
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if value is None:
        return None
    text = normalize_text(value).replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _mean(values: Iterable[float | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    return fmean(numbers) if numbers else None


AVERAGE_FORMULA = re.compile(
    r"^=AVERAGE\(\$?(?P<start>[A-Z]+)\$?\d+:\$?(?P<end>[A-Z]+)\$?\d+\)$",
    flags=re.IGNORECASE,
)


def _stored_mean(
    raw_value: Any,
    x_value: float | None,
    y_values: list[float | None],
) -> tuple[float | None, str | None]:
    number = _number(raw_value)
    if number is not None:
        return number, None
    if not isinstance(raw_value, str):
        return None, None
    formula = normalize_text(raw_value)
    match = AVERAGE_FORMULA.fullmatch(formula)
    if not match:
        return None, formula if formula.startswith("=") else None
    start = column_index_from_string(match.group("start").upper())
    end = column_index_from_string(match.group("end").upper())
    count = abs(end - start) + 1
    if count == 6:
        return _mean(y_values), formula
    if count == 7:
        return _mean([x_value, *y_values]), formula
    return None, formula


def _cell_value(sheet: Worksheet, row: int, column: int) -> Any:
    value = sheet.cell(row=row, column=column)
    return None if isinstance(value, MergedCell) else value.value


def _wide_headers(sheet: Worksheet) -> list[tuple[int, int, str]]:
    headers: list[tuple[int, int, str]] = []
    for row in sheet.iter_rows():
        for cell in row:
            if isinstance(cell, MergedCell):
                continue
            if normalized_key(cell.value) == normalized_key("폴더 명"):
                folder = normalize_text(_cell_value(sheet, cell.row, cell.column + 2))
                if folder:
                    headers.append((cell.row, cell.column, folder))
    return headers


def _parse_wide_brightness(
    path: Path,
    sheet: Worksheet,
    overrides: dict[str, Any],
) -> MetadataLoadResult:
    headers = _wide_headers(sheet)
    if not headers:
        raise EAFDDatasetError(f"No '폴더 명' blocks found in {path.name}!{sheet.title}")

    by_column: dict[int, list[int]] = defaultdict(list)
    for row, column, _ in headers:
        by_column[column].append(row)
    for rows in by_column.values():
        rows.sort()

    records: list[BrightnessRecord] = []
    issues: list[dict[str, Any]] = []
    block_names: Counter[str] = Counter(normalized_key(folder) for _, _, folder in headers)

    for header_row, base_column, raw_folder in headers:
        block_ref = f"{sheet.title}!{sheet.cell(header_row, base_column).coordinate}"
        corrected_folder = overrides.get(block_ref)
        effective_folder = normalize_text(corrected_folder or raw_folder)
        condition = parse_folder_condition(effective_folder)
        original_condition = parse_folder_condition(raw_folder)
        if corrected_folder:
            issues.append(
                {
                    "severity": "info",
                    "code": "explicit_folder_override",
                    "source_block": block_ref,
                    "original": raw_folder,
                    "corrected": effective_folder,
                }
            )

        next_rows = [row for row in by_column[base_column] if row > header_row]
        block_end = (next_rows[0] - 1) if next_rows else sheet.max_row
        data_start = header_row + 4
        elapsed_sheet = None
        for row_number in range(data_start, block_end + 1):
            candidate = _number(_cell_value(sheet, row_number, base_column))
            if candidate is not None:
                elapsed_sheet = candidate
                break

        block_flags: list[str] = []
        if condition.temperature_c is None:
            block_flags.append("folder_condition_unparsed")
        if (
            original_condition.elapsed_day is not None
            and elapsed_sheet is not None
            and not math.isclose(original_condition.elapsed_day, elapsed_sheet, abs_tol=1e-9)
        ):
            block_flags.append("folder_elapsed_conflicts_with_sheet")
            issues.append(
                {
                    "severity": "error",
                    "code": "folder_elapsed_conflicts_with_sheet",
                    "source_block": block_ref,
                    "folder_raw": raw_folder,
                    "elapsed_day_folder": original_condition.elapsed_day,
                    "elapsed_day_sheet": elapsed_sheet,
                }
            )
        if block_names[normalized_key(raw_folder)] > 1:
            block_flags.append("duplicate_folder_header")

        seen_specimens: set[int] = set()
        for row_number in range(data_start, block_end + 1):
            specimen_value = _number(_cell_value(sheet, row_number, base_column + 1))
            if specimen_value is None or not specimen_value.is_integer():
                continue
            specimen_no = int(specimen_value)
            x_value = _number(_cell_value(sheet, row_number, base_column + 2))
            y_values = [
                _number(_cell_value(sheet, row_number, base_column + offset))
                for offset in range(3, 9)
            ]
            if x_value is None and all(value is None for value in y_values):
                continue
            stored_mean_raw = _cell_value(sheet, row_number, base_column + 9)
            stored_mean, stored_formula = _stored_mean(stored_mean_raw, x_value, y_values)
            y_mean = _mean(y_values)
            xy_mean = _mean([x_value, *y_values])
            flags = list(block_flags)
            if specimen_no in seen_specimens:
                flags.append("duplicate_specimen_in_block")
            seen_specimens.add(specimen_no)
            if any(value is None for value in y_values):
                flags.append("brightness_y_incomplete")
            if stored_mean is not None and y_mean is not None and xy_mean is not None:
                matches_y = math.isclose(stored_mean, y_mean, rel_tol=1e-8, abs_tol=1e-8)
                matches_xy = math.isclose(stored_mean, xy_mean, rel_tol=1e-8, abs_tol=1e-8)
                if matches_xy and not matches_y:
                    flags.append("stored_mean_uses_x_plus_y")
                elif not matches_y and not matches_xy:
                    flags.append("stored_mean_definition_unknown")

            records.append(
                BrightnessRecord(
                    source_file=path.name,
                    source_sheet=sheet.title,
                    source_block=block_ref,
                    source_row=row_number,
                    folder_raw=raw_folder,
                    folder_normalized=normalized_key(effective_folder),
                    series=condition.series,
                    temperature_c=condition.temperature_c,
                    elapsed_day_folder=condition.elapsed_day,
                    elapsed_day_sheet=elapsed_sheet,
                    specimen_no=specimen_no,
                    brightness_x_raw=x_value,
                    brightness_y_raw=y_values,
                    brightness_mean_stored=stored_mean,
                    brightness_mean_formula=stored_formula,
                    brightness_y_mean=y_mean,
                    brightness_xy_mean=xy_mean,
                    qc_flags=flags,
                )
            )

    duplicate_folders = sorted(folder for folder, count in block_names.items() if count > 1)
    for folder in duplicate_folders:
        issues.append(
            {
                "severity": "error",
                "code": "duplicate_folder_header",
                "folder_normalized": folder,
                "count": block_names[folder],
            }
        )
    return MetadataLoadResult(
        records=records,
        issues=issues,
        summary={
            "format": "xlsx_wide_brightness",
            "source_file": path.name,
            "source_sha256": sha256_file(path),
            "sheet": sheet.title,
            "block_count": len(headers),
            "record_count": len(records),
            "duplicate_folder_count": len(duplicate_folders),
        },
    )


def _normalized_header(value: Any) -> str:
    return re.sub(r"[\s_./()\[\]%-]+", "", normalized_key(value))


CSV_ALIASES = {
    "folder": {"folder", "foldername", "폴더", "폴더명", "sourcefolder"},
    "specimen": {"no", "number", "specimen", "specimenno", "공시체", "공시체번호"},
    "temperature": {"temperature", "temperaturec", "tempc", "온도"},
    "elapsed": {"elapsed", "elapsedday", "elapsedtime", "경과", "경과일", "경과시간"},
    "x": {"x", "xbrightness", "brightnessx", "x명도", "명도x"},
    "mean": {"mean", "average", "brightnessmean", "평균", "명도평균"},
}


def _find_column(headers: list[str], aliases: set[str]) -> str | None:
    normalized_aliases = {_normalized_header(alias) for alias in aliases}
    return next((header for header in headers if _normalized_header(header) in normalized_aliases), None)


def _parse_long_csv(path: Path) -> MetadataLoadResult:
    last_error: UnicodeDecodeError | None = None
    rows: list[dict[str, Any]] | None = None
    encoding_used = "utf-8-sig"
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
                rows = list(csv.DictReader(stream, delimiter=delimiter))
            encoding_used = encoding
            break
        except UnicodeDecodeError as error:
            last_error = error
    if rows is None:
        raise EAFDDatasetError(f"Cannot decode metadata CSV {path}: {last_error}")
    if not rows:
        return MetadataLoadResult([], [], {"format": "csv_long", "record_count": 0})
    headers = list(rows[0])
    folder_column = _find_column(headers, CSV_ALIASES["folder"])
    specimen_column = _find_column(headers, CSV_ALIASES["specimen"])
    if not folder_column or not specimen_column:
        raise EAFDDatasetError("Long metadata CSV requires folder_name and specimen/no columns")
    temperature_column = _find_column(headers, CSV_ALIASES["temperature"])
    elapsed_column = _find_column(headers, CSV_ALIASES["elapsed"])
    x_column = _find_column(headers, CSV_ALIASES["x"])
    mean_column = _find_column(headers, CSV_ALIASES["mean"])
    y_columns: list[str | None] = []
    for index in range(1, 7):
        aliases = {f"y{index}", f"ybrightness{index}", f"brightnessy{index}", f"y명도{index}"}
        column = _find_column(headers, aliases)
        y_columns.append(column)

    records: list[BrightnessRecord] = []
    issues: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows, start=2):
        folder = normalize_text(row.get(folder_column))
        specimen_value = _number(row.get(specimen_column))
        if not folder or specimen_value is None or not specimen_value.is_integer():
            issues.append(
                {"severity": "error", "code": "invalid_csv_key", "source_row": row_number}
            )
            continue
        condition = parse_folder_condition(folder)
        temperature = _number(row.get(temperature_column)) if temperature_column else None
        elapsed = _number(row.get(elapsed_column)) if elapsed_column else None
        if temperature is None:
            temperature = condition.temperature_c
        if elapsed is None:
            elapsed = condition.elapsed_day
        x_value = _number(row.get(x_column)) if x_column else None
        y_values = [
            _number(row.get(column)) if column is not None else None
            for column in y_columns
        ]
        stored_mean = _number(row.get(mean_column)) if mean_column else None
        flags = []
        if any(value is None for value in y_values):
            flags.append("brightness_y_incomplete")
        records.append(
            BrightnessRecord(
                source_file=path.name,
                source_sheet="csv",
                source_block=f"csv:{row_number}",
                source_row=row_number,
                folder_raw=folder,
                folder_normalized=normalized_key(folder),
                series=condition.series,
                temperature_c=temperature,
                elapsed_day_folder=condition.elapsed_day,
                elapsed_day_sheet=elapsed,
                specimen_no=int(specimen_value),
                brightness_x_raw=x_value,
                brightness_y_raw=y_values,
                brightness_mean_stored=stored_mean,
                brightness_mean_formula=None,
                brightness_y_mean=_mean(y_values),
                brightness_xy_mean=_mean([x_value, *y_values]),
                qc_flags=flags,
            )
        )
    return MetadataLoadResult(
        records,
        issues,
        {
            "format": "csv_long",
            "encoding": encoding_used,
            "source_file": path.name,
            "source_sha256": sha256_file(path),
            "record_count": len(records),
        },
    )


def _parse_supplementary(
    sheet: Worksheet,
    mass_unit: str | None,
) -> dict[tuple[float, int], dict[str, Any]]:
    result: dict[tuple[float, int], dict[str, Any]] = {}
    for base_column in range(1, sheet.max_column + 1):
        temperature = _number(_cell_value(sheet, 1, base_column))
        if temperature is None:
            continue
        header = _normalized_header(_cell_value(sheet, 2, base_column))
        if header not in {_normalized_header("No."), _normalized_header("No")}:
            continue
        for row_number in range(3, sheet.max_row + 1):
            specimen = _number(_cell_value(sheet, row_number, base_column))
            if specimen is None or not specimen.is_integer():
                continue
            before = _number(_cell_value(sheet, row_number, base_column + 1))
            after = _number(_cell_value(sheet, row_number, base_column + 2))
            absorption_raw = _cell_value(sheet, row_number, base_column + 3)
            stored_absorption = _number(absorption_raw)
            upv = _number(_cell_value(sheet, row_number, base_column + 4))
            recomputed = None
            if before not in (None, 0) and after is not None:
                recomputed = (after - before) / before
            if (
                stored_absorption is None
                and isinstance(absorption_raw, str)
                and absorption_raw.startswith("=")
            ):
                stored_absorption = recomputed
            result[(temperature, int(specimen))] = {
                "mass_before_raw": before,
                "mass_after_raw": after,
                "mass_unit": mass_unit,
                "mass_unit_source": "config" if mass_unit else None,
                "absorption_fraction_stored": stored_absorption,
                "absorption_formula": (
                    absorption_raw
                    if isinstance(absorption_raw, str) and absorption_raw.startswith("=")
                    else None
                ),
                "absorption_fraction_recomputed": recomputed,
                "upv_m_per_s": upv,
                "source_sheet": sheet.title,
                "source_row": row_number,
            }
    return result


def load_metadata(path: Path, config: dict[str, Any]) -> MetadataLoadResult:
    path = path.resolve()
    if path.suffix.casefold() in {".csv", ".tsv"}:
        return _parse_long_csv(path)
    if path.suffix.casefold() not in {".xlsx", ".xlsm"}:
        raise EAFDDatasetError(f"Unsupported metadata format: {path.suffix}")
    workbook = load_workbook(path, data_only=False, read_only=False)
    sheet_name = config["metadata"].get("sheet") or workbook.sheetnames[0]
    if sheet_name not in workbook.sheetnames:
        raise EAFDDatasetError(f"Metadata sheet not found: {sheet_name}")
    result = _parse_wide_brightness(
        path,
        workbook[sheet_name],
        {normalize_text(key): value for key, value in config["metadata"].get("overrides", {}).items()},
    )
    supplementary_name = config["metadata"].get("supplementary_sheet")
    if supplementary_name and supplementary_name in workbook.sheetnames:
        supplementary = _parse_supplementary(
            workbook[supplementary_name],
            config["metadata"].get("supplementary_mass_unit"),
        )
        matched = 0
        for record in result.records:
            key = (float(record.temperature_c), record.specimen_no) if record.temperature_c is not None else None
            if key and key in supplementary:
                record.supplementary = supplementary[key]
                matched += 1
        result.summary["supplementary_record_count"] = len(supplementary)
        result.summary["supplementary_link_count"] = matched
    return result
