from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FolderCondition:
    raw: str
    series: str | None
    temperature_c: float | None
    elapsed_day: float | None


@dataclass
class BrightnessRecord:
    source_file: str
    source_sheet: str
    source_block: str
    source_row: int
    folder_raw: str
    folder_normalized: str
    series: str | None
    temperature_c: float | None
    elapsed_day_folder: float | None
    elapsed_day_sheet: float | None
    specimen_no: int
    brightness_x_raw: float | None
    brightness_y_raw: list[float | None]
    brightness_mean_stored: float | None
    brightness_mean_formula: str | None
    brightness_y_mean: float | None
    brightness_xy_mean: float | None
    qc_flags: list[str] = field(default_factory=list)
    supplementary: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MetadataLoadResult:
    records: list[BrightnessRecord]
    issues: list[dict[str, Any]]
    summary: dict[str, Any]
