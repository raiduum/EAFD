from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParsedName:
    role: str
    sample_id: str
    temperature_c: int
    condition_token: int
    specimen_token: int
    factor: str | None = None
    level: str | None = None
    copy_index: int | None = None


@dataclass(frozen=True)
class MaskRecord:
    factor: str
    path: str | None
    sha256: str | None
    width: int
    height: int
    mode: str | None
    score: float
    level: str | None
    status: str
    is_emitted: bool
    black_pixel_count: int
    black_pixel_count_within_specimen: int
    outside_specimen_pixel_count: int
    black_fraction_image: float
    black_fraction_specimen: float
    ambiguous_pixel_count: int
    connected_component_count: int
    valid_component_count: int
    is_empty: bool
    state: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RawSampleRecord:
    sample_id: str
    temperature_c: int
    condition_token: int
    specimen_token: int
    image_path: str
    image_sha256: str
    image_width: int
    image_height: int
    image_mode: str
    specimen_roi_policy_id: str
    specimen_roi_path: str
    specimen_roi_file_sha256: str
    specimen_roi_sha256: str
    specimen_pixel_count: int
    source_copy_index: int | None
    masks: dict[str, MaskRecord]
    source_role: str
    annotation_complete: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["masks"] = {
            name: record.to_dict() for name, record in self.masks.items()
        }
        data["warnings"] = list(self.warnings)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawSampleRecord":
        masks = {
            name: MaskRecord(**record) for name, record in data["masks"].items()
        }
        values = dict(data)
        values["masks"] = masks
        values["warnings"] = tuple(values.get("warnings", ()))
        return cls(**values)


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    primary_factor: str
    semantic_factors: tuple[str, ...]
    asset_kind: str
    source_sample_id: str
    source_mask_path: str
    source_level: str
    source_score: float
    sampling_weight: float
    semantic_factor_scores: dict[str, float]
    path: str
    sha256: str
    source_bbox_xyxy: tuple[int, int, int, int]
    source_pixel_count: int
    source_width: int
    source_height: int
    normalized_size: int
    source_specimen_area_fraction: float
    semantic_pixel_counts: dict[str, int]
    overlap_fractions: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_bbox_xyxy"] = list(self.source_bbox_xyxy)
        data["semantic_factors"] = list(self.semantic_factors)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetRecord":
        values = dict(data)
        values["source_bbox_xyxy"] = tuple(values["source_bbox_xyxy"])
        values["semantic_factors"] = tuple(values["semantic_factors"])
        return cls(**values)
