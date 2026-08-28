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
    confidence: str | None = None
    confirmation: str | None = None
    copy_index: int | None = None


@dataclass(frozen=True)
class MaskRecord:
    factor: str
    path: str
    sha256: str
    width: int
    height: int
    mode: str
    confidence: str
    confirmation: str | None
    black_pixel_count: int
    black_fraction: float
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
    confidence: str
    confidence_weight: float
    path: str
    source_bbox_xyxy: tuple[int, int, int, int]
    source_pixel_count: int
    source_width: int
    source_height: int
    normalized_size: int
    source_area_fraction: float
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
