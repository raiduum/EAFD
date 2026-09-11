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
class BackgroundSampleRecord:
    sample_id: str
    image_path: str
    image_sha256: str
    width: int
    height: int
    image_mode: str
    specimen_roi_path: str
    specimen_roi_file_sha256: str
    specimen_roi_sha256: str
    specimen_pixel_count: int
    specimen_roi_policy_id: str
    source_role: str = "clean"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BackgroundSampleRecord":
        return cls(
            sample_id=str(data["sample_id"]),
            image_path=str(data["image_path"]),
            image_sha256=str(data["image_sha256"]),
            width=int(data["width"]),
            height=int(data["height"]),
            image_mode=str(data["image_mode"]),
            specimen_roi_path=str(data["specimen_roi_path"]),
            specimen_roi_file_sha256=str(data["specimen_roi_file_sha256"]),
            specimen_roi_sha256=str(data["specimen_roi_sha256"]),
            specimen_pixel_count=int(data["specimen_pixel_count"]),
            specimen_roi_policy_id=str(data["specimen_roi_policy_id"]),
            source_role=str(data.get("source_role", "clean")),
        )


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
    # Geometry audit fields introduced by v8 and retained by the v9/v10/v11
    # contracts. They describe the normalized primary plane actually consumed
    # by synthesis, rather than an approximation from the source-resolution
    # bounding box.
    normalized_primary_support_fraction: float
    normalized_semantic_pixel_counts: dict[str, int]
    normalized_semantic_union_pixel_count: int
    normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction: float
    normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction: float
    primary_normalized_frame_maximum_run_fraction: float
    transfer_crop_xyxy: tuple[int, int, int, int]
    transfer_zoom_factor: float
    surface_transfer_applied: bool
    transfer_geometry_policy_id: str
    transfer_geometry_sha256: str
    # v9 introduced a conservative compact-and-thin donor guard. Defaults keep
    # focused unit-test records concise; persisted v10/v11 banks attest these
    # fields.
    normalized_semantic_union_compactness: float = 0.0
    normalized_semantic_union_feret_over_mean_interior_thickness: float = 0.0
    normalized_semantic_union_robust_straight_boundary_fraction: float = 0.0
    normalized_semantic_union_oriented_aspect_ratio: float = 1.0
    normalized_semantic_union_solidity: float = 0.0
    normalized_semantic_union_convexity: float = 0.0
    normalized_semantic_union_maximum_convexity_defect_depth_over_feret: float = (
        0.0
    )
    # The v5 bank persists source dataset/image identity. Bank and source-asset
    # IDs remain runtime bindings so independently prepared banks can be routed
    # together without rewriting either bank on disk.
    source_dataset_fingerprint: str | None = None
    source_bank_id: str | None = None
    source_asset_id: str | None = None
    source_image_sha256: str | None = None
    # v11 keeps a native-resolution C geometry plane beside every surface
    # atlas.  The normalized C plane remains an appearance-support envelope;
    # synthesis rasterizes this attested native plane directly into the final
    # placement geometry so a 512 px bottleneck cannot thicken or merge cracks.
    native_c_geometry_policy_id: str = "not_applicable"
    native_c_geometry_shape_hw: tuple[int, int] = (0, 0)
    native_c_geometry_pixel_count: int = 0
    native_c_geometry_sha256: str = (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )
    # v12 separately attests native relative appearance, without altering C
    # geometry. Factor patches retain the not-applicable empty defaults.
    native_appearance_policy_id: str = "not_applicable"
    native_appearance_shape_hw: tuple[int, int] = (0, 0)
    native_appearance_support_pixel_count: int = 0
    native_relative_log_luminance_sha256: str = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    native_relative_log_chroma_sha256: str = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    native_appearance_support_sha256: str = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    native_appearance_sha256: str = (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_bbox_xyxy"] = list(self.source_bbox_xyxy)
        data["transfer_crop_xyxy"] = list(self.transfer_crop_xyxy)
        data["semantic_factors"] = list(self.semantic_factors)
        data["native_c_geometry_shape_hw"] = list(
            self.native_c_geometry_shape_hw
        )
        data["native_appearance_shape_hw"] = list(self.native_appearance_shape_hw)
        for key in (
            "source_dataset_fingerprint",
            "source_bank_id",
            "source_asset_id",
            "source_image_sha256",
        ):
            if data[key] is None:
                data.pop(key)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetRecord":
        required_v11_native_c_fields = {
            "native_c_geometry_policy_id",
            "native_c_geometry_shape_hw",
            "native_c_geometry_pixel_count",
            "native_c_geometry_sha256",
        }
        missing = sorted(required_v11_native_c_fields - set(data))
        if missing:
            raise KeyError(
                "ASSET_V11_NATIVE_C_ATTESTATION_MISSING: "
                + ",".join(missing)
            )
        required_v12_native_appearance_fields = {
            "native_appearance_policy_id", "native_appearance_shape_hw",
            "native_appearance_support_pixel_count",
            "native_relative_log_luminance_sha256",
            "native_relative_log_chroma_sha256",
            "native_appearance_support_sha256", "native_appearance_sha256",
        }
        missing = sorted(required_v12_native_appearance_fields - set(data))
        if missing:
            raise KeyError(
                "ASSET_V12_NATIVE_APPEARANCE_ATTESTATION_MISSING: "
                + ",".join(missing)
            )
        values = dict(data)
        values["source_bbox_xyxy"] = tuple(values["source_bbox_xyxy"])
        values["transfer_crop_xyxy"] = tuple(values["transfer_crop_xyxy"])
        values["semantic_factors"] = tuple(values["semantic_factors"])
        values["native_c_geometry_shape_hw"] = tuple(
            values["native_c_geometry_shape_hw"]
        )
        values["native_appearance_shape_hw"] = tuple(
            values["native_appearance_shape_hw"]
        )
        return cls(**values)
