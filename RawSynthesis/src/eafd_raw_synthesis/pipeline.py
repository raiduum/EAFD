from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import replace
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .assets import (
    ASSET_BANK_SCHEMA_VERSION,
    SURFACE_ATLAS_MANIFEST_POLICY,
    asset_bank_fingerprint,
    build_asset_bank,
)
from .background_index import (
    BACKGROUND_MANIFEST_SCHEMA,
    resolve_background_manifest_roots,
    validate_background_manifest,
)
from .backgrounds import BackgroundStore, CleanBackgroundStore
from .compositor import (
    AssetTensorStore,
    BatchCompositor,
    _centered_canvas_axis_placement,
    _lossless_rotation_canvas_size,
    _recipient_surface_inner_feather,
)
from .constants import (
    FACTORS,
    SPECIMEN_ROI_POLICY,
    SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
)
from .evidence import score_synthetic_masks
from .errors import InputContractError
from .indexer import index_raw_folder
from .recipe import (
    RecipeSampler,
    SampleRecipe,
    resolve_surface_atlas_roi_size,
    surface_atlas_semantic_pattern,
)
from .records import AssetRecord, BackgroundSampleRecord, RawSampleRecord
from .surface_geometry import binary_surface_shape_metrics
from .utils import read_json, sha256_file, stable_digest
from .writer import AsyncRunWriter


def _validate_raw_background_manifest(
    raw_manifest: dict[str, Any], config: dict[str, Any]
) -> None:
    if raw_manifest.get("schema_version") != "eafd.raw_manifest.v3":
        raise InputContractError("unsupported annotated background manifest schema")
    if raw_manifest.get("factor_order") != list(FACTORS):
        raise InputContractError("raw factor order is not C/F/G/D")
    if (
        raw_manifest.get("index_config_fingerprint")
        != stable_digest(config["index"])
    ):
        raise InputContractError(
            "raw manifest uses a different index policy; run prepare again"
        )
    if (
        raw_manifest.get("scoring_policy") != config["scoring"]
        or raw_manifest.get("scoring_policy_fingerprint")
        != stable_digest(config["scoring"])
    ):
        raise InputContractError(
            "raw manifest uses a different four-factor scoring policy; "
            "run prepare again"
        )
    if (
        raw_manifest.get("specimen_roi_policy") != SPECIMEN_ROI_POLICY
        or raw_manifest.get("specimen_roi_policy_fingerprint")
        != stable_digest(SPECIMEN_ROI_POLICY)
    ):
        raise InputContractError(
            "raw manifest uses a different production specimen ROI policy; "
            "run prepare again"
        )


def _validate_donor_asset_manifest(
    asset_manifest: dict[str, Any], config: dict[str, Any]
) -> None:
    if asset_manifest.get("schema_version") != ASSET_BANK_SCHEMA_VERSION:
        raise InputContractError(
            "DONOR_BANK_REBUILD_REQUIRED: the cross-dataset contract requires "
            f"{ASSET_BANK_SCHEMA_VERSION}; "
            f"found={asset_manifest.get('schema_version')!r}. "
            "Run prepare-donors with the original annotated donor directory "
            "and a new --work-dir, then use its asset_bank. "
            "An unchanged valid Normal background manifest can be reused."
        )
    if asset_manifest.get("factor_order") != list(FACTORS):
        raise InputContractError(
            "factor asset order is incompatible with this pipeline; "
            "run build-assets again"
        )
    configured_normalized_size = int(config["assets"]["normalized_size"])
    manifest_normalized_size = asset_manifest.get("normalized_size")
    if (
        not isinstance(manifest_normalized_size, int)
        or isinstance(manifest_normalized_size, bool)
        or manifest_normalized_size <= 0
    ):
        raise InputContractError("DONOR_BANK_NORMALIZED_SIZE_INVALID")
    if manifest_normalized_size != configured_normalized_size:
        raise InputContractError(
            "DONOR_BANK_NORMALIZED_SIZE_MISMATCH: "
            f"manifest={manifest_normalized_size}, "
            f"config={configured_normalized_size}"
        )
    source_dataset = str(asset_manifest.get("raw_dataset_fingerprint") or "")
    source_annotation = str(
        asset_manifest.get("source_annotation_manifest_sha256") or ""
    )
    for label, digest in (
        ("DONOR_DATASET_FINGERPRINT", source_dataset),
        ("DONOR_ANNOTATION_MANIFEST_SHA256", source_annotation),
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise InputContractError(f"INVALID_{label}")
    expected_asset_fingerprint = stable_digest(
        {
            "assets": config["assets"],
            "appearance_encoding": {
                "mode": config["harmonization"]["mode"],
                "epsilon": config["harmonization"]["epsilon"],
                "shadow_chroma_floor": config["harmonization"][
                    "shadow_chroma_floor"
                ],
            },
            "scoring": config["scoring"],
            "specimen_roi": SPECIMEN_ROI_POLICY,
        }
    )
    if asset_manifest.get("asset_config_fingerprint") != expected_asset_fingerprint:
        raise InputContractError(
            "factor asset bank uses a different asset/configuration policy; "
            "run prepare-donors again"
        )
    if asset_manifest.get("source_scoring_policy") != config["scoring"]:
        raise InputContractError(
            "factor asset bank uses a different four-factor scoring policy; "
            "run build-assets again"
        )
    if asset_manifest.get("source_specimen_roi_policy") != SPECIMEN_ROI_POLICY:
        raise InputContractError(
            "factor asset bank uses a different production specimen ROI policy; "
            "run build-assets again"
        )
    if asset_manifest.get("surface_transfer_geometry") != config["assets"][
        "surface_transfer_geometry"
    ]:
        raise InputContractError(
            "factor asset bank uses a different surface transfer geometry; "
            "run prepare-donors again"
        )
    if asset_manifest.get("surface_atlas_geometry") != (
        SURFACE_ATLAS_MANIFEST_POLICY
    ):
        raise InputContractError(
            "factor asset bank uses a different whole-specimen surface atlas "
            "geometry; run prepare-donors again"
        )
    encoded = asset_manifest.get("appearance_encoding")
    expected = config["harmonization"]
    if not isinstance(encoded, dict) or encoded.get("mode") != expected["mode"]:
        raise InputContractError(
            "factor asset color encoding does not match the configured "
            "harmonization mode; run build-assets again"
        )
    for key in ("epsilon", "shadow_chroma_floor"):
        try:
            matches = math.isclose(
                float(encoded[key]),
                float(expected[key]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        except (KeyError, TypeError, ValueError):
            matches = False
        if not matches:
            raise InputContractError(
                f"factor asset {key} does not match the configured color "
                "encoding; run build-assets again"
            )
    expected_bank_fingerprint = asset_bank_fingerprint(asset_manifest)
    if asset_manifest.get("asset_bank_fingerprint") != expected_bank_fingerprint:
        raise InputContractError("DONOR_BANK_FINGERPRINT_MISMATCH")
    asset_items = asset_manifest.get("assets")
    if not isinstance(asset_items, list):
        raise InputContractError("DONOR_BANK_ASSETS_INVALID")
    asset_ids: set[str] = set()
    for item in asset_items:
        if not isinstance(item, dict):
            raise InputContractError("DONOR_BANK_ASSET_RECORD_INVALID")
        required_v10_shape_fields = {
            "normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction",
            "normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction",
            "normalized_semantic_union_compactness",
            "normalized_semantic_union_feret_over_mean_interior_thickness",
            "normalized_semantic_union_robust_straight_boundary_fraction",
            "normalized_semantic_union_oriented_aspect_ratio",
            "normalized_semantic_union_solidity",
            "normalized_semantic_union_convexity",
            "normalized_semantic_union_maximum_convexity_defect_depth_over_feret",
        }
        missing_v10_shape_fields = sorted(
            required_v10_shape_fields - set(item)
        )
        if missing_v10_shape_fields:
            raise InputContractError(
                "ASSET_V10_SHAPE_ATTESTATION_MISSING: "
                + ",".join(missing_v10_shape_fields)
            )
        try:
            record = AssetRecord.from_dict(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise InputContractError(
                "DONOR_BANK_ASSET_RECORD_INVALID"
            ) from exc
        if record.asset_id in asset_ids:
            raise InputContractError(f"DUPLICATE_ASSET_ID: {record.asset_id}")
        asset_ids.add(record.asset_id)
        if (
            not isinstance(record.normalized_size, int)
            or isinstance(record.normalized_size, bool)
            or record.normalized_size != manifest_normalized_size
        ):
            raise InputContractError(
                "ASSET_NORMALIZED_SIZE_MISMATCH: "
                f"{record.asset_id}: record={record.normalized_size}, "
                f"manifest={manifest_normalized_size}"
            )
        if record.source_dataset_fingerprint != source_dataset:
            raise InputContractError(
                f"ASSET_SOURCE_DATASET_MISMATCH: {record.asset_id}"
            )
        source_hash = str(record.source_image_sha256 or "")
        if len(source_hash) != 64 or any(
            character not in "0123456789abcdef" for character in source_hash
        ):
            raise InputContractError(
                f"ASSET_SOURCE_IMAGE_SHA256_REQUIRED: {record.asset_id}"
            )
        if record.source_bank_id is not None or record.source_asset_id is not None:
            raise InputContractError(
                f"RUNTIME_ASSET_PROVENANCE_PERSISTED: {record.asset_id}"
            )
        canonical_semantics = tuple(
            factor for factor in FACTORS if factor in record.semantic_factors
        )
        if record.semantic_factors != canonical_semantics:
            raise InputContractError(
                f"ASSET_SEMANTIC_FACTOR_ORDER_INVALID: {record.asset_id}"
            )
        if record.primary_factor not in record.semantic_factors:
            raise InputContractError(
                f"ASSET_PRIMARY_FACTOR_MISSING: {record.asset_id}"
            )
        if (
            record.source_width <= 0
            or record.source_height <= 0
            or record.normalized_size <= 0
        ):
            raise InputContractError(
                f"ASSET_DIMENSIONS_INVALID: {record.asset_id}"
            )
        x0, y0, x1, y1 = record.source_bbox_xyxy
        source_crop_area = (x1 - x0) * (y1 - y0)
        if not (
            0 <= x0 < x1 <= record.source_width
            and 0 <= y0 < y1 <= record.source_height
            and isinstance(record.source_pixel_count, int)
            and not isinstance(record.source_pixel_count, bool)
            and 0 < record.source_pixel_count <= source_crop_area
        ):
            raise InputContractError(
                f"ASSET_SOURCE_GEOMETRY_INVALID: {record.asset_id}"
            )
        if not (
            math.isfinite(float(record.source_specimen_area_fraction))
            and 0.0
            < float(record.source_specimen_area_fraction)
            <= 1.0
        ):
            raise InputContractError(
                f"ASSET_SOURCE_SPECIMEN_FRACTION_INVALID: {record.asset_id}"
            )
        if set(record.semantic_factor_scores) != set(record.semantic_factors):
            raise InputContractError(
                f"ASSET_SEMANTIC_SCORE_KEYS_INVALID: {record.asset_id}"
            )
        if set(record.semantic_pixel_counts) != set(record.semantic_factors):
            raise InputContractError(
                f"ASSET_SEMANTIC_PIXEL_KEYS_INVALID: {record.asset_id}"
            )
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 < value <= source_crop_area
            for value in record.semantic_pixel_counts.values()
        ):
            raise InputContractError(
                f"ASSET_SEMANTIC_PIXEL_COUNTS_INVALID: {record.asset_id}"
            )
        if set(record.normalized_semantic_pixel_counts) != set(
            record.semantic_factors
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_SEMANTIC_PIXEL_KEYS_INVALID: {record.asset_id}"
            )
        normalized_area = int(record.normalized_size) ** 2
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 < value <= normalized_area
            for value in record.normalized_semantic_pixel_counts.values()
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_SEMANTIC_COUNTS_INVALID: {record.asset_id}"
            )
        primary_count = int(
            record.normalized_semantic_pixel_counts[record.primary_factor]
        )
        expected_primary_fraction = primary_count / float(
            max(normalized_area, 1)
        )
        if not math.isclose(
            float(record.normalized_primary_support_fraction),
            expected_primary_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_PRIMARY_FRACTION_INVALID: {record.asset_id}"
            )
        if not (
            isinstance(record.normalized_semantic_union_pixel_count, int)
            and not isinstance(record.normalized_semantic_union_pixel_count, bool)
            and
            max(record.normalized_semantic_pixel_counts.values())
            <= int(record.normalized_semantic_union_pixel_count)
            <= min(
                sum(record.normalized_semantic_pixel_counts.values()),
                normalized_area,
            )
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_UNION_COUNT_INVALID: {record.asset_id}"
            )
        if not (
            math.isfinite(
                float(record.primary_normalized_frame_maximum_run_fraction)
            )
            and 0.0
            <= float(record.primary_normalized_frame_maximum_run_fraction)
            <= 1.0
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_FRAME_RUN_INVALID: {record.asset_id}"
            )
        boundary_run = (
            record.normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction
        )
        try:
            boundary_run_value = float(boundary_run)
        except (TypeError, ValueError):
            boundary_run_value = float("nan")
        if (
            isinstance(boundary_run, bool)
            or not math.isfinite(boundary_run_value)
            or not 0.0 <= boundary_run_value <= 1.0
        ):
            raise InputContractError(
                "ASSET_NORMALIZED_UNION_BOUNDARY_RUN_INVALID: "
                f"{record.asset_id}"
            )
        straight_boundary = (
            record.normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction
        )
        try:
            straight_boundary_value = float(straight_boundary)
        except (TypeError, ValueError):
            straight_boundary_value = float("nan")
        if (
            isinstance(straight_boundary, bool)
            or not math.isfinite(straight_boundary_value)
            or not 0.0 <= straight_boundary_value <= math.sqrt(2.0)
        ):
            raise InputContractError(
                "ASSET_NORMALIZED_UNION_STRAIGHT_BOUNDARY_INVALID: "
                f"{record.asset_id}"
            )
        for label, value in (
            (
                "COMPACTNESS",
                record.normalized_semantic_union_compactness,
            ),
            (
                "FERET_OVER_MEAN_INTERIOR_THICKNESS",
                record.normalized_semantic_union_feret_over_mean_interior_thickness,
            ),
        ):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = float("nan")
            if (
                isinstance(value, bool)
                or not math.isfinite(numeric)
                or numeric <= 0.0
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_INVALID: {record.asset_id}"
                )
        primitive_ranges = (
            (
                "ROBUST_STRAIGHT_BOUNDARY_FRACTION",
                record.normalized_semantic_union_robust_straight_boundary_fraction,
                0.0,
                math.sqrt(2.0),
            ),
            (
                "ORIENTED_ASPECT_RATIO",
                record.normalized_semantic_union_oriented_aspect_ratio,
                1.0,
                float(record.normalized_size),
            ),
            (
                "SOLIDITY",
                record.normalized_semantic_union_solidity,
                0.0,
                1.0,
            ),
            (
                "CONVEXITY",
                record.normalized_semantic_union_convexity,
                0.0,
                1.0,
            ),
            (
                "MAXIMUM_CONVEXITY_DEFECT_DEPTH_OVER_FERET",
                record.normalized_semantic_union_maximum_convexity_defect_depth_over_feret,
                0.0,
                1.0,
            ),
        )
        for label, value, minimum, maximum in primitive_ranges:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = float("nan")
            if (
                isinstance(value, bool)
                or not math.isfinite(numeric)
                or not minimum <= numeric <= maximum
            ):
                raise InputContractError(
                    f"ASSET_NORMALIZED_UNION_{label}_INVALID: {record.asset_id}"
                )
        tx0, ty0, tx1, ty1 = record.transfer_crop_xyxy
        if not (
            0 <= tx0 < tx1 <= record.normalized_size
            and 0 <= ty0 < ty1 <= record.normalized_size
            and (tx1 - tx0) == (ty1 - ty0)
        ):
            raise InputContractError(
                f"ASSET_TRANSFER_CROP_INVALID: {record.asset_id}"
            )
        expected_zoom = record.normalized_size / float(tx1 - tx0)
        if not (
            math.isfinite(float(record.transfer_zoom_factor))
            and 1.0
            <= float(record.transfer_zoom_factor)
            <= float(
                config["assets"]["surface_transfer_geometry"]["maximum_zoom"]
            )
            and math.isclose(
                float(record.transfer_zoom_factor),
                expected_zoom,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise InputContractError(
                f"ASSET_TRANSFER_ZOOM_INVALID: {record.asset_id}"
            )
        if record.asset_kind == "surface_atlas":
            if (
                record.primary_factor not in {"F", "G", "D"}
                or not any(
                    factor in record.semantic_factors
                    for factor in ("F", "G", "D")
                )
            ):
                raise InputContractError(
                    f"ASSET_SURFACE_ATLAS_PRIMARY_INVALID: {record.asset_id}"
                )
            if (
                not record.surface_transfer_applied
                or record.transfer_geometry_policy_id
                != "whole_specimen_surface_atlas_v1"
                or record.transfer_crop_xyxy
                != (0, 0, record.normalized_size, record.normalized_size)
                or not math.isclose(
                    float(record.transfer_zoom_factor),
                    1.0,
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
            ):
                raise InputContractError(
                    f"ASSET_SURFACE_ATLAS_POLICY_INVALID: {record.asset_id}"
                )
        elif record.primary_factor == "C":
            if (
                record.surface_transfer_applied
                or record.transfer_geometry_policy_id
                != "identity_C_unmodified_v1"
                or record.transfer_crop_xyxy
                != (0, 0, record.normalized_size, record.normalized_size)
                or not math.isclose(
                    float(record.transfer_zoom_factor),
                    1.0,
                    rel_tol=0.0,
                    abs_tol=0.0,
                )
            ):
                raise InputContractError(
                    f"ASSET_C_TRANSFER_NOT_IDENTITY: {record.asset_id}"
                )
        elif (
            not record.surface_transfer_applied
            or record.transfer_geometry_policy_id
            != config["assets"]["surface_transfer_geometry"]["policy_id"]
        ):
            raise InputContractError(
                f"ASSET_SURFACE_TRANSFER_POLICY_INVALID: {record.asset_id}"
            )
        geometry_sha256 = str(record.transfer_geometry_sha256)
        if len(geometry_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in geometry_sha256
        ):
            raise InputContractError(
                f"ASSET_TRANSFER_GEOMETRY_SHA256_INVALID: {record.asset_id}"
            )
        if "D" in record.semantic_factors and "F" not in record.semantic_factors:
            raise InputContractError(
                f"ASSET_D_WITHOUT_STRUCTURAL_F: {record.asset_id}"
            )
        primary_only_semantics = (
            ("F", "D")
            if record.primary_factor == "D"
            else (record.primary_factor,)
        )
        if record.asset_kind not in {
            "factor_patch",
            "composite_patch",
            "surface_atlas",
        }:
            raise InputContractError(
                f"ASSET_KIND_INVALID: {record.asset_id}"
            )
        if record.asset_kind == "factor_patch" and (
            record.semantic_factors != primary_only_semantics
        ):
            raise InputContractError(
                f"ASSET_KIND_SEMANTIC_MISMATCH: {record.asset_id}"
            )
        if record.asset_kind == "factor_patch" and record.primary_factor == "D":
            if (
                record.semantic_pixel_counts["F"]
                != record.semantic_pixel_counts["D"]
            ):
                raise InputContractError(
                    f"ASSET_KIND_SEMANTIC_MISMATCH: {record.asset_id}"
                )
        if record.asset_kind == "composite_patch" and (
            record.semantic_factors == (record.primary_factor,)
        ):
            raise InputContractError(
                f"ASSET_KIND_SEMANTIC_MISMATCH: {record.asset_id}"
            )
        if (
            record.asset_kind == "composite_patch"
            and record.primary_factor == "D"
            and record.semantic_factors == primary_only_semantics
            and record.semantic_pixel_counts["F"]
            <= record.semantic_pixel_counts["D"]
        ):
            raise InputContractError(
                f"ASSET_KIND_SEMANTIC_MISMATCH: {record.asset_id}"
            )


def _validate_asset_manifest(
    asset_manifest: dict[str, Any],
    raw_manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Backward-compatible same-dataset validation helper.

    Cross-dataset generation calls the two independent validators instead.
    """
    _validate_raw_background_manifest(raw_manifest, config)
    _validate_donor_asset_manifest(asset_manifest, config)
    if asset_manifest.get("raw_dataset_fingerprint") != raw_manifest.get(
        "dataset_fingerprint"
    ):
        raise InputContractError(
            "factor asset bank belongs to a different Raw dataset"
        )
    if asset_manifest.get("source_annotation_manifest_sha256") != raw_manifest.get(
        "annotation_manifest_sha256"
    ):
        raise InputContractError(
            "factor asset bank uses a different annotation manifest"
        )


def _asset_bank_roots(
    value: str | Path | Sequence[str | Path],
) -> list[Path]:
    if isinstance(value, (str, Path)):
        roots = [Path(value).resolve()]
    else:
        roots = [Path(item).resolve() for item in value]
    if not roots:
        raise InputContractError("AT_LEAST_ONE_DONOR_BANK_REQUIRED")
    return roots


def _recipe_config_fingerprint(config: dict[str, Any]) -> str:
    """Hash semantic recipe controls while excluding execution-only tuning."""
    execution_only = {
        "device",
        "require_cuda",
        "batch_size",
        "asset_cache_items",
        "writer_workers",
        "output_image_format",
        "output_mask_polarity",
    }
    synthesis = {
        key: value
        for key, value in config["synthesis"].items()
        if key not in execution_only
    }
    return stable_digest(
        {
            "contract": "eafd.recipe_config.v6",
            "config_version": config["version"],
            "seed": config["seed"],
            "harmonization": config["harmonization"],
            "synthesis": synthesis,
            "observation": config["observation"],
            "scoring": config["scoring"],
        }
    )


def _composition_recipe_config_fingerprint(config: dict[str, Any]) -> str:
    """Hash controls that affect donor choice, geometry, masks, and observation.

    The local luminance auxiliary is intentionally excluded: toggling that
    post-score appearance-only policy must not shift the sampled C/F/G/D
    geometry for the corresponding synthetic index.
    """

    execution_only = {
        "device",
        "require_cuda",
        "batch_size",
        "asset_cache_items",
        "writer_workers",
        "output_image_format",
        "output_mask_polarity",
    }
    synthesis = {
        key: value
        for key, value in config["synthesis"].items()
        if key not in execution_only
    }
    # Retry exhaustion, deterministic late-retry pool traversal, and
    # post-score appearance clipping must not perturb the underlying random
    # candidate stream for a synthetic index. The residual-strength floor and
    # guided-proposal start are retained because they change placement
    # appearance or geometry once their respective retry phases are reached.
    synthesis = copy.deepcopy(synthesis)
    label_consistency = synthesis.pop("label_consistency")
    synthesis["composition_retry_controls"] = {
        "retry_min_residual_strength": label_consistency[
            "retry_min_residual_strength"
        ],
        "retry_recovery_policy_id": label_consistency[
            "retry_recovery"
        ]["policy_id"],
        "retry_recovery_start_attempt": label_consistency[
            "retry_recovery"
        ]["start_attempt"],
    }
    # The relation mode is selected once per synthetic index and therefore
    # belongs to the sampled composition namespace.  Geometric acceptance
    # thresholds remain part of the full recipe fingerprint without
    # needlessly perturbing the candidate stream.
    relation_policy = label_consistency[
        "decomposed_c_surface_relation"
    ]
    synthesis["decomposed_c_surface_relation_selector"] = {
        "policy_id": relation_policy["policy_id"],
        "proposal_policy_id": relation_policy["proposal_policy_id"],
        "mode_probabilities": copy.deepcopy(
            relation_policy["mode_probabilities"]
        ),
    }
    # This is a capacity limit only under round-robin scheduling; it does not
    # alter the background or candidate recipe for any overlapping index.
    synthesis.pop("samples_per_background", None)
    harmonization = {
        key: value
        for key, value in config["harmonization"].items()
        if key != "local_luminance_auxiliary"
    }
    return stable_digest(
        {
            "contract": "eafd.composition_recipe_config.v7",
            "config_version": config["version"],
            "seed": config["seed"],
            "harmonization": harmonization,
            "synthesis": synthesis,
            "observation": config["observation"],
            "scoring": config["scoring"],
        }
    )


def _load_donor_banks(
    value: str | Path | Sequence[str | Path],
    *,
    config: dict[str, Any],
) -> tuple[list[AssetRecord], dict[str, Path], list[dict[str, Any]], str]:
    loaded: list[tuple[str, Path, dict[str, Any], str]] = []
    seen_bank_fingerprints: set[str] = set()
    for root in _asset_bank_roots(value):
        manifest_path = root / "asset_manifest.json"
        if not manifest_path.is_file():
            raise InputContractError(f"DONOR_BANK_MANIFEST_MISSING: {root}")
        manifest = read_json(manifest_path)
        _validate_donor_asset_manifest(manifest, config)
        if not manifest["assets"]:
            raise InputContractError(f"DONOR_BANK_ASSETS_EMPTY: {root}")
        fingerprint = str(manifest["asset_bank_fingerprint"])
        if fingerprint in seen_bank_fingerprints:
            raise InputContractError(
                f"DUPLICATE_DONOR_BANK_FINGERPRINT: {fingerprint}"
            )
        seen_bank_fingerprints.add(fingerprint)
        loaded.append((fingerprint, root, manifest, sha256_file(manifest_path)))

    assets: list[AssetRecord] = []
    roots_by_id: dict[str, Path] = {}
    provenance: list[dict[str, Any]] = []
    seen_source_asset_ids: set[str] = set()
    for fingerprint, root, manifest, manifest_sha256 in sorted(loaded):
        for item in manifest["assets"]:
            source_record = AssetRecord.from_dict(item)
            if source_record.asset_id in seen_source_asset_ids:
                raise InputContractError(
                    f"CROSS_BANK_ASSET_ID_COLLISION: {source_record.asset_id}"
                )
            seen_source_asset_ids.add(source_record.asset_id)
            qualified_id = f"{fingerprint}:{source_record.asset_id}"
            bound = replace(
                source_record,
                asset_id=qualified_id,
                source_bank_id=fingerprint,
                source_asset_id=source_record.asset_id,
                source_dataset_fingerprint=manifest[
                    "raw_dataset_fingerprint"
                ],
            )
            assets.append(bound)
            roots_by_id[qualified_id] = root
        provenance.append(
            {
                "bank_fingerprint": fingerprint,
                "bank_schema_version": manifest["schema_version"],
                "asset_manifest_sha256": manifest_sha256,
                "donor_dataset_fingerprint": manifest[
                    "raw_dataset_fingerprint"
                ],
                "source_annotation_manifest_sha256": manifest[
                    "source_annotation_manifest_sha256"
                ],
                "asset_config_fingerprint": manifest[
                    "asset_config_fingerprint"
                ],
                "appearance_encoding": copy.deepcopy(
                    manifest["appearance_encoding"]
                ),
                "surface_atlas_geometry": manifest[
                    "surface_atlas_geometry"
                ],
                "asset_count": len(manifest["assets"]),
            }
        )
    donor_set_fingerprint = stable_digest(
        {
            "contract": "eafd.donor_bank_set.v2",
            "bank_fingerprints": [
                item["bank_fingerprint"] for item in provenance
            ],
        }
    )
    return assets, roots_by_id, provenance, donor_set_fingerprint


def prepare_raw_data(
    raw_root: str | Path,
    work_root: str | Path,
    *,
    config: dict[str, Any],
    annotation_manifest_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    work = Path(work_root)
    work.mkdir(parents=True, exist_ok=True)
    raw_manifest_path = work / "raw_manifest.json"
    raw_manifest = index_raw_folder(
        raw_root,
        config=config,
        manifest_path=raw_manifest_path,
        annotation_manifest_path=annotation_manifest_path,
    )
    asset_root = work / "asset_bank"
    asset_manifest = build_asset_bank(
        raw_manifest, output_root=asset_root, config=config
    )
    return raw_manifest, asset_manifest


def _evaluate_result(
    result: dict[str, Any],
    *,
    recipe: SampleRecipe,
    config: dict[str, Any],
) -> dict[str, Any]:
    # The compositor has already gated the background and every placement as
    # independent C contributors. The scorer still applies the final combined-C
    # geometry gate before retaining this maximum source score.
    gated_c_source_score = float(result["visible_source_factor_scores"][0])
    return score_synthetic_masks(
        result["combined_factor_masks"],
        result["surface_mask"],
        c_source_score=gated_c_source_score,
        c_geometry_policy=config["scoring"]["c_geometry"],
    )


def _expected_surface_atlas_roi_bucket(
    config: dict[str, Any], specimen_diameter: float
) -> int:
    """Mirror recipe atlas sizing through the shared deterministic resolver."""

    return resolve_surface_atlas_roi_size(
        config["synthesis"], specimen_diameter
    )


def _measure_retained_injected_surface_union_geometry(
    result: dict[str, Any],
    scoring: dict[str, Any],
    *,
    recipe: SampleRecipe,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate one whole-specimen surface atlas after final scoring.

    Specimen-scale F/G/D support is expected for the atlas representation and
    must not be rejected by the legacy local-patch compactness/Feret gate.
    Instead, this contract proves that exactly one surface atlas was mapped to
    the recipient specimen center in the smallest bucket that covers its bbox
    diameter, subject only to the output-size hard cap.
    Natural F/G/D component geometry remains measured for audit only.
    """

    policy = config["synthesis"]["label_consistency"][
        "retained_injected_surface_union_geometry"
    ]
    required_count = int(policy["required_surface_placement_count"])
    maximum_center_error = float(policy["maximum_center_error_pixels"])
    minimum_ratio = float(policy["minimum_roi_to_specimen_diameter_ratio"])
    maximum_ratio = float(policy["maximum_roi_to_specimen_diameter_ratio"])
    transform_policy = config["synthesis"]["placement_transform"]
    source_domain_erosion_pixels = int(
        transform_policy["surface_atlas_source_domain_erosion_pixels"]
    )
    source_domain_coverage_threshold = float(
        transform_policy["surface_atlas_source_domain_coverage_threshold"]
    )
    retained = np.asarray(scoring["retained_factor_masks"], dtype=bool)
    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    if retained.shape != injected.shape or retained.shape[0] != len(FACTORS):
        raise ValueError("retained and injected factor masks are incompatible")
    surface_union = np.any(retained[1:] & injected[1:], axis=0)
    metrics = binary_surface_shape_metrics(surface_union)
    specimen = np.asarray(result["surface_mask"], dtype=bool)
    specimen_pixel_count = int(np.count_nonzero(specimen))
    if specimen_pixel_count <= 0:
        raise ValueError("surface mask must contain specimen pixels")
    ys, xs = np.nonzero(specimen)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    specimen_center_x = (x_min + x_max) * 0.5
    specimen_center_y = (y_min + y_max) * 0.5
    specimen_diameter = max(x_max - x_min + 1, y_max - y_min + 1)
    height, width = specimen.shape
    surface_placements = [
        placement
        for placement in recipe.placements
        if placement.target_factor in {"F", "G", "D"}
    ]
    applicable = recipe.retention_target.surface_factor is not None
    failure_reasons: list[str] = []
    atlas_center_x: float | None = None
    atlas_center_y: float | None = None
    atlas_requested_center_x: float | None = None
    atlas_requested_center_y: float | None = None
    atlas_rotation_canvas_size: int | None = None
    center_error: float | None = None
    atlas_roi_size: int | None = None
    roi_to_specimen_ratio: float | None = None
    expected_roi_bucket: int | None = None
    atlas_semantic_factors: list[str] = []
    atlas_domain_coverage_by_placement: list[dict[str, Any]] = []
    atlas_uncovered_pixel_count: int | None = None
    atlas_uncovered_fraction: float | None = None
    if not applicable:
        if surface_placements:
            failure_reasons.append("unexpected_surface_placement")
    else:
        if len(surface_placements) != required_count:
            failure_reasons.append("surface_atlas_placement_count_mismatch")
        if any(
            placement.asset_kind != "surface_atlas"
            for placement in surface_placements
        ):
            failure_reasons.append("surface_placement_is_not_atlas")
        if metrics["surface_pixel_count"] <= 0:
            failure_reasons.append("surface_union_empty")
        if len(surface_placements) == 1:
            placement = surface_placements[0]
            atlas_roi_size = int(placement.roi_size)
            atlas_rotation_canvas_size = _lossless_rotation_canvas_size(
                atlas_roi_size,
                guard_pixels=int(transform_policy["canvas_guard_pixels"]),
            )
            _, atlas_center_x, atlas_requested_center_x = (
                _centered_canvas_axis_placement(
                    placement.center_x_fraction,
                    width,
                    atlas_rotation_canvas_size,
                )
            )
            _, atlas_center_y, atlas_requested_center_y = (
                _centered_canvas_axis_placement(
                    placement.center_y_fraction,
                    height,
                    atlas_rotation_canvas_size,
                )
            )
            center_error = math.hypot(
                atlas_center_x - specimen_center_x,
                atlas_center_y - specimen_center_y,
            )
            if center_error > maximum_center_error:
                failure_reasons.append("surface_atlas_center_mismatch")
            roi_to_specimen_ratio = atlas_roi_size / float(specimen_diameter)
            if not minimum_ratio <= roi_to_specimen_ratio <= maximum_ratio:
                failure_reasons.append("surface_atlas_scale_ratio_out_of_bounds")
            expected_roi_bucket = _expected_surface_atlas_roi_bucket(
                config, float(specimen_diameter)
            )
            if atlas_roi_size != expected_roi_bucket:
                failure_reasons.append("surface_atlas_roi_bucket_mismatch")
            atlas_semantic_factors = list(placement.semantic_factors)
            target_factor = str(recipe.retention_target.surface_factor)
            if target_factor not in placement.semantic_factors:
                failure_reasons.append("surface_atlas_target_factor_missing")
            expected_atlas_factors = surface_atlas_semantic_pattern(
                recipe.retention_target.profile,
                recipe.retention_target.required_factors,
            )
            if tuple(placement.semantic_factors) != expected_atlas_factors:
                failure_reasons.append(
                    "surface_atlas_semantic_pattern_mismatch"
                )
            local_c_placements = [
                candidate
                for candidate in recipe.placements
                if candidate.target_factor == "C"
                and candidate.asset_kind == "factor_patch"
            ]
            decomposed = (
                recipe.retention_target.profile == "C_WITH_SURFACE"
                and expected_atlas_factors
                != recipe.retention_target.required_factors
            )
            if decomposed:
                if len(local_c_placements) != 1:
                    failure_reasons.append(
                        "decomposed_c_surface_local_c_count_mismatch"
                    )
                elif local_c_placements[0].z_order <= placement.z_order:
                    failure_reasons.append(
                        "decomposed_c_surface_z_order_mismatch"
                    )
            elif local_c_placements:
                failure_reasons.append(
                    "coherent_surface_atlas_has_unexpected_local_c"
                )
        transformed_domains = result.get(
            "transformed_source_specimen_domains"
        )
        transformed_domain_present = result.get(
            "transformed_source_specimen_domain_present"
        )
        domains_valid = bool(
            isinstance(transformed_domains, np.ndarray)
            and transformed_domains.dtype == np.bool_
            and transformed_domains.ndim == 3
            and transformed_domains.shape[1:] == specimen.shape
            and isinstance(transformed_domain_present, np.ndarray)
            and transformed_domain_present.dtype == np.bool_
            and transformed_domain_present.ndim == 1
            and transformed_domain_present.shape[0]
            == transformed_domains.shape[0]
        )
        atlas_uncovered_counts: list[int] = []
        for slot, placement in enumerate(recipe.placements):
            if (
                placement.target_factor not in {"F", "G", "D"}
                or placement.asset_kind != "surface_atlas"
            ):
                # C-only/local patches do not carry a specimen-scale domain
                # and therefore never participate in this gate.
                continue
            coverage: dict[str, Any] = {
                "placement_slot": slot,
                "asset_id": placement.asset_id,
                "asset_kind": placement.asset_kind,
                "source_specimen_domain_erosion_pixels": (
                    source_domain_erosion_pixels
                ),
                "transformed_domain_coverage_threshold": (
                    source_domain_coverage_threshold
                ),
                "metadata_present": False,
                "transformed_source_domain_pixel_count": None,
                "transformed_source_domain_pixel_count_within_recipient_surface": None,
                "recipient_surface_pixel_count": specimen_pixel_count,
                "recipient_surface_uncovered_pixel_count": None,
                "recipient_surface_uncovered_fraction": None,
                "accepted": False,
            }
            if (
                domains_valid
                and slot < int(transformed_domains.shape[0])
                and bool(transformed_domain_present[slot])
            ):
                domain = np.asarray(
                    transformed_domains[slot], dtype=bool
                )
                uncovered = specimen & ~domain
                uncovered_count = int(np.count_nonzero(uncovered))
                uncovered_fraction = uncovered_count / float(
                    specimen_pixel_count
                )
                atlas_uncovered_counts.append(uncovered_count)
                coverage.update(
                    {
                        "metadata_present": True,
                        "transformed_source_domain_pixel_count": int(
                            np.count_nonzero(domain)
                        ),
                        "transformed_source_domain_pixel_count_within_recipient_surface": int(
                            np.count_nonzero(domain & specimen)
                        ),
                        "recipient_surface_uncovered_pixel_count": (
                            uncovered_count
                        ),
                        "recipient_surface_uncovered_fraction": (
                            uncovered_fraction
                        ),
                        "accepted": uncovered_count == 0,
                    }
                )
                if uncovered_count:
                    failure_reasons.append(
                        "surface_atlas_source_domain_does_not_cover_recipient"
                    )
            else:
                failure_reasons.append(
                    "surface_atlas_source_domain_metadata_missing"
                )
            atlas_domain_coverage_by_placement.append(coverage)
        if atlas_uncovered_counts:
            atlas_uncovered_pixel_count = max(atlas_uncovered_counts)
            atlas_uncovered_fraction = atlas_uncovered_pixel_count / float(
                specimen_pixel_count
            )
    failure_reasons = list(dict.fromkeys(failure_reasons))
    accepted = not failure_reasons
    return {
        "policy_id": policy["policy_id"],
        "reference": "retained_intersection_injected_F_union_G_union_D",
        "applicable": applicable,
        "required_surface_placement_count": required_count,
        "observed_surface_placement_count": len(surface_placements),
        "surface_placement_asset_kinds": [
            placement.asset_kind for placement in surface_placements
        ],
        "specimen_pixel_count": specimen_pixel_count,
        "specimen_bbox_xyxy": [x_min, y_min, x_max + 1, y_max + 1],
        "specimen_bbox_center_xy": [specimen_center_x, specimen_center_y],
        "specimen_bbox_diameter_pixels": specimen_diameter,
        "surface_atlas_center_xy": (
            [atlas_center_x, atlas_center_y]
            if atlas_center_x is not None and atlas_center_y is not None
            else None
        ),
        "surface_atlas_requested_center_xy": (
            [atlas_requested_center_x, atlas_requested_center_y]
            if atlas_requested_center_x is not None
            and atlas_requested_center_y is not None
            else None
        ),
        "surface_atlas_center_error_pixels": center_error,
        "surface_atlas_rotation_canvas_size": atlas_rotation_canvas_size,
        "surface_atlas_roi_size": atlas_roi_size,
        "expected_surface_atlas_roi_bucket": expected_roi_bucket,
        "surface_atlas_roi_to_specimen_diameter_ratio": (
            roi_to_specimen_ratio
        ),
        "surface_atlas_semantic_factors": atlas_semantic_factors,
        "surface_atlas_source_domain_coverage_by_placement": (
            atlas_domain_coverage_by_placement
        ),
        "surface_atlas_recipient_surface_uncovered_pixel_count": (
            atlas_uncovered_pixel_count
        ),
        "surface_atlas_recipient_surface_uncovered_fraction": (
            atlas_uncovered_fraction
        ),
        "configured_alignment_bounds": {
            "maximum_center_error_pixels": maximum_center_error,
            "minimum_roi_to_specimen_diameter_ratio": minimum_ratio,
            "maximum_roi_to_specimen_diameter_ratio": maximum_ratio,
        },
        **metrics,
        "failure_reasons": failure_reasons,
        "accepted": accepted,
    }


def _decomposed_c_surface_relation_is_applicable(
    recipe: SampleRecipe,
) -> bool:
    required_factors = recipe.retention_target.required_factors
    return bool(
        recipe.retention_target.profile == "C_WITH_SURFACE"
        and surface_atlas_semantic_pattern(
            recipe.retention_target.profile,
            required_factors,
        )
        != required_factors
    )


def _measure_retained_decomposed_c_surface_relation(
    result: dict[str, Any],
    scoring: dict[str, Any],
    *,
    recipe: SampleRecipe,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Measure C against actual retained F/G/D support after all transforms.

    Split CF/CFG recipes place a whole-specimen surface atlas and a local C
    patch independently.  The relation target is fixed per synthetic index,
    while this function evaluates the realized, clipped binary masks on every
    retry.  It deliberately does not use either placement center as a proxy
    for semantic support.
    """

    policy = config["synthesis"]["label_consistency"][
        "decomposed_c_surface_relation"
    ]
    applicable = _decomposed_c_surface_relation_is_applicable(recipe)
    mode = str(recipe.c_surface_spatial_relation_mode)
    coupled = mode in {"overlap", "adjacent"}
    failure_reasons: list[str] = []
    if not applicable:
        if mode != "not_applicable" or (
            recipe.c_surface_spatial_relation_policy_id != "not_applicable"
        ):
            failure_reasons.append(
                "decomposed_c_surface_relation_recipe_mismatch"
            )
        return {
            "policy_id": str(policy["policy_id"]),
            "reference": (
                "retained_injected_C_vs_retained_injected_F_union_G_union_D"
            ),
            "applicable": False,
            "mode": "not_applicable",
            "coupled": False,
            "specimen_equivalent_diameter_pixels": None,
            "c_pixel_count": 0,
            "surface_pixel_count": 0,
            "surface_specimen_fraction": None,
            "overlap_pixel_count": 0,
            "c_overlap_fraction": None,
            "minimum_gap_pixels": None,
            "minimum_gap_fraction": None,
            "near_distance_pixels": None,
            "c_near_surface_pixel_count": 0,
            "c_near_surface_fraction": None,
            "major_component_pixel_threshold": None,
            "major_component_count": 0,
            "major_component_maximum_minimum_gap_pixels": None,
            "major_component_maximum_minimum_gap_fraction": None,
            "major_component_gap_failure_count": 0,
            "overlap_cap_exempted_by_surface_fraction": False,
            "failure_reasons": failure_reasons,
            "accepted": not failure_reasons,
        }

    expected_modes = set(policy["mode_probabilities"])
    if mode not in expected_modes:
        failure_reasons.append("decomposed_c_surface_relation_mode_invalid")
    if recipe.c_surface_spatial_relation_policy_id != policy["policy_id"]:
        failure_reasons.append(
            "decomposed_c_surface_relation_policy_mismatch"
        )
    if recipe.c_surface_spatial_coupling_applied != coupled:
        failure_reasons.append(
            "decomposed_c_surface_relation_coupling_flag_mismatch"
        )

    retained = np.asarray(scoring["retained_factor_masks"], dtype=bool)
    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    specimen = np.asarray(result["surface_mask"], dtype=bool)
    if (
        retained.shape != injected.shape
        or retained.ndim != 3
        or retained.shape[0] != len(FACTORS)
        or specimen.shape != retained.shape[1:]
    ):
        raise ValueError(
            "retained, injected, and specimen masks are incompatible"
        )
    retained_injected = retained & injected
    c_mask = retained_injected[0]
    surface_mask = np.any(retained_injected[1:], axis=0)
    c_pixel_count = int(np.count_nonzero(c_mask))
    surface_pixel_count = int(np.count_nonzero(surface_mask))
    specimen_pixel_count = int(np.count_nonzero(specimen))
    if specimen_pixel_count <= 0:
        raise ValueError("surface mask must contain specimen pixels")
    equivalent_diameter = 2.0 * math.sqrt(specimen_pixel_count / math.pi)
    surface_specimen_fraction = surface_pixel_count / float(
        specimen_pixel_count
    )

    overlap_pixel_count = int(np.count_nonzero(c_mask & surface_mask))
    c_overlap_fraction: float | None = None
    minimum_gap_pixels: float | None = None
    minimum_gap_fraction: float | None = None
    near_distance_pixels = (
        float(policy["near_distance_fraction"]) * equivalent_diameter
    )
    c_near_surface_pixel_count = 0
    c_near_surface_fraction: float | None = None
    major_component_pixel_threshold: int | None = None
    major_component_count = 0
    major_component_maximum_gap_pixels: float | None = None
    major_component_maximum_gap_fraction: float | None = None
    major_component_gap_failure_count = 0
    overlap_cap_exempted = False

    if c_pixel_count <= 0:
        failure_reasons.append("decomposed_c_surface_relation_c_empty")
    if surface_pixel_count <= 0:
        failure_reasons.append("decomposed_c_surface_relation_surface_empty")
    if c_pixel_count > 0 and surface_pixel_count > 0:
        c_overlap_fraction = overlap_pixel_count / float(c_pixel_count)
        distance_to_surface = cv2.distanceTransform(
            np.logical_not(surface_mask).astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
        )
        c_distances = distance_to_surface[c_mask]
        minimum_gap_pixels = float(c_distances.min())
        minimum_gap_fraction = minimum_gap_pixels / equivalent_diameter
        c_near_surface_pixel_count = int(
            np.count_nonzero(c_distances <= near_distance_pixels)
        )
        c_near_surface_fraction = c_near_surface_pixel_count / float(
            c_pixel_count
        )

        component_policy = policy["major_component"]
        output_reference = min(int(value) for value in specimen.shape)
        scaled_component_floor = int(
            math.ceil(
                int(component_policy["minimum_pixels_at_1024"])
                * (output_reference / 1024.0) ** 2
            )
        )
        major_component_pixel_threshold = max(
            int(component_policy["minimum_pixels_floor"]),
            scaled_component_floor,
            int(
                math.ceil(
                    float(component_policy["minimum_fraction_of_c"])
                    * c_pixel_count
                )
            ),
        )
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            c_mask.astype(np.uint8),
            connectivity=8,
        )
        maximum_major_gap = (
            float(component_policy["maximum_gap_fraction"])
            * equivalent_diameter
        )
        major_component_gaps: list[float] = []
        for component_index in range(1, int(component_count)):
            component_pixels = int(
                stats[component_index, cv2.CC_STAT_AREA]
            )
            if component_pixels < major_component_pixel_threshold:
                continue
            component_gap = float(
                distance_to_surface[labels == component_index].min()
            )
            major_component_gaps.append(component_gap)
            if component_gap > maximum_major_gap:
                major_component_gap_failure_count += 1
        major_component_count = len(major_component_gaps)
        if major_component_gaps:
            major_component_maximum_gap_pixels = max(major_component_gaps)
            major_component_maximum_gap_fraction = (
                major_component_maximum_gap_pixels / equivalent_diameter
            )
        if coupled and major_component_gap_failure_count:
            failure_reasons.append(
                "decomposed_c_surface_major_component_gap_exceeds_maximum"
            )

        if mode == "overlap":
            overlap_policy = policy["overlap"]
            if c_overlap_fraction < float(
                overlap_policy["minimum_c_overlap_fraction"]
            ):
                failure_reasons.append(
                    "decomposed_c_surface_overlap_below_minimum"
                )
            overlap_cap_exempted = surface_specimen_fraction >= float(
                overlap_policy[
                    "maximum_overlap_exemption_surface_fraction"
                ]
            )
            if (
                not overlap_cap_exempted
                and c_overlap_fraction
                > float(overlap_policy["maximum_c_overlap_fraction"])
            ):
                failure_reasons.append(
                    "decomposed_c_surface_overlap_above_maximum"
                )
            if c_near_surface_fraction < float(
                overlap_policy["minimum_c_near_surface_fraction"]
            ):
                failure_reasons.append(
                    "decomposed_c_surface_near_fraction_below_minimum"
                )
        elif mode == "adjacent":
            adjacent_policy = policy["adjacent"]
            if c_overlap_fraction > float(
                adjacent_policy["maximum_c_overlap_fraction"]
            ):
                failure_reasons.append(
                    "decomposed_c_surface_adjacent_overlap_above_maximum"
                )
            if minimum_gap_fraction > float(
                adjacent_policy["maximum_minimum_gap_fraction"]
            ):
                failure_reasons.append(
                    "decomposed_c_surface_adjacent_gap_exceeds_maximum"
                )
            if c_near_surface_fraction < float(
                adjacent_policy["minimum_c_near_surface_fraction"]
            ):
                failure_reasons.append(
                    "decomposed_c_surface_near_fraction_below_minimum"
                )

    failure_reasons = list(dict.fromkeys(failure_reasons))
    return {
        "policy_id": str(policy["policy_id"]),
        "reference": (
            "retained_injected_C_vs_retained_injected_F_union_G_union_D"
        ),
        "applicable": True,
        "mode": mode,
        "coupled": coupled,
        "specimen_equivalent_diameter_pixels": equivalent_diameter,
        "c_pixel_count": c_pixel_count,
        "surface_pixel_count": surface_pixel_count,
        "surface_specimen_fraction": surface_specimen_fraction,
        "overlap_pixel_count": overlap_pixel_count,
        "c_overlap_fraction": c_overlap_fraction,
        "minimum_gap_pixels": minimum_gap_pixels,
        "minimum_gap_fraction": minimum_gap_fraction,
        "near_distance_pixels": near_distance_pixels,
        "c_near_surface_pixel_count": c_near_surface_pixel_count,
        "c_near_surface_fraction": c_near_surface_fraction,
        "major_component_pixel_threshold": major_component_pixel_threshold,
        "major_component_count": major_component_count,
        "major_component_maximum_minimum_gap_pixels": (
            major_component_maximum_gap_pixels
        ),
        "major_component_maximum_minimum_gap_fraction": (
            major_component_maximum_gap_fraction
        ),
        "major_component_gap_failure_count": (
            major_component_gap_failure_count
        ),
        "overlap_cap_exempted_by_surface_fraction": (
            overlap_cap_exempted
        ),
        "failure_reasons": failure_reasons,
        "accepted": not failure_reasons,
    }


def _compose_batch(
    recipes: list[SampleRecipe],
    *,
    backgrounds: BackgroundStore,
    compositor: BatchCompositor,
) -> dict[str, Any]:
    background_batch = backgrounds.batch(
        [recipe.background_sample_id for recipe in recipes]
    )
    composite = compositor.compose(background_batch, recipes)
    outputs = composite.cpu_numpy()
    scoring_results = tuple(
        _evaluate_result(
            {key: value[index] for key, value in outputs.items()},
            recipe=recipe,
            config=compositor.config,
        )
        for index, recipe in enumerate(recipes)
    )
    surface_union_geometry = tuple(
        _measure_retained_injected_surface_union_geometry(
            {key: value[index] for key, value in outputs.items()},
            scoring_results[index],
            recipe=recipe,
            config=compositor.config,
        )
        for index, recipe in enumerate(recipes)
    )
    c_surface_relations = tuple(
        _measure_retained_decomposed_c_surface_relation(
            {key: value[index] for key, value in outputs.items()},
            scoring_results[index],
            recipe=recipe,
            config=compositor.config,
        )
        for index, recipe in enumerate(recipes)
    )
    preobservation_appearance_support = (
        compositor.measure_preobservation_appearance_support(
            composite,
            scoring_results,
        )
    )
    rgb, luminance_metadata = compositor.finalize(
        composite, scoring_results
    )
    outputs["rgb"] = rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    outputs["scoring"] = scoring_results
    outputs["preobservation_appearance_support"] = (
        preobservation_appearance_support
    )
    outputs["retained_injected_surface_union_geometry"] = (
        surface_union_geometry
    )
    outputs["retained_decomposed_c_surface_relation"] = (
        c_surface_relations
    )
    outputs["local_luminance_auxiliary"] = luminance_metadata
    return outputs


def _result_at(outputs: dict[str, Any], position: int) -> dict[str, Any]:
    """Detach one ordered result from a composed batch."""

    return {key: value[position] for key, value in outputs.items()}


def _retained_injected_pixel_count(result: dict[str, Any]) -> int:
    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    retained = np.asarray(
        result["scoring"]["retained_factor_masks"], dtype=bool
    )
    return int(np.count_nonzero(np.any(injected & retained, axis=0)))


def _retained_injected_factor_pixel_counts(
    result: dict[str, Any],
) -> dict[str, int]:
    """Count only injected pixels that survive in each retained factor plane."""

    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    retained = np.asarray(
        result["scoring"]["retained_factor_masks"], dtype=bool
    )
    return {
        factor: int(np.count_nonzero(injected[index] & retained[index]))
        for index, factor in enumerate(FACTORS)
    }


def _linear_percentile(values: Sequence[float], fraction: float) -> float | None:
    """Return a deterministic linearly interpolated percentile."""

    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(fraction)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _surface_magnification_summary(
    values: Sequence[float],
    *,
    configured_cap: float,
) -> dict[str, int | float | None]:
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "min": ordered[0] if ordered else None,
        "mean": math.fsum(ordered) / len(ordered) if ordered else None,
        "p50": _linear_percentile(ordered, 0.50),
        "p95": _linear_percentile(ordered, 0.95),
        "max": ordered[-1] if ordered else None,
        "configured_cap": float(configured_cap),
        "cap_exceeded_count": sum(
            value > float(configured_cap) for value in ordered
        ),
    }


def _distribution_summary(
    values: Sequence[float],
) -> dict[str, int | float | None]:
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "min": ordered[0] if ordered else None,
        "p05": _linear_percentile(ordered, 0.05),
        "p50": _linear_percentile(ordered, 0.50),
        "p95": _linear_percentile(ordered, 0.95),
        "max": ordered[-1] if ordered else None,
    }


def _inject_result_acceptance(
    recipe: SampleRecipe, result: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    """Evaluate retention, appearance integrity, and final surface geometry."""

    scoring = result["scoring"]
    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    retained_counts = _retained_injected_factor_pixel_counts(result)
    target = recipe.retention_target
    missing = [
        factor
        for factor in target.required_factors
        if retained_counts[factor] <= 0
    ]
    forbidden = [
        factor
        for factor in target.forbidden_factors
        if retained_counts[factor] > 0
    ]
    invalid_target = target.profile == "NO_INJECTION"
    appearance_support = result.get("preobservation_appearance_support")
    appearance_support_valid = bool(
        isinstance(appearance_support, dict)
        and appearance_support.get("accepted") is True
    )
    appearance_failure_reasons = (
        list(appearance_support.get("failure_reasons", ()))
        if isinstance(appearance_support, dict)
        else ["appearance_support_metadata_missing"]
    )
    local_luminance_metadata = result.get("local_luminance_auxiliary")
    retained_clip = (
        local_luminance_metadata.get("retained_eafd_appearance_clip")
        if isinstance(local_luminance_metadata, dict)
        else None
    )
    recipient_feather = (
        retained_clip.get("recipient_surface_boundary_feather")
        if isinstance(retained_clip, dict)
        else None
    )
    postseal_appearance_valid = bool(
        isinstance(recipient_feather, dict)
        and recipient_feather.get("accepted") is True
    )
    postseal_failure_reasons = (
        list(recipient_feather.get("failure_reasons", ()))
        if isinstance(recipient_feather, dict)
        else ["postseal_appearance_support_metadata_missing"]
    )
    appearance_failure_reasons.extend(postseal_failure_reasons)
    surface_geometry = result.get(
        "retained_injected_surface_union_geometry"
    )
    surface_geometry_valid = bool(
        isinstance(surface_geometry, dict)
        and surface_geometry.get("accepted") is True
    )
    surface_geometry_failure_reasons = (
        list(surface_geometry.get("failure_reasons", ()))
        if isinstance(surface_geometry, dict)
        else ["surface_union_geometry_metadata_missing"]
    )
    c_surface_relation = result.get(
        "retained_decomposed_c_surface_relation"
    )
    c_surface_relation_applicable = (
        _decomposed_c_surface_relation_is_applicable(recipe)
    )
    c_surface_relation_metadata_valid = bool(
        isinstance(c_surface_relation, dict)
        and bool(c_surface_relation.get("applicable"))
        == c_surface_relation_applicable
        and c_surface_relation.get("mode")
        == recipe.c_surface_spatial_relation_mode
        and (
            not c_surface_relation_applicable
            or c_surface_relation.get("policy_id")
            == recipe.c_surface_spatial_relation_policy_id
        )
    )
    c_surface_relation_valid = bool(
        c_surface_relation_metadata_valid
        and c_surface_relation.get("accepted") is True
    )
    c_surface_relation_failure_reasons = (
        list(c_surface_relation.get("failure_reasons", ()))
        if isinstance(c_surface_relation, dict)
        else ["decomposed_c_surface_relation_metadata_missing"]
    )
    if (
        isinstance(c_surface_relation, dict)
        and not c_surface_relation_metadata_valid
    ):
        c_surface_relation_failure_reasons.append(
            "decomposed_c_surface_relation_metadata_mismatch"
        )
    c_surface_relation_failure_reasons = list(
        dict.fromkeys(c_surface_relation_failure_reasons)
    )
    expected_native_c_slots = {
        slot
        for slot, placement in enumerate(recipe.placements)
        if placement.asset_kind == "surface_atlas"
        and "C" in placement.semantic_factors
    }
    native_c_geometry_support = result.get(
        "native_c_geometry_support_by_placement"
    )
    native_c_geometry_support_failure_reasons: list[str] = []
    native_c_geometry_support_valid = True
    if expected_native_c_slots:
        if not isinstance(native_c_geometry_support, (list, tuple)) or len(
            native_c_geometry_support
        ) != len(recipe.placements):
            native_c_geometry_support_valid = False
            native_c_geometry_support_failure_reasons.append(
                "native_c_geometry_support_metadata_missing"
            )
        else:
            expected_policy_id = str(
                SURFACE_ATLAS_MANIFEST_POLICY["c_geometry"]["policy_id"]
            )
            for slot, placement in enumerate(recipe.placements):
                diagnostic = native_c_geometry_support[slot]
                if not isinstance(diagnostic, dict):
                    native_c_geometry_support_valid = False
                    native_c_geometry_support_failure_reasons.append(
                        "native_c_geometry_support_metadata_missing"
                    )
                    continue
                placement_identity_matches = bool(
                    diagnostic.get("z_order") == int(placement.z_order)
                    and diagnostic.get("asset_id") == placement.asset_id
                )
                if not placement_identity_matches:
                    native_c_geometry_support_valid = False
                    native_c_geometry_support_failure_reasons.append(
                        "native_c_geometry_support_mismatch"
                    )
                if slot in expected_native_c_slots:
                    resulting_pixel_count = diagnostic.get(
                        "resulting_pixel_count"
                    )
                    candidate_valid = bool(
                        diagnostic.get("policy_id") == expected_policy_id
                        and diagnostic.get("applicable") is True
                        and diagnostic.get("source_nonempty") is True
                        and diagnostic.get("accepted") is True
                        and diagnostic.get("cleared_for_retry") is False
                        and isinstance(
                            resulting_pixel_count, (int, np.integer)
                        )
                        and not isinstance(resulting_pixel_count, bool)
                        and int(resulting_pixel_count) > 0
                        and not diagnostic.get("failure_reasons")
                    )
                    if not candidate_valid:
                        native_c_geometry_support_valid = False
                        native_c_geometry_support_failure_reasons.extend(
                            str(reason)
                            for reason in diagnostic.get(
                                "failure_reasons", ()
                            )
                        )
                        native_c_geometry_support_failure_reasons.append(
                            "native_c_geometry_support_mismatch"
                        )
                elif diagnostic.get("applicable") is not False:
                    native_c_geometry_support_valid = False
                    native_c_geometry_support_failure_reasons.append(
                        "native_c_geometry_support_mismatch"
                    )
    native_c_geometry_support_failure_reasons = list(
        dict.fromkeys(native_c_geometry_support_failure_reasons)
    )
    base_label_valid = bool(
        recipe.placements
        and injected.any()
        and scoring["eafd_level"] is not None
        and np.asarray(scoring["eafd_mask"], dtype=bool).any()
    )
    accepted = bool(
        base_label_valid
        and not invalid_target
        and not missing
        and not forbidden
        and appearance_support_valid
        and postseal_appearance_valid
        and surface_geometry_valid
        and c_surface_relation_valid
        and native_c_geometry_support_valid
    )
    return accepted, {
        "retention_target_satisfied": accepted,
        "retained_injected_factor_pixel_counts": retained_counts,
        "retained_injected_factors": [
            factor for factor in FACTORS if retained_counts[factor] > 0
        ],
        "missing_required_factors": missing,
        "present_forbidden_factors": forbidden,
        "base_label_valid": base_label_valid,
        "invalid_target_for_inject": invalid_target,
        "preobservation_appearance_support_valid": (
            appearance_support_valid
        ),
        "appearance_failure_reasons": appearance_failure_reasons,
        "preobservation_appearance_support": appearance_support,
        "postseal_appearance_support_valid": postseal_appearance_valid,
        "recipient_surface_boundary_feather": recipient_feather,
        "retained_injected_surface_union_geometry_valid": (
            surface_geometry_valid
        ),
        "surface_geometry_failure_reasons": (
            surface_geometry_failure_reasons
        ),
        "retained_injected_surface_union_geometry": surface_geometry,
        "retained_decomposed_c_surface_relation_valid": (
            c_surface_relation_valid
        ),
        "c_surface_relation_failure_reasons": (
            c_surface_relation_failure_reasons
        ),
        "retained_decomposed_c_surface_relation": c_surface_relation,
        "native_c_geometry_support_valid": (
            native_c_geometry_support_valid
        ),
        "native_c_geometry_support_failure_reasons": (
            native_c_geometry_support_failure_reasons
        ),
        "native_c_geometry_support": native_c_geometry_support,
    }


def _inject_result_is_accepted(
    recipe: SampleRecipe, result: dict[str, Any]
) -> bool:
    """Require every fixed target factor to survive four-factor scoring."""

    accepted, _ = _inject_result_acceptance(recipe, result)
    return accepted


def _surface_atlas_retry_recovery_applied(
    recipe: SampleRecipe,
    *,
    recovery_start_attempt: int,
) -> bool:
    return bool(
        recipe.synthesis_mode == "inject"
        and int(recipe.attempt) >= recovery_start_attempt
        and any(
            placement.asset_kind == "surface_atlas"
            for placement in recipe.placements
        )
    )


_ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_CANDIDATE_CHECKS = 256
_ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_FULL_RECOMPOSITIONS = 8
_ADJACENT_BOUNDARY_PROPOSAL_PREFERRED_CORE_FRACTION = 0.995
_ADJACENT_BOUNDARY_PROPOSAL_MINIMUM_SEPARATION_DIAMETER_FRACTION = 0.02


def _passes_all_non_relation_inject_gates(
    acceptance: dict[str, Any],
) -> bool:
    """Return whether only the decomposed C-surface relation may be invalid."""

    return bool(
        acceptance.get("base_label_valid") is True
        and acceptance.get("invalid_target_for_inject") is False
        and not acceptance.get("missing_required_factors")
        and not acceptance.get("present_forbidden_factors")
        and acceptance.get("preobservation_appearance_support_valid") is True
        and acceptance.get("postseal_appearance_support_valid") is True
        and acceptance.get(
            "retained_injected_surface_union_geometry_valid"
        )
        is True
        and acceptance.get("native_c_geometry_support_valid") is True
    )


def _propose_actual_surface_boundary_c_translations(
    recipe: SampleRecipe,
    result: dict[str, Any],
    *,
    config: dict[str, Any],
) -> tuple[tuple[tuple[SampleRecipe, dict[str, Any]], ...], dict[str, Any]]:
    """Propose bounded retained-C translations against the actual surface.

    This is a proposal optimization, not an acceptance shortcut.  It uses the
    exact transformed-and-clipped masks from an otherwise quality-valid
    candidate, holds the donor assets/rotation/strength fixed, and changes only
    the local C center.  The caller must sequentially compose and validate each
    returned recipe again with the ordinary fail-closed quality gates.
    """

    policy = config["synthesis"]["label_consistency"][
        "decomposed_c_surface_relation"
    ]
    policy_id = str(policy["proposal_policy_id"])
    mode = recipe.c_surface_spatial_relation_mode
    diagnostic: dict[str, Any] = {
        "policy_id": policy_id,
        "relation_mode": mode,
        "reference": (
            "actual_retained_injected_C_vs_actual_retained_injected_"
            "F_union_G_union_D"
        ),
        "applied": False,
        "candidate_pool_count": 0,
        "candidate_checks": 0,
        "maximum_candidate_checks": (
            _ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_CANDIDATE_CHECKS
        ),
        "maximum_full_recompositions": (
            _ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_FULL_RECOMPOSITIONS
        ),
        "proposal_count": 0,
        "proposals": [],
        "minimum_proposal_separation_fraction_of_specimen_diameter": (
            _ADJACENT_BOUNDARY_PROPOSAL_MINIMUM_SEPARATION_DIAMETER_FRACTION
        ),
        "spatial_separation_rejection_count": 0,
    }
    relation = result.get("retained_decomposed_c_surface_relation")
    if (
        not _decomposed_c_surface_relation_is_applicable(recipe)
        or mode not in {"adjacent", "overlap"}
        or not isinstance(relation, dict)
        or relation.get("applicable") is not True
        or relation.get("mode") != mode
        or relation.get("policy_id")
        != recipe.c_surface_spatial_relation_policy_id
        or relation.get("accepted") is True
    ):
        diagnostic["not_applied_reason"] = "candidate_not_coupled_relation_failure"
        return (), diagnostic

    c_slots = [
        slot
        for slot, placement in enumerate(recipe.placements)
        if placement.asset_kind == "factor_patch"
        and placement.target_factor == "C"
        and tuple(placement.semantic_factors) == ("C",)
    ]
    if len(c_slots) != 1:
        diagnostic["not_applied_reason"] = "local_c_placement_contract_mismatch"
        return (), diagnostic
    c_slot = c_slots[0]
    c_placement = recipe.placements[c_slot]

    injected = np.asarray(result["injected_factor_visible"], dtype=bool)
    retained = np.asarray(
        result["scoring"]["retained_factor_masks"], dtype=bool
    )
    specimen = np.asarray(result["surface_mask"], dtype=bool)
    if (
        injected.shape != retained.shape
        or injected.ndim != 3
        or injected.shape[0] != len(FACTORS)
        or specimen.shape != injected.shape[1:]
    ):
        raise ValueError(
            "retained, injected, and specimen masks are incompatible"
        )
    retained_injected = retained & injected
    c_mask = retained_injected[FACTORS.index("C")]
    surface_mask = np.any(retained_injected[1:], axis=0)
    if not c_mask.any() or not surface_mask.any() or not specimen.any():
        diagnostic["not_applied_reason"] = "retained_relation_mask_empty"
        return (), diagnostic

    c_ys, c_xs = np.nonzero(c_mask)
    crop_y0, crop_y1 = int(c_ys.min()), int(c_ys.max()) + 1
    crop_x0, crop_x1 = int(c_xs.min()), int(c_xs.max()) + 1
    c_template = c_mask[crop_y0:crop_y1, crop_x0:crop_x1]
    height, width = specimen.shape
    template_height, template_width = c_template.shape
    if template_height > height or template_width > width:
        diagnostic["not_applied_reason"] = "retained_c_template_exceeds_output"
        return (), diagnostic

    template_float = c_template.astype(np.float32)
    c_pixel_count = int(np.count_nonzero(c_template))
    if c_pixel_count <= 0:  # pragma: no cover - guarded above
        diagnostic["not_applied_reason"] = "retained_c_template_empty"
        return (), diagnostic

    specimen_pixel_count = int(np.count_nonzero(specimen))
    equivalent_diameter = 2.0 * math.sqrt(specimen_pixel_count / math.pi)
    minimum_proposal_separation_pixels = max(
        4,
        int(
            math.ceil(
                equivalent_diameter
                * _ADJACENT_BOUNDARY_PROPOSAL_MINIMUM_SEPARATION_DIAMETER_FRACTION
            )
        ),
    )
    diagnostic["minimum_proposal_separation_pixels"] = (
        minimum_proposal_separation_pixels
    )
    distance_to_surface = cv2.distanceTransform(
        np.logical_not(surface_mask).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    near_distance_pixels = (
        float(policy["near_distance_fraction"]) * equivalent_diameter
    )
    near_surface = distance_to_surface <= near_distance_pixels
    feather_policy = config["synthesis"]["label_consistency"][
        "recipient_surface_appearance_feather"
    ]
    feather_width_pixels = max(
        1.0,
        min(height, width)
        * float(
            feather_policy["width_fraction_of_min_output_dimension"]
        ),
    )
    recipient_visibility_core = _recipient_surface_inner_feather(
        specimen,
        width_pixels=feather_width_pixels,
    ) == 1.0

    def matched_counts(mask: np.ndarray) -> np.ndarray:
        matched = cv2.matchTemplate(
            mask.astype(np.float32),
            template_float,
            cv2.TM_CCORR,
        )
        return np.rint(matched).astype(np.int64)

    specimen_counts = matched_counts(specimen)
    overlap_counts = matched_counts(surface_mask)
    near_counts = matched_counts(near_surface & specimen)
    visibility_core_counts = matched_counts(recipient_visibility_core)
    mode_policy = policy[mode]
    maximum_overlap = float(
        mode_policy["maximum_c_overlap_fraction"]
    )
    minimum_overlap = 0.0
    if mode == "overlap":
        minimum_overlap = float(mode_policy["minimum_c_overlap_fraction"])
        if np.count_nonzero(surface_mask) / specimen_pixel_count >= float(
            mode_policy["maximum_overlap_exemption_surface_fraction"]
        ):
            maximum_overlap = 1.0
    minimum_near = float(
        mode_policy["minimum_c_near_surface_fraction"]
    )
    valid = (
        (specimen_counts == c_pixel_count)
        & (overlap_counts >= math.ceil(minimum_overlap * c_pixel_count))
        & (overlap_counts <= math.floor(maximum_overlap * c_pixel_count))
        & (near_counts >= math.ceil(minimum_near * c_pixel_count))
    )
    candidate_ys, candidate_xs = np.nonzero(valid)
    diagnostic["candidate_pool_count"] = int(candidate_xs.size)
    diagnostic["retained_c_template_pixel_count"] = c_pixel_count
    diagnostic["preferred_recipient_visibility_core_fraction"] = (
        _ADJACENT_BOUNDARY_PROPOSAL_PREFERRED_CORE_FRACTION
    )
    if candidate_xs.size == 0:
        diagnostic["not_applied_reason"] = "no_boundary_translation_candidate"
        return (), diagnostic

    # Check the closest candidates first.  The original center is already a
    # deterministic random draw, so minimum translation preserves both its
    # spatial diversity and its already-validated local appearance.
    squared_shift = (
        (candidate_xs.astype(np.int64) - crop_x0) ** 2
        + (candidate_ys.astype(np.int64) - crop_y0) ** 2
    )
    candidate_core_counts = visibility_core_counts[
        candidate_ys, candidate_xs
    ]
    preferred_core = candidate_core_counts >= math.ceil(
        _ADJACENT_BOUNDARY_PROPOSAL_PREFERRED_CORE_FRACTION
        * c_pixel_count
    )
    candidate_order = np.lexsort(
        (
            candidate_xs,
            candidate_ys,
            -candidate_core_counts,
            squared_shift,
            np.logical_not(preferred_core),
        )
    )
    template_ys, template_xs = np.nonzero(c_template)
    component_count, component_labels, component_stats, _ = (
        cv2.connectedComponentsWithStats(
            c_template.astype(np.uint8), connectivity=8
        )
    )
    component_policy = policy["major_component"]
    output_reference = min(height, width)
    major_component_pixel_threshold = max(
        int(component_policy["minimum_pixels_floor"]),
        int(
            math.ceil(
                int(component_policy["minimum_pixels_at_1024"])
                * (output_reference / 1024.0) ** 2
            )
        ),
        int(
            math.ceil(
                float(component_policy["minimum_fraction_of_c"])
                * c_pixel_count
            )
        ),
    )
    major_component_ids = tuple(
        component_index
        for component_index in range(1, int(component_count))
        if int(component_stats[component_index, cv2.CC_STAT_AREA])
        >= major_component_pixel_threshold
    )
    template_component_ids = component_labels[template_ys, template_xs]
    maximum_minimum_gap = (
        float(mode_policy["maximum_minimum_gap_fraction"]) * equivalent_diameter
        if mode == "adjacent" else math.inf
    )
    maximum_major_gap = float(
        component_policy["maximum_gap_fraction"]
    ) * equivalent_diameter

    proposals: list[tuple[SampleRecipe, dict[str, Any]]] = []
    proposal_positions: list[tuple[int, int]] = []
    for geometric_order_rank, order_index in enumerate(
        candidate_order[
            :_ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_CANDIDATE_CHECKS
        ],
        start=1,
    ):
        candidate_y0 = int(candidate_ys[order_index])
        candidate_x0 = int(candidate_xs[order_index])
        shift_x = candidate_x0 - crop_x0
        shift_y = candidate_y0 - crop_y0
        if shift_x == 0 and shift_y == 0:
            continue
        diagnostic["candidate_checks"] = int(
            diagnostic["candidate_checks"]
        ) + 1
        translated_ys = template_ys + candidate_y0
        translated_xs = template_xs + candidate_x0
        translated_distances = distance_to_surface[
            translated_ys, translated_xs
        ]
        if float(translated_distances.min()) > maximum_minimum_gap:
            continue
        if any(
            float(
                translated_distances[
                    template_component_ids == component_index
                ].min()
            )
            > maximum_major_gap
            for component_index in major_component_ids
        ):
            continue

        # Convert the requested translation through the compositor's exact
        # padded-canvas placement rule.  Adding a fraction directly can move
        # an even canvas by one pixel less or more at a half-integer rounding
        # boundary, which is enough to violate the deliberately tight
        # adjacent-overlap cap after the proposal prefilter passed.
        canvas_size = _lossless_rotation_canvas_size(c_placement.roi_size)
        _, realized_center_x, _ = _centered_canvas_axis_placement(
            c_placement.center_x_fraction,
            width,
            canvas_size,
        )
        _, realized_center_y, _ = _centered_canvas_axis_placement(
            c_placement.center_y_fraction,
            height,
            canvas_size,
        )
        new_center_x = (realized_center_x + shift_x) / float(
            max(width - 1, 1)
        )
        new_center_y = (realized_center_y + shift_y) / float(
            max(height - 1, 1)
        )
        if not (0.0 <= new_center_x <= 1.0 and 0.0 <= new_center_y <= 1.0):
            continue
        center_pixel_x = int(round(new_center_x * max(width - 1, 1)))
        center_pixel_y = int(round(new_center_y * max(height - 1, 1)))
        if not specimen[center_pixel_y, center_pixel_x]:
            continue
        minimum_distance_to_prior_proposal = min(
            (
                math.hypot(
                    candidate_x0 - prior_x,
                    candidate_y0 - prior_y,
                )
                for prior_x, prior_y in proposal_positions
            ),
            default=None,
        )
        if (
            minimum_distance_to_prior_proposal is not None
            and minimum_distance_to_prior_proposal
            < minimum_proposal_separation_pixels
        ):
            diagnostic["spatial_separation_rejection_count"] = int(
                diagnostic["spatial_separation_rejection_count"]
            ) + 1
            continue

        translated_overlap = int(
            np.count_nonzero(surface_mask[translated_ys, translated_xs])
        )
        translated_near = int(
            np.count_nonzero(
                translated_distances <= near_distance_pixels
            )
        )
        replacement = replace(
            c_placement,
            center_x_fraction=new_center_x,
            center_y_fraction=new_center_y,
        )
        placements = list(recipe.placements)
        placements[c_slot] = replacement
        proposal_diagnostic = {
            "policy_id": policy_id,
            "relation_mode": mode,
            "reference": diagnostic["reference"],
            "applied": True,
            "proposal_rank": len(proposals) + 1,
            "geometric_candidate_order_rank": geometric_order_rank,
            "geometric_candidate_check_rank": int(
                diagnostic["candidate_checks"]
            ),
            "minimum_proposal_separation_pixels": (
                minimum_proposal_separation_pixels
            ),
            "minimum_distance_to_prior_proposal_pixels": (
                minimum_distance_to_prior_proposal
            ),
            "source_center_fraction_xy": [
                float(c_placement.center_x_fraction),
                float(c_placement.center_y_fraction),
            ],
            "proposed_center_fraction_xy": [
                new_center_x,
                new_center_y,
            ],
            "translation_pixels_xy": [shift_x, shift_y],
            "predicted_actual_mask_relation": {
                "c_overlap_fraction": (
                    translated_overlap / float(c_pixel_count)
                ),
                "minimum_gap_fraction": (
                    float(translated_distances.min())
                    / equivalent_diameter
                ),
                "c_near_surface_fraction": (
                    translated_near / float(c_pixel_count)
                ),
                "recipient_visibility_core_fraction": (
                    int(candidate_core_counts[order_index])
                    / float(c_pixel_count)
                ),
                "major_component_maximum_minimum_gap_fraction": (
                    max(
                        (
                            float(
                                translated_distances[
                                    template_component_ids
                                    == component_index
                                ].min()
                            )
                            / equivalent_diameter
                            for component_index in major_component_ids
                        ),
                        default=None,
                    )
                ),
            },
        }
        proposals.append(
            (replace(recipe, placements=tuple(placements)), proposal_diagnostic)
        )
        proposal_positions.append((candidate_x0, candidate_y0))
        if len(proposals) >= (
            _ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_FULL_RECOMPOSITIONS
        ):
            break

    diagnostic["applied"] = bool(proposals)
    diagnostic["proposal_count"] = len(proposals)
    diagnostic["proposals"] = [
        dict(proposal_diagnostic)
        for _, proposal_diagnostic in proposals
    ]
    if not proposals:
        diagnostic["not_applied_reason"] = (
            "boundary_candidate_checks_exhausted"
        )
    return tuple(proposals), diagnostic


def _propose_actual_surface_boundary_c_translation(
    recipe: SampleRecipe,
    result: dict[str, Any],
    *,
    config: dict[str, Any],
) -> tuple[SampleRecipe | None, dict[str, Any]]:
    """Return the first bounded proposal for diagnostic compatibility."""

    proposals, search_diagnostic = (
        _propose_actual_surface_boundary_c_translations(
            recipe,
            result,
            config=config,
        )
    )
    if not proposals:
        return None, search_diagnostic
    proposed_recipe, proposal_diagnostic = proposals[0]
    return proposed_recipe, {
        **search_diagnostic,
        **proposal_diagnostic,
    }


def _resolve_label_consistent_batch(
    indices: list[int],
    *,
    sampler: RecipeSampler,
    backgrounds: BackgroundStore,
    compositor: BatchCompositor,
    max_inject_attempts: int,
) -> tuple[list[SampleRecipe], list[dict[str, Any]]]:
    """Resolve only failed inject positions while preserving output order.

    The synthesis mode is sampled once at attempt zero.  Deliberate
    ``no_injection`` negatives are accepted immediately; an ``inject`` recipe
    is fail-closed unless every required target factor retains injected support,
    no forbidden injected factor survives, and the exact EAFD union remains
    nonempty.  The target is fixed by synthetic index and never changes when
    only the composition is retried.
    """

    recipes_by_position: list[SampleRecipe | None] = [
        sampler.sample(index) for index in indices
    ]
    results_by_position: list[dict[str, Any] | None] = [None] * len(indices)
    attempt_histories_by_position: list[list[dict[str, Any]]] = [
        [] for _ in indices
    ]
    # Store recipes only, never full image tensors. Revisit at most eight
    # otherwise valid overlap candidates only after the ordinary retry loop
    # would fail. Every index previously accepted keeps its original result.
    overlap_candidates: list[list[SampleRecipe]] = [[] for _ in indices]
    sampler_synthesis = getattr(sampler, "synthesis", {})
    retry_recovery = (
        sampler_synthesis.get("label_consistency", {}).get(
            "retry_recovery"
        )
        if isinstance(sampler_synthesis, dict)
        else None
    )
    if not isinstance(retry_recovery, dict):
        # Small interface-only test samplers do not carry a resolved config.
        retry_recovery = {
            "policy_id": SURFACE_ATLAS_RETRY_RECOVERY_POLICY_ID,
            "start_attempt": max_inject_attempts,
        }
    retry_recovery_start_attempt = int(retry_recovery["start_attempt"])
    pending = list(range(len(indices)))

    def append_attempt_history(
        original_position: int,
        recipe: SampleRecipe,
        acceptance: dict[str, Any],
        *,
        composition_accepted: bool,
        proposal_phase: str,
        boundary_guidance: dict[str, Any] | None = None,
    ) -> None:
        surface_atlas_placements = [
            placement
            for placement in recipe.placements
            if placement.asset_kind == "surface_atlas"
        ]
        status = {
            "attempt": int(recipe.attempt),
            "composition_accepted": bool(composition_accepted),
            "proposal_phase": proposal_phase,
            "retry_recovery_applied": (
                _surface_atlas_retry_recovery_applied(
                    recipe,
                    recovery_start_attempt=retry_recovery_start_attempt,
                )
            ),
            "surface_atlas_asset_ids": [
                placement.asset_id
                for placement in surface_atlas_placements
            ],
            "surface_atlas_residual_strengths": [
                float(placement.residual_strength)
                for placement in surface_atlas_placements
            ],
            **acceptance,
        }
        if boundary_guidance is not None:
            status["actual_surface_boundary_c_translation"] = dict(
                boundary_guidance
            )
        attempt_histories_by_position[original_position].append(status)

    def recover_exhausted_overlap(original_position: int) -> bool:
        for candidate in overlap_candidates[original_position]:
            replay = _result_at(_compose_batch(
                [candidate], backgrounds=backgrounds, compositor=compositor,
            ), 0)
            replay_accepted, replay_status = _inject_result_acceptance(
                candidate, replay
            )
            append_attempt_history(
                original_position, candidate, replay_status,
                composition_accepted=replay_accepted,
                proposal_phase="exhausted_overlap_candidate_replay",
            )
            if replay_accepted:
                proposals = ()
                accepted_recipe, accepted_result = candidate, replay
                accepted_guidance = None
            else:
                if not _passes_all_non_relation_inject_gates(replay_status):
                    continue
                proposals, search = _propose_actual_surface_boundary_c_translations(
                    candidate, replay, config=compositor.config,
                )
                attempt_histories_by_position[original_position][-1][
                    "actual_surface_boundary_c_translation"
                ] = search
                accepted_recipe = accepted_result = accepted_guidance = None
            for rank, (proposed, guidance) in enumerate(proposals, start=1):
                proposed_result = _result_at(_compose_batch(
                    [proposed], backgrounds=backgrounds, compositor=compositor,
                ), 0)
                accepted, status = _inject_result_acceptance(proposed, proposed_result)
                evaluated_guidance = {
                    **guidance,
                    "full_recomposition_evaluation_rank": rank,
                    "full_recomposition_accepted": accepted,
                }
                append_attempt_history(
                    original_position, proposed, status,
                    composition_accepted=accepted,
                    proposal_phase="actual_retained_surface_boundary_guided",
                    boundary_guidance=evaluated_guidance,
                )
                if accepted:
                    accepted_recipe, accepted_result = proposed, proposed_result
                    accepted_guidance = evaluated_guidance
                    break
            if accepted_result is not None:
                accepted_result = dict(accepted_result)
                accepted_result["label_consistency_attempt_history"] = tuple(
                    attempt_histories_by_position[original_position]
                )
                if accepted_guidance is not None:
                    accepted_result["actual_surface_boundary_c_translation"] = accepted_guidance
                accepted_result["exhausted_overlap_recovery"] = {
                    "policy_id": "exhausted_overlap_valid_candidate_translation_v1",
                    "ordinary_recipe_attempts_evaluated": max_inject_attempts,
                    "source_recipe_attempt": candidate.attempt,
                    "maximum_candidate_replays": 8,
                    "maximum_full_recompositions_per_candidate": 8,
                }
                recipes_by_position[original_position] = accepted_recipe
                results_by_position[original_position] = accepted_result
                return True
        return False

    while pending:
        pending_recipes = [
            recipes_by_position[position] for position in pending
        ]
        if any(recipe is None for recipe in pending_recipes):  # pragma: no cover
            raise RuntimeError("pending recipe state is incomplete")
        concrete_recipes = [
            recipe for recipe in pending_recipes if recipe is not None
        ]
        outputs = _compose_batch(
            concrete_recipes,
            backgrounds=backgrounds,
            compositor=compositor,
        )
        retry_positions: list[int] = []
        for batch_position, original_position in enumerate(pending):
            recipe = concrete_recipes[batch_position]
            result = _result_at(outputs, batch_position)
            if recipe.synthesis_mode == "no_injection":
                accepted = True
                acceptance: dict[str, Any] | None = None
                append_attempt_history(
                    original_position,
                    recipe,
                    {"retention_target_satisfied": True},
                    composition_accepted=True,
                    proposal_phase="sampled",
                )
            else:
                accepted, acceptance = _inject_result_acceptance(
                    recipe, result
                )
                append_attempt_history(
                    original_position,
                    recipe,
                    acceptance,
                    composition_accepted=accepted,
                    proposal_phase="sampled",
                )
            if accepted:
                accepted_result = dict(result)
                accepted_result["label_consistency_attempt_history"] = tuple(
                    attempt_histories_by_position[original_position]
                )
                results_by_position[original_position] = accepted_result
                continue

            if (
                recipe.c_surface_spatial_relation_mode == "overlap"
                and acceptance is not None
                and _passes_all_non_relation_inject_gates(acceptance)
                and len(overlap_candidates[original_position]) < 8
            ):
                overlap_candidates[original_position].append(recipe)

            if (
                acceptance is not None
                and int(recipe.attempt) >= retry_recovery_start_attempt
                and recipe.c_surface_spatial_relation_mode == "adjacent"
                and _passes_all_non_relation_inject_gates(acceptance)
                and acceptance.get(
                    "retained_decomposed_c_surface_relation_valid"
                )
                is False
            ):
                guided_proposals, boundary_search = (
                    _propose_actual_surface_boundary_c_translations(
                        recipe,
                        result,
                        config=compositor.config,
                    )
                )
                attempt_histories_by_position[original_position][-1][
                    "actual_surface_boundary_c_translation"
                ] = dict(boundary_search)
                for guided_evaluation_rank, (
                    guided_recipe,
                    boundary_guidance,
                ) in enumerate(guided_proposals, start=1):
                    guided_outputs = _compose_batch(
                        [guided_recipe],
                        backgrounds=backgrounds,
                        compositor=compositor,
                    )
                    guided_result = _result_at(guided_outputs, 0)
                    guided_accepted, guided_acceptance = (
                        _inject_result_acceptance(
                            guided_recipe, guided_result
                        )
                    )
                    evaluated_boundary_guidance = {
                        **boundary_guidance,
                        "full_recomposition_evaluation_rank": (
                            guided_evaluation_rank
                        ),
                        "full_recomposition_accepted": bool(
                            guided_accepted
                        ),
                    }
                    append_attempt_history(
                        original_position,
                        guided_recipe,
                        guided_acceptance,
                        composition_accepted=guided_accepted,
                        proposal_phase=(
                            "actual_retained_surface_boundary_guided"
                        ),
                        boundary_guidance=evaluated_boundary_guidance,
                    )
                    recipe = guided_recipe
                    result = guided_result
                    acceptance = guided_acceptance
                    if guided_accepted:
                        accepted_result = dict(guided_result)
                        accepted_result[
                            "label_consistency_attempt_history"
                        ] = tuple(
                            attempt_histories_by_position[
                                original_position
                            ]
                        )
                        accepted_result[
                            "actual_surface_boundary_c_translation"
                        ] = dict(evaluated_boundary_guidance)
                        recipes_by_position[
                            original_position
                        ] = guided_recipe
                        results_by_position[
                            original_position
                        ] = accepted_result
                        break
                if results_by_position[original_position] is not None:
                    continue

            next_attempt = int(recipe.attempt) + 1
            if next_attempt >= max_inject_attempts:
                if recover_exhausted_overlap(original_position):
                    continue
                scoring = result["scoring"]
                if acceptance is None:  # pragma: no cover
                    _, acceptance = _inject_result_acceptance(recipe, result)
                attempt_history = attempt_histories_by_position[
                    original_position
                ]
                rejection_reason_counts: Counter[str] = Counter()
                c_surface_relation_rejection_reason_counts: Counter[
                    str
                ] = Counter()
                preobservation_support_fractions: list[float] = []
                postseal_support_fractions: list[float] = []
                unique_surface_atlas_asset_ids: set[str] = set()
                for attempt_status in attempt_history:
                    rejection_reason_counts.update(
                        str(reason)
                        for reason in attempt_status.get(
                            "appearance_failure_reasons", ()
                        )
                    )
                    c_surface_relation_rejection_reason_counts.update(
                        str(reason)
                        for reason in attempt_status.get(
                            "c_surface_relation_failure_reasons", ()
                        )
                    )
                    unique_surface_atlas_asset_ids.update(
                        str(asset_id)
                        for asset_id in attempt_status.get(
                            "surface_atlas_asset_ids", ()
                        )
                    )
                    preobservation = attempt_status.get(
                        "preobservation_appearance_support"
                    )
                    preobservation_delta_e = (
                        preobservation.get("delta_e")
                        if isinstance(preobservation, dict)
                        else None
                    )
                    preobservation_fraction = (
                        preobservation_delta_e.get("support_fraction")
                        if isinstance(preobservation_delta_e, dict)
                        else None
                    )
                    if isinstance(preobservation_fraction, (int, float)) and not (
                        isinstance(preobservation_fraction, bool)
                    ) and math.isfinite(float(preobservation_fraction)):
                        preobservation_support_fractions.append(
                            float(preobservation_fraction)
                        )
                    recipient_feather = attempt_status.get(
                        "recipient_surface_boundary_feather"
                    )
                    postseal_delta_e = (
                        recipient_feather.get("postseal_8bit_delta_e")
                        if isinstance(recipient_feather, dict)
                        else None
                    )
                    postseal_fraction = (
                        postseal_delta_e.get("support_fraction")
                        if isinstance(postseal_delta_e, dict)
                        else None
                    )
                    if isinstance(postseal_fraction, (int, float)) and not (
                        isinstance(postseal_fraction, bool)
                    ) and math.isfinite(float(postseal_fraction)):
                        postseal_support_fractions.append(
                            float(postseal_fraction)
                        )
                diagnostic = {
                    "synthetic_id": recipe.synthetic_id,
                    "synthetic_index": recipe.synthetic_index,
                    "background_sample_id": recipe.background_sample_id,
                    "attempts_evaluated": int(recipe.attempt) + 1,
                    "recipe_attempts_evaluated": (
                        int(recipe.attempt) + 1
                    ),
                    "composition_evaluations": len(attempt_history),
                    "rejected_composition_evaluation_count": sum(
                        status.get("composition_accepted") is False
                        for status in attempt_history
                    ),
                    "last_recipe_seed": recipe.recipe_seed,
                    "last_injected_pixel_count": int(
                        np.count_nonzero(
                            np.any(
                                np.asarray(
                                    result["injected_factor_visible"],
                                    dtype=bool,
                                ),
                                axis=0,
                            )
                        )
                    ),
                    "last_retained_injected_pixel_count": (
                        _retained_injected_pixel_count(result)
                    ),
                    "last_factor_scores": scoring["factor_scores"],
                    "last_factor_levels": scoring["factor_levels"],
                    "last_eafd_score": scoring["eafd_score"],
                    "last_eafd_level": scoring["eafd_level"],
                    "retention_target": recipe.retention_target.to_dict(),
                    "last_retention_target_status": acceptance,
                    "retry_recovery_policy": dict(retry_recovery),
                    "retry_recovery_attempts_evaluated": len(
                        {
                            int(status["attempt"])
                            for status in attempt_history
                            if status.get("retry_recovery_applied")
                        }
                    ),
                    "retry_recovery_composition_evaluations": sum(
                        bool(status.get("retry_recovery_applied"))
                        for status in attempt_history
                    ),
                    "actual_surface_boundary_c_translation_evaluations": sum(
                        status.get("proposal_phase")
                        == "actual_retained_surface_boundary_guided"
                        for status in attempt_history
                    ),
                    "unique_surface_atlas_count_evaluated": len(
                        unique_surface_atlas_asset_ids
                    ),
                    "appearance_rejection_reason_counts": dict(
                        sorted(rejection_reason_counts.items())
                    ),
                    "c_surface_relation_mode": (
                        recipe.c_surface_spatial_relation_mode
                    ),
                    "c_surface_relation_rejection_reason_counts": dict(
                        sorted(
                            c_surface_relation_rejection_reason_counts.items()
                        )
                    ),
                    "best_preobservation_eafd_delta_e_support_fraction": (
                        max(preobservation_support_fractions, default=None)
                    ),
                    "best_postseal_eafd_delta_e_support_fraction": (
                        max(postseal_support_fractions, default=None)
                    ),
                }
                error = InputContractError(
                    "INJECT_RETRY_EXHAUSTED: "
                    + str(diagnostic)
                )
                error.diagnostics = diagnostic
                raise error
            recipes_by_position[original_position] = sampler.sample(
                indices[original_position],
                attempt=next_attempt,
                synthesis_mode_override="inject",
            )
            retry_positions.append(original_position)
        pending = retry_positions

    if any(recipe is None for recipe in recipes_by_position):  # pragma: no cover
        raise RuntimeError("accepted recipe state is incomplete")
    if any(result is None for result in results_by_position):  # pragma: no cover
        raise RuntimeError("accepted result state is incomplete")
    return (
        [recipe for recipe in recipes_by_position if recipe is not None],
        [result for result in results_by_position if result is not None],
    )


def _load_background_contract(
    value: str | Path | dict[str, Any],
    *,
    config: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[RawSampleRecord] | list[BackgroundSampleRecord],
    str,
    str,
]:
    if isinstance(value, (str, Path)):
        manifest_path = Path(value).resolve()
        if not manifest_path.is_file():
            raise InputContractError(
                f"BACKGROUND_MANIFEST_MISSING: {manifest_path}"
            )
        parsed = read_json(manifest_path)
    else:
        parsed = value
    if not isinstance(parsed, dict):
        raise InputContractError("BACKGROUND_MANIFEST_MUST_BE_OBJECT")
    # This is a canonical content digest, so a parsed manifest and the same
    # manifest loaded from a path produce byte-identical output provenance.
    manifest_sha256 = stable_digest(parsed)

    schema = parsed.get("schema_version")
    if schema == BACKGROUND_MANIFEST_SCHEMA:
        if isinstance(value, (str, Path)):
            raw_root, artifact_root = resolve_background_manifest_roots(
                parsed, manifest_path
            )
            validated = validate_background_manifest(
                parsed,
                raw_root=raw_root,
                artifact_root=artifact_root,
            )
            manifest = dict(validated)
            manifest["raw_root"] = raw_root.as_posix()
            manifest["artifact_root"] = artifact_root.as_posix()
        else:
            manifest = validate_background_manifest(parsed)
        samples: list[BackgroundSampleRecord] = [
            BackgroundSampleRecord.from_dict(item) for item in manifest["samples"]
        ]
        clean_policy = str(
            manifest["clean_zero_semantics"]["contract"]
        )
        return manifest, samples, manifest_sha256, clean_policy
    if schema == "eafd.raw_manifest.v3":
        _validate_raw_background_manifest(parsed, config)
        annotated_samples = [
            RawSampleRecord.from_dict(item) for item in parsed["samples"]
        ]
        return (
            parsed,
            annotated_samples,
            manifest_sha256,
            "annotated_background_factors_v1",
        )
    raise InputContractError(f"UNSUPPORTED_BACKGROUND_MANIFEST_SCHEMA: {schema}")


def generate_dataset(
    raw_manifest: str | Path | dict[str, Any],
    asset_bank_root: str | Path | Sequence[str | Path],
    output_root: str | Path,
    *,
    config: dict[str, Any],
    start_index: int = 0,
    count: int | None = None,
) -> dict[str, Any]:
    background, samples, background_manifest_sha256, clean_policy = (
        _load_background_contract(raw_manifest, config=config)
    )
    assets, asset_roots_by_id, donor_banks, donor_bank_set_fingerprint = (
        _load_donor_banks(asset_bank_root, config=config)
    )
    if not assets:
        raise InputContractError("DONOR_BANK_ASSETS_EMPTY")
    background_dataset_fingerprint = str(background["dataset_fingerprint"])
    recipe_config_fingerprint = _recipe_config_fingerprint(config)
    composition_recipe_config_fingerprint = (
        _composition_recipe_config_fingerprint(config)
    )
    synthesis_namespace_fingerprint = stable_digest(
        {
            "contract": "eafd.synthesis_namespace.v7",
            "background_dataset_fingerprint": background_dataset_fingerprint,
            "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
            "recipe_config_fingerprint": recipe_config_fingerprint,
        }
    )
    sampling_namespace_fingerprint = stable_digest(
        {
            "contract": "eafd.composition_sampling_namespace.v5",
            "background_dataset_fingerprint": background_dataset_fingerprint,
            "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
            "composition_recipe_config_fingerprint": (
                composition_recipe_config_fingerprint
            ),
        }
    )
    cache_items = max(16, int(config["synthesis"]["batch_size"]) * 4)
    if background["schema_version"] == BACKGROUND_MANIFEST_SCHEMA:
        backgrounds: BackgroundStore = CleanBackgroundStore(
            background["raw_root"],
            background["artifact_root"],
            samples,  # type: ignore[arg-type]
            output_height=int(config["synthesis"]["output_height"]),
            output_width=int(config["synthesis"]["output_width"]),
            cache_items=cache_items,
        )
    else:
        backgrounds = BackgroundStore(
            background["raw_root"],
            samples,  # type: ignore[arg-type]
            output_height=int(config["synthesis"]["output_height"]),
            output_width=int(config["synthesis"]["output_width"]),
            index_config=config["index"],
            cache_items=cache_items,
        )
    sampler = RecipeSampler(
        samples,
        assets,
        dataset_fingerprint=synthesis_namespace_fingerprint,
        sampling_fingerprint=sampling_namespace_fingerprint,
        background_dataset_fingerprint=background_dataset_fingerprint,
        config=config,
        specimen_roi_provider=lambda sample_id: np.asarray(
            backgrounds.get(sample_id)["surface_mask"], dtype=bool
        ),
    )
    stop = sampler.total_samples if count is None else min(
        sampler.total_samples, start_index + int(count)
    )
    if not 0 <= start_index < stop <= sampler.total_samples:
        raise ValueError("requested synthetic index range is empty or invalid")
    default_asset_root = _asset_bank_roots(asset_bank_root)[0]
    tensor_assets = AssetTensorStore(
        default_asset_root,
        assets,
        cache_items=int(config["synthesis"]["asset_cache_items"]),
        asset_roots_by_id=asset_roots_by_id,
    )
    compositor = BatchCompositor(tensor_assets, config=config)
    background_schedule_policy_id = str(config["synthesis"]["background_schedule"])
    background_schedule_policy = {
        "policy_id": background_schedule_policy_id,
        "ordering": "sample_id_ascending",
        "index_rule": "synthetic_index_mod_background_count",
    }
    background_schedule_policy_fingerprint = stable_digest(
        background_schedule_policy
    )
    label_consistency_policy = dict(
        config["synthesis"]["label_consistency"]
    )
    placement_transform_policy = copy.deepcopy(
        config["synthesis"]["placement_transform"]
    )
    placement_transform_policy_fingerprint = stable_digest(
        placement_transform_policy
    )
    maximum_inject_attempts = int(
        label_consistency_policy["max_inject_attempts"]
    )
    retry_recovery_policy = dict(
        label_consistency_policy["retry_recovery"]
    )
    retry_recovery_start_attempt = int(
        retry_recovery_policy["start_attempt"]
    )
    writer: AsyncRunWriter | None = None
    level_counts: Counter[str] = Counter()
    donor_usage_by_bank_factor: Counter[tuple[str, str]] = Counter()
    background_usage_by_sample_id: Counter[str] = Counter()
    accepted_attempt_histogram: Counter[int] = Counter()
    accepted_attempt_histogram_by_profile: Counter[tuple[str, int]] = Counter()
    retry_recovery_accepted_count = 0
    retry_recovery_accepted_by_profile: Counter[str] = Counter()
    boundary_c_translation_evaluation_count = 0
    boundary_c_translation_accepted_count = 0
    exhausted_overlap_recovery_count = 0
    retention_target_profile_counts: Counter[str] = Counter()
    retention_target_surface_factor_counts: Counter[str] = Counter()
    retention_target_pattern_counts: Counter[str] = Counter()
    accepted_placement_count_by_profile: Counter[tuple[str, int]] = Counter()
    accepted_surface_roi_size_counts: Counter[int] = Counter()
    accepted_surface_effective_linear_magnifications: list[float] = []
    accepted_surface_atlas_center_errors: list[float] = []
    accepted_surface_atlas_roi_to_specimen_ratios: list[float] = []
    accepted_surface_atlas_uncovered_pixel_counts: list[float] = []
    accepted_surface_atlas_uncovered_fractions: list[float] = []
    accepted_surface_slot_count = 0
    retained_injected_pattern_counts: Counter[str] = Counter()
    retried_sample_count = 0
    rejected_attempt_count = 0
    composition_evaluation_count = 0
    rejected_composition_evaluation_count = 0
    appearance_support_rejection_counts: Counter[str] = Counter()
    surface_geometry_rejection_counts: Counter[str] = Counter()
    c_surface_relation_rejection_counts: Counter[str] = Counter()
    c_surface_relation_mode_counts: Counter[str] = Counter()
    c_surface_relation_applicable_count = 0
    c_surface_relation_coupled_count = 0
    accepted_c_surface_overlap_fractions: dict[str, list[float]] = (
        defaultdict(list)
    )
    accepted_c_surface_minimum_gap_fractions: dict[str, list[float]] = (
        defaultdict(list)
    )
    accepted_c_surface_near_fractions: dict[str, list[float]] = (
        defaultdict(list)
    )
    accepted_c_surface_major_component_gap_fractions: dict[
        str, list[float]
    ] = defaultdict(list)
    native_c_geometry_support_rejection_counts: Counter[str] = Counter()
    native_c_geometry_support_candidate_count = 0
    native_c_geometry_support_clear_retry_count = 0
    native_c_geometry_support_outside_fractions: list[float] = []
    accepted_eafd_delta_e_support_fractions: list[float] = []
    accepted_eafd_delta_e_support_by_level: dict[str, list[float]] = {
        level: [] for level in ("L", "M", "H")
    }
    accepted_eafd_delta_e_support_by_profile: dict[str, list[float]] = (
        defaultdict(list)
    )
    accepted_factor_strength_support_fractions: dict[str, list[float]] = {
        factor: [] for factor in FACTORS
    }
    accepted_factor_delta_e_support_fractions: dict[str, list[float]] = {
        factor: [] for factor in FACTORS
    }
    accepted_postseal_eafd_delta_e_support_fractions: list[float] = []
    accepted_postseal_eafd_full_delta_e_support_fractions: list[float] = []
    accepted_postseal_eafd_visibility_domain_fractions: list[float] = []
    accepted_postseal_eafd_delta_e_support_by_level: dict[
        str, list[float]
    ] = {level: [] for level in ("L", "M", "H")}
    accepted_postseal_eafd_delta_e_support_by_profile: dict[
        str, list[float]
    ] = defaultdict(list)
    accepted_postseal_factor_delta_e_support_fractions: dict[
        str, list[float]
    ] = {factor: [] for factor in FACTORS}
    accepted_postseal_factor_full_delta_e_support_fractions: dict[
        str, list[float]
    ] = {factor: [] for factor in FACTORS}
    accepted_postseal_factor_visibility_domain_fractions: dict[
        str, list[float]
    ] = {factor: [] for factor in FACTORS}
    accepted_surface_union_feret_fractions: list[float] = []
    retained_injected_pixel_count = 0
    clipped_unretained_injected_pixel_count = 0
    post_observation_preseal_outside_pixel_count = 0
    post_observation_postseal_outside_pixel_count = 0
    luminance_mode_counts: Counter[str] = Counter()
    luminance_support_pixels = 0
    luminance_added_delta_sum = 0.0
    luminance_added_delta_max = 0.0
    luminance_headroom_limited_pixels = 0
    luminance_selected_reinforcement_count = 0
    luminance_effect_applied_count = 0
    luminance_active_pixels = 0
    batch_size = int(config["synthesis"]["batch_size"])
    execution_provenance = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": str(compositor.torch.__version__),
        "device": str(compositor.device),
        "source_sha256": {
            path.name: sha256_file(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "overlap_recovery_implementation": "exhausted_overlap_valid_candidate_translation_v1",
    }
    run_context = {
        "schema_version": "eafd.synthesis_run_context.v1",
        "start_index": start_index,
        "stop_index_exclusive": stop,
        "run_config": config,
        "run_config_fingerprint": stable_digest(config),
        "background_manifest_sha256": background_manifest_sha256,
        "donor_banks": donor_banks,
        "recipe_config_fingerprint": recipe_config_fingerprint,
        "composition_recipe_config_fingerprint": composition_recipe_config_fingerprint,
        "execution_provenance": execution_provenance,
    }
    writer = AsyncRunWriter(
        output_root,
        workers=int(config["synthesis"]["writer_workers"]),
        image_format=str(config["synthesis"]["output_image_format"]),
        mask_polarity=str(config["synthesis"]["output_mask_polarity"]),
        run_context=run_context,
    )

    indices: list[int] = []
    try:
        for batch_start in range(start_index, stop, batch_size):
            indices = list(range(batch_start, min(stop, batch_start + batch_size)))
            try:
                recipes, resolved_results = _resolve_label_consistent_batch(
                    indices,
                    sampler=sampler,
                    backgrounds=backgrounds,
                    compositor=compositor,
                    max_inject_attempts=maximum_inject_attempts,
                )
            except BaseException as error:
                writer.abort(error=error, context={
                    "stage": "composition", "batch_indices": indices,
                })
                raise
            for position, synthetic_index in enumerate(indices):
                recipe = recipes[position]
                result = resolved_results[position]
                scoring = result["scoring"]
                gated_visible_contributor_scores = result[
                    "visible_source_factor_scores"
                ]
                luminance_metadata = result["local_luminance_auxiliary"]
                luminance_mode_counts[
                    str(luminance_metadata["resolved_mode"])
                ] += 1
                luminance_selected_reinforcement_count += int(
                    bool(luminance_metadata["selected_for_reinforcement"])
                )
                luminance_effect_applied_count += int(
                    bool(luminance_metadata["effect_applied"])
                )
                luminance_active_pixels += int(
                    luminance_metadata["active_pixel_count"]
                )
                clip_metadata = luminance_metadata.get(
                    "retained_eafd_appearance_clip", {}
                )
                clipped_count = int(clip_metadata.get("clipped_pixel_count", 0))
                clipped_unretained_injected_pixel_count += clipped_count
                preseal_count = int(
                    clip_metadata.get(
                        "post_observation_preseal_outside_retained_eafd_pixel_count",
                        0,
                    )
                )
                postseal_count = int(
                    clip_metadata.get(
                        "post_observation_postseal_outside_retained_eafd_pixel_count",
                        0,
                    )
                )
                post_observation_preseal_outside_pixel_count += preseal_count
                post_observation_postseal_outside_pixel_count += postseal_count
                if postseal_count:
                    raise InputContractError(
                        "POST_OBSERVATION_EAFD_SEAL_FAILED: "
                        f"{recipe.synthetic_id}/{postseal_count}"
                    )
                support_pixels = int(luminance_metadata["support_pixel_count"])
                luminance_support_pixels += support_pixels
                luminance_added_delta_sum += (
                    float(luminance_metadata["realized_added_delta_lstar_mean"])
                    * support_pixels
                )
                luminance_added_delta_max = max(
                    luminance_added_delta_max,
                    float(luminance_metadata["realized_added_delta_lstar_max"]),
                )
                luminance_headroom_limited_pixels += int(
                    luminance_metadata["headroom_limited_pixel_count"]
                )
                eafd_level = scoring["eafd_level"]
                level_counts[eafd_level or "omitted_below_0.25"] += 1
                attempt_history = tuple(
                    result.get("label_consistency_attempt_history", ())
                )
                sample_composition_evaluations = len(attempt_history)
                sample_rejected_recipe_attempts = sum(
                    status.get("proposal_phase") == "sampled"
                    and status.get("composition_accepted") is False
                    for status in attempt_history
                )
                sample_recipe_attempts = max(
                    (int(status["attempt"]) for status in attempt_history),
                    default=int(recipe.attempt),
                ) + 1
                exhausted_overlap_recovery_count += int(
                    result.get("exhausted_overlap_recovery") is not None
                )
                sample_rejected_composition_evaluations = sum(
                    attempt_status.get("composition_accepted") is False
                    for attempt_status in attempt_history
                )
                sample_accepted_composition_evaluations = sum(
                    attempt_status.get("composition_accepted") is True
                    for attempt_status in attempt_history
                )
                if (
                    sample_composition_evaluations < 1
                    or sample_accepted_composition_evaluations != 1
                    or sample_rejected_composition_evaluations
                    != sample_composition_evaluations - 1
                ):  # pragma: no cover - resolver owns this contract
                    raise RuntimeError(
                        "accepted composition history is inconsistent: "
                        f"{recipe.synthetic_id}"
                    )
                composition_evaluation_count += sample_composition_evaluations
                rejected_composition_evaluation_count += (
                    sample_rejected_composition_evaluations
                )
                sample_boundary_c_translation_evaluations = sum(
                    attempt_status.get("proposal_phase")
                    == "actual_retained_surface_boundary_guided"
                    for attempt_status in attempt_history
                )
                boundary_c_translation_evaluation_count += (
                    sample_boundary_c_translation_evaluations
                )
                accepted_boundary_c_translation = result.get(
                    "actual_surface_boundary_c_translation"
                )
                boundary_c_translation_accepted = bool(
                    isinstance(accepted_boundary_c_translation, dict)
                    and accepted_boundary_c_translation.get("applied") is True
                )
                boundary_c_translation_accepted_count += int(
                    boundary_c_translation_accepted
                )
                sample_appearance_rejection_counts: Counter[str] = Counter()
                sample_surface_geometry_rejection_counts: Counter[str] = Counter()
                sample_c_surface_relation_rejection_counts: Counter[str] = (
                    Counter()
                )
                sample_native_c_geometry_support_rejection_counts: Counter[
                    str
                ] = Counter()
                for attempt_status in attempt_history:
                    for diagnostic in attempt_status.get(
                        "native_c_geometry_support", ()
                    ) or ():
                        if not isinstance(diagnostic, dict) or (
                            diagnostic.get("applicable") is not True
                        ):
                            continue
                        native_c_geometry_support_candidate_count += 1
                        if diagnostic.get("cleared_for_retry") is True:
                            native_c_geometry_support_clear_retry_count += 1
                        outside_fraction = diagnostic.get(
                            "outside_support_fraction"
                        )
                        if isinstance(outside_fraction, (int, float)) and not (
                            isinstance(outside_fraction, bool)
                        ) and math.isfinite(float(outside_fraction)):
                            native_c_geometry_support_outside_fractions.append(
                                float(outside_fraction)
                            )
                    if attempt_status.get("retention_target_satisfied") is True:
                        continue
                    for reason in attempt_status.get(
                        "appearance_failure_reasons", ()
                    ):
                        sample_appearance_rejection_counts[str(reason)] += 1
                        appearance_support_rejection_counts[str(reason)] += 1
                    for reason in attempt_status.get(
                        "surface_geometry_failure_reasons", ()
                    ):
                        sample_surface_geometry_rejection_counts[str(reason)] += 1
                        surface_geometry_rejection_counts[str(reason)] += 1
                    for reason in attempt_status.get(
                        "c_surface_relation_failure_reasons", ()
                    ):
                        sample_c_surface_relation_rejection_counts[
                            str(reason)
                        ] += 1
                        c_surface_relation_rejection_counts[str(reason)] += 1
                    for reason in attempt_status.get(
                        "native_c_geometry_support_failure_reasons", ()
                    ):
                        sample_native_c_geometry_support_rejection_counts[
                            str(reason)
                        ] += 1
                        native_c_geometry_support_rejection_counts[
                            str(reason)
                        ] += 1
                appearance_support = result[
                    "preobservation_appearance_support"
                ]
                postseal_appearance_support = clip_metadata.get(
                    "recipient_surface_boundary_feather"
                )
                if not isinstance(postseal_appearance_support, dict):
                    raise RuntimeError(
                        "postseal appearance support metadata is missing: "
                        f"{recipe.synthetic_id}"
                    )
                surface_union_geometry = result[
                    "retained_injected_surface_union_geometry"
                ]
                c_surface_relation = result[
                    "retained_decomposed_c_surface_relation"
                ]
                if recipe.synthesis_mode == "inject":
                    if appearance_support.get("accepted") is not True:
                        raise RuntimeError(
                            "accepted appearance support is unsatisfied: "
                            f"{recipe.synthetic_id}"
                        )
                    delta_e_support_fraction = appearance_support["delta_e"][
                        "support_fraction"
                    ]
                    if delta_e_support_fraction is None:  # pragma: no cover
                        raise RuntimeError("accepted injection has empty EAFD support")
                    accepted_eafd_delta_e_support_fractions.append(
                        float(delta_e_support_fraction)
                    )
                    accepted_eafd_delta_e_support_by_level[str(eafd_level)].append(
                        float(delta_e_support_fraction)
                    )
                    accepted_eafd_delta_e_support_by_profile[
                        recipe.retention_target.profile
                    ].append(float(delta_e_support_fraction))
                    for factor in FACTORS:
                        factor_support = appearance_support[
                            "factor_blend_support"
                        ]["factors"][factor]
                        if factor_support["support_fraction"] is not None:
                            accepted_factor_strength_support_fractions[
                                factor
                            ].append(float(factor_support["support_fraction"]))
                        factor_delta_e_support = appearance_support[
                            "factor_delta_e_support"
                        ]["factors"][factor]
                        if factor_delta_e_support["support_fraction"] is not None:
                            accepted_factor_delta_e_support_fractions[
                                factor
                            ].append(
                                float(factor_delta_e_support["support_fraction"])
                            )
                    if postseal_appearance_support.get("accepted") is not True:
                        raise RuntimeError(
                            "accepted postseal appearance support is unsatisfied: "
                            f"{recipe.synthetic_id}"
                        )
                    postseal_delta_e = postseal_appearance_support[
                        "postseal_8bit_delta_e"
                    ]
                    postseal_support_fraction = postseal_delta_e["support_fraction"]
                    if postseal_support_fraction is None:  # pragma: no cover
                        raise RuntimeError(
                            "accepted injection has empty postseal EAFD support"
                        )
                    accepted_postseal_eafd_delta_e_support_fractions.append(
                        float(postseal_support_fraction)
                    )
                    accepted_postseal_eafd_delta_e_support_by_level[
                        str(eafd_level)
                    ].append(float(postseal_support_fraction))
                    accepted_postseal_eafd_delta_e_support_by_profile[
                        recipe.retention_target.profile
                    ].append(float(postseal_support_fraction))
                    accepted_postseal_eafd_full_delta_e_support_fractions.append(
                        float(postseal_delta_e["full_support_fraction"])
                    )
                    accepted_postseal_eafd_visibility_domain_fractions.append(
                        float(postseal_delta_e["visibility_evaluated_fraction"])
                    )
                    for factor in FACTORS:
                        factor_postseal = postseal_delta_e["factors"][factor]
                        factor_postseal_support = factor_postseal["support_fraction"]
                        if factor_postseal_support is not None:
                            accepted_postseal_factor_delta_e_support_fractions[
                                factor
                            ].append(float(factor_postseal_support))
                            accepted_postseal_factor_full_delta_e_support_fractions[
                                factor
                            ].append(float(factor_postseal["full_support_fraction"]))
                            accepted_postseal_factor_visibility_domain_fractions[
                                factor
                            ].append(
                                float(
                                    factor_postseal[
                                        "visibility_evaluated_fraction"
                                    ]
                                )
                            )
                    if surface_union_geometry.get("accepted") is not True:
                        raise RuntimeError(
                            "accepted surface-union geometry is unsatisfied: "
                            f"{recipe.synthetic_id}"
                        )
                    if surface_union_geometry.get("applicable") is True:
                        accepted_surface_union_feret_fractions.append(
                            float(
                                surface_union_geometry[
                                    "maximum_component_feret_fraction_output_diagonal"
                                ]
                            )
                        )
                        center_error = surface_union_geometry.get(
                            "surface_atlas_center_error_pixels"
                        )
                        if center_error is not None:
                            accepted_surface_atlas_center_errors.append(
                                float(center_error)
                            )
                        atlas_ratio = surface_union_geometry.get(
                            "surface_atlas_roi_to_specimen_diameter_ratio"
                        )
                        if atlas_ratio is not None:
                            accepted_surface_atlas_roi_to_specimen_ratios.append(
                                float(atlas_ratio)
                            )
                        uncovered_count = surface_union_geometry.get(
                            "surface_atlas_recipient_surface_uncovered_pixel_count"
                        )
                        if uncovered_count is not None:
                            accepted_surface_atlas_uncovered_pixel_counts.append(
                                float(uncovered_count)
                            )
                        uncovered_fraction = surface_union_geometry.get(
                            "surface_atlas_recipient_surface_uncovered_fraction"
                        )
                        if uncovered_fraction is not None:
                            accepted_surface_atlas_uncovered_fractions.append(
                                float(uncovered_fraction)
                            )
                    if c_surface_relation.get("accepted") is not True:
                        raise RuntimeError(
                            "accepted decomposed C-surface relation is unsatisfied: "
                            f"{recipe.synthetic_id}"
                        )
                    if c_surface_relation.get("applicable") is True:
                        relation_mode = str(c_surface_relation["mode"])
                        c_surface_relation_applicable_count += 1
                        c_surface_relation_coupled_count += int(
                            bool(c_surface_relation["coupled"])
                        )
                        for key, destination in (
                            (
                                "c_overlap_fraction",
                                accepted_c_surface_overlap_fractions,
                            ),
                            (
                                "minimum_gap_fraction",
                                accepted_c_surface_minimum_gap_fractions,
                            ),
                            (
                                "c_near_surface_fraction",
                                accepted_c_surface_near_fractions,
                            ),
                            (
                                "major_component_maximum_minimum_gap_fraction",
                                accepted_c_surface_major_component_gap_fractions,
                            ),
                        ):
                            value = c_surface_relation.get(key)
                            if value is not None:
                                destination[relation_mode].append(float(value))
                retry_recovery_applied = (
                    _surface_atlas_retry_recovery_applied(
                        recipe,
                        recovery_start_attempt=retry_recovery_start_attempt,
                    )
                )
                if retry_recovery_applied:
                    retry_recovery_accepted_count += 1
                    retry_recovery_accepted_by_profile[
                        recipe.retention_target.profile
                    ] += 1
                background_usage_by_sample_id[recipe.background_sample_id] += 1
                accepted_attempt_histogram[int(recipe.attempt)] += 1
                accepted_attempt_histogram_by_profile[
                    (recipe.retention_target.profile, int(recipe.attempt))
                ] += 1
                retention_target_profile_counts[
                    recipe.retention_target.profile
                ] += 1
                c_surface_relation_mode_counts[
                    recipe.c_surface_spatial_relation_mode
                ] += 1
                target_pattern = "+".join(
                    recipe.retention_target.required_factors
                )
                retention_target_pattern_counts[
                    target_pattern if target_pattern else "NONE"
                ] += 1
                accepted_placement_count_by_profile[
                    (recipe.retention_target.profile, len(recipe.placements))
                ] += 1
                accepted_surface_placements = [
                    placement
                    for placement in recipe.placements
                    if placement.target_factor in {"F", "G", "D"}
                ]
                accepted_surface_slot_count += len(accepted_surface_placements)
                accepted_surface_roi_size_counts.update(
                    placement.roi_size
                    for placement in accepted_surface_placements
                )
                for placement in accepted_surface_placements:
                    asset = sampler.assets_by_id[placement.asset_id]
                    if asset.asset_kind == "surface_atlas":
                        continue
                    maximum_surface_magnification = float(
                        config["synthesis"]["retention_targets"][
                            "surface_asset_maximum_effective_linear_magnification"
                        ]
                    )
                    effective_magnification = (
                        sampler._surface_effective_linear_magnification(
                            asset,
                            int(placement.roi_size),
                        )
                    )
                    if effective_magnification > maximum_surface_magnification:
                        raise InputContractError(
                            "SURFACE_EFFECTIVE_LINEAR_MAGNIFICATION_CAP_EXCEEDED: "
                            f"{recipe.synthetic_id}/{placement.asset_id}/"
                            f"{effective_magnification:.12g}>"
                            f"{maximum_surface_magnification:.12g}"
                        )
                    accepted_surface_effective_linear_magnifications.append(
                        effective_magnification
                    )
                if recipe.retention_target.surface_factor is not None:
                    retention_target_surface_factor_counts[
                        recipe.retention_target.surface_factor
                    ] += 1
                rejected_attempt_count += sample_rejected_recipe_attempts
                retried_sample_count += int(sample_recipe_attempts > 1)
                retained_injected_pixels = _retained_injected_pixel_count(result)
                retained_injected_pixel_count += retained_injected_pixels
                retained_injected_counts = (
                    _retained_injected_factor_pixel_counts(result)
                )
                retained_injected = [
                    factor
                    for factor in FACTORS
                    if retained_injected_counts[factor] > 0
                ]
                retained_injected_pattern_counts[
                    "+".join(retained_injected) if retained_injected else "NONE"
                ] += 1
                target_satisfied = (
                    recipe.synthesis_mode == "no_injection"
                    or _inject_result_is_accepted(recipe, result)
                )
                if not target_satisfied:  # pragma: no cover - resolver guarantees it
                    raise RuntimeError(
                        f"accepted retention target is unsatisfied: {recipe.synthetic_id}"
                    )
                factor_counts = {
                    factor: int(
                        np.count_nonzero(scoring["retained_factor_masks"][index])
                    )
                    for index, factor in enumerate(FACTORS)
                }
                for placement in recipe.placements:
                    if placement.donor_bank_id is None:
                        raise InputContractError(
                            f"DONOR_BANK_PROVENANCE_MISSING: {placement.asset_id}"
                        )
                    for factor in placement.semantic_factors:
                        donor_usage_by_bank_factor[
                            (placement.donor_bank_id, factor)
                        ] += 1
                record = {
                    "schema_version": "eafd.synthetic_record.v11",
                    "synthetic_id": recipe.synthetic_id,
                    "synthetic_index": synthetic_index,
                    "background_sample_id": recipe.background_sample_id,
                    "background_dataset_fingerprint": (
                        background_dataset_fingerprint
                    ),
                    "background_manifest_sha256": background_manifest_sha256,
                    "background_clean_policy": clean_policy,
                    "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
                    "recipe_config_fingerprint": recipe_config_fingerprint,
                    "composition_recipe_config_fingerprint": (
                        composition_recipe_config_fingerprint
                    ),
                    "source_declared_clean": bool(result["verified_clean"]),
                    "source_clean_provenance": (
                        clean_policy
                        if bool(result["verified_clean"])
                        else "annotated_damage_present"
                    ),
                    "synthesis_mode": recipe.synthesis_mode,
                    "placement_transform": {
                        "policy": placement_transform_policy,
                        "policy_fingerprint": (
                            placement_transform_policy_fingerprint
                        ),
                        "placement_rotation_canvas_sizes": [
                            {
                                "z_order": int(placement.z_order),
                                "nominal_roi_size": int(placement.roi_size),
                                "rotation_canvas_size": (
                                    _lossless_rotation_canvas_size(
                                        int(placement.roi_size),
                                        guard_pixels=int(
                                            placement_transform_policy[
                                                "canvas_guard_pixels"
                                            ]
                                        ),
                                    )
                                ),
                            }
                            for placement in recipe.placements
                        ],
                    },
                    "retention_target": recipe.retention_target.to_dict(),
                    "background_schedule_policy_id": (
                        background_schedule_policy_id
                    ),
                    "background_schedule_policy_fingerprint": (
                        background_schedule_policy_fingerprint
                    ),
                    "background_schedule_round": int(
                        recipe.background_schedule_round
                    ),
                    "background_schedule_position": int(
                        recipe.background_schedule_position
                    ),
                    "label_consistency": {
                        "policy_id": label_consistency_policy["policy_id"],
                        "configured_max_inject_attempts": (
                            maximum_inject_attempts
                        ),
                        "accepted_attempt": int(recipe.attempt),
                        "accepted_attempt_definition": "source_recipe_attempt",
                        "attempts_evaluated": sample_recipe_attempts,
                        "recipe_attempts_evaluated": sample_recipe_attempts,
                        "rejected_attempt_count": sample_rejected_recipe_attempts,
                        "rejected_attempt_count_definition": "rejected_sampled_compositions",
                        "exhausted_overlap_recovery": result.get("exhausted_overlap_recovery"),
                        "sampled_composition_evaluations": sum(
                            status.get("proposal_phase") == "sampled"
                            for status in attempt_history
                        ),
                        "rejected_sampled_composition_evaluations": sample_rejected_recipe_attempts,
                        "rejected_composition_evaluation_count": (
                            sample_rejected_composition_evaluations
                        ),
                        "composition_evaluations": (
                            sample_composition_evaluations
                        ),
                        "actual_surface_boundary_c_translation": {
                            "policy_id": label_consistency_policy[
                                "decomposed_c_surface_relation"
                            ]["proposal_policy_id"],
                            "applied": boundary_c_translation_accepted,
                            "evaluation_count": (
                                sample_boundary_c_translation_evaluations
                            ),
                            "accepted_proposal": (
                                dict(accepted_boundary_c_translation)
                                if boundary_c_translation_accepted
                                else None
                            ),
                        },
                        "retry_recovery": {
                            "policy_id": retry_recovery_policy["policy_id"],
                            "start_attempt": retry_recovery_start_attempt,
                            "applied": retry_recovery_applied,
                            "recovery_attempt_rank": (
                                int(recipe.attempt)
                                - retry_recovery_start_attempt
                                if retry_recovery_applied
                                else None
                            ),
                            "surface_residual_strength_mode": (
                                "configured_maximum"
                                if retry_recovery_applied
                                else "sampled"
                            ),
                        },
                        "appearance_rejection_reason_counts": dict(
                            sorted(sample_appearance_rejection_counts.items())
                        ),
                        "surface_geometry_rejection_reason_counts": dict(
                            sorted(
                                sample_surface_geometry_rejection_counts.items()
                            )
                        ),
                        "c_surface_relation_rejection_reason_counts": dict(
                            sorted(
                                sample_c_surface_relation_rejection_counts.items()
                            )
                        ),
                        "native_c_geometry_support_rejection_reason_counts": dict(
                            sorted(
                                sample_native_c_geometry_support_rejection_counts.items()
                            )
                        ),
                        "retained_injected_pixel_count": (
                            retained_injected_pixels
                        ),
                        "retained_injected_factor_pixel_counts": (
                            retained_injected_counts
                        ),
                        "retained_injected_factors": retained_injected,
                        "retention_target_satisfied": target_satisfied,
                        "unretained_injected_pixel_count_clipped": (
                            clipped_count
                        ),
                        "post_observation_preseal_outside_retained_eafd_pixel_count": (
                            preseal_count
                        ),
                        "post_observation_postseal_outside_retained_eafd_pixel_count": (
                            postseal_count
                        ),
                        "preobservation_appearance_support": (
                            appearance_support
                        ),
                        "postseal_appearance_support": (
                            postseal_appearance_support
                        ),
                        "retained_injected_surface_union_geometry": (
                            surface_union_geometry
                        ),
                        "retained_decomposed_c_surface_relation": (
                            c_surface_relation
                        ),
                        "native_c_geometry_support": copy.deepcopy(
                            result.get(
                                "native_c_geometry_support_by_placement", ()
                            )
                        ),
                    },
                    "factor_scores": scoring["factor_scores"],
                    "factor_levels": scoring["factor_levels"],
                    "retained_factors": [
                        factor
                        for factor in FACTORS
                        if scoring["factor_levels"][factor] is not None
                    ],
                    "eafd_score": scoring["eafd_score"],
                    "eafd_level": eafd_level,
                    "damage_classification_target": int(eafd_level is not None),
                    "damage_classification_basis": "four_factor_aggregate_score",
                    "scoring_policy_id": scoring["policy_id"],
                    "c_score_policy_id": scoring["c_score_policy_id"],
                    "connected_microcrack_geometry": scoring[
                        "connected_microcrack_geometry"
                    ],
                    "specimen_pixel_count": scoring["surface_pixel_count"],
                    "background_factor_scores": {
                        factor: float(result["source_factor_scores"][index])
                        for index, factor in enumerate(FACTORS)
                    },
                    "visible_contributor_factor_scores": {
                        factor: float(gated_visible_contributor_scores[index])
                        for index, factor in enumerate(FACTORS)
                    },
                    "factor_pixel_counts": factor_counts,
                    "raw_factor_pixel_counts": {
                        factor: int(np.count_nonzero(result["raw_factor_visible"][index]))
                        for index, factor in enumerate(FACTORS)
                    },
                    "injected_factor_pixel_counts": {
                        factor: int(
                            np.count_nonzero(result["injected_factor_visible"][index])
                        )
                        for index, factor in enumerate(FACTORS)
                    },
                    "final_total_pixel_count": int(
                        np.count_nonzero(scoring["eafd_mask"])
                    ),
                    "appearance_augmentation": {
                        "local_luminance": result[
                            "local_luminance_auxiliary"
                        ]
                    },
                    "recipe": recipe.to_dict(),
                }
                try:
                    writer.submit(
                        record=record,
                        rgb=result["rgb"],
                        factor_masks=scoring["retained_factor_masks"],
                        factor_levels=scoring["factor_levels"],
                        total_mask=scoring["eafd_mask"],
                        total_level=eafd_level,
                    )
                except BaseException as error:
                    writer.abort(error=error, context={
                        "stage": "write_submission", "synthetic_index": synthetic_index,
                    })
                    raise

        summary = {
            "schema_version": "eafd.synthesis_run_summary.v11",
            "execution_provenance": execution_provenance,
            "background_manifest_schema_version": background["schema_version"],
            "background_manifest_sha256": background_manifest_sha256,
            "background_dataset_fingerprint": background_dataset_fingerprint,
            "background_clean_policy": clean_policy,
            "background_annotation_manifest_sha256": background.get(
                "annotation_manifest_sha256"
            ),
            "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
            "donor_banks": donor_banks,
            "synthesis_namespace_fingerprint": (
                synthesis_namespace_fingerprint
            ),
            "sampling_namespace_fingerprint": sampling_namespace_fingerprint,
            "recipe_config_fingerprint": recipe_config_fingerprint,
            "composition_recipe_config_fingerprint": (
                composition_recipe_config_fingerprint
            ),
            "background_schedule_policy": background_schedule_policy,
            "background_schedule_policy_fingerprint": (
                background_schedule_policy_fingerprint
            ),
            "background_count": len(sampler.samples),
            "total_sample_capacity": sampler.total_samples,
            "background_usage_by_sample_id": {
                sample.sample_id: background_usage_by_sample_id[sample.sample_id]
                for sample in sampler.samples
            },
            "distinct_background_count": sum(
                background_usage_by_sample_id[sample.sample_id] > 0
                for sample in sampler.samples
            ),
            "background_usage_min": min(
                background_usage_by_sample_id[sample.sample_id]
                for sample in sampler.samples
            ),
            "background_usage_max": max(
                background_usage_by_sample_id[sample.sample_id]
                for sample in sampler.samples
            ),
            "donor_usage_by_bank_factor": {
                bank["bank_fingerprint"]: {
                    factor: donor_usage_by_bank_factor[
                        (bank["bank_fingerprint"], factor)
                    ]
                    for factor in FACTORS
                }
                for bank in donor_banks
            },
            "start_index": start_index,
            "stop_index_exclusive": stop,
            "requested_sample_count": stop - start_index,
            "run_seed": int(config["seed"]),
            "run_config_fingerprint": stable_digest(config),
            "run_config": config,
            "placement_transform": {
                "policy": placement_transform_policy,
                "policy_fingerprint": placement_transform_policy_fingerprint,
            },
            "surface_asset_geometry": sampler.surface_asset_geometry_summary,
            "eafd_level_counts": dict(sorted(level_counts.items())),
            "scoring_policy": dict(config["scoring"]),
            "label_consistency": {
                "policy": label_consistency_policy,
                "exhausted_overlap_recovery": {
                    "policy_id": "exhausted_overlap_valid_candidate_translation_v1",
                    "accepted_sample_count": exhausted_overlap_recovery_count,
                    "maximum_candidate_replays": 8,
                    "maximum_full_recompositions_per_candidate": 8,
                    "accepted_attempt_definition": "source_recipe_attempt",
                },
                "retention_target_policy": dict(
                    config["synthesis"]["retention_targets"]
                ),
                "retention_target_profile_counts": dict(
                    sorted(retention_target_profile_counts.items())
                ),
                "retention_target_surface_factor_counts": {
                    factor: retention_target_surface_factor_counts[factor]
                    for factor in ("F", "G", "D")
                },
                "retention_target_pattern_counts": dict(
                    sorted(retention_target_pattern_counts.items())
                ),
                "retained_injected_pattern_counts": dict(
                    sorted(retained_injected_pattern_counts.items())
                ),
                "accepted_attempt_histogram": {
                    str(attempt): count
                    for attempt, count in sorted(
                        accepted_attempt_histogram.items()
                    )
                },
                "accepted_attempt_histogram_by_profile": {
                    profile: {
                        str(attempt): accepted_attempt_histogram_by_profile[
                            (profile, attempt)
                        ]
                        for attempt in sorted(
                            candidate_attempt
                            for candidate_profile, candidate_attempt in (
                                accepted_attempt_histogram_by_profile
                            )
                            if candidate_profile == profile
                        )
                    }
                    for profile in sorted(retention_target_profile_counts)
                },
                "retried_sample_count": retried_sample_count,
                "rejected_attempt_count": rejected_attempt_count,
                "composition_evaluation_count": composition_evaluation_count,
                "rejected_composition_evaluation_count": (
                    rejected_composition_evaluation_count
                ),
                "retry_recovery": {
                    "policy": retry_recovery_policy,
                    "accepted_sample_count": retry_recovery_accepted_count,
                    "accepted_sample_count_by_profile": dict(
                        sorted(retry_recovery_accepted_by_profile.items())
                    ),
                },
                "appearance_support_rejection_reason_counts": dict(
                    sorted(appearance_support_rejection_counts.items())
                ),
                "surface_geometry_rejection_reason_counts": dict(
                    sorted(surface_geometry_rejection_counts.items())
                ),
                "decomposed_c_surface_relation": {
                    "policy": copy.deepcopy(
                        label_consistency_policy[
                            "decomposed_c_surface_relation"
                        ]
                    ),
                    "reference": (
                        "retained_injected_C_vs_retained_injected_"
                        "F_union_G_union_D"
                    ),
                    "accepted_mode_counts": {
                        mode: int(c_surface_relation_mode_counts[mode])
                        for mode in (
                            "overlap",
                            "adjacent",
                            "independent",
                            "not_applicable",
                        )
                    },
                    "applicable_sample_count": (
                        c_surface_relation_applicable_count
                    ),
                    "coupled_sample_count": c_surface_relation_coupled_count,
                    "coupled_fraction_of_applicable": (
                        c_surface_relation_coupled_count
                        / float(c_surface_relation_applicable_count)
                        if c_surface_relation_applicable_count
                        else None
                    ),
                    "actual_surface_boundary_c_translation": {
                        "policy_id": label_consistency_policy[
                            "decomposed_c_surface_relation"
                        ]["proposal_policy_id"],
                        "maximum_candidate_checks_per_evaluation": (
                            _ADJACENT_BOUNDARY_PROPOSAL_MAXIMUM_CANDIDATE_CHECKS
                        ),
                        "evaluation_count": (
                            boundary_c_translation_evaluation_count
                        ),
                        "accepted_sample_count": (
                            boundary_c_translation_accepted_count
                        ),
                    },
                    "rejection_reason_counts": dict(
                        sorted(c_surface_relation_rejection_counts.items())
                    ),
                    "accepted_metrics_by_mode": {
                        mode: {
                            "c_overlap_fraction": _distribution_summary(
                                accepted_c_surface_overlap_fractions[mode]
                            ),
                            "minimum_gap_fraction": _distribution_summary(
                                accepted_c_surface_minimum_gap_fractions[mode]
                            ),
                            "c_near_surface_fraction": _distribution_summary(
                                accepted_c_surface_near_fractions[mode]
                            ),
                            "major_component_maximum_minimum_gap_fraction": (
                                _distribution_summary(
                                    accepted_c_surface_major_component_gap_fractions[
                                        mode
                                    ]
                                )
                            ),
                        }
                        for mode in ("overlap", "adjacent", "independent")
                    },
                },
                "native_c_geometry_support": {
                    "policy": copy.deepcopy(
                        SURFACE_ATLAS_MANIFEST_POLICY["c_geometry"]
                    ),
                    "candidate_count": (
                        native_c_geometry_support_candidate_count
                    ),
                    "cleared_for_retry_count": (
                        native_c_geometry_support_clear_retry_count
                    ),
                    "rejection_reason_counts": dict(
                        sorted(
                            native_c_geometry_support_rejection_counts.items()
                        )
                    ),
                    "outside_support_fraction": _distribution_summary(
                        native_c_geometry_support_outside_fractions
                    ),
                },
                "accepted_preobservation_appearance_support": {
                    "eafd_delta_e_support_fraction": _distribution_summary(
                        accepted_eafd_delta_e_support_fractions
                    ),
                    "eafd_delta_e_support_fraction_by_level": {
                        level: _distribution_summary(
                            accepted_eafd_delta_e_support_by_level[level]
                        )
                        for level in ("L", "M", "H")
                    },
                    "eafd_delta_e_support_fraction_by_profile": {
                        profile: _distribution_summary(values)
                        for profile, values in sorted(
                            accepted_eafd_delta_e_support_by_profile.items()
                        )
                    },
                    "factor_strength_support_fraction": {
                        factor: _distribution_summary(
                            accepted_factor_strength_support_fractions[factor]
                        )
                        for factor in FACTORS
                    },
                    "factor_delta_e_support_fraction": {
                        factor: _distribution_summary(
                            accepted_factor_delta_e_support_fractions[factor]
                        )
                        for factor in FACTORS
                    },
                },
                "accepted_postseal_appearance_support": {
                    "reference": "final_written_8bit_rgb_vs_observed_clean_background",
                    "visibility_support_domain": (
                        "full_c_plus_unfeathered_surface_core"
                    ),
                    "eafd_delta_e_support_fraction": _distribution_summary(
                        accepted_postseal_eafd_delta_e_support_fractions
                    ),
                    "eafd_full_mask_delta_e_support_fraction": (
                        _distribution_summary(
                            accepted_postseal_eafd_full_delta_e_support_fractions
                        )
                    ),
                    "eafd_visibility_evaluated_fraction": _distribution_summary(
                        accepted_postseal_eafd_visibility_domain_fractions
                    ),
                    "eafd_delta_e_support_fraction_by_level": {
                        level: _distribution_summary(
                            accepted_postseal_eafd_delta_e_support_by_level[level]
                        )
                        for level in ("L", "M", "H")
                    },
                    "eafd_delta_e_support_fraction_by_profile": {
                        profile: _distribution_summary(values)
                        for profile, values in sorted(
                            accepted_postseal_eafd_delta_e_support_by_profile.items()
                        )
                    },
                    "factor_delta_e_support_fraction": {
                        factor: _distribution_summary(
                            accepted_postseal_factor_delta_e_support_fractions[factor]
                        )
                        for factor in FACTORS
                    },
                    "factor_full_mask_delta_e_support_fraction": {
                        factor: _distribution_summary(
                            accepted_postseal_factor_full_delta_e_support_fractions[
                                factor
                            ]
                        )
                        for factor in FACTORS
                    },
                    "factor_visibility_evaluated_fraction": {
                        factor: _distribution_summary(
                            accepted_postseal_factor_visibility_domain_fractions[
                                factor
                            ]
                        )
                        for factor in FACTORS
                    },
                },
                "accepted_retained_injected_surface_union_geometry": {
                    "maximum_component_feret_fraction_output_diagonal": (
                        _distribution_summary(
                            accepted_surface_union_feret_fractions
                        )
                    ),
                    "surface_atlas_center_error_pixels": (
                        _distribution_summary(
                            accepted_surface_atlas_center_errors
                        )
                    ),
                    "surface_atlas_roi_to_specimen_diameter_ratio": (
                        _distribution_summary(
                            accepted_surface_atlas_roi_to_specimen_ratios
                        )
                    ),
                    "surface_atlas_recipient_surface_uncovered_pixel_count": (
                        _distribution_summary(
                            accepted_surface_atlas_uncovered_pixel_counts
                        )
                    ),
                    "surface_atlas_recipient_surface_uncovered_fraction": (
                        _distribution_summary(
                            accepted_surface_atlas_uncovered_fractions
                        )
                    ),
                },
                "maximum_accepted_attempt": max(
                    accepted_attempt_histogram, default=0
                ),
                "retained_injected_pixel_count": (
                    retained_injected_pixel_count
                ),
                "unretained_injected_pixel_count_clipped": (
                    clipped_unretained_injected_pixel_count
                ),
                "post_observation_preseal_outside_retained_eafd_pixel_count": (
                    post_observation_preseal_outside_pixel_count
                ),
                "post_observation_postseal_outside_retained_eafd_pixel_count": (
                    post_observation_postseal_outside_pixel_count
                ),
            },
            "placement_geometry": {
                "policy": {
                    "surface_asset_locality_policy_id": config["synthesis"]
                    ["retention_targets"]["surface_asset_locality_policy_id"],
                    "surface_atlas_center_policy_id": (
                        "recipient_specimen_bbox_center_parity_aware_v2"
                    ),
                    "surface_atlas_roi_policy_id": (
                        "overscanned_smallest_covering_bucket_for_recipient_specimen_bbox_v1"
                    ),
                    "asset_count_by_profile": copy.deepcopy(
                        config["synthesis"]["retention_targets"]
                        ["asset_count_by_profile"]
                    ),
                    "placement_transform_policy_id": (
                        placement_transform_policy["policy_id"]
                    ),
                    "local_c_factor_patch_geometry_policy_id": (
                        placement_transform_policy[
                            "local_c_factor_patch_geometry"
                        ]["policy_id"]
                    ),
                    "c_with_surface_minimum_roi_size_pixels": (
                        placement_transform_policy[
                            "local_c_factor_patch_geometry"
                        ]["c_with_surface_minimum_roi_size_pixels"]
                    ),
                },
                "accepted_placement_count_by_profile": {
                    profile: {
                        str(count): accepted_placement_count_by_profile[
                            (profile, count)
                        ]
                        for count in sorted(
                            candidate_count
                            for candidate_profile, candidate_count in (
                                accepted_placement_count_by_profile
                            )
                            if candidate_profile == profile
                        )
                    }
                    for profile in sorted(retention_target_profile_counts)
                },
                "accepted_surface_roi_size_counts": {
                    str(size): count
                    for size, count in sorted(
                        accepted_surface_roi_size_counts.items()
                    )
                },
                "accepted_surface_slot_count": accepted_surface_slot_count,
                "accepted_surface_effective_linear_magnification": (
                    {
                        "scope": "legacy_local_surface_assets_only",
                        **_surface_magnification_summary(
                            accepted_surface_effective_linear_magnifications,
                            configured_cap=float(
                                config["synthesis"]["retention_targets"][
                                    "surface_asset_maximum_effective_linear_magnification"
                                ]
                            ),
                        ),
                    }
                ),
                "accepted_surface_atlas_center_error_pixels": (
                    _distribution_summary(accepted_surface_atlas_center_errors)
                ),
                "accepted_surface_atlas_roi_to_specimen_diameter_ratio": (
                    _distribution_summary(
                        accepted_surface_atlas_roi_to_specimen_ratios
                    )
                ),
                "accepted_surface_atlas_recipient_surface_uncovered_pixel_count": (
                    _distribution_summary(
                        accepted_surface_atlas_uncovered_pixel_counts
                    )
                ),
                "accepted_surface_atlas_recipient_surface_uncovered_fraction": (
                    _distribution_summary(
                        accepted_surface_atlas_uncovered_fractions
                    )
                ),
            },
            "local_luminance_auxiliary": {
                "policy": dict(
                    config["harmonization"]["local_luminance_auxiliary"]
                ),
                "resolved_mode_counts": dict(
                    sorted(luminance_mode_counts.items())
                ),
                "selected_for_reinforcement_count": (
                    luminance_selected_reinforcement_count
                ),
                "effect_applied_count": luminance_effect_applied_count,
                "active_pixel_count": luminance_active_pixels,
                "support_pixel_count": luminance_support_pixels,
                "realized_added_delta_lstar_max": luminance_added_delta_max,
                "realized_added_delta_lstar_mean_over_support": (
                    luminance_added_delta_sum / luminance_support_pixels
                    if luminance_support_pixels
                    else 0.0
                ),
                "headroom_limited_pixel_count": (
                    luminance_headroom_limited_pixels
                ),
            },
            "device": str(compositor.device),
            "batch_size": batch_size,
            "harmonization": dict(config["harmonization"]),
        }
        if writer is None:  # pragma: no cover - range validation guarantees output
            raise RuntimeError("no synthetic records were generated")
        final_path = writer.close(summary)
        summary["output_root"] = final_path.as_posix()
        return summary
    except BaseException as error:
        writer.abort(error=error, context={
            "stage": "record_or_summary", "batch_indices": indices,
        })
        raise
