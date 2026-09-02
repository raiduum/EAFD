from __future__ import annotations

from collections import Counter
import copy
from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .assets import (
    ASSET_BANK_SCHEMA_VERSION,
    asset_bank_fingerprint,
    build_asset_bank,
)
from .background_index import (
    BACKGROUND_MANIFEST_SCHEMA,
    resolve_background_manifest_roots,
    validate_background_manifest,
)
from .backgrounds import BackgroundStore, CleanBackgroundStore
from .compositor import AssetTensorStore, BatchCompositor
from .constants import FACTORS, SPECIMEN_ROI_POLICY
from .evidence import score_synthetic_masks
from .errors import InputContractError
from .indexer import index_raw_folder
from .recipe import RecipeSampler, SampleRecipe
from .records import AssetRecord, BackgroundSampleRecord, RawSampleRecord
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
            f"{ASSET_BANK_SCHEMA_VERSION}"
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
        record = AssetRecord.from_dict(item)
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
        if record.primary_factor == "C":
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
        if record.asset_kind not in {"factor_patch", "composite_patch"}:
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
            "contract": "eafd.recipe_config.v5",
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
    # Retry/exhaustion and post-score appearance clipping must not perturb the
    # deterministic candidate stream for a synthetic index.  In particular,
    # increasing the retry cap preserves candidates for all existing attempts.
    synthesis = copy.deepcopy(synthesis)
    synthesis.pop("label_consistency", None)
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
            "contract": "eafd.composition_recipe_config.v4",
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
                "asset_count": len(manifest["assets"]),
            }
        )
    donor_set_fingerprint = stable_digest(
        {
            "contract": "eafd.donor_bank_set.v1",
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
    rgb, luminance_metadata = compositor.finalize(
        composite, scoring_results
    )
    outputs["rgb"] = rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    outputs["scoring"] = scoring_results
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


def _inject_result_acceptance(
    recipe: SampleRecipe, result: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    """Evaluate the fixed retention target against injected evidence only."""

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
    }


def _inject_result_is_accepted(
    recipe: SampleRecipe, result: dict[str, Any]
) -> bool:
    """Require every fixed target factor to survive four-factor scoring."""

    accepted, _ = _inject_result_acceptance(recipe, result)
    return accepted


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
    pending = list(range(len(indices)))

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
            accepted = recipe.synthesis_mode == "no_injection" or (
                recipe.synthesis_mode == "inject"
                and _inject_result_is_accepted(recipe, result)
            )
            if accepted:
                results_by_position[original_position] = result
                continue

            next_attempt = int(recipe.attempt) + 1
            if next_attempt >= max_inject_attempts:
                scoring = result["scoring"]
                _, acceptance = _inject_result_acceptance(recipe, result)
                diagnostic = {
                    "synthetic_id": recipe.synthetic_id,
                    "synthetic_index": recipe.synthetic_index,
                    "background_sample_id": recipe.background_sample_id,
                    "attempts_evaluated": max_inject_attempts,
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
                }
                raise InputContractError(
                    "INJECT_RETRY_EXHAUSTED: "
                    + str(diagnostic)
                )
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
            "contract": "eafd.synthesis_namespace.v6",
            "background_dataset_fingerprint": background_dataset_fingerprint,
            "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
            "recipe_config_fingerprint": recipe_config_fingerprint,
        }
    )
    sampling_namespace_fingerprint = stable_digest(
        {
            "contract": "eafd.composition_sampling_namespace.v4",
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
    maximum_inject_attempts = int(
        label_consistency_policy["max_inject_attempts"]
    )
    writer: AsyncRunWriter | None = None
    level_counts: Counter[str] = Counter()
    donor_usage_by_bank_factor: Counter[tuple[str, str]] = Counter()
    background_usage_by_sample_id: Counter[str] = Counter()
    accepted_attempt_histogram: Counter[int] = Counter()
    accepted_attempt_histogram_by_profile: Counter[tuple[str, int]] = Counter()
    retention_target_profile_counts: Counter[str] = Counter()
    retention_target_surface_factor_counts: Counter[str] = Counter()
    accepted_placement_count_by_profile: Counter[tuple[str, int]] = Counter()
    accepted_surface_roi_size_counts: Counter[int] = Counter()
    accepted_surface_slot_count = 0
    accepted_surface_periphery_slot_count = 0
    c_surface_spatial_coupling_applied_count = 0
    retained_injected_pattern_counts: Counter[str] = Counter()
    retried_sample_count = 0
    rejected_attempt_count = 0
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
        except BaseException:
            if writer is not None:
                writer.abort()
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
            background_usage_by_sample_id[recipe.background_sample_id] += 1
            accepted_attempt_histogram[int(recipe.attempt)] += 1
            accepted_attempt_histogram_by_profile[
                (recipe.retention_target.profile, int(recipe.attempt))
            ] += 1
            retention_target_profile_counts[
                recipe.retention_target.profile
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
            accepted_surface_periphery_slot_count += int(
                recipe.surface_periphery_slot_count
            )
            c_surface_spatial_coupling_applied_count += int(
                recipe.c_surface_spatial_coupling_applied
            )
            accepted_surface_roi_size_counts.update(
                placement.roi_size
                for placement in accepted_surface_placements
            )
            if recipe.retention_target.surface_factor is not None:
                retention_target_surface_factor_counts[
                    recipe.retention_target.surface_factor
                ] += 1
            rejected_attempt_count += int(recipe.attempt)
            retried_sample_count += int(recipe.attempt > 0)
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
                "schema_version": "eafd.synthetic_record.v7",
                "synthetic_id": recipe.synthetic_id,
                "synthetic_index": synthetic_index,
                "background_sample_id": recipe.background_sample_id,
                "background_dataset_fingerprint": (
                    background_dataset_fingerprint
                ),
                "background_manifest_sha256": background_manifest_sha256,
                "background_clean_policy": clean_policy,
                "donor_bank_set_fingerprint": donor_bank_set_fingerprint,
                "source_declared_clean": bool(result["verified_clean"]),
                "source_clean_provenance": (
                    clean_policy
                    if bool(result["verified_clean"])
                    else "annotated_damage_present"
                ),
                "synthesis_mode": recipe.synthesis_mode,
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
                    "accepted_attempt": int(recipe.attempt),
                    "attempts_evaluated": int(recipe.attempt) + 1,
                    "rejected_attempt_count": int(recipe.attempt),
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
            if writer is None:
                writer = AsyncRunWriter(
                    output_root,
                    workers=int(config["synthesis"]["writer_workers"]),
                    image_format=str(config["synthesis"]["output_image_format"]),
                    mask_polarity=str(config["synthesis"]["output_mask_polarity"]),
                )
            try:
                writer.submit(
                    record=record,
                    rgb=result["rgb"],
                    factor_masks=scoring["retained_factor_masks"],
                    factor_levels=scoring["factor_levels"],
                    total_mask=scoring["eafd_mask"],
                    total_level=eafd_level,
                )
            except BaseException:
                writer.abort()
                raise

    summary = {
        "schema_version": "eafd.synthesis_run_summary.v7",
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
        "surface_asset_geometry": sampler.surface_asset_geometry_summary,
        "eafd_level_counts": dict(sorted(level_counts.items())),
        "scoring_policy": dict(config["scoring"]),
        "label_consistency": {
            "policy": label_consistency_policy,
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
                key: copy.deepcopy(
                    config["synthesis"]["retention_targets"][key]
                )
                for key in (
                    "asset_count_by_profile",
                    "surface_target_scale_fractions",
                    "surface_target_scale_probabilities",
                    "surface_target_minimum_total_roi_area_fraction_by_factor",
                    "surface_target_minimum_center_distance_fraction",
                    "surface_target_periphery_probability",
                    "surface_target_periphery_band_fraction",
                    "c_surface_spatial_coupling_probability",
                    "c_surface_spatial_coupling_distance_fraction",
                )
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
            "accepted_surface_periphery_slot_count": (
                accepted_surface_periphery_slot_count
            ),
            "c_surface_spatial_coupling_applied_count": (
                c_surface_spatial_coupling_applied_count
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
