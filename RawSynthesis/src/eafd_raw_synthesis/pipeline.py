from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .assets import build_asset_bank
from .backgrounds import BackgroundStore
from .compositor import AssetTensorStore, BatchCompositor
from .constants import FACTORS, SPECIMEN_ROI_POLICY
from .evidence import score_synthetic_masks
from .errors import InputContractError
from .indexer import index_raw_folder
from .recipe import RecipeSampler, SampleRecipe
from .records import AssetRecord, RawSampleRecord
from .utils import read_json, sha256_file, stable_digest
from .writer import AsyncRunWriter


def _validate_asset_manifest(
    asset_manifest: dict[str, Any],
    raw_manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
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
    if asset_manifest.get("schema_version") != "eafd.factor_asset_bank.v3":
        raise InputContractError(
            "the four-factor contract requires factor asset bank v3; "
            "run build-assets again"
        )
    if asset_manifest.get("raw_dataset_fingerprint") != raw_manifest.get(
        "dataset_fingerprint"
    ):
        raise InputContractError(
            "factor asset bank belongs to a different Raw dataset; "
            "run build-assets again"
        )
    if asset_manifest.get("factor_order") != list(FACTORS):
        raise InputContractError(
            "factor asset order is incompatible with this pipeline; "
            "run build-assets again"
        )
    if asset_manifest.get("source_annotation_manifest_sha256") != raw_manifest.get(
        "annotation_manifest_sha256"
    ):
        raise InputContractError(
            "factor asset bank uses a different annotation manifest; "
            "run build-assets again"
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
    return composite.cpu_numpy()


def generate_dataset(
    raw_manifest: str | Path | dict[str, Any],
    asset_bank_root: str | Path,
    output_root: str | Path,
    *,
    config: dict[str, Any],
    start_index: int = 0,
    count: int | None = None,
) -> dict[str, Any]:
    raw = read_json(raw_manifest) if isinstance(raw_manifest, (str, Path)) else raw_manifest
    asset_root = Path(asset_bank_root).resolve()
    asset_manifest_path = asset_root / "asset_manifest.json"
    asset_manifest = read_json(asset_manifest_path)
    _validate_asset_manifest(asset_manifest, raw, config)
    samples = [RawSampleRecord.from_dict(item) for item in raw["samples"]]
    assets = [AssetRecord.from_dict(item) for item in asset_manifest["assets"]]
    sampler = RecipeSampler(
        samples,
        assets,
        dataset_fingerprint=raw["dataset_fingerprint"],
        config=config,
    )
    stop = sampler.total_samples if count is None else min(
        sampler.total_samples, start_index + int(count)
    )
    if not 0 <= start_index < stop <= sampler.total_samples:
        raise ValueError("requested synthetic index range is empty or invalid")
    backgrounds = BackgroundStore(
        raw["raw_root"],
        samples,
        output_height=int(config["synthesis"]["output_height"]),
        output_width=int(config["synthesis"]["output_width"]),
        index_config=config["index"],
        cache_items=max(16, int(config["synthesis"]["batch_size"]) * 4),
    )
    tensor_assets = AssetTensorStore(
        asset_root,
        assets,
        cache_items=int(config["synthesis"]["asset_cache_items"]),
    )
    compositor = BatchCompositor(tensor_assets, config=config)
    writer: AsyncRunWriter | None = None
    level_counts: Counter[str] = Counter()
    batch_size = int(config["synthesis"]["batch_size"])

    for batch_start in range(start_index, stop, batch_size):
        indices = list(range(batch_start, min(stop, batch_start + batch_size)))
        try:
            recipes = [sampler.sample(index) for index in indices]
            outputs = _compose_batch(
                recipes, backgrounds=backgrounds, compositor=compositor
            )
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        for position, synthetic_index in enumerate(indices):
            recipe = recipes[position]
            result = {key: value[position] for key, value in outputs.items()}
            try:
                scoring = _evaluate_result(
                    result,
                    recipe=recipe,
                    config=config,
                )
            except BaseException:
                if writer is not None:
                    writer.abort()
                raise
            gated_visible_contributor_scores = result[
                "visible_source_factor_scores"
            ]
            eafd_level = scoring["eafd_level"]
            level_counts[eafd_level or "omitted_below_0.25"] += 1
            factor_counts = {
                factor: int(
                    np.count_nonzero(scoring["retained_factor_masks"][index])
                )
                for index, factor in enumerate(FACTORS)
            }
            record = {
                "schema_version": "eafd.synthetic_record.v2",
                "synthetic_id": recipe.synthetic_id,
                "synthetic_index": synthetic_index,
                "background_sample_id": recipe.background_sample_id,
                "source_verified_clean": bool(result["verified_clean"]),
                "synthesis_mode": recipe.synthesis_mode,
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
        "schema_version": "eafd.synthesis_run_summary.v2",
        "raw_dataset_fingerprint": raw["dataset_fingerprint"],
        "source_annotation_manifest_sha256": raw[
            "annotation_manifest_sha256"
        ],
        "asset_manifest_sha256": sha256_file(asset_manifest_path),
        "asset_config_fingerprint": asset_manifest["asset_config_fingerprint"],
        "start_index": start_index,
        "stop_index_exclusive": stop,
        "requested_sample_count": stop - start_index,
        "run_seed": int(config["seed"]),
        "run_config_fingerprint": stable_digest(config),
        "run_config": config,
        "eafd_level_counts": dict(sorted(level_counts.items())),
        "scoring_policy": dict(config["scoring"]),
        "device": str(compositor.device),
        "batch_size": batch_size,
        "harmonization": dict(config["harmonization"]),
    }
    if writer is None:  # pragma: no cover - range validation guarantees output
        raise RuntimeError("no synthetic records were generated")
    final_path = writer.close(summary)
    summary["output_root"] = final_path.as_posix()
    return summary
