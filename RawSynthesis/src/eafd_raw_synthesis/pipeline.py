from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .assets import build_asset_bank
from .backgrounds import BackgroundStore
from .compositor import AssetTensorStore, BatchCompositor
from .constants import FACTORS, NONCRACK_FACTORS
from .evidence import classify_visible_evidence
from .errors import InputContractError
from .indexer import index_raw_folder
from .recipe import RecipeSampler, SampleRecipe
from .records import AssetRecord, RawSampleRecord
from .utils import read_json
from .writer import AsyncRunWriter


def _validate_asset_manifest(
    asset_manifest: dict[str, Any],
    raw_manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    if asset_manifest.get("schema_version") != "eafd.factor_asset_bank.v2":
        raise InputContractError(
            "relative color harmonization requires factor asset bank v2; "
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    work = Path(work_root)
    work.mkdir(parents=True, exist_ok=True)
    raw_manifest_path = work / "raw_manifest.json"
    raw_manifest = index_raw_folder(
        raw_root, config=config, manifest_path=raw_manifest_path
    )
    asset_root = work / "asset_bank"
    asset_manifest = build_asset_bank(
        raw_manifest, output_root=asset_root, config=config
    )
    return raw_manifest, asset_manifest


def _evaluate_result(
    factor_masks: np.ndarray,
    *,
    source_verified_clean: bool,
    recipe: SampleRecipe,
    config: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    mapping = {factor: factor_masks[index] for index, factor in enumerate(FACTORS)}
    requested = (
        "definite" if recipe.requested_evidence_level == "definite" else None
    )
    evidence = classify_visible_evidence(
        mapping,
        source_verified_clean=source_verified_clean,
        policy=config["evidence"],
        requested_level=requested,
    )
    noncrack_visible = any(mapping[factor].any() for factor in NONCRACK_FACTORS)
    accepted = True
    if recipe.requested_evidence_level == "definite":
        accepted = (
            evidence["early_freeze_evidence_level"] == "definite"
            and noncrack_visible
        )
        if evidence["early_freeze_evidence_level"] == "definite" and not noncrack_visible:
            evidence.update(
                {
                    "early_freeze_evidence_level": "unknown",
                    "damage_classification_target": None,
                    "damage_classification_basis": "requested_definite_companion_missing",
                }
            )
    return evidence, accepted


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
    asset_root = Path(asset_bank_root)
    asset_manifest = read_json(asset_root / "asset_manifest.json")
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
    writer = AsyncRunWriter(
        output_root,
        workers=int(config["synthesis"]["writer_workers"]),
        image_format=str(config["synthesis"]["output_image_format"]),
        mask_polarity=str(config["synthesis"]["output_mask_polarity"]),
    )
    evidence_counts: Counter[str] = Counter()
    review_count = 0
    batch_size = int(config["synthesis"]["batch_size"])
    maximum_retries = int(config["synthesis"]["max_recipe_retries"])

    for batch_start in range(start_index, stop, batch_size):
        indices = list(range(batch_start, min(stop, batch_start + batch_size)))
        recipes = [sampler.sample(index) for index in indices]
        outputs = _compose_batch(
            recipes, backgrounds=backgrounds, compositor=compositor
        )
        for position, synthetic_index in enumerate(indices):
            recipe = recipes[position]
            result = {key: value[position] for key, value in outputs.items()}
            evidence, accepted = _evaluate_result(
                result["combined_factor_masks"],
                source_verified_clean=bool(result["verified_clean"]),
                recipe=recipe,
                config=config,
            )
            attempt = 0
            while not accepted and attempt < maximum_retries:
                attempt += 1
                retry_recipe = sampler.sample(
                    synthetic_index,
                    attempt=attempt,
                    requested_level_override=recipe.requested_evidence_level,
                )
                retry_outputs = _compose_batch(
                    [retry_recipe], backgrounds=backgrounds, compositor=compositor
                )
                retry_result = {key: value[0] for key, value in retry_outputs.items()}
                retry_evidence, retry_accepted = _evaluate_result(
                    retry_result["combined_factor_masks"],
                    source_verified_clean=bool(retry_result["verified_clean"]),
                    recipe=retry_recipe,
                    config=config,
                )
                recipe, result, evidence, accepted = (
                    retry_recipe,
                    retry_result,
                    retry_evidence,
                    retry_accepted,
                )
            constraint_status = "accepted" if accepted else "review"
            review_count += int(not accepted)
            level = str(evidence["early_freeze_evidence_level"])
            evidence_counts[level] += 1
            factor_counts = {
                factor: int(np.count_nonzero(result["combined_factor_masks"][index]))
                for index, factor in enumerate(FACTORS)
            }
            record = {
                "schema_version": "eafd.synthetic_record.v1",
                "synthetic_id": recipe.synthetic_id,
                "synthetic_index": synthetic_index,
                "background_sample_id": recipe.background_sample_id,
                "source_verified_clean": bool(result["verified_clean"]),
                "requested_evidence_level": recipe.requested_evidence_level,
                "early_freeze_evidence_level": level,
                "damage_classification_target": evidence[
                    "damage_classification_target"
                ],
                "damage_classification_basis": evidence[
                    "damage_classification_basis"
                ],
                "connected_microcrack_evidence": evidence[
                    "connected_microcrack_evidence"
                ],
                "constraint_status": constraint_status,
                "generation_attempt_count": attempt + 1,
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
                    np.count_nonzero(result["final_total_mask"])
                ),
                "recipe": recipe.to_dict(),
            }
            writer.submit(
                record=record,
                rgb=result["rgb"],
                factor_masks=result["combined_factor_masks"],
                total_mask=result["final_total_mask"],
            )

    summary = {
        "schema_version": "eafd.synthesis_run_summary.v1",
        "raw_dataset_fingerprint": raw["dataset_fingerprint"],
        "asset_config_fingerprint": asset_manifest["asset_config_fingerprint"],
        "start_index": start_index,
        "stop_index_exclusive": stop,
        "requested_sample_count": stop - start_index,
        "review_count": review_count,
        "evidence_counts": dict(sorted(evidence_counts.items())),
        "device": str(compositor.device),
        "batch_size": batch_size,
        "harmonization": dict(config["harmonization"]),
    }
    final_path = writer.close(summary)
    summary["output_root"] = final_path.as_posix()
    return summary
