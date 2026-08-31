from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from eafd_raw_synthesis.constants import (
    FACTORS,
    OVERALL_MASK,
    SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256,
    SPECIMEN_ROI_POLICY,
)
from eafd_raw_synthesis.evidence import aggregate_score, area_score, score_level
from eafd_raw_synthesis.specimen_roi import (
    load_production_specimen_roi,
    production_roi_runtime,
    specimen_roi_sha256,
)
from eafd_raw_synthesis.utils import stable_digest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rgb(path: Path, width: int = 96, height: int = 96) -> None:
    yy, xx = np.mgrid[:height, :width]
    base = 150 + ((xx + yy) % 21)
    rgb = np.stack((base, base, base), axis=2).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def write_mask(path: Path, binary: np.ndarray) -> None:
    values = np.where(binary, 0, 255).astype(np.uint8)
    Image.fromarray(np.repeat(values[:, :, None], 3, axis=2), mode="RGB").save(path)


def write_complete_sample(
    root: Path,
    sample_id: str,
    *,
    copy_index: int | None = None,
    factor_masks: dict[str, np.ndarray] | None = None,
    c_score: float = 0.50,
    width: int = 96,
    height: int = 96,
) -> None:
    suffix = "" if copy_index is None else f"({copy_index})"
    raw_filename = f"{sample_id}{suffix}.png"
    raw_path = root / raw_filename
    write_rgb(raw_path, width=width, height=height)
    production_roi = load_production_specimen_roi(
        raw_path, expected_size=(width, height)
    )
    specimen_pixels = int(production_roi.sum())
    roi_path = root / f"{sample_id}_specimen_roi.png"
    Image.fromarray(production_roi.astype(np.uint8) * 255, mode="L").save(roi_path)
    production_roi_path = root / ".eafd_batch" / "production_nominal_roi_v1" / (
        f"{Path(raw_filename).stem}.png"
    )
    production_roi_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        production_roi.astype(np.uint8) * 255,
        mode="L",
    ).save(production_roi_path)
    empty = np.zeros((height, width), dtype=bool)
    supplied = {
        factor: (
            np.asarray((factor_masks or {}).get(factor, empty), dtype=bool).copy()
            & production_roi
        )
        for factor in FACTORS
    }
    supplied["F"] |= supplied["D"]
    dependency_attestation = json.dumps(
        {
            "deepcrack": {
                "score": c_score if supplied["C"].any() else 0.0,
                "raw_sha256": _sha256(raw_path),
                "width": width,
                "height": height,
            },
            "dino": {
                "raw_sha256": _sha256(raw_path),
                "width": width,
                "height": height,
                "specimen_roi_path": roi_path.resolve().as_posix(),
                "specimen_roi_sha256": _sha256(roi_path),
            },
            "pipeline": {
                "artifacts": {
                    "specimen_roi": {
                        "sha256": SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256,
                    }
                },
                "runtime": production_roi_runtime(),
            },
            "production_roi": {
                "policy_id": "production_nominal_radial_ellipse_v1",
                "generator_policy_fingerprint": stable_digest(
                    SPECIMEN_ROI_POLICY
                ),
                "producer_runtime": production_roi_runtime(),
                "producer_runtime_fingerprint": stable_digest(
                    production_roi_runtime()
                ),
                "producer_runtime_authority": "annotation_pipeline_runtime",
                "generator_source_sha256": (
                    SPECIMEN_ROI_ANNOTATION_SOURCE_SHA256
                ),
                "path": production_roi_path.relative_to(root).as_posix(),
                "file_sha256": _sha256(production_roi_path),
                "canonical_sha256": specimen_roi_sha256(production_roi),
                "pixel_count": specimen_pixels,
                "raw_sha256": _sha256(raw_path),
                "width": width,
                "height": height,
            },
        },
        sort_keys=True,
    )
    factor_scores = {
        "C": c_score if supplied["C"].any() else 0.0,
        **{
            factor: area_score(
                float(np.count_nonzero(supplied[factor])) / specimen_pixels,
                factor,
            )
            for factor in ("F", "G", "D")
        },
    }
    if score_level(factor_scores["D"]) and not score_level(factor_scores["F"]):
        factor_scores["F"] = 0.25
    retained = {
        factor: supplied[factor] if score_level(factor_scores[factor]) else empty
        for factor in FACTORS
    }
    eafd_score = aggregate_score(factor_scores)
    retained[OVERALL_MASK] = np.logical_or.reduce(
        [retained[factor] for factor in FACTORS]
    )
    scores = {**factor_scores, OVERALL_MASK: eafd_score}
    rows: list[dict[str, object]] = []
    for factor in (*FACTORS, OVERALL_MASK):
        score = scores[factor]
        level = score_level(score)
        mask_filename = f"{sample_id}_{factor}_{level}.png" if level else ""
        binary = retained[factor]
        if level:
            write_mask(root / mask_filename, binary)
        candidate = supplied.get(factor, binary)
        _, emitted_components = ndimage.label(
            binary, structure=np.ones((3, 3), dtype=np.uint8)
        )
        _, candidate_components = ndimage.label(
            candidate, structure=np.ones((3, 3), dtype=np.uint8)
        )
        rows.append(
            {
                "raw_filename": raw_filename,
                "raw_width": width,
                "raw_height": height,
                "raw_source_sha256": _sha256(raw_path),
                "factor": factor,
                "score": score,
                "level": level or "",
                "status": "staged" if level else "omitted_below_0.25",
                "mask_filename": mask_filename,
                "mask_sha256": _sha256(root / mask_filename) if level else "",
                "emitted_black_pixel_count": int(binary.sum()) if level else 0,
                "emitted_black_pixel_ratio_specimen": (
                    float(binary.sum()) / specimen_pixels if level else 0.0
                ),
                "emitted_connected_component_count": int(emitted_components),
                "candidate_black_pixel_count": int(candidate.sum()),
                "candidate_black_pixel_ratio_specimen": (
                    float(candidate.sum()) / specimen_pixels
                ),
                "candidate_connected_component_count": int(candidate_components),
                "run_id": "test-run",
                "method": "automatic_test",
                "algorithm_version": "test-four-factor-v1",
                "label_provenance_policy": "uniform_automatic_no_reviewed_output_override",
                "pipeline_contract_sha256": "1" * 64,
                "model_policy_sha256": "2" * 64,
                "reference_source_sha256": "",
                "dependency_attestation_json": dependency_attestation,
            }
        )
    manifest_path = root / "EAFD_all_mask_manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest_path.write_text(json.dumps(existing + rows), encoding="utf-8")
