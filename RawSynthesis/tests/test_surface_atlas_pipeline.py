from __future__ import annotations

from dataclasses import replace

import numpy as np

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import FACTORS
from eafd_raw_synthesis.pipeline import (
    _measure_retained_injected_surface_union_geometry,
)
from eafd_raw_synthesis.recipe import (
    PlacementRecipe,
    RetentionTarget,
    SampleRecipe,
)


def _placement(*, center: float = 0.5, kind: str = "surface_atlas"):
    return PlacementRecipe(
        asset_id="atlas-f",
        donor_sample_id="frozen-1",
        semantic_factors=("F", "G"),
        semantic_factor_scores={"F": 0.8, "G": 0.6},
        center_x_fraction=center,
        center_y_fraction=center,
        roi_size=128,
        rotation_degrees=15.0,
        residual_strength=1.0,
        z_order=0,
        asset_kind=kind,
        target_factor="F",
    )


def _recipe(placement: PlacementRecipe) -> SampleRecipe:
    return SampleRecipe(
        synthetic_id="syn-test",
        synthetic_index=0,
        background_sample_id="normal-1",
        synthesis_mode="inject",
        recipe_seed=1,
        attempt=0,
        placements=(placement,),
        observation={},
        retention_target=RetentionTarget(
            policy_id="deterministic_retained_factor_target_v2",
            profile="SURFACE_ONLY",
            surface_factor="F",
            required_factors=("F",),
            forbidden_factors=("C",),
            target_seed=2,
            placement_count=1,
            surface_roi_sizes=(128,),
        ),
    )


def _inputs():
    size = 64
    specimen = np.zeros((size, size), dtype=bool)
    specimen[4:60, 4:60] = True
    factors = np.zeros((len(FACTORS), size, size), dtype=bool)
    # Deliberately specimen-scale: the legacy local-patch Feret gate rejected
    # this valid whole-atlas geometry.
    factors[FACTORS.index("F"), 9:55, 7:57] = True
    result = {
        "surface_mask": specimen,
        "injected_factor_visible": factors.copy(),
        "transformed_source_specimen_domains": specimen[None].copy(),
        "transformed_source_specimen_domain_present": np.asarray(
            [True], dtype=bool
        ),
    }
    scoring = {"retained_factor_masks": factors.copy()}
    config = load_config()
    config["synthesis"]["output_height"] = size
    config["synthesis"]["output_width"] = size
    return result, scoring, config


def test_specimen_scale_surface_union_is_valid_for_centered_atlas() -> None:
    result, scoring, config = _inputs()
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(_placement()),
        config=config,
    )
    assert measured["accepted"] is True
    assert measured["failure_reasons"] == []
    assert measured["surface_atlas_center_error_pixels"] == 0.0
    assert measured["surface_atlas_roi_size"] == 128
    assert measured["expected_surface_atlas_roi_bucket"] == 128
    assert measured["maximum_component_feret_fraction_output_diagonal"] > 0.49
    assert (
        measured[
            "surface_atlas_recipient_surface_uncovered_pixel_count"
        ]
        == 0
    )
    assert (
        measured["surface_atlas_recipient_surface_uncovered_fraction"]
        == 0.0
    )


def test_atlas_alignment_rejects_wrong_center() -> None:
    result, scoring, config = _inputs()
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(_placement(center=0.35)),
        config=config,
    )
    assert measured["accepted"] is False
    assert "surface_atlas_center_mismatch" in measured["failure_reasons"]


def test_atlas_alignment_reports_realized_canvas_parity_center() -> None:
    result, scoring, config = _inputs()
    specimen = np.zeros((64, 64), dtype=bool)
    specimen[4:59, 4:59] = True
    result["surface_mask"] = specimen
    result["transformed_source_specimen_domains"] = specimen[None].copy()
    placement = _placement(center=31.0 / 63.0)
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(placement),
        config=config,
    )
    assert measured["accepted"] is True
    assert measured["specimen_bbox_center_xy"] == [31.0, 31.0]
    assert measured["surface_atlas_requested_center_xy"] == [31.0, 31.0]
    assert measured["surface_atlas_center_xy"] == [31.5, 31.5]
    assert np.isclose(
        measured["surface_atlas_center_error_pixels"],
        np.sqrt(0.5**2 + 0.5**2),
    )
    assert measured["surface_atlas_center_error_pixels"] <= 0.75


def test_atlas_alignment_rejects_legacy_local_surface_patch() -> None:
    result, scoring, config = _inputs()
    result.pop("transformed_source_specimen_domains")
    result.pop("transformed_source_specimen_domain_present")
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(_placement(kind="factor_patch")),
        config=config,
    )
    assert measured["accepted"] is False
    assert "surface_placement_is_not_atlas" in measured["failure_reasons"]
    assert (
        "surface_atlas_source_domain_metadata_missing"
        not in measured["failure_reasons"]
    )


def test_atlas_alignment_rejects_uncovered_recipient_surface() -> None:
    result, scoring, config = _inputs()
    domain = result["transformed_source_specimen_domains"][0]
    domain[:, 56:] = False
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(_placement()),
        config=config,
    )
    uncovered = int(np.count_nonzero(result["surface_mask"] & ~domain))
    expected_fraction = uncovered / int(np.count_nonzero(result["surface_mask"]))
    assert measured["accepted"] is False
    assert (
        "surface_atlas_source_domain_does_not_cover_recipient"
        in measured["failure_reasons"]
    )
    assert (
        measured[
            "surface_atlas_recipient_surface_uncovered_pixel_count"
        ]
        == uncovered
    )
    assert np.isclose(
        measured["surface_atlas_recipient_surface_uncovered_fraction"],
        expected_fraction,
    )
    placement_coverage = measured[
        "surface_atlas_source_domain_coverage_by_placement"
    ]
    assert len(placement_coverage) == 1
    assert placement_coverage[0]["accepted"] is False
    assert (
        placement_coverage[0]["recipient_surface_uncovered_pixel_count"]
        == uncovered
    )


def test_atlas_alignment_fails_closed_when_domain_metadata_is_missing() -> None:
    result, scoring, config = _inputs()
    result.pop("transformed_source_specimen_domains")
    result.pop("transformed_source_specimen_domain_present")
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=_recipe(_placement()),
        config=config,
    )
    assert measured["accepted"] is False
    assert (
        "surface_atlas_source_domain_metadata_missing"
        in measured["failure_reasons"]
    )


def test_atlas_alignment_rejects_extra_surface_placement() -> None:
    result, scoring, config = _inputs()
    recipe = _recipe(_placement())
    second = replace(_placement(), asset_id="atlas-g", z_order=1)
    recipe = replace(recipe, placements=(*recipe.placements, second))
    measured = _measure_retained_injected_surface_union_geometry(
        result,
        scoring,
        recipe=recipe,
        config=config,
    )
    assert measured["accepted"] is False
    assert (
        "surface_atlas_placement_count_mismatch"
        in measured["failure_reasons"]
    )
