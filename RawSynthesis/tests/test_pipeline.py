from __future__ import annotations

import copy
import json
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from eafd_raw_synthesis.assets import (
    SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID,
    asset_bank_fingerprint,
    build_asset_bank,
)
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.compositor import (
    _centered_canvas_axis_placement,
    _lossless_rotation_canvas_size,
)
from eafd_raw_synthesis.constants import (
    DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
    FACTORS,
    LABEL_CONSISTENCY_POLICY_ID,
    SPECIMEN_ROI_POLICY,
)
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.pipeline import (
    _composition_recipe_config_fingerprint,
    _inject_result_acceptance,
    _inject_result_is_accepted,
    _measure_retained_decomposed_c_surface_relation,
    _measure_retained_injected_surface_union_geometry,
    _propose_actual_surface_boundary_c_translation,
    _propose_actual_surface_boundary_c_translations,
    _recipe_config_fingerprint,
    _resolve_label_consistent_batch,
    _validate_donor_asset_manifest,
    generate_dataset,
    prepare_raw_data,
)
from eafd_raw_synthesis.recipe import (
    PlacementRecipe,
    RetentionTarget,
    SampleRecipe,
)
from eafd_raw_synthesis.utils import stable_digest

from helpers import write_complete_sample

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


class LabelConsistencyRetryTests(unittest.TestCase):
    @staticmethod
    def _c_surface_relation(
        *,
        applicable: bool = False,
        mode: str = "not_applicable",
        accepted: bool = True,
        reasons: tuple[str, ...] = (),
    ) -> dict:
        return {
            "policy_id": DECOMPOSED_C_SURFACE_RELATION_POLICY_ID,
            "applicable": applicable,
            "mode": mode,
            "coupled": mode in {"overlap", "adjacent"},
            "failure_reasons": list(reasons),
            "accepted": accepted,
        }

    @staticmethod
    def _appearance_support(
        *, accepted: bool = True, reasons: tuple[str, ...] = ()
    ) -> dict:
        return {
            "policy_id": "retained_injected_preobservation_support_v1",
            "failure_reasons": list(reasons),
            "accepted": accepted,
        }

    @staticmethod
    def _surface_geometry(
        *, accepted: bool = True, reasons: tuple[str, ...] = ()
    ) -> dict:
        return {
            "policy_id": "retained_injected_surface_atlas_alignment_v4",
            "failure_reasons": list(reasons),
            "accepted": accepted,
        }

    @staticmethod
    def _postseal_metadata(
        *, accepted: bool = True, reasons: tuple[str, ...] = ()
    ) -> dict:
        return {
            "retained_eafd_appearance_clip": {
                "recipient_surface_boundary_feather": {
                    "policy_id": "recipient_surface_inner_cosine_feather_v2",
                    "failure_reasons": list(reasons),
                    "accepted": accepted,
                }
            }
        }

    @staticmethod
    def _source_domain_geometry(*, accepted: bool) -> dict:
        uncovered = 0 if accepted else 17
        return {
            "policy_id": "retained_injected_surface_atlas_alignment_v4",
            "failure_reasons": (
                []
                if accepted
                else [
                    "surface_atlas_source_domain_does_not_cover_recipient"
                ]
            ),
            "surface_atlas_recipient_surface_uncovered_pixel_count": (
                uncovered
            ),
            "surface_atlas_source_domain_coverage_by_placement": [
                {
                    "placement_slot": 0,
                    "recipient_surface_uncovered_pixel_count": uncovered,
                    "accepted": accepted,
                }
            ],
            "accepted": accepted,
        }

    @staticmethod
    def _native_c_geometry_support(*, accepted: bool) -> dict:
        return {
            "z_order": 0,
            "asset_id": "asset",
            "policy_id": SURFACE_ATLAS_NATIVE_C_GEOMETRY_POLICY_ID,
            "applicable": True,
            "source_nonempty": True,
            "transformed_pixel_count_before_support_clip": 12,
            "outside_support_pixel_count": 0 if accepted else 12,
            "outside_support_fraction": 0.0 if accepted else 1.0,
            "support_clipped_pixel_count": 0 if accepted else 12,
            "resulting_pixel_count": 12 if accepted else 0,
            "support_clip_applied": False,
            "cleared_pixel_count": 0 if accepted else 12,
            "cleared_for_retry": not accepted,
            "accepted": accepted,
            "failure_reasons": (
                []
                if accepted
                else ["native_c_geometry_support_mismatch"]
            ),
        }

    @staticmethod
    def _target(
        profile: str = "SURFACE_ONLY",
        *,
        surface_factor: str | None = "F",
        required: tuple[str, ...] = ("F",),
        forbidden: tuple[str, ...] = ("C",),
    ) -> RetentionTarget:
        return RetentionTarget(
            policy_id="deterministic_retained_factor_target_v4",
            profile=profile,
            surface_factor=surface_factor,
            required_factors=required,
            forbidden_factors=forbidden,
            target_seed=123,
            placement_count=1,
            surface_roi_sizes=(2,) if surface_factor is not None else (),
        )

    @staticmethod
    def _placement(
        *,
        asset_kind: str = "surface_atlas",
        center_x_fraction: float = 0.5,
        center_y_fraction: float = 0.5,
        roi_size: int = 2,
        semantic_factors: tuple[str, ...] = ("F",),
        target_factor: str = "F",
    ) -> PlacementRecipe:
        return PlacementRecipe(
            asset_id="asset",
            donor_sample_id="donor",
            semantic_factors=semantic_factors,
            semantic_factor_scores={factor: 0.8 for factor in semantic_factors},
            center_x_fraction=center_x_fraction,
            center_y_fraction=center_y_fraction,
            roi_size=roi_size,
            rotation_degrees=0.0,
            residual_strength=1.0,
            z_order=0,
            asset_kind=asset_kind,
            target_factor=target_factor,
        )

    class _Sampler:
        def __init__(self, modes: dict[int, str]) -> None:
            self.modes = modes
            self.calls: list[tuple[int, int, str | None]] = []

        def sample(
            self,
            index: int,
            *,
            attempt: int = 0,
            synthesis_mode_override: str | None = None,
        ) -> SampleRecipe:
            self.calls.append((index, attempt, synthesis_mode_override))
            mode = synthesis_mode_override or self.modes[index]
            return SampleRecipe(
                synthetic_id=f"syn_{index}",
                synthetic_index=index,
                background_sample_id=f"background_{index}",
                synthesis_mode=mode,
                recipe_seed=attempt + 1,
                attempt=attempt,
                placements=(LabelConsistencyRetryTests._placement(),)
                if mode == "inject"
                else (),
                observation={},
                retention_target=(
                    LabelConsistencyRetryTests._target()
                    if mode == "inject"
                    else LabelConsistencyRetryTests._target(
                        "NO_INJECTION",
                        surface_factor=None,
                        required=(),
                        forbidden=(),
                    )
                ),
            )

    @staticmethod
    def _outputs(
        recipes: list[SampleRecipe],
        *,
        passing_attempt_by_index: dict[int, int],
        background_only_on_failure: bool = False,
    ) -> dict:
        injected = np.zeros((len(recipes), 4, 2, 2), dtype=bool)
        scoring = []
        markers = []
        for position, recipe in enumerate(recipes):
            passing = (
                recipe.synthesis_mode == "inject"
                and recipe.attempt
                >= passing_attempt_by_index.get(recipe.synthetic_index, 999)
            )
            retained = np.zeros((4, 2, 2), dtype=bool)
            if passing:
                injected[position, 1, 0, 0] = True
                retained[1, 0, 0] = True
            elif background_only_on_failure:
                retained[1, 1, 1] = True
            eafd = retained.any(axis=0)
            scoring.append(
                {
                    "retained_factor_masks": retained,
                    "eafd_mask": eafd,
                    "eafd_level": "L" if eafd.any() else None,
                    "eafd_score": 0.3 if eafd.any() else 0.2,
                    "factor_scores": {
                        "C": 0.0,
                        "F": 0.25 if eafd.any() else 0.0,
                        "G": 0.0,
                        "D": 0.0,
                    },
                    "factor_levels": {
                        "C": None,
                        "F": "L" if eafd.any() else None,
                        "G": None,
                        "D": None,
                    },
                }
            )
            markers.append(recipe.attempt)
        return {
            "injected_factor_visible": injected,
            "scoring": tuple(scoring),
            "preobservation_appearance_support": tuple(
                LabelConsistencyRetryTests._appearance_support()
                for _ in recipes
            ),
            "retained_injected_surface_union_geometry": tuple(
                LabelConsistencyRetryTests._surface_geometry()
                for _ in recipes
            ),
            "retained_decomposed_c_surface_relation": tuple(
                LabelConsistencyRetryTests._c_surface_relation(
                    applicable=(
                        recipe.c_surface_spatial_relation_mode
                        != "not_applicable"
                    ),
                    mode=recipe.c_surface_spatial_relation_mode,
                )
                for recipe in recipes
            ),
            "local_luminance_auxiliary": tuple(
                LabelConsistencyRetryTests._postseal_metadata()
                for _ in recipes
            ),
            "marker": np.asarray(markers),
        }

    @staticmethod
    def _acceptance_result(
        *,
        injected_factors: tuple[str, ...],
        retained_factors: tuple[str, ...],
        c_surface_relation: dict | None = None,
    ) -> dict:
        factor_order = ("C", "F", "G", "D")
        injected = np.zeros((4, 2, 2), dtype=bool)
        retained = np.zeros((4, 2, 2), dtype=bool)
        for position, factor in enumerate(injected_factors):
            injected[factor_order.index(factor), position // 2, position % 2] = True
        for position, factor in enumerate(retained_factors):
            retained[factor_order.index(factor), position // 2, position % 2] = True
        eafd = retained.any(axis=0)
        return {
            "injected_factor_visible": injected,
            "preobservation_appearance_support": (
                LabelConsistencyRetryTests._appearance_support()
            ),
            "retained_injected_surface_union_geometry": (
                LabelConsistencyRetryTests._surface_geometry()
            ),
            "retained_decomposed_c_surface_relation": (
                LabelConsistencyRetryTests._c_surface_relation()
                if c_surface_relation is None
                else c_surface_relation
            ),
            "local_luminance_auxiliary": (
                LabelConsistencyRetryTests._postseal_metadata()
            ),
            "scoring": {
                "retained_factor_masks": retained,
                "eafd_mask": eafd,
                "eafd_level": "L" if eafd.any() else None,
            },
        }

    def test_appearance_support_failure_rejects_valid_semantics(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result["preobservation_appearance_support"] = self._appearance_support(
            accepted=False,
            reasons=("eafd_change_support_below_floor",),
        )
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    def test_missing_appearance_support_fails_closed(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result.pop("preobservation_appearance_support")
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    def test_postseal_appearance_failure_rejects_valid_semantics(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result["local_luminance_auxiliary"] = self._postseal_metadata(
            accepted=False,
            reasons=("postseal_factor_delta_e_support_below_floor",),
        )
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    def test_missing_postseal_appearance_support_fails_closed(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result.pop("local_luminance_auxiliary")
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    def test_surface_union_geometry_failure_rejects_valid_semantics(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result["retained_injected_surface_union_geometry"] = (
            self._surface_geometry(
                accepted=False,
                reasons=("surface_atlas_center_mismatch",),
            )
        )
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    def test_missing_surface_union_geometry_fails_closed(self) -> None:
        recipe = self._acceptance_recipe(self._target())
        result = self._acceptance_result(
            injected_factors=("F",), retained_factors=("F",)
        )
        result.pop("retained_injected_surface_union_geometry")
        self.assertFalse(_inject_result_is_accepted(recipe, result))

    @staticmethod
    def _atlas_geometry_inputs() -> tuple[dict, dict]:
        injected = np.zeros((4, 100, 100), dtype=bool)
        retained = np.zeros_like(injected)
        # Specimen-scale surface support is natural for a whole-specimen atlas
        # and is deliberately not rejected by local-patch Feret/shape gates.
        injected[1, 12:88, 12:88] = True
        retained[1] = injected[1]
        specimen = np.zeros((100, 100), dtype=bool)
        specimen[10:90, 10:90] = True
        return (
            {
                "injected_factor_visible": injected,
                "surface_mask": specimen,
                "transformed_source_specimen_domains": specimen[None].copy(),
                "transformed_source_specimen_domain_present": np.asarray(
                    [True], dtype=bool
                ),
            },
            {"retained_factor_masks": retained},
        )

    @staticmethod
    def _atlas_geometry_config() -> dict:
        config = load_config()
        config["synthesis"].update(
            {
                "output_height": 100,
                "output_width": 100,
                "roi_buckets": [80],
            }
        )
        return config

    def test_specimen_scale_surface_union_is_accepted_for_aligned_atlas(
        self,
    ) -> None:
        config = self._atlas_geometry_config()
        result, scoring = self._atlas_geometry_inputs()
        recipe = self._acceptance_recipe(
            self._target(),
            placements=(self._placement(roi_size=100),),
        )
        measured = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=recipe,
            config=config,
        )

        self.assertTrue(measured["accepted"])
        self.assertEqual(measured["failure_reasons"], [])
        self.assertEqual(measured["observed_surface_placement_count"], 1)
        self.assertEqual(
            measured["surface_placement_asset_kinds"], ["surface_atlas"]
        )
        self.assertEqual(measured["surface_atlas_roi_size"], 100)
        self.assertEqual(measured["expected_surface_atlas_roi_bucket"], 100)
        self.assertAlmostEqual(
            measured["surface_atlas_roi_to_specimen_diameter_ratio"], 1.25
        )
        self.assertGreater(
            measured["maximum_component_feret_fraction_output_diagonal"],
            0.5,
        )

    def test_surface_geometry_rejects_local_patch_and_multiple_atlases(
        self,
    ) -> None:
        config = self._atlas_geometry_config()
        result, scoring = self._atlas_geometry_inputs()
        local_patch = self._acceptance_recipe(
            self._target(),
            placements=(
                self._placement(asset_kind="factor_patch", roi_size=100),
            ),
        )
        local_measured = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=local_patch,
            config=config,
        )
        self.assertFalse(local_measured["accepted"])
        self.assertIn(
            "surface_placement_is_not_atlas",
            local_measured["failure_reasons"],
        )

        two_atlases = self._acceptance_recipe(
            self._target(),
            placements=(
                self._placement(roi_size=100),
                self._placement(roi_size=100),
            ),
        )
        multiple_measured = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=two_atlases,
            config=config,
        )
        self.assertFalse(multiple_measured["accepted"])
        self.assertIn(
            "surface_atlas_placement_count_mismatch",
            multiple_measured["failure_reasons"],
        )

    def test_surface_geometry_rejects_atlas_center_and_scale_mismatch(
        self,
    ) -> None:
        config = self._atlas_geometry_config()
        result, scoring = self._atlas_geometry_inputs()
        misaligned = self._acceptance_recipe(
            self._target(),
            placements=(
                self._placement(
                    center_x_fraction=0.20,
                    center_y_fraction=0.20,
                    roi_size=32,
                ),
            ),
        )
        measured = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=misaligned,
            config=config,
        )
        self.assertFalse(measured["accepted"])
        self.assertIn("surface_atlas_center_mismatch", measured["failure_reasons"])
        self.assertIn(
            "surface_atlas_scale_ratio_out_of_bounds",
            measured["failure_reasons"],
        )
        self.assertIn(
            "surface_atlas_roi_bucket_mismatch",
            measured["failure_reasons"],
        )

    def test_surface_geometry_preserves_profile_specific_c_cooccurrence(
        self,
    ) -> None:
        config = self._atlas_geometry_config()
        result, scoring = self._atlas_geometry_inputs()
        c_with_surface_target = self._target(
            "C_WITH_SURFACE",
            required=("C", "F"),
            forbidden=(),
        )
        hybrid_target = replace(c_with_surface_target, placement_count=2)
        hybrid = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=self._acceptance_recipe(
                hybrid_target,
                placements=(
                    self._placement(roi_size=100, semantic_factors=("F",)),
                    replace(
                        self._placement(
                            asset_kind="factor_patch",
                            roi_size=32,
                            semantic_factors=("C",),
                            target_factor="C",
                        ),
                        asset_id="local-c",
                        donor_sample_id="c-donor",
                        z_order=1,
                    ),
                ),
            ),
            config=config,
        )
        self.assertTrue(hybrid["accepted"])
        self.assertEqual(
            hybrid["surface_atlas_semantic_factors"], ["F"]
        )

        missing_local_c = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=self._acceptance_recipe(
                hybrid_target,
                placements=(self._placement(roi_size=100),),
            ),
            config=config,
        )
        self.assertFalse(missing_local_c["accepted"])
        self.assertIn(
            "decomposed_c_surface_local_c_count_mismatch",
            missing_local_c["failure_reasons"],
        )

        surface_only_with_c = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=self._acceptance_recipe(
                self._target(),
                placements=(
                    self._placement(
                        roi_size=100,
                        semantic_factors=("C", "F"),
                    ),
                ),
            ),
            config=config,
        )
        self.assertFalse(surface_only_with_c["accepted"])
        self.assertIn(
            "surface_atlas_semantic_pattern_mismatch",
            surface_only_with_c["failure_reasons"],
        )

    def test_surface_geometry_fails_closed_for_empty_retained_union(self) -> None:
        config = self._atlas_geometry_config()
        result, scoring = self._atlas_geometry_inputs()
        scoring["retained_factor_masks"][:] = False
        measured = _measure_retained_injected_surface_union_geometry(
            result,
            scoring,
            recipe=self._acceptance_recipe(
                self._target(),
                placements=(self._placement(roi_size=100),),
            ),
            config=config,
        )
        self.assertFalse(measured["accepted"])
        self.assertIn("surface_union_empty", measured["failure_reasons"])

    @classmethod
    def _acceptance_recipe(
        cls,
        target: RetentionTarget,
        *,
        placements: tuple[PlacementRecipe, ...] | None = None,
        relation_mode: str = "not_applicable",
    ) -> SampleRecipe:
        return SampleRecipe(
            synthetic_id="syn_target",
            synthetic_index=0,
            background_sample_id="background",
            synthesis_mode="inject",
            recipe_seed=1,
            attempt=0,
            placements=(cls._placement(),) if placements is None else placements,
            observation={},
            retention_target=target,
            c_surface_spatial_coupling_applied=(
                relation_mode in {"overlap", "adjacent"}
            ),
            c_surface_spatial_relation_policy_id=(
                DECOMPOSED_C_SURFACE_RELATION_POLICY_ID
                if relation_mode != "not_applicable"
                else "not_applicable"
            ),
            c_surface_spatial_relation_mode=relation_mode,
            c_surface_spatial_relation_seed=(
                1234 if relation_mode != "not_applicable" else 0
            ),
        )

    @classmethod
    def _decomposed_relation_recipe(cls, mode: str) -> SampleRecipe:
        target = replace(
            cls._target(
                "C_WITH_SURFACE",
                surface_factor="F",
                required=("C", "F"),
                forbidden=("G", "D"),
            ),
            placement_count=2,
            surface_roi_sizes=(100,),
        )
        surface = cls._placement(
            roi_size=100,
            semantic_factors=("F",),
            target_factor="F",
        )
        local_c = replace(
            cls._placement(
                asset_kind="factor_patch",
                roi_size=32,
                semantic_factors=("C",),
                target_factor="C",
            ),
            asset_id="local-c",
            donor_sample_id="c-donor",
            z_order=1,
        )
        return cls._acceptance_recipe(
            target,
            placements=(surface, local_c),
            relation_mode=mode,
        )

    @classmethod
    def _final_mask_relation_result(
        cls,
        recipe: SampleRecipe,
        *,
        c_mask: np.ndarray,
        surface_mask: np.ndarray,
    ) -> dict:
        if c_mask.shape != surface_mask.shape:
            raise ValueError("C and surface fixtures must have equal shapes")
        retained = np.zeros((len(FACTORS), *c_mask.shape), dtype=bool)
        retained[0] = np.asarray(c_mask, dtype=bool)
        retained[1] = np.asarray(surface_mask, dtype=bool)
        injected = retained.copy()
        scoring = {
            "retained_factor_masks": retained,
            "eafd_mask": retained.any(axis=0),
            "eafd_level": "L",
        }
        result = {
            "injected_factor_visible": injected,
            "surface_mask": np.ones(c_mask.shape, dtype=bool),
            "preobservation_appearance_support": cls._appearance_support(),
            "retained_injected_surface_union_geometry": (
                cls._surface_geometry()
            ),
            "local_luminance_auxiliary": cls._postseal_metadata(),
            "scoring": scoring,
        }
        result["retained_decomposed_c_surface_relation"] = (
            _measure_retained_decomposed_c_surface_relation(
                result,
                scoring,
                recipe=recipe,
                config=load_config(),
            )
        )
        return result

    class _OverlapSampler:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, str | None]] = []
            self.synthesis = load_config()["synthesis"]
            # Even when regular recovery starts immediately, overlap must
            # leave the ordinary candidate stream unchanged until exhaustion.
            self.synthesis["label_consistency"]["retry_recovery"][
                "start_attempt"
            ] = 0

        def sample(
            self,
            index: int,
            *,
            attempt: int = 0,
            synthesis_mode_override: str | None = None,
        ) -> SampleRecipe:
            self.calls.append((index, attempt, synthesis_mode_override))
            recipe = LabelConsistencyRetryTests._decomposed_relation_recipe(
                "overlap"
            )
            return replace(
                recipe,
                synthetic_id=f"syn_{index}",
                synthetic_index=index,
                attempt=attempt,
                recipe_seed=attempt + 1,
                observation={"brightness": 0.97, "observation_noise_seed": 81},
                placements=(
                    replace(
                        recipe.placements[0],
                        asset_id=f"surface-{attempt}",
                        donor_sample_id=f"surface-donor-{attempt}",
                        residual_strength=0.83,
                    ),
                    replace(
                        recipe.placements[1],
                        rotation_degrees=23.0,
                        residual_strength=0.72,
                    ),
                ),
            )

    @classmethod
    def _overlap_retry_result(
        cls, recipe: SampleRecipe, *, ordinary_relation_passes: bool = False
    ) -> dict:
        surface = np.zeros((100, 100), dtype=bool)
        surface[20:80, 20:40] = True
        c_mask = np.zeros_like(surface)
        if ordinary_relation_passes:
            c_mask[30:40, 36:46] = True
        else:
            # Model exactly the translation the compositor realizes. All
            # other C geometry and the surface stay fixed between proposals.
            local_c = recipe.placements[1]
            canvas = _lossless_rotation_canvas_size(local_c.roi_size)
            original_origin = _centered_canvas_axis_placement(
                0.5, 100, canvas
            )[0]
            dx = _centered_canvas_axis_placement(
                local_c.center_x_fraction, 100, canvas
            )[0] - original_origin
            dy = _centered_canvas_axis_placement(
                local_c.center_y_fraction, 100, canvas
            )[0] - original_origin
            c_mask[60 + dy : 70 + dy, 70 + dx : 80 + dx] = True
        output = cls._final_mask_relation_result(
            recipe, c_mask=c_mask, surface_mask=surface
        )
        output["scoring"].update(
            {
                "factor_scores": {"C": 0.3, "F": 0.3, "G": 0.0, "D": 0.0},
                "factor_levels": {"C": "L", "F": "L", "G": None, "D": None},
                "eafd_score": 0.3,
            }
        )
        return output

    @staticmethod
    def _single_result_batch(result: dict) -> dict:
        return {
            key: value[None] if isinstance(value, np.ndarray) else (value,)
            for key, value in result.items()
        }

    def test_decomposed_overlap_accepts_actual_final_masks(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[20:80, 20:50] = True
        c_mask = np.zeros_like(surface)
        c_mask[30:40, 46:56] = True
        recipe = self._decomposed_relation_recipe("overlap")

        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )
        relation = result["retained_decomposed_c_surface_relation"]
        accepted, status = _inject_result_acceptance(recipe, result)

        self.assertTrue(relation["accepted"])
        self.assertTrue(relation["applicable"])
        self.assertTrue(relation["coupled"])
        self.assertEqual(relation["mode"], "overlap")
        self.assertEqual(relation["c_pixel_count"], 100)
        self.assertEqual(relation["surface_pixel_count"], 1800)
        self.assertEqual(relation["overlap_pixel_count"], 40)
        self.assertAlmostEqual(relation["c_overlap_fraction"], 0.40)
        self.assertAlmostEqual(relation["c_near_surface_fraction"], 0.60)
        self.assertEqual(relation["major_component_count"], 1)
        self.assertEqual(relation["major_component_gap_failure_count"], 0)
        self.assertTrue(accepted)
        self.assertTrue(
            status["retained_decomposed_c_surface_relation_valid"]
        )

    def test_decomposed_adjacent_accepts_actual_final_masks(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[20:80, 20:40] = True
        c_mask = np.zeros_like(surface)
        c_mask[30:40, 40:44] = True
        recipe = self._decomposed_relation_recipe("adjacent")

        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )
        relation = result["retained_decomposed_c_surface_relation"]
        accepted, _ = _inject_result_acceptance(recipe, result)

        self.assertTrue(relation["accepted"])
        self.assertTrue(relation["coupled"])
        self.assertEqual(relation["mode"], "adjacent")
        self.assertEqual(relation["overlap_pixel_count"], 0)
        self.assertEqual(relation["minimum_gap_pixels"], 1.0)
        self.assertLessEqual(relation["minimum_gap_fraction"], 0.01)
        self.assertAlmostEqual(relation["c_near_surface_fraction"], 0.50)
        self.assertEqual(relation["major_component_count"], 1)
        self.assertEqual(relation["major_component_gap_failure_count"], 0)
        self.assertTrue(accepted)

    def test_actual_surface_boundary_proposal_translates_distant_c(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[20:80, 20:40] = True
        c_mask = np.zeros_like(surface)
        c_mask[60:70, 70:80] = True
        recipe = self._decomposed_relation_recipe("adjacent")
        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )
        specimen = np.zeros_like(surface)
        specimen[5:95, 5:95] = True
        result["surface_mask"] = specimen
        result["retained_decomposed_c_surface_relation"] = (
            _measure_retained_decomposed_c_surface_relation(
                result,
                result["scoring"],
                recipe=recipe,
                config=load_config(),
            )
        )
        self.assertFalse(
            result["retained_decomposed_c_surface_relation"]["accepted"]
        )

        proposed, diagnostic = (
            _propose_actual_surface_boundary_c_translation(
                recipe,
                result,
                config=load_config(),
            )
        )

        self.assertIsNotNone(proposed)
        self.assertTrue(diagnostic["applied"])
        self.assertGreater(diagnostic["candidate_pool_count"], 0)
        self.assertGreater(diagnostic["candidate_checks"], 0)
        predicted = diagnostic["predicted_actual_mask_relation"]
        relation_policy = load_config()["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]
        self.assertLessEqual(
            predicted["c_overlap_fraction"],
            relation_policy["adjacent"]["maximum_c_overlap_fraction"],
        )
        self.assertLessEqual(
            predicted["minimum_gap_fraction"],
            relation_policy["adjacent"][
                "maximum_minimum_gap_fraction"
            ],
        )
        self.assertGreaterEqual(
            predicted["c_near_surface_fraction"],
            relation_policy["adjacent"][
                "minimum_c_near_surface_fraction"
            ],
        )
        self.assertGreaterEqual(
            predicted["recipient_visibility_core_fraction"], 0.995
        )
        self.assertNotEqual(
            proposed.placements[1].center_x_fraction,
            recipe.placements[1].center_x_fraction,
        )
        canvas_size = _lossless_rotation_canvas_size(
            recipe.placements[1].roi_size
        )
        old_x0 = _centered_canvas_axis_placement(
            recipe.placements[1].center_x_fraction,
            specimen.shape[1],
            canvas_size,
        )[0]
        old_y0 = _centered_canvas_axis_placement(
            recipe.placements[1].center_y_fraction,
            specimen.shape[0],
            canvas_size,
        )[0]
        new_x0 = _centered_canvas_axis_placement(
            proposed.placements[1].center_x_fraction,
            specimen.shape[1],
            canvas_size,
        )[0]
        new_y0 = _centered_canvas_axis_placement(
            proposed.placements[1].center_y_fraction,
            specimen.shape[0],
            canvas_size,
        )[0]
        self.assertEqual(
            (new_x0 - old_x0, new_y0 - old_y0),
            tuple(diagnostic["translation_pixels_xy"]),
        )

        repeated, repeated_diagnostic = (
            _propose_actual_surface_boundary_c_translation(
                recipe,
                result,
                config=load_config(),
            )
        )
        self.assertEqual(proposed, repeated)
        self.assertEqual(diagnostic, repeated_diagnostic)

        proposals, search = (
            _propose_actual_surface_boundary_c_translations(
                recipe,
                result,
                config=load_config(),
            )
        )
        repeated_proposals, repeated_search = (
            _propose_actual_surface_boundary_c_translations(
                recipe,
                result,
                config=load_config(),
            )
        )
        self.assertGreater(len(proposals), 1)
        self.assertLessEqual(len(proposals), 8)
        self.assertEqual(search["proposal_count"], len(proposals))
        self.assertEqual(search["maximum_full_recompositions"], 8)
        self.assertEqual(
            [details["proposal_rank"] for _, details in proposals],
            list(range(1, len(proposals) + 1)),
        )
        minimum_separation = search["minimum_proposal_separation_pixels"]
        translations = [
            details["translation_pixels_xy"] for _, details in proposals
        ]
        for left_index, (left_x, left_y) in enumerate(translations):
            for right_x, right_y in translations[left_index + 1 :]:
                self.assertGreaterEqual(
                    float(np.hypot(right_x - left_x, right_y - left_y)),
                    minimum_separation,
                )
        self.assertEqual(proposals, repeated_proposals)
        self.assertEqual(search, repeated_search)

    def test_overlap_boundary_translation_preserves_recipe_and_c_geometry(
        self,
    ) -> None:
        recipe = self._OverlapSampler().sample(0)
        original = self._overlap_retry_result(recipe)
        before = copy.deepcopy(original)
        self.assertFalse(_inject_result_is_accepted(recipe, original))

        proposals, search = _propose_actual_surface_boundary_c_translations(
            recipe, original, config=load_config()
        )

        self.assertGreater(len(proposals), 0)
        self.assertLessEqual(len(proposals), 8)
        self.assertEqual(search["relation_mode"], "overlap")
        for proposed, diagnostic in proposals:
            with self.subTest(rank=diagnostic["proposal_rank"]):
                self.assertEqual(proposed.placements[0], recipe.placements[0])
                self.assertEqual(
                    replace(
                        proposed.placements[1],
                        center_x_fraction=recipe.placements[1].center_x_fraction,
                        center_y_fraction=recipe.placements[1].center_y_fraction,
                    ),
                    recipe.placements[1],
                )
                self.assertEqual(
                    replace(proposed, placements=recipe.placements), recipe
                )
                translated = self._overlap_retry_result(proposed)
                relation = translated["retained_decomposed_c_surface_relation"]
                self.assertTrue(relation["accepted"], relation["failure_reasons"])
                self.assertTrue(_inject_result_is_accepted(proposed, translated))
                self.assertEqual(relation["major_component_gap_failure_count"], 0)
                self.assertEqual(
                    relation["c_pixel_count"],
                    original["retained_decomposed_c_surface_relation"][
                        "c_pixel_count"
                    ],
                )
                np.testing.assert_array_equal(
                    translated["scoring"]["retained_factor_masks"][1:],
                    original["scoring"]["retained_factor_masks"][1:],
                )
                predicted = diagnostic["predicted_actual_mask_relation"]
                self.assertAlmostEqual(
                    relation["c_overlap_fraction"], predicted["c_overlap_fraction"]
                )
                self.assertAlmostEqual(
                    relation["c_near_surface_fraction"],
                    predicted["c_near_surface_fraction"],
                )
        np.testing.assert_array_equal(
            original["injected_factor_visible"], before["injected_factor_visible"]
        )
        np.testing.assert_array_equal(
            original["scoring"]["retained_factor_masks"],
            before["scoring"]["retained_factor_masks"],
        )

    def test_overlap_recovery_does_not_preempt_ordinary_accepted_recipe(
        self,
    ) -> None:
        sampler = self._OverlapSampler()
        composed: list[SampleRecipe] = []

        def compose(recipes, **_kwargs):
            recipe = recipes[0]
            composed.append(recipe)
            return self._single_result_batch(
                self._overlap_retry_result(
                    recipe, ordinary_relation_passes=recipe.attempt == 1
                )
            )

        with (
            patch("eafd_raw_synthesis.pipeline._compose_batch", compose),
            patch(
                "eafd_raw_synthesis.pipeline."
                "_propose_actual_surface_boundary_c_translations"
            ) as propose,
        ):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=SimpleNamespace(config=load_config()),
                max_inject_attempts=3,
            )

        propose.assert_not_called()
        self.assertEqual(sampler.calls, [(0, 0, None), (0, 1, "inject")])
        self.assertEqual([recipe.attempt for recipe in composed], [0, 1])
        self.assertEqual(recipes, [composed[1]])
        self.assertNotIn("exhausted_overlap_recovery", results[0])
        self.assertEqual(
            [entry["proposal_phase"] for entry in results[0][
                "label_consistency_attempt_history"
            ]],
            ["sampled", "sampled"],
        )

    def test_exhausted_overlap_replays_earlier_relation_only_candidate(
        self,
    ) -> None:
        sampler = self._OverlapSampler()
        composed: list[SampleRecipe] = []

        def compose(recipes, **_kwargs):
            recipe = recipes[0]
            composed.append(recipe)
            output = self._overlap_retry_result(recipe)
            if recipe.attempt == 1:
                output["local_luminance_auxiliary"] = self._postseal_metadata(
                    accepted=False,
                    reasons=("postseal_factor_delta_e_support_below_floor",),
                )
            return self._single_result_batch(output)

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=SimpleNamespace(config=load_config()),
                max_inject_attempts=2,
            )

        self.assertEqual(sampler.calls, [(0, 0, None), (0, 1, "inject")])
        self.assertEqual([recipe.attempt for recipe in composed], [0, 1, 0, 0])
        self.assertEqual(composed[2], composed[0])
        self.assertEqual(recipes[0], composed[-1])
        self.assertEqual(recipes[0].synthesis_mode, "inject")
        self.assertEqual(recipes[0].placements[0], composed[0].placements[0])
        self.assertTrue(_inject_result_is_accepted(recipes[0], results[0]))
        history = results[0]["label_consistency_attempt_history"]
        self.assertEqual(
            [entry["proposal_phase"] for entry in history],
            [
                "sampled", "sampled", "exhausted_overlap_candidate_replay",
                "actual_retained_surface_boundary_guided",
            ],
        )
        self.assertEqual(
            [entry["composition_accepted"] for entry in history],
            [False, False, False, True],
        )
        self.assertFalse(history[1]["postseal_appearance_support_valid"])
        self.assertEqual(
            results[0]["exhausted_overlap_recovery"][
                "ordinary_recipe_attempts_evaluated"
            ],
            2,
        )
        self.assertEqual(
            results[0]["exhausted_overlap_recovery"]["source_recipe_attempt"], 0
        )

    def test_exhausted_overlap_rechecks_guided_appearance_and_fails_closed(
        self,
    ) -> None:
        for failed_gate in ("preobservation", "postseal"):
            with self.subTest(failed_gate=failed_gate):
                sampler = self._OverlapSampler()
                composed: list[SampleRecipe] = []
                guided_relations: list[dict] = []

                def compose(recipes, **_kwargs):
                    recipe = recipes[0]
                    composed.append(recipe)
                    output = self._overlap_retry_result(recipe)
                    moved = (
                        recipe.placements[1].center_x_fraction != 0.5
                        or recipe.placements[1].center_y_fraction != 0.5
                    )
                    if moved:
                        guided_relations.append(
                            output["retained_decomposed_c_surface_relation"]
                        )
                        if failed_gate == "preobservation":
                            output["preobservation_appearance_support"] = (
                                self._appearance_support(
                                    accepted=False,
                                    reasons=("factor_delta_e_support_below_floor",),
                                )
                            )
                        else:
                            output["local_luminance_auxiliary"] = (
                                self._postseal_metadata(
                                    accepted=False,
                                    reasons=(
                                        "postseal_factor_delta_e_support_below_floor",
                                    ),
                                )
                            )
                    return self._single_result_batch(output)

                with (
                    patch("eafd_raw_synthesis.pipeline._compose_batch", compose),
                    self.assertRaisesRegex(
                        InputContractError, "INJECT_RETRY_EXHAUSTED"
                    ) as raised,
                ):
                    _resolve_label_consistent_batch(
                        [0],
                        sampler=sampler,
                        backgrounds=object(),
                        compositor=SimpleNamespace(config=load_config()),
                        max_inject_attempts=1,
                    )

                self.assertEqual(sampler.calls, [(0, 0, None)])
                self.assertGreater(len(guided_relations), 0)
                self.assertLessEqual(len(guided_relations), 8)
                self.assertTrue(all(item["accepted"] for item in guided_relations))
                self.assertTrue(all(item.synthesis_mode == "inject" for item in composed))
                self.assertEqual(
                    raised.exception.diagnostics["composition_evaluations"],
                    len(composed),
                )
                self.assertEqual(
                    raised.exception.diagnostics[
                        "actual_surface_boundary_c_translation_evaluations"
                    ],
                    len(guided_relations),
                )

    def test_exhausted_overlap_bounds_replays_and_rechecks_appearance(
        self,
    ) -> None:
        sampler = self._OverlapSampler()
        composed: list[SampleRecipe] = []

        def compose(recipes, **_kwargs):
            recipe = recipes[0]
            composed.append(recipe)
            output = self._overlap_retry_result(recipe)
            if len(composed) > 10:
                # A recipe cached as quality-valid must still be rejected
                # if replay no longer satisfies the ordinary appearance gate.
                output["preobservation_appearance_support"] = (
                    self._appearance_support(
                        accepted=False,
                        reasons=("factor_delta_e_support_below_floor",),
                    )
                )
            return self._single_result_batch(output)

        with (
            patch("eafd_raw_synthesis.pipeline._compose_batch", compose),
            patch(
                "eafd_raw_synthesis.pipeline."
                "_propose_actual_surface_boundary_c_translations"
            ) as propose,
            self.assertRaisesRegex(InputContractError, "INJECT_RETRY_EXHAUSTED"),
        ):
            _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=SimpleNamespace(config=load_config()),
                max_inject_attempts=10,
            )

        propose.assert_not_called()
        self.assertEqual(
            [recipe.attempt for recipe in composed],
            [*range(10), *range(8)],
        )
        self.assertEqual(len(sampler.calls), 10)
        self.assertEqual(composed[10:], composed[:8])

    def test_relation_only_failure_uses_same_attempt_boundary_proposal(
        self,
    ) -> None:
        class AdjacentSampler:
            def __init__(self) -> None:
                self.calls: list[tuple[int, int, str | None]] = []
                self.synthesis = {
                    "label_consistency": {
                        "retry_recovery": {
                            "policy_id": "test-recovery",
                            "start_attempt": 0,
                        }
                    }
                }

            def sample(
                self,
                index: int,
                *,
                attempt: int = 0,
                synthesis_mode_override: str | None = None,
            ) -> SampleRecipe:
                self.calls.append(
                    (index, attempt, synthesis_mode_override)
                )
                return replace(
                    LabelConsistencyRetryTests._decomposed_relation_recipe(
                        "adjacent"
                    ),
                    synthetic_id=f"syn_{index}",
                    synthetic_index=index,
                    attempt=attempt,
                )

        sampler = AdjacentSampler()
        composed_centers: list[tuple[float, float]] = []

        def compose(recipes, **_kwargs):
            recipe = recipes[0]
            local_c = recipe.placements[1]
            composed_centers.append(
                (
                    local_c.center_x_fraction,
                    local_c.center_y_fraction,
                )
            )
            surface = np.zeros((100, 100), dtype=bool)
            surface[20:80, 20:40] = True
            c_mask = np.zeros_like(surface)
            if len(composed_centers) <= 2:
                c_mask[60:70, 70:80] = True
            else:
                c_mask[40:50, 40:44] = True
            output = self._final_mask_relation_result(
                recipe,
                c_mask=c_mask,
                surface_mask=surface,
            )
            return {
                key: (value,)
                if not isinstance(value, np.ndarray)
                else value[None]
                for key, value in output.items()
            }

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=SimpleNamespace(config=load_config()),
                max_inject_attempts=2,
            )

        self.assertEqual(len(composed_centers), 3)
        self.assertNotEqual(composed_centers[0], composed_centers[1])
        self.assertNotEqual(composed_centers[1], composed_centers[2])
        self.assertEqual(len(sampler.calls), 1)
        self.assertEqual(recipes[0].attempt, 0)
        history = results[0]["label_consistency_attempt_history"]
        self.assertEqual(len(history), 3)
        self.assertEqual(
            [entry["composition_accepted"] for entry in history],
            [False, False, True],
        )
        self.assertEqual(history[0]["proposal_phase"], "sampled")
        self.assertEqual(
            history[0]["actual_surface_boundary_c_translation"][
                "proposal_count"
            ],
            8,
        )
        self.assertEqual(
            history[1]["proposal_phase"],
            "actual_retained_surface_boundary_guided",
        )
        self.assertEqual(
            history[2]["proposal_phase"],
            "actual_retained_surface_boundary_guided",
        )
        self.assertFalse(
            history[1]["actual_surface_boundary_c_translation"][
                "full_recomposition_accepted"
            ]
        )
        self.assertTrue(
            history[2]["actual_surface_boundary_c_translation"][
                "full_recomposition_accepted"
            ]
        )
        self.assertTrue(
            results[0]["actual_surface_boundary_c_translation"]["applied"]
        )
        self.assertEqual(
            results[0]["actual_surface_boundary_c_translation"][
                "proposal_rank"
            ],
            2,
        )

    def test_decomposed_independent_accepts_distant_final_masks(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[10:30, 10:30] = True
        c_mask = np.zeros_like(surface)
        c_mask[70:80, 70:80] = True
        recipe = self._decomposed_relation_recipe("independent")

        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )
        relation = result["retained_decomposed_c_surface_relation"]
        accepted, _ = _inject_result_acceptance(recipe, result)

        self.assertTrue(relation["accepted"])
        self.assertFalse(relation["coupled"])
        self.assertEqual(relation["mode"], "independent")
        self.assertEqual(relation["overlap_pixel_count"], 0)
        self.assertGreater(relation["minimum_gap_fraction"], 0.01)
        self.assertEqual(relation["c_near_surface_fraction"], 0.0)
        self.assertEqual(relation["major_component_count"], 1)
        self.assertEqual(relation["major_component_gap_failure_count"], 1)
        self.assertTrue(accepted)

    def test_decomposed_overlap_rejects_distant_final_masks(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[10:30, 10:30] = True
        c_mask = np.zeros_like(surface)
        c_mask[70:80, 70:80] = True
        recipe = self._decomposed_relation_recipe("overlap")

        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )
        relation = result["retained_decomposed_c_surface_relation"]
        accepted, status = _inject_result_acceptance(recipe, result)

        self.assertFalse(relation["accepted"])
        self.assertIn(
            "decomposed_c_surface_overlap_below_minimum",
            relation["failure_reasons"],
        )
        self.assertIn(
            "decomposed_c_surface_near_fraction_below_minimum",
            relation["failure_reasons"],
        )
        self.assertFalse(accepted)
        self.assertFalse(
            status["retained_decomposed_c_surface_relation_valid"]
        )
        self.assertNotIn(
            "decomposed_c_surface_relation_metadata_mismatch",
            status["c_surface_relation_failure_reasons"],
        )

    def test_decomposed_relation_metadata_fails_closed(self) -> None:
        surface = np.zeros((100, 100), dtype=bool)
        surface[20:80, 20:50] = True
        c_mask = np.zeros_like(surface)
        c_mask[30:40, 46:56] = True
        recipe = self._decomposed_relation_recipe("overlap")
        result = self._final_mask_relation_result(
            recipe,
            c_mask=c_mask,
            surface_mask=surface,
        )

        missing = dict(result)
        missing.pop("retained_decomposed_c_surface_relation")
        accepted, status = _inject_result_acceptance(recipe, missing)
        self.assertFalse(accepted)
        self.assertEqual(
            status["c_surface_relation_failure_reasons"],
            ["decomposed_c_surface_relation_metadata_missing"],
        )

        mismatched = dict(result)
        mismatched["retained_decomposed_c_surface_relation"] = {
            **result["retained_decomposed_c_surface_relation"],
            "mode": "adjacent",
        }
        accepted, status = _inject_result_acceptance(recipe, mismatched)
        self.assertFalse(accepted)
        self.assertIn(
            "decomposed_c_surface_relation_metadata_mismatch",
            status["c_surface_relation_failure_reasons"],
        )

    def test_c_only_rejects_an_injected_surface_companion(self) -> None:
        recipe = self._acceptance_recipe(
            self._target(
                "C_ONLY",
                surface_factor=None,
                required=("C",),
                forbidden=("F", "G", "D"),
            )
        )
        self.assertTrue(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C",), retained_factors=("C",)
                ),
            )
        )
        self.assertFalse(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "F"),
                    retained_factors=("C", "F"),
                ),
            )
        )

    def test_c_with_surface_requires_both_injected_target_factors(self) -> None:
        recipe = self._acceptance_recipe(
            self._target(
                "C_WITH_SURFACE",
                surface_factor="G",
                required=("C", "G"),
                forbidden=(),
            ),
            relation_mode="independent",
        )
        relation = self._c_surface_relation(
            applicable=True,
            mode="independent",
        )
        self.assertFalse(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "G"),
                    retained_factors=("C",),
                    c_surface_relation=relation,
                ),
            )
        )
        self.assertTrue(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "G"),
                    retained_factors=("C", "G"),
                    c_surface_relation=relation,
                ),
            )
        )

    def test_surface_only_rejects_retained_injected_c_but_allows_other_surface(
        self,
    ) -> None:
        recipe = self._acceptance_recipe(self._target())
        self.assertTrue(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("F", "G"),
                    retained_factors=("F", "G"),
                ),
            )
        )
        self.assertFalse(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "F"),
                    retained_factors=("C", "F"),
                ),
            )
        )

    def test_only_failed_positions_retry_and_order_is_preserved(self) -> None:
        sampler = self._Sampler({0: "inject", 1: "inject"})
        composed_indices: list[list[int]] = []

        def compose(recipes, **_kwargs):
            composed_indices.append(
                [recipe.synthetic_index for recipe in recipes]
            )
            return self._outputs(
                recipes,
                passing_attempt_by_index={0: 0, 1: 2},
            )

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0, 1],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=4,
            )

        self.assertEqual(composed_indices, [[0, 1], [1], [1]])
        self.assertEqual([recipe.synthetic_index for recipe in recipes], [0, 1])
        self.assertEqual([recipe.attempt for recipe in recipes], [0, 2])
        self.assertEqual([int(result["marker"]) for result in results], [0, 2])

    def test_background_eafd_alone_cannot_accept_injection(self) -> None:
        sampler = self._Sampler({0: "inject"})

        def compose(recipes, **_kwargs):
            return self._outputs(
                recipes,
                passing_attempt_by_index={0: 1},
                background_only_on_failure=True,
            )

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=3,
            )
        self.assertEqual(recipes[0].attempt, 1)

    def test_no_injection_empty_label_is_accepted_without_retry(self) -> None:
        sampler = self._Sampler({0: "no_injection"})
        calls = 0

        def compose(recipes, **_kwargs):
            nonlocal calls
            calls += 1
            return self._outputs(recipes, passing_attempt_by_index={})

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=3,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(recipes[0].attempt, 0)
        self.assertEqual(len(sampler.calls), 1)
        history = results[0]["label_consistency_attempt_history"]
        self.assertEqual(len(history), 1)
        self.assertTrue(history[0]["composition_accepted"])
        self.assertTrue(history[0]["retention_target_satisfied"])
        self.assertEqual(history[0]["proposal_phase"], "sampled")

    def test_exhaustion_is_fail_closed(self) -> None:
        sampler = self._Sampler({0: "inject"})

        def compose(recipes, **_kwargs):
            return self._outputs(recipes, passing_attempt_by_index={})

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            with self.assertRaisesRegex(
                InputContractError, "INJECT_RETRY_EXHAUSTED"
            ):
                _resolve_label_consistent_batch(
                    [0],
                    sampler=sampler,
                    backgrounds=object(),
                    compositor=object(),
                    max_inject_attempts=2,
                )

    def test_source_domain_failure_retries_with_new_donor_and_angle(self) -> None:
        class CoverageSampler(self._Sampler):
            def sample(self, index: int, **kwargs) -> SampleRecipe:
                recipe = super().sample(index, **kwargs)
                placement = replace(
                    recipe.placements[0],
                    asset_id=f"atlas-attempt-{recipe.attempt}",
                    donor_sample_id=f"donor-attempt-{recipe.attempt}",
                    rotation_degrees=float(recipe.attempt * 31),
                )
                return replace(recipe, placements=(placement,))

        sampler = CoverageSampler({0: "inject"})
        candidates: list[tuple[str, str, float]] = []

        def compose(recipes, **_kwargs):
            outputs = self._outputs(
                recipes,
                passing_attempt_by_index={0: 0},
            )
            geometry = []
            for recipe in recipes:
                placement = recipe.placements[0]
                candidates.append(
                    (
                        placement.asset_id,
                        placement.donor_sample_id,
                        placement.rotation_degrees,
                    )
                )
                geometry.append(
                    self._source_domain_geometry(
                        accepted=recipe.attempt > 0
                    )
                )
            outputs["retained_injected_surface_union_geometry"] = tuple(
                geometry
            )
            return outputs

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=3,
            )

        self.assertEqual(recipes[0].attempt, 1)
        self.assertEqual(
            candidates,
            [
                ("atlas-attempt-0", "donor-attempt-0", 0.0),
                ("atlas-attempt-1", "donor-attempt-1", 31.0),
            ],
        )
        history = results[0]["label_consistency_attempt_history"]
        self.assertEqual(len(history), 2)
        self.assertIn(
            "surface_atlas_source_domain_does_not_cover_recipient",
            history[0]["surface_geometry_failure_reasons"],
        )
        self.assertTrue(history[1]["retention_target_satisfied"])

    def test_source_domain_retry_exhaustion_reports_last_coverage_failure(
        self,
    ) -> None:
        sampler = self._Sampler({0: "inject"})

        def compose(recipes, **_kwargs):
            outputs = self._outputs(
                recipes,
                passing_attempt_by_index={0: 0},
            )
            outputs["retained_injected_surface_union_geometry"] = tuple(
                self._source_domain_geometry(accepted=False)
                for _ in recipes
            )
            return outputs

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            with self.assertRaises(InputContractError) as raised:
                _resolve_label_consistent_batch(
                    [0],
                    sampler=sampler,
                    backgrounds=object(),
                    compositor=object(),
                    max_inject_attempts=2,
                )

        diagnostic = str(raised.exception)
        self.assertIn("INJECT_RETRY_EXHAUSTED", diagnostic)
        self.assertIn("'attempts_evaluated': 2", diagnostic)
        self.assertIn(
            "surface_atlas_source_domain_does_not_cover_recipient",
            diagnostic,
        )
        self.assertEqual(
            [(index, attempt) for index, attempt, _ in sampler.calls],
            [(0, 0), (0, 1)],
        )

    def test_native_c_geometry_mismatch_retries_and_records_attempts(
        self,
    ) -> None:
        class NativeCSampler(self._Sampler):
            def sample(self, index: int, **kwargs) -> SampleRecipe:
                recipe = super().sample(index, **kwargs)
                placement = replace(
                    recipe.placements[0],
                    semantic_factors=FACTORS,
                    semantic_factor_scores={
                        factor: 0.8 for factor in FACTORS
                    },
                )
                target = LabelConsistencyRetryTests._target(
                    "C_WITH_SURFACE",
                    required=FACTORS,
                    forbidden=(),
                )
                return replace(
                    recipe,
                    placements=(placement,),
                    retention_target=target,
                )

        sampler = NativeCSampler({0: "inject"})

        def compose(recipes, **_kwargs):
            outputs = self._outputs(
                recipes,
                passing_attempt_by_index={0: 0},
            )
            for position, recipe in enumerate(recipes):
                for factor_index, (y, x) in enumerate(
                    ((0, 1), (0, 0), (1, 0), (1, 1))
                ):
                    outputs["injected_factor_visible"][
                        position, factor_index, y, x
                    ] = True
                scoring = outputs["scoring"][position]
                for factor_index, (y, x) in enumerate(
                    ((0, 1), (0, 0), (1, 0), (1, 1))
                ):
                    scoring["retained_factor_masks"][factor_index, y, x] = (
                        True
                    )
                scoring["eafd_mask"] = scoring["retained_factor_masks"].any(
                    axis=0
                )
                for factor in FACTORS:
                    scoring["factor_scores"][factor] = 0.5
                    scoring["factor_levels"][factor] = "M"
            outputs["native_c_geometry_support_by_placement"] = tuple(
                (
                    self._native_c_geometry_support(
                        accepted=recipe.attempt > 0
                    ),
                )
                for recipe in recipes
            )
            return outputs

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            recipes, results = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=3,
            )

        self.assertEqual(recipes[0].attempt, 1)
        history = results[0]["label_consistency_attempt_history"]
        self.assertEqual(len(history), 2)
        self.assertFalse(history[0]["native_c_geometry_support_valid"])
        self.assertIn(
            "native_c_geometry_support_mismatch",
            history[0]["native_c_geometry_support_failure_reasons"],
        )
        self.assertTrue(history[1]["native_c_geometry_support_valid"])
        self.assertTrue(
            history[1]["native_c_geometry_support"][0]["accepted"]
        )

    def test_native_c_geometry_retry_exhaustion_reports_last_mismatch(
        self,
    ) -> None:
        class NativeCSampler(self._Sampler):
            def sample(self, index: int, **kwargs) -> SampleRecipe:
                recipe = super().sample(index, **kwargs)
                placement = replace(
                    recipe.placements[0],
                    semantic_factors=FACTORS,
                    semantic_factor_scores={
                        factor: 0.8 for factor in FACTORS
                    },
                )
                return replace(
                    recipe,
                    placements=(placement,),
                    retention_target=LabelConsistencyRetryTests._target(
                        "C_WITH_SURFACE",
                        required=FACTORS,
                        forbidden=(),
                    ),
                )

        sampler = NativeCSampler({0: "inject"})

        def compose(recipes, **_kwargs):
            outputs = self._outputs(
                recipes,
                passing_attempt_by_index={0: 0},
            )
            for position in range(len(recipes)):
                for factor_index, (y, x) in enumerate(
                    ((0, 1), (0, 0), (1, 0), (1, 1))
                ):
                    outputs["injected_factor_visible"][
                        position, factor_index, y, x
                    ] = True
                scoring = outputs["scoring"][position]
                for factor_index, (y, x) in enumerate(
                    ((0, 1), (0, 0), (1, 0), (1, 1))
                ):
                    scoring["retained_factor_masks"][factor_index, y, x] = (
                        True
                    )
                scoring["eafd_mask"] = scoring["retained_factor_masks"].any(
                    axis=0
                )
                for factor in FACTORS:
                    scoring["factor_scores"][factor] = 0.5
                    scoring["factor_levels"][factor] = "M"
            outputs["native_c_geometry_support_by_placement"] = tuple(
                (self._native_c_geometry_support(accepted=False),)
                for _ in recipes
            )
            return outputs

        with patch("eafd_raw_synthesis.pipeline._compose_batch", compose):
            with self.assertRaises(InputContractError) as raised:
                _resolve_label_consistent_batch(
                    [0],
                    sampler=sampler,
                    backgrounds=object(),
                    compositor=object(),
                    max_inject_attempts=2,
                )

        diagnostic = str(raised.exception)
        self.assertIn("INJECT_RETRY_EXHAUSTED", diagnostic)
        self.assertIn("native_c_geometry_support_mismatch", diagnostic)
        self.assertIn("'native_c_geometry_support_valid': False", diagnostic)

    def test_retry_cap_changes_output_identity_not_candidate_stream(self) -> None:
        first = load_config()
        self.assertEqual(
            _recipe_config_fingerprint(first),
            "2cde72deb5c64cab9317d7f29ba82e6af183d40b771caa890f89deb12490b1c7",
        )
        self.assertEqual(
            _composition_recipe_config_fingerprint(first),
            "93794256dc00ddbe8b17057a133de442c3a2d9febe23f59bf4771c5111a47fbc",
        )
        self.assertEqual(
            stable_digest(
                {
                    "assets": first["assets"],
                    "appearance_encoding": {
                        "mode": first["harmonization"]["mode"],
                        "epsilon": first["harmonization"]["epsilon"],
                        "shadow_chroma_floor": first["harmonization"][
                            "shadow_chroma_floor"
                        ],
                    },
                    "scoring": first["scoring"],
                    "specimen_roi": SPECIMEN_ROI_POLICY,
                }
            ),
            "a88aeeb5733e4c87ef48a38d04d24626f2e5401c6d364b6bc5aa008c657d0dcc",
        )
        second = load_config()
        second["synthesis"]["label_consistency"][
            "max_inject_attempts"
        ] = 64
        validate_config(second)

        self.assertNotEqual(
            _recipe_config_fingerprint(first),
            _recipe_config_fingerprint(second),
        )
        self.assertEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(second),
        )

        recovery_start_changed = load_config()
        recovery_start_changed["synthesis"]["label_consistency"][
            "retry_recovery"
        ]["start_attempt"] = 32
        validate_config(recovery_start_changed)
        self.assertNotEqual(
            _recipe_config_fingerprint(first),
            _recipe_config_fingerprint(recovery_start_changed),
        )
        self.assertNotEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(recovery_start_changed),
        )

        recovery_policy_changed = load_config()
        recovery_policy_changed["synthesis"]["label_consistency"][
            "retry_recovery"
        ]["policy_id"] = "future_retry_recovery_policy"
        self.assertNotEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(recovery_policy_changed),
        )

        proposal_changed = load_config()
        proposal_changed["synthesis"]["label_consistency"][
            "decomposed_c_surface_relation"
        ]["proposal_policy_id"] = "future_proposal_policy"
        self.assertNotEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(proposal_changed),
        )

        capacity_changed = load_config()
        capacity_changed["synthesis"]["samples_per_background"] = 20
        validate_config(capacity_changed)
        self.assertNotEqual(
            _recipe_config_fingerprint(first),
            _recipe_config_fingerprint(capacity_changed),
        )
        self.assertEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(capacity_changed),
        )

        target_changed = load_config()
        target_changed["synthesis"]["retention_targets"][
            "surface_factor_probabilities"
        ] = {"F": 0.0, "G": 1.0, "D": 0.0}
        validate_config(target_changed)
        self.assertNotEqual(
            _recipe_config_fingerprint(first),
            _recipe_config_fingerprint(target_changed),
        )
        self.assertNotEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(target_changed),
        )

        retry_strength_changed = load_config()
        retry_strength_changed["synthesis"]["label_consistency"][
            "retry_min_residual_strength"
        ] = 1.20
        validate_config(retry_strength_changed)
        self.assertNotEqual(
            _recipe_config_fingerprint(first),
            _recipe_config_fingerprint(retry_strength_changed),
        )
        self.assertNotEqual(
            _composition_recipe_config_fingerprint(first),
            _composition_recipe_config_fingerprint(retry_strength_changed),
        )


class DonorAssetManifestValidationTests(unittest.TestCase):
    @staticmethod
    def _bank_fixture(root: Path) -> tuple[dict, dict]:
        raw = root / "raw"
        raw.mkdir()
        factor = np.zeros((64, 64), dtype=bool)
        factor[20:44, 20:44] = True
        write_complete_sample(
            raw,
            "-5_1_1",
            width=64,
            height=64,
            factor_masks={"F": factor},
        )
        config = load_config()
        config["assets"]["normalized_size"] = 512
        raw_manifest = index_raw_folder(raw, config=config)
        bank = build_asset_bank(
            raw_manifest,
            output_root=root / "asset_bank",
            config=config,
        )
        return config, bank

    def test_manifest_normalized_size_must_match_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, bank = self._bank_fixture(Path(directory))

            wrong_manifest = copy.deepcopy(bank)
            wrong_manifest["normalized_size"] = 32
            wrong_manifest["asset_bank_fingerprint"] = asset_bank_fingerprint(
                wrong_manifest
            )
            with self.assertRaisesRegex(
                InputContractError,
                "DONOR_BANK_NORMALIZED_SIZE_MISMATCH",
            ):
                _validate_donor_asset_manifest(wrong_manifest, config)

            wrong_config = copy.deepcopy(config)
            wrong_config["assets"]["normalized_size"] = 32
            with self.assertRaisesRegex(
                InputContractError,
                "DONOR_BANK_NORMALIZED_SIZE_MISMATCH",
            ):
                _validate_donor_asset_manifest(bank, wrong_config)

    def test_every_asset_normalized_size_must_match_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, bank = self._bank_fixture(Path(directory))
            changed = copy.deepcopy(bank)
            changed["assets"][0]["normalized_size"] = 32
            changed["asset_bank_fingerprint"] = asset_bank_fingerprint(changed)

            with self.assertRaisesRegex(
                InputContractError,
                "ASSET_NORMALIZED_SIZE_MISMATCH",
            ):
                _validate_donor_asset_manifest(changed, config)

    def test_union_boundary_run_metadata_must_be_finite_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, bank = self._bank_fixture(Path(directory))
            for value in (float("nan"), -0.01, 1.01, True, "invalid"):
                changed = copy.deepcopy(bank)
                changed["assets"][0][
                    "normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction"
                ] = value
                changed["asset_bank_fingerprint"] = asset_bank_fingerprint(
                    changed
                )
                with self.subTest(value=value), self.assertRaisesRegex(
                    InputContractError,
                    "ASSET_NORMALIZED_UNION_BOUNDARY_RUN_INVALID",
                ):
                    _validate_donor_asset_manifest(changed, config)

    def test_v10_compact_thin_attestations_are_required_and_positive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, bank = self._bank_fixture(Path(directory))
            fields = (
                "normalized_semantic_union_compactness",
                "normalized_semantic_union_feret_over_mean_interior_thickness",
            )
            for field in fields:
                missing = copy.deepcopy(bank)
                missing["assets"][0].pop(field)
                missing["asset_bank_fingerprint"] = asset_bank_fingerprint(
                    missing
                )
                with self.subTest(field=field, case="missing"), self.assertRaisesRegex(
                    InputContractError,
                    "ASSET_V10_SHAPE_ATTESTATION_MISSING",
                ):
                    _validate_donor_asset_manifest(missing, config)

                zero = copy.deepcopy(bank)
                zero["assets"][0][field] = 0.0
                zero["asset_bank_fingerprint"] = asset_bank_fingerprint(zero)
                with self.subTest(field=field, case="zero"), self.assertRaisesRegex(
                    InputContractError,
                    "ASSET_NORMALIZED_UNION_.*_INVALID",
                ):
                    _validate_donor_asset_manifest(zero, config)

    def test_every_v10_boundary_and_primitive_attestation_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config, bank = self._bank_fixture(Path(directory))
            fields = (
                "normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction",
                "normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction",
                "normalized_semantic_union_robust_straight_boundary_fraction",
                "normalized_semantic_union_oriented_aspect_ratio",
                "normalized_semantic_union_solidity",
                "normalized_semantic_union_convexity",
                "normalized_semantic_union_maximum_convexity_defect_depth_over_feret",
            )
            for field in fields:
                missing = copy.deepcopy(bank)
                missing["assets"][0].pop(field)
                missing["asset_bank_fingerprint"] = asset_bank_fingerprint(
                    missing
                )
                with self.subTest(field=field), self.assertRaisesRegex(
                    InputContractError,
                    "ASSET_V10_SHAPE_ATTESTATION_MISSING",
                ):
                    _validate_donor_asset_manifest(missing, config)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class PipelineSmokeTests(unittest.TestCase):
    def test_empty_donor_bank_fails_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            write_complete_sample(raw, "20_1_1", width=64, height=64)
            config = load_config()
            config["assets"]["normalized_size"] = 512
            config["synthesis"].update(
                {
                    "device": "cpu",
                    "require_cuda": False,
                    "output_height": 64,
                    "output_width": 64,
                    "samples_per_background": 1,
                }
            )
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {
                "C_ONLY": 0.0,
                "C_WITH_SURFACE": 0.0,
                "SURFACE_ONLY": 1.0,
            }
            raw_manifest, asset_manifest = prepare_raw_data(
                raw,
                root / "work",
                config=config,
            )
            self.assertEqual(asset_manifest["assets"], [])

            output = root / "out"
            with self.assertRaisesRegex(
                InputContractError,
                "DONOR_BANK_ASSETS_EMPTY",
            ):
                generate_dataset(
                    raw_manifest,
                    root / "work" / "asset_bank",
                    output,
                    config=config,
                    count=1,
                )
            self.assertFalse(output.exists())

    def test_four_factor_prepare_generate_and_omission_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            write_complete_sample(raw, "20_1_1", width=65, height=64)
            factor = np.zeros((64, 64), dtype=bool)
            factor[12:52, 12:52] = True
            write_complete_sample(
                raw,
                "-5_1_2",
                width=64,
                height=64,
                factor_masks={"F": factor},
            )
            config = load_config()
            config["assets"]["normalized_size"] = 512
            config["synthesis"].update(
                {
                    "device": "cpu",
                    "require_cuda": False,
                    "batch_size": 1,
                    "output_height": 64,
                    "output_width": 64,
                    "samples_per_background": 1,
                    "writer_workers": 1,
                    "roi_buckets": [32, 64],
                    "recipe_probabilities": {"inject": 1.0, "no_injection": 0.0},
                    "injected_asset_count": [1, 1],
                    "placement_scale_fraction": [1.0, 1.0],
                    "center_fraction": [0.5, 0.5],
                    "rotation_degrees": [0.0, 0.0],
                }
            )
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {
                "C_ONLY": 0.0,
                "C_WITH_SURFACE": 0.0,
                "SURFACE_ONLY": 1.0,
            }
            auxiliary = config["harmonization"]["local_luminance_auxiliary"]
            auxiliary["reinforce_probability_by_level"] = {
                "L": 0.999,
                "M": 0.999,
                "H": 0.999,
            }
            auxiliary["reinforce_delta_lstar_by_level"] = {
                "L": [1.0, 1.0],
                "M": [1.0, 1.0],
                "H": [1.0, 1.0],
            }
            auxiliary["local_severity_gamma"] = [1.0, 1.0]
            appearance = config["synthesis"]["label_consistency"][
                "preobservation_appearance_support"
            ]
            # This 64 px contract fixture validates manifests, scoring, and
            # deterministic replay; the production appearance floor is tested
            # with purpose-built compositor inputs below.
            appearance["minimum_eafd_delta_e_support_fraction"] = 0.0
            appearance["minimum_factor_delta_e_support_fraction"] = 0.0
            appearance["minimum_factor_strength_support_fraction"] = 0.0
            postseal = config["synthesis"]["label_consistency"][
                "recipient_surface_appearance_feather"
            ]
            postseal["minimum_eafd_delta_e_support_fraction"] = 0.0
            postseal["minimum_factor_delta_e_support_fraction"] = 0.0
            validate_config(config)
            raw_manifest, asset_manifest = prepare_raw_data(
                raw, root / "work", config=config
            )
            self.assertEqual(raw_manifest["schema_version"], "eafd.raw_manifest.v3")
            self.assertEqual(
                asset_manifest["schema_version"], "eafd.factor_asset_bank.v12"
            )
            summary = generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out",
                config=config,
                start_index=1,
                count=1,
            )
            self.assertEqual(
                summary["schema_version"], "eafd.synthesis_run_summary.v11"
            )
            self.assertEqual(summary["background_count"], 2)
            self.assertEqual(summary["total_sample_capacity"], 2)
            self.assertEqual(
                summary["background_usage_by_sample_id"],
                {"-5_1_2": 0, "20_1_1": 1},
            )
            self.assertEqual(summary["distinct_background_count"], 1)
            self.assertEqual(summary["background_usage_min"], 0)
            self.assertEqual(summary["background_usage_max"], 1)
            self.assertEqual(
                summary["background_schedule_policy"]["policy_id"],
                "round_robin_v1",
            )
            self.assertEqual(
                summary["label_consistency"]["retried_sample_count"], 0
            )
            self.assertEqual(
                summary["label_consistency"]["rejected_attempt_count"], 0
            )
            self.assertEqual(
                summary["label_consistency"]["composition_evaluation_count"],
                1,
            )
            self.assertEqual(
                summary["label_consistency"][
                    "rejected_composition_evaluation_count"
                ],
                0,
            )
            self.assertEqual(len(summary["donor_banks"]), 1)
            donor_provenance = summary["donor_banks"][0]
            self.assertEqual(
                donor_provenance["source_annotation_manifest_sha256"],
                raw_manifest["annotation_manifest_sha256"],
            )
            self.assertEqual(len(donor_provenance["asset_manifest_sha256"]), 64)
            persisted_summary = json.loads(
                (root / "out" / "run_summary.json").read_text()
            )
            self.assertEqual(
                persisted_summary["donor_banks"],
                summary["donor_banks"],
            )
            placement_geometry = summary["placement_geometry"]
            expected_geometry_policy = {
                "surface_asset_locality_policy_id": (
                    "whole_specimen_surface_atlas_v1"
                ),
                "surface_atlas_center_policy_id": (
                    "recipient_specimen_bbox_center_parity_aware_v2"
                ),
                "surface_atlas_roi_policy_id": (
                    "overscanned_smallest_covering_bucket_for_recipient_specimen_bbox_v1"
                ),
                "asset_count_by_profile": config["synthesis"][
                    "retention_targets"
                ]["asset_count_by_profile"],
                "placement_transform_policy_id": (
                    "parity_aware_centered_same_parity_diagonal_pad_v3"
                ),
                "local_c_factor_patch_geometry_policy_id": (
                    "local_c_factor_patch_geometry_v1"
                ),
                "c_with_surface_minimum_roi_size_pixels": 256,
            }
            self.assertEqual(
                placement_geometry["policy"],
                expected_geometry_policy,
            )
            self.assertEqual(
                placement_geometry["accepted_placement_count_by_profile"],
                {"SURFACE_ONLY": {"1": 1}},
            )
            self.assertEqual(
                placement_geometry["accepted_surface_roi_size_counts"],
                {"128": 1},
            )
            self.assertEqual(
                placement_geometry["accepted_surface_slot_count"], 1
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_effective_linear_magnification"
                ]["count"],
                0,
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_effective_linear_magnification"
                ]["scope"],
                "legacy_local_surface_assets_only",
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_atlas_center_error_pixels"
                ]["count"],
                1,
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_atlas_roi_to_specimen_diameter_ratio"
                ]["count"],
                1,
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_atlas_recipient_surface_uncovered_pixel_count"
                ]["max"],
                0.0,
            )
            self.assertEqual(
                placement_geometry[
                    "accepted_surface_atlas_recipient_surface_uncovered_fraction"
                ]["max"],
                0.0,
            )
            self.assertEqual(
                summary["surface_asset_geometry"]["policy_id"],
                "whole_specimen_surface_atlas_v1",
            )
            self.assertEqual(
                summary["surface_asset_geometry"]["asset_kind"],
                "surface_atlas",
            )
            self.assertEqual(
                persisted_summary["placement_geometry"],
                placement_geometry,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )
            self.assertEqual(record["schema_version"], "eafd.synthetic_record.v11")
            self.assertEqual(
                record["recipe_config_fingerprint"],
                summary["recipe_config_fingerprint"],
            )
            self.assertEqual(
                record["composition_recipe_config_fingerprint"],
                summary["composition_recipe_config_fingerprint"],
            )
            expected_local_c_geometry = config["synthesis"][
                "placement_transform"
            ]["local_c_factor_patch_geometry"]
            self.assertEqual(
                record["placement_transform"]["policy"][
                    "local_c_factor_patch_geometry"
                ],
                expected_local_c_geometry,
            )
            self.assertEqual(
                summary["placement_transform"]["policy"][
                    "local_c_factor_patch_geometry"
                ],
                expected_local_c_geometry,
            )
            self.assertEqual(
                persisted_summary["placement_transform"]["policy"][
                    "local_c_factor_patch_geometry"
                ],
                expected_local_c_geometry,
            )
            self.assertEqual(
                record["label_consistency"]["policy_id"],
                LABEL_CONSISTENCY_POLICY_ID,
            )
            self.assertEqual(
                record["retention_target"]["profile"], "SURFACE_ONLY"
            )
            self.assertEqual(len(record["recipe"]["placements"]), 1)
            self.assertEqual(
                record["recipe"]["placements"][0]["asset_kind"],
                "surface_atlas",
            )
            self.assertEqual(record["retention_target"]["required_factors"], ["F"])
            self.assertTrue(
                record["label_consistency"]["retention_target_satisfied"]
            )
            self.assertIn(
                "F", record["label_consistency"]["retained_injected_factors"]
            )
            atlas_geometry = record["label_consistency"][
                "retained_injected_surface_union_geometry"
            ]
            self.assertEqual(
                atlas_geometry[
                    "surface_atlas_recipient_surface_uncovered_pixel_count"
                ],
                0,
            )
            self.assertEqual(
                atlas_geometry[
                    "surface_atlas_recipient_surface_uncovered_fraction"
                ],
                0.0,
            )
            self.assertTrue(
                atlas_geometry[
                    "surface_atlas_source_domain_coverage_by_placement"
                ][0]["accepted"]
            )
            postseal_support = record["label_consistency"][
                "postseal_appearance_support"
            ]
            self.assertTrue(postseal_support["accepted"])
            self.assertTrue(postseal_support["postseal_8bit_delta_e"]["accepted"])
            self.assertEqual(
                summary["label_consistency"][
                    "accepted_postseal_appearance_support"
                ]["eafd_delta_e_support_fraction"]["count"],
                1,
            )
            self.assertEqual(
                summary["label_consistency"][
                    "retention_target_profile_counts"
                ],
                {"SURFACE_ONLY": 1},
            )
            self.assertEqual(
                record["label_consistency"]["accepted_attempt"], 0
            )
            self.assertEqual(
                record["label_consistency"]["attempts_evaluated"], 1
            )
            self.assertEqual(
                record["label_consistency"]["recipe_attempts_evaluated"], 1
            )
            self.assertEqual(
                record["label_consistency"]["rejected_attempt_count"], 0
            )
            self.assertEqual(
                record["label_consistency"][
                    "rejected_composition_evaluation_count"
                ],
                0,
            )
            self.assertEqual(
                record["label_consistency"]["composition_evaluations"], 1
            )
            self.assertEqual(
                record["label_consistency"][
                    "configured_max_inject_attempts"
                ],
                config["synthesis"]["label_consistency"][
                    "max_inject_attempts"
                ],
            )
            self.assertEqual(
                record["label_consistency"]["retry_recovery"],
                {
                    "policy_id": config["synthesis"][
                        "label_consistency"
                    ]["retry_recovery"]["policy_id"],
                    "start_attempt": 16,
                    "applied": False,
                    "recovery_attempt_rank": None,
                    "surface_residual_strength_mode": "sampled",
                },
            )
            self.assertEqual(
                summary["label_consistency"]["retry_recovery"],
                {
                    "policy": config["synthesis"]["label_consistency"][
                        "retry_recovery"
                    ],
                    "accepted_sample_count": 0,
                    "accepted_sample_count_by_profile": {},
                },
            )
            self.assertGreater(
                record["label_consistency"][
                    "retained_injected_pixel_count"
                ],
                0,
            )
            self.assertEqual(
                record["background_schedule_policy_id"], "round_robin_v1"
            )
            self.assertEqual(set(record["factor_scores"]), {"C", "F", "G", "D"})
            self.assertEqual(record["mask_status"]["C"], "omitted_below_0.25")
            self.assertIn("EAFD", record["mask_paths"])
            self.assertIn("appearance_augmentation", record)
            self.assertIn(
                "retained_eafd_appearance_clip",
                record["appearance_augmentation"]["local_luminance"],
            )
            self.assertEqual(
                record["appearance_augmentation"]["local_luminance"][
                    "policy_id"
                ],
                "stochastic_severity_conditioned_lstar_v1",
            )
            luminance = record["appearance_augmentation"][
                "local_luminance"
            ]
            self.assertIn(
                luminance["resolution_reason"],
                {
                    "reinforce_applied",
                    "reinforce_headroom_exhausted",
                    "stochastic_preserve",
                },
            )
            self.assertEqual(
                luminance["selected_for_reinforcement"],
                luminance["selector_unit"]
                < luminance["application_probability"],
            )
            self.assertGreater(
                record["appearance_augmentation"]["local_luminance"][
                    "support_pixel_count"
                ],
                0,
            )

            generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out_replay",
                config=config,
                start_index=1,
                count=1,
            )
            self.assertEqual(
                (root / "out" / "synthetic_manifest.jsonl").read_bytes(),
                (root / "out_replay" / "synthetic_manifest.jsonl").read_bytes(),
            )
            for relative in sorted(
                path.relative_to(root / "out")
                for path in (root / "out").rglob("*")
                if path.is_file() and path.parent.name in {"images", "masks"}
            ):
                first = hashlib.sha256((root / "out" / relative).read_bytes()).digest()
                replay = hashlib.sha256(
                    (root / "out_replay" / relative).read_bytes()
                ).digest()
                self.assertEqual(first, replay)

            requested_source = raw / raw_manifest["samples"][1]["image_path"]
            original_bytes = requested_source.read_bytes()
            requested_source.write_bytes(b"tampered raw")
            with self.assertRaisesRegex(
                InputContractError, "RAW_HASH_MISMATCH_AFTER_INDEX"
            ):
                generate_dataset(
                    raw_manifest,
                    root / "work" / "asset_bank",
                    root / "out_tampered_raw",
                    config=config,
                    start_index=1,
                    count=1,
                )
            requested_source.write_bytes(original_bytes)

            asset_path = root / "work" / "asset_bank" / asset_manifest["assets"][0]["path"]
            asset_path.write_bytes(asset_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(InputContractError, "ASSET_HASH_MISMATCH"):
                generate_dataset(
                    raw_manifest,
                    root / "work" / "asset_bank",
                    root / "out_tampered_asset",
                    config=config,
                    start_index=1,
                    count=1,
                )

    def test_record_uses_gated_visible_c_contributor_score(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()

            # This H source C is valid inside the production ROI of its native
            # 128x64 image, but the centered 32x64 cover crop removes it from
            # the synthesis frame.
            cropped_high_c = np.zeros((64, 128), dtype=bool)
            cropped_high_c[30:32, 36:48] = True
            write_complete_sample(
                raw,
                "-5_1_1",
                width=128,
                height=64,
                factor_masks={"C": cropped_high_c},
                c_score=0.90,
            )

            retained_low_c = np.zeros((64, 64), dtype=bool)
            retained_low_c[30:32, 20:44] = True
            write_complete_sample(
                raw,
                "0_1_2",
                width=64,
                height=64,
                factor_masks={"C": retained_low_c},
                c_score=0.30,
            )
            # Keep a second eligible non-self donor so this end-to-end fixture
            # still exercises deterministic choice among multiple C assets.
            write_complete_sample(
                raw,
                "0_1_3",
                width=64,
                height=64,
                factor_masks={"C": retained_low_c},
                c_score=0.30,
            )

            config = load_config()
            config["assets"]["normalized_size"] = 512
            config["synthesis"].update(
                {
                    "device": "cpu",
                    "require_cuda": False,
                    "batch_size": 1,
                    "output_height": 64,
                    "output_width": 32,
                    "samples_per_background": 1,
                    "writer_workers": 1,
                    "roi_buckets": [32, 64],
                    "recipe_probabilities": {"inject": 1.0, "no_injection": 0.0},
                    "injected_asset_count": [1, 1],
                    "placement_scale_fraction": [1.0, 1.0],
                    "center_fraction": [0.5, 0.5],
                    "rotation_degrees": [0.0, 0.0],
                }
            )
            config["synthesis"]["retention_targets"][
                "profile_probabilities"
            ] = {
                "C_ONLY": 1.0,
                "C_WITH_SURFACE": 0.0,
                "SURFACE_ONLY": 0.0,
            }
            config["observation"].update(
                {
                    "brightness": [1.0, 1.0],
                    "contrast": [1.0, 1.0],
                    "gamma": [1.0, 1.0],
                    "white_balance": [1.0, 1.0],
                    "gaussian_noise_std": [0.0, 0.0],
                    "blur_probability": 0.0,
                }
            )
            appearance = config["synthesis"]["label_consistency"][
                "preobservation_appearance_support"
            ]
            appearance["minimum_eafd_delta_e_support_fraction"] = 0.0
            appearance["minimum_factor_delta_e_support_fraction"] = 0.0
            appearance["minimum_factor_strength_support_fraction"] = 0.0
            validate_config(config)
            raw_manifest, _ = prepare_raw_data(raw, root / "work", config=config)
            generate_dataset(
                raw_manifest,
                root / "work" / "asset_bank",
                root / "out",
                config=config,
                count=1,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )

            self.assertEqual(record["background_sample_id"], "-5_1_1")
            self.assertAlmostEqual(record["background_factor_scores"]["C"], 0.90)
            self.assertAlmostEqual(
                record["visible_contributor_factor_scores"]["C"], 0.30
            )
            self.assertAlmostEqual(record["factor_scores"]["C"], 0.30)
            self.assertEqual(record["factor_levels"]["C"], "L")


if __name__ == "__main__":
    unittest.main()
