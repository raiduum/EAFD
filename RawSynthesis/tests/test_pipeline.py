from __future__ import annotations

import copy
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eafd_raw_synthesis.assets import asset_bank_fingerprint, build_asset_bank
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.pipeline import (
    _composition_recipe_config_fingerprint,
    _inject_result_is_accepted,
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

from helpers import write_complete_sample

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


class LabelConsistencyRetryTests(unittest.TestCase):
    @staticmethod
    def _target(
        profile: str = "SURFACE_ONLY",
        *,
        surface_factor: str | None = "F",
        required: tuple[str, ...] = ("F",),
        forbidden: tuple[str, ...] = ("C",),
    ) -> RetentionTarget:
        return RetentionTarget(
            policy_id="deterministic_retained_factor_target_v1",
            profile=profile,
            surface_factor=surface_factor,
            required_factors=required,
            forbidden_factors=forbidden,
            target_seed=123,
        )

    @staticmethod
    def _placement() -> PlacementRecipe:
        return PlacementRecipe(
            asset_id="asset",
            donor_sample_id="donor",
            semantic_factors=("F",),
            semantic_factor_scores={"F": 0.8},
            center_x_fraction=0.5,
            center_y_fraction=0.5,
            roi_size=2,
            rotation_degrees=0.0,
            residual_strength=1.0,
            z_order=0,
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
            "marker": np.asarray(markers),
        }

    @staticmethod
    def _acceptance_result(
        *,
        injected_factors: tuple[str, ...],
        retained_factors: tuple[str, ...],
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
            "scoring": {
                "retained_factor_masks": retained,
                "eafd_mask": eafd,
                "eafd_level": "L" if eafd.any() else None,
            },
        }

    @classmethod
    def _acceptance_recipe(cls, target: RetentionTarget) -> SampleRecipe:
        return SampleRecipe(
            synthetic_id="syn_target",
            synthetic_index=0,
            background_sample_id="background",
            synthesis_mode="inject",
            recipe_seed=1,
            attempt=0,
            placements=(cls._placement(),),
            observation={},
            retention_target=target,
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
            )
        )
        self.assertFalse(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "G"), retained_factors=("C",)
                ),
            )
        )
        self.assertTrue(
            _inject_result_is_accepted(
                recipe,
                self._acceptance_result(
                    injected_factors=("C", "G"),
                    retained_factors=("C", "G"),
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
            recipes, _ = _resolve_label_consistent_batch(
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
            recipes, _ = _resolve_label_consistent_batch(
                [0],
                sampler=sampler,
                backgrounds=object(),
                compositor=object(),
                max_inject_attempts=3,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(recipes[0].attempt, 0)
        self.assertEqual(len(sampler.calls), 1)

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

    def test_retry_cap_changes_output_identity_not_candidate_stream(self) -> None:
        first = load_config()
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
        config["assets"]["normalized_size"] = 64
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


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class PipelineSmokeTests(unittest.TestCase):
    def test_empty_donor_bank_fails_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            write_complete_sample(raw, "20_1_1", width=64, height=64)
            config = load_config()
            config["assets"]["normalized_size"] = 64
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
            config["assets"]["normalized_size"] = 64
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
            retention = config["synthesis"]["retention_targets"]
            retention[
                "surface_asset_maximum_source_specimen_area_fraction"
            ] = 1.0
            retention[
                "surface_asset_maximum_source_dimension_fraction"
            ] = 1.0
            retention["surface_asset_maximum_semantic_bbox_fraction"] = 1.0
            retention["asset_count_by_profile"]["SURFACE_ONLY"] = [1, 1]
            retention["surface_target_scale_fractions"] = [0.5, 1.0]
            retention["surface_target_scale_probabilities"] = [0.0, 1.0]
            retention[
                "surface_target_minimum_total_roi_area_fraction_by_factor"
            ] = {"F": 1.0, "G": 1.0, "D": 1.0}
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
            validate_config(config)
            raw_manifest, asset_manifest = prepare_raw_data(
                raw, root / "work", config=config
            )
            self.assertEqual(raw_manifest["schema_version"], "eafd.raw_manifest.v3")
            self.assertEqual(
                asset_manifest["schema_version"], "eafd.factor_asset_bank.v6"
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
                summary["schema_version"], "eafd.synthesis_run_summary.v7"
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
                key: config["synthesis"]["retention_targets"][key]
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
                {"64": 1},
            )
            self.assertEqual(
                placement_geometry["accepted_surface_slot_count"], 1
            )
            self.assertIn(
                placement_geometry["accepted_surface_periphery_slot_count"],
                (0, 1),
            )
            self.assertEqual(
                placement_geometry[
                    "c_surface_spatial_coupling_applied_count"
                ],
                0,
            )
            self.assertEqual(
                persisted_summary["placement_geometry"],
                placement_geometry,
            )
            record = json.loads(
                (root / "out" / "synthetic_manifest.jsonl").read_text()
            )
            self.assertEqual(record["schema_version"], "eafd.synthetic_record.v7")
            self.assertEqual(
                record["label_consistency"]["policy_id"],
                "retry_inject_until_retention_target_v2",
            )
            self.assertEqual(
                record["retention_target"]["profile"], "SURFACE_ONLY"
            )
            self.assertEqual(record["retention_target"]["required_factors"], ["F"])
            self.assertTrue(
                record["label_consistency"]["retention_target_satisfied"]
            )
            self.assertIn(
                "F", record["label_consistency"]["retained_injected_factors"]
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
            self.assertTrue(
                record["appearance_augmentation"]["local_luminance"][
                    "selected_for_reinforcement"
                ]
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

            config = load_config()
            config["assets"]["normalized_size"] = 64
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
            config["synthesis"]["retention_targets"][
                "asset_count_by_profile"
            ]["C_ONLY"] = [1, 1]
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
