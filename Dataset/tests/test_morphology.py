from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from eafd_dataset.config import DAMAGE_TYPES, load_config, refresh_config_hashes
from eafd_dataset.morphology import apply_morphology, build_morphology_scenario
from eafd_dataset.randomization import build_scenario, randomize_image


class MorphologyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
        yy, xx = np.mgrid[0:192, 0:192]
        texture = np.stack(
            [
                95 + ((xx + yy) % 31),
                100 + ((xx * 2 + yy) % 27),
                105 + ((xx + yy * 2) % 23),
            ],
            axis=2,
        ).astype(np.uint8)
        self.image = Image.fromarray(texture, mode="RGB")
        self.surface = np.ones((192, 192), dtype=np.uint8)

    def _scenario_for_damage(self, damage_type: str):
        for index in range(40):
            scenario = build_morphology_scenario(index, "X", self.config)
            if scenario["damage_types"] == [damage_type]:
                return scenario
        self.fail(f"No scheduled scenario found for {damage_type}")

    def test_all_five_parametric_assets_are_nonempty_deterministic_and_constrained(self):
        for damage_type in DAMAGE_TYPES:
            with self.subTest(damage_type=damage_type):
                scenario = self._scenario_for_damage(damage_type)
                first = apply_morphology(
                    self.image, self.surface, "source_same", scenario, self.config
                )
                second = apply_morphology(
                    self.image, self.surface, "source_same", scenario, self.config
                )
                self.assertEqual(first.constraint_status, "pass")
                self.assertGreater(int(first.damage_masks[damage_type].sum()), 0)
                self.assertTrue(
                    all(
                        int(mask.sum()) == 0
                        for name, mask in first.damage_masks.items()
                        if name != damage_type
                    )
                )
                self.assertTrue(
                    np.array_equal(
                        first.damage_masks[damage_type], second.damage_masks[damage_type]
                    )
                )
                self.assertEqual(first.image.tobytes(), second.image.tobytes())
                self.assertEqual(len(first.damage_instances), 1)
                self.assertEqual(
                    first.damage_instances[0]["asset_origin"], "procedural_parametric"
                )
                if damage_type in {
                    "paste_discontinuity",
                    "granulation",
                    "crack",
                }:
                    self.assertIn(
                        "area_control_basis",
                        first.damage_instances[0]["realized_metrics"],
                    )

    def test_definite_recipe_requires_a_maskable_connected_microcrack(self):
        scenario = self._scenario_for_damage("crack")
        self.assertEqual(
            scenario["requested_early_freeze_evidence_level"], "definite"
        )
        result = apply_morphology(
            self.image, self.surface, "source_crack_gate", scenario, self.config
        )
        rules = [
            rule
            for rule in result.constraint_trace
            if rule["rule_id"]
            == "definite_early_freeze_requires_connected_microcrack"
        ]
        self.assertTrue(rules)
        self.assertTrue(rules[-1]["required"])
        self.assertTrue(rules[-1]["connected_microcrack_evidence"]["passed"])
        self.assertTrue(rules[-1]["passed"])

    def test_failed_definite_microcrack_gate_retries_then_marks_review(self):
        config = copy.deepcopy(self.config)
        config["constraints"]["max_attempts"] = 2
        config["damage"]["evidence_policy"][
            "min_component_pixels_floor"
        ] = 1_000_000
        scenario = self._scenario_for_damage("crack")
        result = apply_morphology(
            self.image, self.surface, "source_impossible_crack_gate", scenario, config
        )
        self.assertEqual(result.constraint_status, "review")
        self.assertEqual(result.generation_attempt_count, 2)
        rules = [
            rule
            for rule in result.constraint_trace
            if rule["rule_id"]
            == "definite_early_freeze_requires_connected_microcrack"
        ]
        self.assertEqual(len(rules), 2)
        self.assertTrue(all(rule["required"] for rule in rules))
        self.assertTrue(all(not rule["passed"] for rule in rules))

    def test_possible_recipe_does_not_require_microcrack_gate(self):
        scenario = self._scenario_for_damage("granulation")
        self.assertEqual(
            scenario["requested_early_freeze_evidence_level"], "possible"
        )
        result = apply_morphology(
            self.image, self.surface, "source_possible_gate", scenario, self.config
        )
        rule = next(
            rule
            for rule in result.constraint_trace
            if rule["rule_id"]
            == "definite_early_freeze_requires_connected_microcrack"
        )
        self.assertFalse(rule["required"])
        self.assertTrue(rule["passed"])

    def test_explicit_hard_negatives_never_create_target_damage(self):
        observed = set()
        for index in range(40):
            scenario = build_morphology_scenario(index, "X", self.config)
            if scenario["sample_role"] != "injected_hard_negative":
                continue
            result = apply_morphology(
                self.image, self.surface, "source_hard", scenario, self.config
            )
            self.assertEqual(sum(int(mask.sum()) for mask in result.damage_masks.values()), 0)
            self.assertGreater(sum(int(mask.sum()) for mask in result.hard_negative_masks.values()), 0)
            observed.update(scenario["hard_negative_types"])
            if observed == {"rough_finish", "contamination"}:
                break
        self.assertEqual(observed, {"rough_finish", "contamination"})

    def test_default_batch_covers_every_damage_and_explicit_hard_negative_type(self):
        damage_seen = set()
        hard_seen = set()
        roles_seen = set()
        multi_damage_seen = False
        repeat = int(self.config["damage"]["observations_per_asset"])
        for variant_index in range(int(self.config["synthesis"]["variants_per_source"])):
            scenario = build_morphology_scenario(
                variant_index // repeat, "X", self.config
            )
            damage_seen.update(scenario["damage_types"])
            hard_seen.update(scenario["hard_negative_types"])
            roles_seen.add(scenario["sample_role"])
            multi_damage_seen = multi_damage_seen or len(scenario["damage_types"]) > 1
        self.assertEqual(damage_seen, set(DAMAGE_TYPES))
        self.assertEqual(hard_seen, {"rough_finish", "contamination"})
        self.assertIn("injected_damage_with_hard_negative", roles_seen)
        self.assertTrue(multi_damage_seen)

    def test_multi_damage_recipe_preserves_independent_overlapping_factor_masks(self):
        scenario = None
        result = None
        active = None
        for index in range(80):
            candidate = build_morphology_scenario(index, "X", self.config)
            if len(candidate["damage_types"]) <= 1:
                continue
            rendered = apply_morphology(
                self.image, self.surface, "source_combo", candidate, self.config
            )
            candidate_masks = [
                rendered.damage_masks[name] > 0
                for name in candidate["damage_types"]
            ]
            if np.logical_and.reduce(candidate_masks).any():
                scenario = candidate
                result = rendered
                active = candidate_masks
                break
        self.assertIsNotNone(scenario)
        self.assertIsNotNone(result)
        self.assertIsNotNone(active)
        assert scenario is not None and result is not None and active is not None
        self.assertTrue(all(mask.any() for mask in active))
        self.assertTrue(np.logical_and.reduce(active).any())
        self.assertEqual(len(result.damage_instances), len(active))
        packed = sum(mask.astype(np.uint8) << bit for bit, mask in enumerate(active))
        self.assertTrue(np.any(packed == (1 << len(active)) - 1))

    def test_damage_observation_and_execution_hashes_are_independent(self):
        base_damage = build_morphology_scenario(0, "X", self.config)
        base_observation = build_scenario(0, "X", self.config)

        changed_observation = copy.deepcopy(self.config)
        changed_observation["synthesis"]["probabilities"]["wetness"] = 0.99
        refresh_config_hashes(changed_observation)
        self.assertEqual(
            base_damage,
            build_morphology_scenario(0, "X", changed_observation),
        )
        self.assertNotEqual(
            base_observation["observation_scenario_id"],
            build_scenario(0, "X", changed_observation)["observation_scenario_id"],
        )

        changed_damage = copy.deepcopy(self.config)
        changed_damage["damage"]["types"]["paste_discontinuity"][
            "contrast_range"
        ] = [0.20, 0.50]
        refresh_config_hashes(changed_damage)
        self.assertEqual(
            base_observation,
            build_scenario(0, "X", changed_damage),
        )
        self.assertNotEqual(
            base_damage["damage_scenario_id"],
            build_morphology_scenario(0, "X", changed_damage)["damage_scenario_id"],
        )

        changed_workers = copy.deepcopy(self.config)
        changed_workers["execution"]["workers"] = 1
        refresh_config_hashes(changed_workers)
        self.assertEqual(
            self.config["_generation_recipe_sha256"],
            changed_workers["_generation_recipe_sha256"],
        )
        self.assertNotEqual(
            self.config["_execution_config_sha256"],
            changed_workers["_execution_config_sha256"],
        )
        self.assertEqual(base_observation, build_scenario(0, "X", changed_workers))
        self.assertEqual(base_damage, build_morphology_scenario(0, "X", changed_workers))

        changed_hard = copy.deepcopy(self.config)
        changed_hard["hard_negatives"]["types"]["contamination"][
            "opacity_range"
        ] = [0.20, 0.30]
        refresh_config_hashes(changed_hard)
        damage_before = apply_morphology(
            self.image, self.surface, "axis_source", base_damage, self.config
        )
        damage_after = apply_morphology(
            self.image,
            self.surface,
            "axis_source",
            build_morphology_scenario(0, "X", changed_hard),
            changed_hard,
        )
        self.assertTrue(
            all(
                np.array_equal(
                    damage_before.damage_masks[name], damage_after.damage_masks[name]
                )
                for name in DAMAGE_TYPES
            )
        )

        hard_index = next(
            index
            for index in range(40)
            if build_morphology_scenario(index, "X", self.config)["sample_role"]
            == "injected_hard_negative"
        )
        hard_before_scenario = build_morphology_scenario(hard_index, "X", self.config)
        hard_after_scenario = build_morphology_scenario(hard_index, "X", changed_damage)
        hard_before = apply_morphology(
            self.image, self.surface, "axis_source", hard_before_scenario, self.config
        )
        hard_after = apply_morphology(
            self.image, self.surface, "axis_source", hard_after_scenario, changed_damage
        )
        self.assertTrue(
            all(
                np.array_equal(
                    hard_before.hard_negative_masks[name],
                    hard_after.hard_negative_masks[name],
                )
                for name in hard_before.hard_negative_masks
            )
        )
        self.assertEqual(hard_before.image.tobytes(), hard_after.image.tobytes())

        changed_substrate = copy.deepcopy(self.config)
        changed_substrate["synthesis"]["composition"]["patch_scale_range"] = [
            0.70,
            0.80,
        ]
        refresh_config_hashes(changed_substrate)
        substrate_observation = build_scenario(0, "X", changed_substrate)
        self.assertEqual(
            base_observation["observation_scenario_id"],
            substrate_observation["observation_scenario_id"],
        )
        self.assertEqual(
            base_observation["observation_seed"],
            substrate_observation["observation_seed"],
        )
        self.assertEqual(
            base_observation["photometric"], substrate_observation["photometric"]
        )
        self.assertEqual(base_observation["environment"], substrate_observation["environment"])
        self.assertEqual(base_observation["camera"], substrate_observation["camera"])
        for key in (
            "rotation_deg",
            "horizontal_flip",
            "vertical_flip",
            "crop_area_fraction",
            "crop_center",
            "crop_aspect_log",
            "perspective_offsets",
        ):
            self.assertEqual(
                base_observation["geometry"][key],
                substrate_observation["geometry"][key],
            )

    def test_spatial_resampling_keeps_render_effect_within_mask_support(self):
        source_surface = (
            self.surface.astype(np.float32),
            (0, 0, self.image.width, self.image.height),
        )
        maximum_leakage = float(
            self.config["constraints"]["maximum_effect_leakage"]
        )
        for variant_index in range(
            int(self.config["synthesis"]["variants_per_source"])
        ):
            morphology = build_morphology_scenario(variant_index // 3, "X", self.config)
            if morphology["sample_role"] != "injected_damage":
                continue
            randomized = randomize_image(
                self.image,
                "resampling_support_source",
                build_scenario(variant_index, "X", self.config),
                morphology,
                self.config,
                source_surface,
            )
            damage_union = np.logical_or.reduce(
                [mask > 0 for mask in randomized.damage_masks.values()]
            )
            changed = np.max(
                np.abs(
                    np.asarray(randomized.geometry_reference, dtype=np.int16)
                    - np.asarray(randomized.hard_negative_reference, dtype=np.int16)
                ),
                axis=2,
            ) >= 2
            support = np.asarray(
                Image.fromarray(np.uint8(damage_union) * 255, mode="L").filter(
                    ImageFilter.MaxFilter(
                        2
                        * int(
                            self.config["constraints"][
                                "effect_support_dilation_pixels"
                            ]
                        )
                        + 1
                    )
                )
            ) > 0
            leakage = float(
                np.logical_and(changed, ~support).sum() / max(1, changed.sum())
            )
            self.assertLessEqual(
                leakage,
                maximum_leakage,
                (variant_index, morphology["damage_types"], leakage),
            )


if __name__ == "__main__":
    unittest.main()
