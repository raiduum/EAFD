from __future__ import annotations

import unittest

from eafd_dataset.schema_validation import load_packaged_schema, schema_errors


class SyntheticManifestEvidenceSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = load_packaged_schema("synthetic_manifest.schema.json")

    def test_early_freeze_evidence_fields_are_required(self):
        required = set(self.schema["required"])
        self.assertTrue(
            {
                "requested_early_freeze_evidence_level",
                "early_freeze_evidence_level",
                "early_freeze_evidence_basis",
                "connected_microcrack_evidence",
            }.issubset(required)
        )

    def test_evidence_level_and_basis_vocabularies_are_explicit(self):
        properties = self.schema["properties"]
        self.assertEqual(
            properties["requested_early_freeze_evidence_level"]["enum"],
            ["definite", "possible", "none"],
        )
        self.assertEqual(
            properties["early_freeze_evidence_level"]["enum"],
            ["definite", "possible", "none", "unknown"],
        )
        self.assertEqual(
            set(properties["early_freeze_evidence_basis"]["enum"]),
            {
                "valid_connected_microcrack_component",
                "noncrack_factor_evidence_only",
                "known_negative_source_without_visible_damage",
                "unverified_source_without_visible_damage",
                "requested_definite_microcrack_missing_or_invalid",
            },
        )

    def test_connected_microcrack_metrics_are_structurally_validated(self):
        contract = self.schema["properties"]["connected_microcrack_evidence"]
        valid = {
            "policy_id": "connected_microcrack_gate_v1",
            "connectivity": 8,
            "component_count": 2,
            "qualifying_component_count": 1,
            "largest_component_pixel_count": 31,
            "largest_component_span_fraction_diagonal": 0.08,
            "minimum_components": 1,
            "minimum_component_pixels": 8,
            "minimum_component_span_fraction_diagonal": 0.005,
            "passed": True,
        }
        self.assertEqual(schema_errors(valid, contract), [])

        invalid = dict(valid)
        invalid.pop("passed")
        invalid["connectivity"] = 6
        invalid["largest_component_span_fraction_diagonal"] = 1.2
        errors = schema_errors(invalid, contract)
        self.assertTrue(any("missing required property 'passed'" in item for item in errors))
        self.assertTrue(any("must equal 8" in item for item in errors))
        self.assertTrue(any("must be <= 1" in item for item in errors))


if __name__ == "__main__":
    unittest.main()
