from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eafd_dataset.quality import DistributionAuditAccumulator, distribution_audit
from eafd_dataset.utils import iter_jsonl, write_jsonl_and_csv_stream


class UtilsTests(unittest.TestCase):
    def test_distribution_accumulator_matches_one_shot_wrapper(self):
        rows = [
            {
                "exposure_class": "control",
                "scenario_id": "scenario_1",
                "scenario_profile": "field",
                "requested_early_freeze_evidence_level": "none",
                "early_freeze_evidence_level": "none",
                "qc_status": "pass",
                "generic_observability": "gradable",
            },
            {
                "exposure_class": "freeze_exposed",
                "scenario_id": "scenario_1",
                "scenario_profile": "field",
                "requested_early_freeze_evidence_level": "definite",
                "early_freeze_evidence_level": "definite",
                "qc_status": "review",
                "generic_observability": "ungradable",
            },
        ]
        accumulator = DistributionAuditAccumulator()
        for row in rows:
            accumulator.update(row)

        self.assertEqual(
            accumulator.finalize(),
            distribution_audit(row for row in rows),
        )
        summary = accumulator.finalize()
        self.assertEqual(
            summary["early_freeze_evidence_level_counts"],
            {"none": 1, "definite": 1},
        )

    def test_stream_writer_publishes_jsonl_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = ({"id": index, "nested": {"value": index}} for index in range(3))

            count = write_jsonl_and_csv_stream(
                root / "records.jsonl", root / "records.csv", records
            )

            self.assertEqual(count, 3)
            self.assertEqual(
                [item["id"] for item in iter_jsonl(root / "records.jsonl")],
                [0, 1, 2],
            )
            self.assertTrue((root / "records.csv").read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_stream_writer_preflights_both_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "records.csv"
            csv_path.write_text("existing", encoding="utf-8")
            consumed = False

            def records():
                nonlocal consumed
                consumed = True
                yield {"id": 1}

            with self.assertRaises(FileExistsError):
                write_jsonl_and_csv_stream(
                    root / "records.jsonl", csv_path, records()
                )

            self.assertFalse(consumed)
            self.assertFalse((root / "records.jsonl").exists())

    def test_stream_writer_failure_preserves_both_previous_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jsonl_path = root / "records.jsonl"
            csv_path = root / "records.csv"
            jsonl_path.write_text("previous jsonl", encoding="utf-8")
            csv_path.write_text("previous csv", encoding="utf-8")

            def records():
                yield {"id": 1}
                yield {"different_field": 2}

            with self.assertRaises(ValueError):
                write_jsonl_and_csv_stream(
                    jsonl_path, csv_path, records(), overwrite=True
                )

            self.assertEqual(jsonl_path.read_text(encoding="utf-8"), "previous jsonl")
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "previous csv")
            self.assertFalse(any(path.name.startswith(".records") for path in root.iterdir()))

    def test_stream_writer_rejects_identical_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records"

            with self.assertRaises(ValueError):
                write_jsonl_and_csv_stream(path, path, [{"id": 1}])

            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
