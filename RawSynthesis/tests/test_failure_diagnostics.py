from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eafd_raw_synthesis import pipeline
from eafd_raw_synthesis.config import load_config, validate_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.utils import sha256_file, stable_digest

from helpers import write_complete_sample

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class GenerationFailureDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        raw = cls.root / "raw"
        raw.mkdir()
        write_complete_sample(raw, "20_1_1", width=64, height=64)
        factor = np.zeros((64, 64), dtype=bool)
        factor[12:52, 12:52] = True
        write_complete_sample(
            raw, "-5_1_2", width=64, height=64, factor_masks={"F": factor}
        )
        cls.config = load_config()
        cls.config["assets"]["normalized_size"] = 512
        cls.config["synthesis"].update(
            {
                "device": "cpu",
                "require_cuda": False,
                "batch_size": 1,
                "output_height": 64,
                "output_width": 64,
                "samples_per_background": 2,
                "writer_workers": 1,
                "roi_buckets": [32, 64],
                "recipe_probabilities": {"inject": 0.0, "no_injection": 1.0},
            }
        )
        cls.config["synthesis"]["retention_targets"]["profile_probabilities"] = {
            "C_ONLY": 0.0,
            "C_WITH_SURFACE": 0.0,
            "SURFACE_ONLY": 1.0,
        }
        validate_config(cls.config)
        cls.manifest, _ = pipeline.prepare_raw_data(
            raw, cls.root / "work", config=cls.config
        )

    def _run_with_failure(self, *, successful_prefix: int) -> Path:
        output = self.root / f"failure_after_{successful_prefix}"
        start_index = 1  # The first sample uses the clean Normal fixture.
        failed_index = start_index + successful_prefix
        error = InputContractError(f"INJECT_RETRY_EXHAUSTED: {failed_index}")
        error.diagnostics = {
            "synthetic_index": failed_index,
            "attempt_count": 512,
            "c_surface_relation_mode": "overlap",
        }
        resolve = pipeline._resolve_label_consistent_batch

        def resolve_or_fail(indices: list[int], **kwargs):
            if indices == [failed_index]:
                temporary = next(self.root.glob(f".{output.name}.tmp-*"))
                self.assertTrue((temporary / "run_context.json").is_file())
                raise error
            return resolve(indices, **kwargs)

        with patch.object(
            pipeline, "_resolve_label_consistent_batch", side_effect=resolve_or_fail
        ):
            with self.assertRaises(InputContractError) as caught:
                pipeline.generate_dataset(
                    self.manifest,
                    self.root / "work" / "asset_bank",
                    output,
                    config=self.config,
                    start_index=start_index,
                    count=successful_prefix + 1,
                )
        self.assertIs(caught.exception, error)
        self.assertFalse(output.exists())
        failed = next(self.root.glob(f".{output.name}.tmp-*.failed"))
        self.assertFalse((failed / "run_summary.json").exists())
        run_context = json.loads((failed / "run_context.json").read_text())
        self.assertEqual(run_context["start_index"], start_index)
        self.assertEqual(run_context["stop_index_exclusive"], failed_index + 1)
        self.assertEqual(run_context["run_config"], self.config)
        self.assertEqual(run_context["run_config_fingerprint"], stable_digest(self.config))
        self.assertTrue(run_context["execution_provenance"]["source_sha256"]["pipeline.py"])
        failure = json.loads((failed / "failure.json").read_text())
        self.assertEqual(failure["run_context"], run_context)
        self.assertEqual(failure["written_sample_count"], successful_prefix)
        self.assertTrue(failure["manifest_synced"])
        self.assertEqual(failure["context"]["stage"], "composition")
        self.assertEqual(failure["context"]["batch_indices"], [failed_index])
        self.assertEqual(failure["error"]["type"], "InputContractError")
        self.assertEqual(failure["error"]["message"], str(error))
        self.assertEqual(failure["error"]["diagnostics"], error.diagnostics)
        self.assertIn("resolve_or_fail", failure["error"]["traceback"])
        return failed

    def test_first_batch_retry_failure_keeps_context_and_original_error(self) -> None:
        failed = self._run_with_failure(successful_prefix=0)
        self.assertEqual((failed / "synthetic_manifest.jsonl").read_text(), "")
        self.assertEqual(list((failed / "images").iterdir()), [])
        self.assertEqual(list((failed / "masks").iterdir()), [])

    def test_later_retry_failure_preserves_successful_pending_prefix(self) -> None:
        failed = self._run_with_failure(successful_prefix=1)
        records = [
            json.loads(line)
            for line in (failed / "synthetic_manifest.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["synthetic_index"], 1)
        self.assertEqual(record["synthesis_mode"], "no_injection")
        self.assertEqual(sha256_file(failed / record["image_path"]), record["image_sha256"])
        self.assertEqual(record["mask_paths"], {})
        self.assertEqual(list((failed / "masks").iterdir()), [])

    def test_postresolve_validation_failure_aborts_and_records_context(self) -> None:
        output = self.root / "failure_validation"
        resolve = pipeline._resolve_label_consistent_batch

        def resolve_with_invalid_seal(indices: list[int], **kwargs):
            recipes, results = resolve(indices, **kwargs)
            clip = results[0]["local_luminance_auxiliary"][
                "retained_eafd_appearance_clip"
            ]
            clip["post_observation_postseal_outside_retained_eafd_pixel_count"] = 1
            return recipes, results

        with patch.object(
            pipeline,
            "_resolve_label_consistent_batch",
            side_effect=resolve_with_invalid_seal,
        ):
            with self.assertRaisesRegex(
                InputContractError, "POST_OBSERVATION_EAFD_SEAL_FAILED"
            ):
                pipeline.generate_dataset(
                    self.manifest,
                    self.root / "work" / "asset_bank",
                    output,
                    config=self.config,
                    start_index=1,
                    count=1,
                )
        self.assertFalse(output.exists())
        failed = next(self.root.glob(f".{output.name}.tmp-*.failed"))
        failure = json.loads((failed / "failure.json").read_text())
        self.assertEqual(failure["context"]["stage"], "record_or_summary")
        self.assertEqual(failure["context"]["batch_indices"], [1])
        self.assertEqual(failure["written_sample_count"], 0)
        self.assertTrue(failure["manifest_synced"])
        self.assertEqual(failure["error"]["type"], "InputContractError")
        self.assertIn("POST_OBSERVATION_EAFD_SEAL_FAILED", failure["error"]["message"])
        self.assertEqual((failed / "synthetic_manifest.jsonl").read_text(), "")


if __name__ == "__main__":
    unittest.main()
