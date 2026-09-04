from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.constants import FACTORS
from eafd_raw_synthesis.errors import RawSynthesisError
from eafd_raw_synthesis.writer import AsyncRunWriter


class WriterContractTests(unittest.TestCase):
    def _assert_write_fails(
        self,
        *,
        masks: np.ndarray,
        levels: dict[str, str | None],
        total_mask: np.ndarray,
        total_level: str | None,
        message: str,
        synthesis_mode: str | None = "no_injection",
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = AsyncRunWriter(
                Path(directory) / "run",
                workers=1,
                image_format="png",
                mask_polarity="black_foreground",
            )
            record = {"synthetic_id": "syn_invalid"}
            if synthesis_mode is not None:
                record["synthesis_mode"] = synthesis_mode
            writer.submit(
                record=record,
                rgb=np.full((*total_mask.shape, 3), 0.5, dtype=np.float32),
                factor_masks=masks,
                factor_levels=levels,
                total_mask=total_mask,
                total_level=total_level,
            )
            with self.assertRaisesRegex(RawSynthesisError, message):
                writer.close({"schema_version": "test"})

    def test_only_retained_levelled_masks_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            masks = np.zeros((4, 16, 16), dtype=bool)
            masks[1, 2:12, 3:13] = True
            levels = {"C": None, "F": "L", "G": None, "D": None}
            writer = AsyncRunWriter(
                output,
                workers=1,
                image_format="png",
                mask_polarity="black_foreground",
            )
            writer.submit(
                record={"synthetic_id": "syn_test", "synthesis_mode": "inject"},
                rgb=np.full((16, 16, 3), 0.5, dtype=np.float32),
                factor_masks=masks,
                factor_levels=levels,
                total_mask=masks.any(axis=0),
                total_level="L",
            )
            writer.close({"schema_version": "test"})
            files = {path.name for path in (output / "masks").iterdir()}
            self.assertEqual(files, {"syn_test_F_L.png", "syn_test_EAFD_L.png"})
            record = json.loads(
                (output / "synthetic_manifest.jsonl").read_text().strip()
            )
            self.assertEqual(record["mask_status"]["C"], "omitted_below_0.25")
            self.assertEqual(record["mask_status"]["F"], "emitted")
            self.assertEqual(set(record["mask_paths"]), {"F", "EAFD"})

    def test_abort_preserves_successful_pending_prefix_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = AsyncRunWriter(
                root / "run",
                workers=1,
                image_format="png",
                mask_polarity="black_foreground",
            )
            masks = np.zeros((4, 8, 8), dtype=bool)
            for index in range(3):
                writer.submit(
                    record={
                        "synthetic_id": f"syn_{index}",
                        "synthesis_mode": "no_injection",
                    },
                    rgb=np.full((8, 8, 3), 0.5, dtype=np.float32),
                    factor_masks=masks,
                    factor_levels={factor: None for factor in FACTORS},
                    total_mask=masks.any(axis=0),
                    total_level=None,
                )

            writer.abort()

            failed_directories = list(root.glob(".run.tmp-*.failed"))
            self.assertEqual(len(failed_directories), 1)
            failed = failed_directories[0]
            records = [
                json.loads(line)
                for line in (failed / "synthetic_manifest.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(
                [record["synthetic_id"] for record in records],
                ["syn_0", "syn_1", "syn_2"],
            )
            self.assertEqual(
                sorted(path.name for path in (failed / "images").iterdir()),
                ["syn_0.png", "syn_1.png", "syn_2.png"],
            )

    def test_abort_never_records_a_success_after_failed_pending_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = AsyncRunWriter(
                root / "run",
                workers=1,
                image_format="png",
                mask_polarity="black_foreground",
            )
            empty = np.zeros((4, 8, 8), dtype=bool)
            levels = {factor: None for factor in FACTORS}
            for index, mode in enumerate(
                ("no_injection", "inject", "no_injection")
            ):
                writer.submit(
                    record={
                        "synthetic_id": f"syn_{index}",
                        "synthesis_mode": mode,
                    },
                    rgb=np.full((8, 8, 3), 0.5, dtype=np.float32),
                    factor_masks=empty,
                    factor_levels=levels,
                    total_mask=empty.any(axis=0),
                    total_level=None,
                )

            writer.abort()

            failed = next(root.glob(".run.tmp-*.failed"))
            records = [
                json.loads(line)
                for line in (failed / "synthetic_manifest.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(
                [record["synthetic_id"] for record in records],
                ["syn_0"],
            )

    def test_inject_without_retained_eafd_is_rejected(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        self._assert_write_fails(
            masks=masks,
            levels={factor: None for factor in FACTORS},
            total_mask=masks.any(axis=0),
            total_level=None,
            synthesis_mode="inject",
            message="inject sample has no retained EAFD",
        )

    def test_missing_synthesis_mode_is_rejected(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        self._assert_write_fails(
            masks=masks,
            levels={factor: None for factor in FACTORS},
            total_mask=masks.any(axis=0),
            total_level=None,
            synthesis_mode=None,
            message="invalid or missing synthesis mode",
        )

    def test_unknown_synthesis_mode_is_rejected(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        self._assert_write_fails(
            masks=masks,
            levels={factor: None for factor in FACTORS},
            total_mask=masks.any(axis=0),
            total_level=None,
            synthesis_mode="typo",
            message="invalid or missing synthesis mode",
        )

    def test_no_injection_without_retained_eafd_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            masks = np.zeros((4, 16, 16), dtype=bool)
            writer = AsyncRunWriter(
                output,
                workers=1,
                image_format="png",
                mask_polarity="black_foreground",
            )
            writer.submit(
                record={
                    "synthetic_id": "syn_no_injection",
                    "synthesis_mode": "no_injection",
                },
                rgb=np.full((16, 16, 3), 0.5, dtype=np.float32),
                factor_masks=masks,
                factor_levels={factor: None for factor in FACTORS},
                total_mask=masks.any(axis=0),
                total_level=None,
            )
            writer.close({"schema_version": "test"})

            self.assertTrue((output / "images" / "syn_no_injection.png").is_file())
            self.assertEqual(list((output / "masks").iterdir()), [])
            record = json.loads(
                (output / "synthetic_manifest.jsonl").read_text().strip()
            )
            self.assertEqual(
                set(record["mask_status"].values()),
                {"omitted_below_0.25"},
            )

    def test_only_h_m_l_levels_are_accepted(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        masks[1, 2:12, 3:13] = True
        levels = {"C": None, "F": "High", "G": None, "D": None}
        self._assert_write_fails(
            masks=masks,
            levels=levels,
            total_mask=masks.any(axis=0),
            total_level="L",
            message="invalid F level",
        )
        levels["F"] = "L"
        self._assert_write_fails(
            masks=masks,
            levels=levels,
            total_mask=masks.any(axis=0),
            total_level="High",
            message="invalid EAFD level",
        )

    def test_retained_factor_and_eafd_masks_must_be_nonempty(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        self._assert_write_fails(
            masks=masks,
            levels={"C": "L", "F": None, "G": None, "D": None},
            total_mask=masks.any(axis=0),
            total_level=None,
            message="retained C mask is empty",
        )
        self._assert_write_fails(
            masks=masks,
            levels={factor: None for factor in FACTORS},
            total_mask=masks.any(axis=0),
            total_level="L",
            message="retained EAFD mask is empty",
        )

    def test_omitted_factor_mask_must_be_empty(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        masks[2, 4:8, 4:8] = True
        self._assert_write_fails(
            masks=masks,
            levels={factor: None for factor in FACTORS},
            total_mask=masks.any(axis=0),
            total_level="L",
            message="subthreshold G mask is nonempty",
        )

    def test_eafd_must_be_exact_factor_union(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        masks[1, 2:12, 3:13] = True
        wrong_total = masks.any(axis=0)
        wrong_total[0, 0] = True
        self._assert_write_fails(
            masks=masks,
            levels={"C": None, "F": "L", "G": None, "D": None},
            total_mask=wrong_total,
            total_level="L",
            message="EAFD is not the exact factor union",
        )

    def test_d_must_be_a_subset_of_f(self) -> None:
        masks = np.zeros((4, 16, 16), dtype=bool)
        masks[1, 2:6, 2:6] = True
        masks[3, 8:12, 8:12] = True
        self._assert_write_fails(
            masks=masks,
            levels={"C": None, "F": "L", "G": None, "D": "L"},
            total_mask=masks.any(axis=0),
            total_level="L",
            message="D is not a subset of F",
        )


if __name__ == "__main__":
    unittest.main()
