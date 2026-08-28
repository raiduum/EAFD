from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder, parse_flat_filename

from helpers import write_complete_sample


class FilenameTests(unittest.TestCase):
    def test_original_copy_suffix_and_negative_temperature(self) -> None:
        parsed = parse_flat_filename("-5_9_20(2).jpg")
        self.assertEqual(parsed.role, "original")
        self.assertEqual(parsed.sample_id, "-5_9_20")
        self.assertEqual(parsed.temperature_c, -5)
        self.assertEqual(parsed.condition_token, 9)
        self.assertEqual(parsed.specimen_token, 20)
        self.assertEqual(parsed.copy_index, 2)

    def test_not_confirmed_is_one_token(self) -> None:
        parsed = parse_flat_filename(
            "0_6_27_early_frost_damage_area_High_Not_Confirmed.png"
        )
        self.assertEqual(parsed.role, "mask")
        self.assertEqual(parsed.confirmation, "not_confirmed")

    def test_factor_confirmation_is_rejected(self) -> None:
        with self.assertRaisesRegex(InputContractError, "CONFIRMATION_ON_FACTOR"):
            parse_flat_filename(
                "0_6_27_connected_microcracks_High_Confirmed.png"
            )


class IndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_empty_complete_sample_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21", copy_index=1)
            manifest = index_raw_folder(root, config=self.config)
            self.assertEqual(manifest["summary"]["clean_background_count"], 1)
            self.assertEqual(manifest["samples"][0]["source_role"], "clean")
            self.assertTrue(
                all(record["state"] == "empty" for record in manifest["samples"][0]["masks"].values())
            )

    def test_nonempty_factor_is_damaged_and_donor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paste = np.zeros((96, 96), dtype=bool)
            paste[20:55, 18:72] = True
            write_complete_sample(
                root,
                "0_6_27",
                factor_masks={"paste_film_continuity_loss": paste},
            )
            manifest = index_raw_folder(root, config=self.config)
            sample = manifest["samples"][0]
            self.assertEqual(sample["source_role"], "damaged")
            self.assertEqual(
                sample["masks"]["paste_film_continuity_loss"]["black_pixel_count"],
                int(paste.sum()),
            )
            self.assertGreater(
                sample["masks"]["paste_film_continuity_loss"]["valid_component_count"],
                0,
            )

    def test_missing_mask_is_not_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            next(root.glob("*_connected_microcracks_*.png")).unlink()
            with self.assertRaisesRegex(InputContractError, "MISSING_MASK"):
                index_raw_folder(root, config=self.config)

    def test_gray_mask_is_rejected_in_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21")
            target = next(root.glob("*_connected_microcracks_*.png"))
            gray = np.full((96, 96, 3), 127, dtype=np.uint8)
            Image.fromarray(gray, mode="RGB").save(target)
            with self.assertRaisesRegex(InputContractError, "NON_BINARY_MASK"):
                index_raw_folder(root, config=self.config)

    def test_duplicate_canonical_source_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_complete_sample(root, "20_4_21", copy_index=1)
            source = root / "20_4_21(1).png"
            Image.open(source).save(root / "20_4_21(2).png")
            with self.assertRaisesRegex(InputContractError, "DUPLICATE_SOURCE"):
                index_raw_folder(root, config=self.config)


if __name__ == "__main__":
    unittest.main()

