from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from eafd_dataset.config import load_config
from eafd_dataset.indexing import build_source_index
from eafd_dataset.models import BrightnessRecord, MetadataLoadResult


class IndexingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")

    @staticmethod
    def _metadata() -> MetadataLoadResult:
        record = BrightnessRecord(
            source_file="metadata.csv",
            source_sheet="csv",
            source_block="csv:2",
            source_row=2,
            folder_raw="A-20-0",
            folder_normalized="a-20-0",
            series="A",
            temperature_c=20.0,
            elapsed_day_folder=0.0,
            elapsed_day_sheet=0.0,
            specimen_no=1,
            brightness_x_raw=45.0,
            brightness_y_raw=[40, 41, 42, 43, 44, 45],
            brightness_mean_stored=42.5,
            brightness_mean_formula=None,
            brightness_y_mean=42.5,
            brightness_xy_mean=42.857142857,
        )
        return MetadataLoadResult([record], [], {"format": "test"})

    def test_view_roles_strict_names_and_grouped_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "A-20-0"
            folder.mkdir()
            for name in ("1X.jpg", "1X.png", "1Y.jpg", "1Y-L.jpg", "1X(1).jpg"):
                Image.new("RGB", (64, 64), (100, 110, 120)).save(folder / name)
            records, reports, summary = build_source_index(root, self._metadata(), self.config)
            by_name = {record["source_filename_original"]: record for record in records}
            self.assertEqual(by_name["1X.jpg"]["view_role"], "ambiguous_duplicate_key")
            self.assertEqual(by_name["1X.png"]["view_role"], "ambiguous_duplicate_key")
            self.assertFalse(by_name["1X.jpg"]["eligible_for_synthesis"])
            self.assertEqual(by_name["1Y.jpg"]["view_role"], "source")
            self.assertEqual(by_name["1Y-L.jpg"]["view_role"], "auxiliary")
            self.assertFalse(by_name["1Y-L.jpg"]["eligible_for_synthesis"])
            self.assertIn("filename_unparsed", by_name["1X(1).jpg"]["exclusion_reasons"])
            self.assertEqual(by_name["1X.jpg"]["split_group_id"], by_name["1Y.jpg"]["split_group_id"])
            self.assertEqual(by_name["1X.jpg"]["fold_id"], by_name["1Y.jpg"]["fold_id"])
            self.assertEqual(summary["eligible_source_count"], 1)
            self.assertEqual(len(reports["invalid"]), 1)
            self.assertEqual(sum(item["status"] == "duplicate_image_key" for item in reports["ambiguous"]), 2)

    def test_manifest_preserves_exact_filesystem_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "A-20-0  "
            folder.mkdir()
            Image.new("RGB", (64, 64), (100, 110, 120)).save(folder / "1X.jpg")

            records, _, _ = build_source_index(root, self._metadata(), self.config)

            self.assertEqual(records[0]["source_path"], "A-20-0  /1X.jpg")
            self.assertTrue((root / records[0]["source_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
