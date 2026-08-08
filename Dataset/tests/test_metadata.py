from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

from eafd_dataset.config import load_config
from eafd_dataset.indexing import MetadataMatcher
from eafd_dataset.metadata import load_metadata, parse_folder_condition


def _write_block(sheet, row: int, column: int, folder: str, elapsed: int, specimen: int = 1):
    sheet.cell(row, column, "폴더 명")
    sheet.cell(row, column + 2, folder)
    sheet.cell(row + 1, column, "경과시간")
    sheet.cell(row + 1, column + 1, "No.")
    sheet.cell(row + 2, column + 2, "X축")
    sheet.cell(row + 2, column + 3, "Y축")
    sheet.cell(row + 3, column + 3, 1)
    sheet.cell(row + 3, column + 8, 6)
    data_row = row + 4
    sheet.cell(data_row, column, elapsed)
    sheet.cell(data_row, column + 1, specimen)
    sheet.cell(data_row, column + 2, 45.0)
    for offset, value in enumerate([40, 41, 42, 43, 44, 45], start=3):
        sheet.cell(data_row, column + offset, value)
    start = sheet.cell(data_row, column + 3).coordinate
    end = sheet.cell(data_row, column + 8).coordinate
    sheet.cell(data_row, column + 9, f"=AVERAGE({start}:{end})")


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")

    def test_folder_normalizes_unicode_minus_and_parentheses(self):
        condition = parse_folder_condition(" A-(−10)-16 ")
        self.assertEqual(condition.series, "A")
        self.assertEqual(condition.temperature_c, -10.0)
        self.assertEqual(condition.elapsed_day, 16.0)

    def test_wide_parser_preserves_conflict_and_recomputes_means(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "명도"
            _write_block(sheet, 1, 1, "A-(-10)-14", 14)
            _write_block(sheet, 6, 1, "A-(-10)-14", 16)
            workbook.create_sheet("흡수율 및 초음파 전달속도")
            workbook.save(path)

            result = load_metadata(path, self.config)
            self.assertEqual(len(result.records), 2)
            self.assertAlmostEqual(result.records[0].brightness_y_mean, 42.5)
            self.assertAlmostEqual(result.records[0].brightness_xy_mean, 42.8571428571)
            self.assertIn("folder_elapsed_conflicts_with_sheet", result.records[1].qc_flags)
            self.assertIn("duplicate_folder_header", result.records[0].qc_flags)

            matcher = MetadataMatcher(result)
            first, status, _, _ = matcher.match(["A-(-10)-14"], 1, True)
            self.assertEqual(status, "exact_resolved_by_sheet_elapsed")
            self.assertEqual(first.elapsed_day_sheet, 14)
            second, status, _, _ = matcher.match(["A-(-10)-16"], 1, True)
            self.assertEqual(status, "semantic_condition")
            self.assertEqual(second.elapsed_day_sheet, 16)

    def test_csv_preserves_missing_y_measurement_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "folder_name",
                        "specimen_no",
                        "y1",
                        "y3",
                        "y4",
                        "y5",
                        "y6",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "folder_name": "A-20-0",
                        "specimen_no": 1,
                        "y1": 11,
                        "y3": 33,
                        "y4": 44,
                        "y5": 55,
                        "y6": 66,
                    }
                )

            record = load_metadata(path, self.config).records[0]

            self.assertEqual(record.brightness_y_raw, [11, None, 33, 44, 55, 66])
            self.assertIn("brightness_y_incomplete", record.qc_flags)


if __name__ == "__main__":
    unittest.main()
