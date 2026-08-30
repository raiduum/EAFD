from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eafd_raw_synthesis.mask_io import load_specimen_roi


class SpecimenRoiTests(unittest.TestCase):
    def test_attested_geometry_is_loaded_without_area_adjustment(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:30, 10:30] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roi.png"
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)
            loaded = load_specimen_roi(path, expected_size=(40, 40))
        self.assertTrue(np.array_equal(loaded, mask))
        self.assertEqual(int(loaded.sum()), 400)


if __name__ == "__main__":
    unittest.main()
