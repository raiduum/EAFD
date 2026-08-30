from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from eafd_raw_synthesis.constants import SPECIMEN_ROI_POLICY
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis import specimen_roi
from eafd_raw_synthesis.specimen_roi import (
    load_production_specimen_roi,
    specimen_roi_sha256,
)

from helpers import write_rgb


class ProductionSpecimenRoiTests(unittest.TestCase):
    def test_opencv_version_is_part_of_the_runtime_contract(self) -> None:
        with mock.patch.object(specimen_roi.cv2, "__version__", "0.0.0"):
            with self.assertRaisesRegex(
                InputContractError,
                "SPECIMEN_ROI_OPENCV_VERSION_MISMATCH",
            ):
                specimen_roi.production_specimen_roi(
                    np.zeros((16, 16, 3), dtype=np.uint8)
                )

    def test_nominal_roi_is_pixel_stable_and_sealed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.png"
            write_rgb(path, width=128, height=64)
            first = load_production_specimen_roi(
                path, expected_size=(128, 64)
            )
            second = load_production_specimen_roi(
                path, expected_size=(128, 64)
            )

        self.assertEqual(
            SPECIMEN_ROI_POLICY["policy_id"],
            "production_nominal_radial_ellipse_v1",
        )
        self.assertEqual(first.shape, (64, 128))
        self.assertEqual(int(first.sum()), 2550)
        self.assertTrue((first == second).all())
        self.assertEqual(
            specimen_roi_sha256(first),
            "65065a0819738a21890b4a5b80b733e498405b551ab824c1140b344eb5740638",
        )


if __name__ == "__main__":
    unittest.main()
