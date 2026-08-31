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
    load_sealed_production_specimen_roi,
    specimen_roi_sha256,
)
from eafd_raw_synthesis.utils import sha256_file

from helpers import write_rgb


class ProductionSpecimenRoiTests(unittest.TestCase):
    def test_sealed_roi_load_does_not_rerun_opencv_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / ".eafd_batch" / "production" / "source.png"
            artifact.parent.mkdir(parents=True)
            binary = np.zeros((16, 20), dtype=bool)
            binary[2:14, 3:17] = True
            from PIL import Image

            Image.fromarray(binary.astype(np.uint8) * 255, mode="L").save(artifact)
            with mock.patch.object(specimen_roi.cv2, "__version__", "0.0.0"):
                loaded = load_sealed_production_specimen_roi(
                    root,
                    artifact.relative_to(root).as_posix(),
                    expected_size=(20, 16),
                    expected_file_sha256=sha256_file(artifact),
                    expected_canonical_sha256=specimen_roi_sha256(binary),
                    expected_pixel_count=int(binary.sum()),
                    expected_policy_id=str(SPECIMEN_ROI_POLICY["policy_id"]),
                )
            self.assertTrue(np.array_equal(loaded, binary))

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
