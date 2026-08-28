from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.indexer import index_raw_folder


EXAMPLE_ROOT = Path(os.environ.get("EAFD_EXAMPLE_DIR", "/nonexistent"))


@unittest.skipUnless(EXAMPLE_ROOT.is_dir(), "EAFD_EXAMPLE_DIR is not available")
class AttachedExampleRegressionTests(unittest.TestCase):
    def test_exact_foreground_counts_and_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path in EXAMPLE_ROOT.iterdir():
                if path.name.startswith("-5_9_20") or path.name.startswith("0_6_27"):
                    shutil.copy2(path, root / path.name)
            manifest = index_raw_folder(root, config=load_config())
            samples = {sample["sample_id"]: sample for sample in manifest["samples"]}
            expected = {
                "-5_9_20": {
                    "connected_microcracks": 2929,
                    "plate_layer_delamination": 0,
                    "paste_film_continuity_loss": 218386,
                    "irregular_surface_loss": 22885,
                    "granulation_powdering": 99402,
                    "early_frost_damage_area": 231474,
                },
                "0_6_27": {
                    "connected_microcracks": 0,
                    "plate_layer_delamination": 43643,
                    "paste_film_continuity_loss": 565291,
                    "irregular_surface_loss": 109493,
                    "granulation_powdering": 347769,
                    "early_frost_damage_area": 663032,
                },
            }
            self.assertEqual(set(samples), set(expected))
            for sample_id, counts in expected.items():
                for factor, count in counts.items():
                    self.assertEqual(
                        samples[sample_id]["masks"][factor]["black_pixel_count"],
                        count,
                    )


if __name__ == "__main__":
    unittest.main()

