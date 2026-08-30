from __future__ import annotations

import os
import unittest
from pathlib import Path

from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.constants import FACTORS, OVERALL_MASK
from eafd_raw_synthesis.indexer import index_raw_folder


EXAMPLE_ROOT = Path(os.environ.get("EAFD_EXAMPLE_DIR", "/nonexistent"))


@unittest.skipUnless(EXAMPLE_ROOT.is_dir(), "EAFD_EXAMPLE_DIR is not available")
class AttachedExampleRegressionTests(unittest.TestCase):
    def test_current_four_factor_contract(self) -> None:
        manifest = index_raw_folder(EXAMPLE_ROOT, config=load_config())
        self.assertGreater(manifest["summary"]["sample_count"], 0)
        for sample in manifest["samples"]:
            self.assertEqual(set(sample["masks"]), {*FACTORS, OVERALL_MASK})
            self.assertTrue(sample["annotation_complete"])


if __name__ == "__main__":
    unittest.main()
