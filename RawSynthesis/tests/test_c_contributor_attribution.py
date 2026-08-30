from __future__ import annotations

import unittest

import numpy as np

from eafd_raw_synthesis.compositor import _gated_c_contributor_score
from eafd_raw_synthesis.config import load_config


class CContributorAttributionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_config()["scoring"]["c_geometry"]

    def test_only_individually_qualifying_contributor_can_supply_score(self) -> None:
        high_fragment = np.zeros((64, 64), dtype=bool)
        high_fragment[20, 20] = True
        low_connected = np.zeros((64, 64), dtype=bool)
        low_connected[30:32, 12:28] = True

        high_score = _gated_c_contributor_score(
            high_fragment,
            0.90,
            policy=self.policy,
            reference_shape=(64, 64),
        )
        low_score = _gated_c_contributor_score(
            low_connected,
            0.30,
            policy=self.policy,
            reference_shape=(64, 64),
        )

        self.assertEqual(high_score, 0.0)
        self.assertEqual(low_score, 0.30)
        self.assertEqual(max(high_score, low_score), 0.30)


if __name__ == "__main__":
    unittest.main()
