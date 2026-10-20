"""Small deterministic masks check the public rules, without a checkpoint."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Model/inference/package"))
import current_inference_policy_001 as api


def test_anchor_and_probability_examples():
    policy = api.load_policy()
    for score, expected in ((0, .3826453735579909), (api.ANCHOR_RAW, .5),
                            (.5, .6751261298676981)):
        probability, _ = api.probability_from_weighted_score(score, policy)
        assert probability == pytest.approx(expected, abs=1e-12)


def test_inclusive_C2322_filter_preserves_FGD_and_scores_exported_masks():
    roi = np.ones((2048, 2048), dtype=bool)
    membership = np.zeros(roi.shape, np.uint8)
    membership[20:63, 20:74] = 1  # 43*54 = 2,322: retained.
    membership[100:143, 20:74] = 1
    membership[100, 20] = 0  # 2,321: removed as a whole.
    membership[200:210, 200:210] = 2 | 4 | 8  # Three independent overlapping factors.
    before = membership.copy()
    result = api.apply_policy(membership, roi)
    final = result["prediction_membership"]
    assert np.array_equal(membership, before)
    assert (final & 1 != 0).sum() == 2322
    assert np.array_equal(final & 14, before & 14)
    factors = result["factor_scores"]
    assert factors["G"] == factors["D"] == 100 / roi.size
    assert result["weighted_sum"] == math.fsum(api.WEIGHTS[f] * factors[f] for f in "CFGD")


def test_absent_C_has_exactly_zero_contribution():
    roi = np.ones((2048, 2048), dtype=bool)
    membership = np.zeros(roi.shape, np.uint8)
    membership[100:120, 100:130] = 2
    result = api.apply_policy(membership, roi)
    assert result["factor_scores"]["C"] == 0
    assert result["mask_score_details"]["weighted_factor_contributions"]["C"] == 0
