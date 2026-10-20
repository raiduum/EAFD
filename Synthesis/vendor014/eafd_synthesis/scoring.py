"""Versioned companion contribution aggregation, separate from image geometry."""


"""Explicit aggregation choices; never silently select a scoring policy."""
import math

from .catalog import FACTORS, score_vector

POLICIES = ("whole_source_sum_cap1", "whole_source_mean")


def aggregate_contributions(contributions, policy=None):
    if policy not in POLICIES:
        raise ValueError("Select the user-approved whole-factor score aggregation policy")
    factors, values, seen = {}, {}, set()
    for record in contributions:
        identity = record["contribution_id"]
        if identity in seen or record["factor"] not in FACTORS:
            raise ValueError("Duplicate or invalid factor contribution")
        seen.add(identity)
        if (record["source_selected_pixels"] != record["source_full_mask_pixels"] or
                record["copied_native_fraction"] != 1):
            raise ValueError("Scoring only accepts whole source factor masks")
        score = record["source_score"]
        if isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid original factor score")
    for factor in FACTORS:
        records = [c for c in contributions if c["factor"] == factor]
        total = math.fsum(c["source_score"] for c in records)
        value = min(1.0, total) if policy == "whole_source_sum_cap1" else (total / len(records) if records else 0.0)
        values[factor] = value
        factors[factor] = {"score": value, "contributions": records,
                           "source_selected_pixels": sum(c["source_selected_pixels"] for c in records),
                           "visible_pixels": sum(c["visible_pixels"] for c in records),
                           "source_score_sum": total, "contribution_count": len(records),
                           "pre_cap_sum": total, "capped": policy == "whole_source_sum_cap1" and total > 1}
    scores = score_vector(values)
    scores.update(label_policy="companion_whole_factor_score_aggregation", aggregation_policy=policy)
    return scores, factors
