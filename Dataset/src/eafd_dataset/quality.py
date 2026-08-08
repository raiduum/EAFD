from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np
from PIL import Image


def _gray(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return np.sum(array * np.asarray([0.2126, 0.7152, 0.0722]), axis=2)


def _edge_magnitude(gray: np.ndarray) -> np.ndarray:
    dy = np.zeros_like(gray)
    dx = np.zeros_like(gray)
    dy[1:-1] = (gray[2:] - gray[:-2]) * 0.5
    dx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    return np.sqrt(dx * dx + dy * dy)


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.reshape(-1).astype(np.float64)
    b = second.reshape(-1).astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denominator <= 1e-12:
        return 0.0
    return float(np.sum(a * b) / denominator)


def evaluate_quality(
    geometry_reference: Image.Image,
    output: Image.Image,
    visible_surface_ratio: float,
    config: dict[str, Any],
) -> tuple[dict[str, Any], str, list[str], str]:
    reference_gray = _gray(geometry_reference)
    output_gray = _gray(output)
    if reference_gray.shape != output_gray.shape:
        geometry_reference = geometry_reference.resize(output.size, Image.Resampling.BILINEAR)
        reference_gray = _gray(geometry_reference)
    reference_edge = _edge_magnitude(reference_gray)
    output_edge = _edge_magnitude(output_gray)
    edge_correlation = _correlation(reference_edge, output_edge)
    reference_sharpness = float(np.var(reference_edge))
    output_sharpness = float(np.var(output_edge))
    sharpness_ratio = output_sharpness / max(reference_sharpness, 1e-12)
    low, high = np.quantile(output_gray, [0.05, 0.95])
    metrics = {
        "visible_surface_ratio": round(float(visible_surface_ratio), 6),
        "edge_correlation": round(edge_correlation, 6),
        "sharpness_ratio": round(float(sharpness_ratio), 6),
        "dynamic_range_5_95": round(float((high - low) * 255.0), 6),
        "dark_clipping_ratio": round(float(np.mean(output_gray <= 5.0 / 255.0)), 6),
        "bright_clipping_ratio": round(float(np.mean(output_gray >= 250.0 / 255.0)), 6),
        "mean_luminance": round(float(np.mean(output_gray)), 6),
        "std_luminance": round(float(np.std(output_gray)), 6),
    }
    limits = config["quality"]
    reasons: list[str] = []
    if metrics["visible_surface_ratio"] < float(limits["minimum_visible_surface_ratio"]):
        reasons.append("visible_surface_below_minimum")
    if metrics["edge_correlation"] < float(limits["minimum_edge_correlation"]):
        reasons.append("edge_correlation_below_minimum")
    if metrics["dynamic_range_5_95"] < float(limits["minimum_dynamic_range"]):
        reasons.append("dynamic_range_below_minimum")
    if metrics["dark_clipping_ratio"] > float(limits["maximum_dark_clipping_ratio"]):
        reasons.append("excessive_dark_clipping")
    if metrics["bright_clipping_ratio"] > float(limits["maximum_bright_clipping_ratio"]):
        reasons.append("excessive_bright_clipping")
    qc_status = "pass" if not reasons else "review"
    gradable = (
        metrics["edge_correlation"] >= float(limits["gradable_edge_correlation"])
        and metrics["visible_surface_ratio"] >= float(limits["gradable_minimum_visible_ratio"])
        and metrics["dynamic_range_5_95"] >= float(limits["minimum_dynamic_range"])
    )
    observability = "gradable" if gradable else "ungradable"
    return metrics, qc_status, reasons, observability


class DistributionAuditAccumulator:
    def __init__(self) -> None:
        self.record_count = 0
        self.class_counts: Counter[str] = Counter()
        self.scenario_sets: dict[str, Counter[str]] = defaultdict(Counter)
        self.profiles: dict[str, Counter[str]] = defaultdict(Counter)
        self.qc_status_counts: Counter[str] = Counter()
        self.observability_counts: Counter[str] = Counter()

    def update(self, row: dict[str, Any]) -> None:
        self.record_count += 1
        label = str(row.get("exposure_class"))
        self.class_counts[label] += 1
        self.scenario_sets[label][str(row.get("scenario_id"))] += 1
        self.profiles[label][str(row.get("scenario_profile"))] += 1
        self.qc_status_counts[str(row.get("qc_status"))] += 1
        self.observability_counts[str(row.get("generic_observability"))] += 1

    def finalize(self) -> dict[str, Any]:
        scenario_sets = self.scenario_sets
        profiles = self.profiles
        scenario_balance = True
        maximum_frequency_delta = 0.0
        labels = sorted(scenario_sets)
        if len(labels) > 1:
            scenario_ids = sorted(
                {key for counter in scenario_sets.values() for key in counter}
            )
            frequencies: dict[str, dict[str, float]] = {}
            for label, counter in scenario_sets.items():
                total = max(1, sum(counter.values()))
                frequencies[label] = {
                    scenario: counter.get(scenario, 0) / total
                    for scenario in scenario_ids
                }
            baseline = frequencies[labels[0]]
            for label in labels[1:]:
                for scenario in scenario_ids:
                    maximum_frequency_delta = max(
                        maximum_frequency_delta,
                        abs(frequencies[label][scenario] - baseline[scenario]),
                    )
        scenario_balance = maximum_frequency_delta <= 1e-12
        return {
            "record_count": self.record_count,
            "class_counts": dict(self.class_counts),
            "scenario_counts_by_class": {
                label: dict(counter) for label, counter in scenario_sets.items()
            },
            "profile_counts_by_class": {
                label: dict(counter) for label, counter in profiles.items()
            },
            "scenario_frequency_balance_across_classes": scenario_balance,
            "maximum_scenario_frequency_delta": round(maximum_frequency_delta, 12),
            "qc_status_counts": dict(self.qc_status_counts),
            "generic_observability_counts": dict(self.observability_counts),
        }


def distribution_audit(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    accumulator = DistributionAuditAccumulator()
    for row in records:
        accumulator.update(row)
    return accumulator.finalize()
