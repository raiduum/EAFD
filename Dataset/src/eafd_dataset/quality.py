from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter

from .evidence import evaluate_connected_microcrack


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


def derive_quality_outcome(
    metrics: dict[str, Any],
    config: dict[str, Any],
    *,
    sample_role: str,
    has_procedural_hard_negative: bool,
    constraint_status: str,
) -> tuple[str, list[str], str]:
    """Derive the training gate from recorded metrics without image access."""
    limits = config["quality"]
    constraints = config.get("constraints", {})
    damage_pixels = int(metrics["damage_nonzero_pixel_count"])
    hard_pixels = int(metrics["hard_negative_nonzero_pixel_count"])
    reasons: list[str] = []
    if float(metrics["visible_surface_ratio"]) < float(
        limits["minimum_visible_surface_ratio"]
    ):
        reasons.append("visible_surface_below_minimum")
    if float(metrics["edge_correlation"]) < float(
        limits["minimum_edge_correlation"]
    ):
        reasons.append("edge_correlation_below_minimum")
    if float(metrics["dynamic_range_5_95"]) < float(
        limits["minimum_dynamic_range"]
    ):
        reasons.append("dynamic_range_below_minimum")
    if float(metrics["dark_clipping_ratio"]) > float(
        limits["maximum_dark_clipping_ratio"]
    ):
        reasons.append("excessive_dark_clipping")
    if float(metrics["bright_clipping_ratio"]) > float(
        limits["maximum_bright_clipping_ratio"]
    ):
        reasons.append("excessive_bright_clipping")
    if metrics["mask_image_dimension_match"] is not True:
        reasons.append("mask_image_dimension_mismatch")
    if sample_role in {
        "injected_damage",
        "injected_damage_with_hard_negative",
    } and damage_pixels == 0:
        reasons.append("expected_injected_damage_mask_is_empty")
    failed_definite_action = config["damage"]["evidence_policy"][
        "failed_definite_action"
    ]
    if failed_definite_action != "review":
        raise ValueError("unsupported failed definite evidence action")
    if metrics.get("requested_definite_microcrack_required") is True and (
        metrics.get("final_connected_microcrack_evidence_passed") is not True
    ):
        reasons.append("required_connected_microcrack_component_missing")
    if sample_role in {
        "injected_hard_negative",
        "injected_damage_with_hard_negative",
    } and hard_pixels == 0:
        reasons.append("expected_hard_negative_mask_is_empty")
    if damage_pixels:
        if float(metrics["damage_surface_containment_ratio"]) < float(
            constraints.get("minimum_surface_containment_ratio", 0.0)
        ):
            reasons.append("damage_outside_valid_surface")
        if float(metrics["damage_union_area_fraction_surface"]) > float(
            constraints.get("max_union_area_fraction", 1.0)
        ):
            reasons.append("damage_union_area_above_maximum")
        if float(metrics["damage_union_area_fraction_surface"]) < float(
            constraints.get("minimum_realized_damage_area_fraction", 0.0)
        ):
            reasons.append("damage_union_area_below_minimum")
        if float(metrics["maximum_pairwise_damage_overlap_ratio"]) > float(
            constraints.get("max_pairwise_overlap_ratio", 1.0)
        ):
            reasons.append("damage_pairwise_overlap_above_maximum")
        if float(metrics["damage_visible_fraction"]) < float(
            constraints.get("minimum_damage_visible_fraction", 0.0)
        ):
            reasons.append("damage_visibility_below_minimum")
        if float(metrics["damage_changed_pixel_recall_inside_mask"]) < float(
            constraints.get("minimum_effect_recall", 0.0)
        ):
            reasons.append("damage_render_effect_below_minimum")
        if float(metrics["damage_change_leakage_ratio_outside_mask"]) > float(
            constraints.get("maximum_effect_leakage", 1.0)
        ):
            reasons.append("damage_render_effect_leaks_outside_mask")
    if has_procedural_hard_negative:
        if float(
            metrics[
                "procedural_hard_negative_changed_pixel_recall_inside_mask"
            ]
        ) < float(constraints.get("minimum_effect_recall", 0.0)):
            reasons.append("hard_negative_render_effect_below_minimum")
        if float(
            metrics[
                "procedural_hard_negative_change_leakage_ratio_outside_mask"
            ]
        ) > float(constraints.get("maximum_effect_leakage", 1.0)):
            reasons.append("hard_negative_render_effect_leaks_outside_mask")
    if constraint_status != "pass":
        reasons.append("morphology_constraint_review")
    status = "pass" if not reasons else "review"
    gradable = (
        float(metrics["edge_correlation"])
        >= float(limits["gradable_edge_correlation"])
        and float(metrics["visible_surface_ratio"])
        >= float(limits["gradable_minimum_visible_ratio"])
        and float(metrics["dynamic_range_5_95"])
        >= float(limits["minimum_dynamic_range"])
        and (
            not damage_pixels
            or float(metrics["damage_visible_fraction"])
            >= float(constraints.get("minimum_damage_visible_fraction", 0.0))
        )
    )
    return status, reasons, "gradable" if gradable else "ungradable"


def compute_effect_change_masks(
    base_geometry_reference: Image.Image,
    hard_negative_reference: Image.Image,
    damage_reference: Image.Image,
    output_size: tuple[int, int],
    *,
    threshold_255: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact staged render-change masks in final output coordinates."""
    base = np.asarray(
        base_geometry_reference.resize(
            output_size, Image.Resampling.BILINEAR
        ).convert("RGB"),
        dtype=np.float32,
    ) / 255.0
    hard = np.asarray(
        hard_negative_reference.resize(
            output_size, Image.Resampling.BILINEAR
        ).convert("RGB"),
        dtype=np.float32,
    ) / 255.0
    damage = np.asarray(
        damage_reference.resize(output_size, Image.Resampling.BILINEAR).convert(
            "RGB"
        ),
        dtype=np.float32,
    ) / 255.0
    threshold = float(threshold_255) / 255.0
    return (
        (np.max(np.abs(damage - hard), axis=2) >= threshold).astype(np.uint8),
        (np.max(np.abs(hard - base), axis=2) >= threshold).astype(np.uint8),
    )


def evaluate_quality(
    geometry_reference: Image.Image,
    output: Image.Image,
    visible_surface_ratio: float,
    config: dict[str, Any],
    *,
    pre_encode_reference: Image.Image | None = None,
    base_geometry_reference: Image.Image | None = None,
    hard_negative_reference: Image.Image | None = None,
    damage_masks: dict[str, np.ndarray] | None = None,
    hard_negative_masks: dict[str, np.ndarray] | None = None,
    hard_negative_effect_masks: dict[str, np.ndarray] | None = None,
    valid_surface_mask: np.ndarray | None = None,
    occlusion_mask: np.ndarray | None = None,
    damage_instances: list[dict[str, Any]] | None = None,
    sample_role: str = "observation_only",
    requested_early_freeze_evidence_level: str = "none",
    constraint_status: str = "pass",
) -> tuple[dict[str, Any], str, list[str], str]:
    reference_gray = _gray(geometry_reference)
    output_gray = _gray(output)
    if reference_gray.shape != output_gray.shape:
        geometry_reference = geometry_reference.resize(output.size, Image.Resampling.BILINEAR)
        reference_gray = _gray(geometry_reference)
    reference_edge = _edge_magnitude(reference_gray)
    output_edge = _edge_magnitude(output_gray)
    edge_correlation = _correlation(reference_edge, output_edge)
    if pre_encode_reference is None:
        pre_encode_reference = output
    pre_encode_gray = _gray(pre_encode_reference)
    if pre_encode_gray.shape != output_gray.shape:
        pre_encode_reference = pre_encode_reference.resize(
            output.size, Image.Resampling.BILINEAR
        )
        pre_encode_gray = _gray(pre_encode_reference)
    encoding_edge_correlation = _correlation(
        _edge_magnitude(pre_encode_gray), output_edge
    )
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
        "encoding_edge_correlation": round(encoding_edge_correlation, 6),
    }

    height, width = output_gray.shape
    mask_shape = (height, width)
    damage_masks = damage_masks or {}
    hard_negative_masks = hard_negative_masks or {}
    hard_negative_effect_masks = hard_negative_effect_masks or {}
    mask_shape_match = all(
        np.asarray(mask).shape == mask_shape
        for mask in [*damage_masks.values(), *hard_negative_masks.values()]
    )
    if valid_surface_mask is not None:
        mask_shape_match = mask_shape_match and np.asarray(valid_surface_mask).shape == mask_shape
    if occlusion_mask is not None:
        mask_shape_match = mask_shape_match and np.asarray(occlusion_mask).shape == mask_shape
    damage_union = np.zeros(mask_shape, dtype=bool)
    hard_union = np.zeros(mask_shape, dtype=bool)
    pairwise_overlap = 0.0
    active_damage: list[np.ndarray] = []
    if mask_shape_match:
        for mask in damage_masks.values():
            active = np.asarray(mask) > 0
            damage_union |= active
            if active.any():
                active_damage.append(active)
        for mask in hard_negative_masks.values():
            hard_union |= np.asarray(mask) > 0
        for first_index, first in enumerate(active_damage):
            for second in active_damage[first_index + 1 :]:
                denominator = max(1, min(int(first.sum()), int(second.sum())))
                pairwise_overlap = max(
                    pairwise_overlap,
                    float(np.logical_and(first, second).sum() / denominator),
                )
    surface = (
        np.asarray(valid_surface_mask) > 0
        if valid_surface_mask is not None and np.asarray(valid_surface_mask).shape == mask_shape
        else np.ones(mask_shape, dtype=bool)
    )
    occlusion = (
        np.asarray(occlusion_mask) > 0
        if occlusion_mask is not None and np.asarray(occlusion_mask).shape == mask_shape
        else np.zeros(mask_shape, dtype=bool)
    )
    damage_pixels = int(damage_union.sum())
    hard_pixels = int(hard_union.sum())
    damage_surface_containment = (
        float(np.logical_and(damage_union, surface).sum() / max(1, damage_pixels))
        if damage_pixels
        else 1.0
    )
    damage_visible_fraction = (
        float(np.logical_and(damage_union, ~occlusion).sum() / max(1, damage_pixels))
        if damage_pixels
        else 1.0
    )
    damage_area_surface = float(damage_pixels / max(1, int(surface.sum())))
    hard_area_surface = float(hard_pixels / max(1, int(surface.sum())))
    visible_microcrack = np.logical_and(
        np.asarray(
            damage_masks.get("crack", np.zeros(mask_shape, dtype=np.uint8))
        )
        > 0,
        np.logical_and(surface, ~occlusion),
    )
    connected_microcrack = evaluate_connected_microcrack(
        visible_microcrack,
        config["damage"]["evidence_policy"],
    )

    constraints = config.get("constraints", {})
    effect_threshold = 2.0 / 255.0
    damage_effect_recall = 1.0 if not damage_pixels else 0.0
    damage_effect_leakage = 0.0
    hard_effect_union = np.zeros(mask_shape, dtype=bool)
    if all(np.asarray(mask).shape == mask_shape for mask in hard_negative_effect_masks.values()):
        for mask in hard_negative_effect_masks.values():
            hard_effect_union |= np.asarray(mask) > 0
    hard_effect_pixels = int(hard_effect_union.sum())
    hard_effect_recall = 1.0 if not hard_effect_pixels else 0.0
    hard_effect_leakage = 0.0
    if base_geometry_reference is not None and hard_negative_reference is not None:
        damage_changed, hard_changed = compute_effect_change_masks(
            base_geometry_reference,
            hard_negative_reference,
            geometry_reference,
            output.size,
            threshold_255=effect_threshold * 255.0,
        )
        damage_changed = damage_changed > 0
        hard_changed = hard_changed > 0
        if damage_pixels:
            damage_effect_recall = float(
                np.logical_and(damage_changed, damage_union).sum() / damage_pixels
            )
            changed_total = max(1, int(damage_changed.sum()))
            leakage_support = np.asarray(
                Image.fromarray(np.uint8(damage_union) * 255, mode="L").filter(
                    ImageFilter.MaxFilter(
                        2
                        * int(
                            constraints.get(
                                "effect_support_dilation_pixels", 3
                            )
                        )
                        + 1
                    )
                ),
                dtype=np.uint8,
            ) > 0
            damage_effect_leakage = float(
                np.logical_and(damage_changed, ~leakage_support).sum() / changed_total
            )
        if hard_effect_pixels:
            hard_effect_recall = float(
                np.logical_and(hard_changed, hard_effect_union).sum()
                / hard_effect_pixels
            )
            hard_changed_total = max(1, int(hard_changed.sum()))
            hard_leakage_support = np.asarray(
                Image.fromarray(
                    np.uint8(hard_effect_union) * 255,
                    mode="L",
                ).filter(
                    ImageFilter.MaxFilter(
                        2
                        * int(
                            constraints.get(
                                "effect_support_dilation_pixels", 3
                            )
                        )
                        + 1
                    )
                ),
                dtype=np.uint8,
            ) > 0
            hard_effect_leakage = float(
                np.logical_and(hard_changed, ~hard_leakage_support).sum()
                / hard_changed_total
            )

    requested_area_errors = []
    for instance in damage_instances or []:
        requested = float(
            instance.get("requested_parameters", {}).get(
                "requested_area_fraction_surface", 0.0
            )
        )
        damage_type = instance.get("damage_type")
        if requested > 0 and damage_type in damage_masks:
            realized = float(
                (np.asarray(damage_masks[damage_type]) > 0).sum()
                / max(1, int(surface.sum()))
            )
            requested_area_errors.append(abs(realized - requested) / requested)

    metrics.update(
        {
            "mask_image_dimension_match": mask_shape_match,
            "damage_nonzero_pixel_count": damage_pixels,
            "hard_negative_nonzero_pixel_count": hard_pixels,
            "damage_union_area_fraction_surface": round(damage_area_surface, 6),
            "hard_negative_union_area_fraction_surface": round(hard_area_surface, 6),
            "damage_surface_containment_ratio": round(damage_surface_containment, 6),
            "damage_visible_fraction": round(damage_visible_fraction, 6),
            "maximum_pairwise_damage_overlap_ratio": round(pairwise_overlap, 6),
            "damage_changed_pixel_recall_inside_mask": round(damage_effect_recall, 6),
            "damage_change_leakage_ratio_outside_mask": round(damage_effect_leakage, 6),
            "procedural_hard_negative_changed_pixel_recall_inside_mask": round(
                hard_effect_recall, 6
            ),
            "procedural_hard_negative_change_leakage_ratio_outside_mask": round(
                hard_effect_leakage, 6
            ),
            "maximum_requested_area_relative_error": round(
                max(requested_area_errors, default=0.0), 6
            ),
            "requested_definite_microcrack_required": (
                requested_early_freeze_evidence_level == "definite"
            ),
            "final_connected_microcrack_evidence_passed": bool(
                connected_microcrack["passed"]
            ),
            "constraint_status": constraint_status,
        }
    )
    qc_status, reasons, observability = derive_quality_outcome(
        metrics,
        config,
        sample_role=sample_role,
        has_procedural_hard_negative=bool(hard_effect_pixels),
        constraint_status=constraint_status,
    )
    return metrics, qc_status, reasons, observability


class DistributionAuditAccumulator:
    def __init__(self) -> None:
        self.record_count = 0
        self.class_counts: Counter[str] = Counter()
        self.damage_classification_counts: Counter[str] = Counter()
        self.early_freeze_evidence_counts: Counter[str] = Counter()
        self.requested_early_freeze_evidence_counts: Counter[str] = Counter()
        self.scenario_sets: dict[str, Counter[str]] = defaultdict(Counter)
        self.profiles: dict[str, Counter[str]] = defaultdict(Counter)
        self.qc_status_counts: Counter[str] = Counter()
        self.observability_counts: Counter[str] = Counter()
        self.sample_kind_counts: Counter[str] = Counter()
        self.damage_type_counts: Counter[str] = Counter()
        self.damage_scenario_sets: dict[str, Counter[str]] = defaultdict(Counter)

    def update(self, row: dict[str, Any]) -> None:
        self.record_count += 1
        label = str(row.get("exposure_class"))
        self.class_counts[label] += 1
        damage_target = row.get("damage_classification_target")
        self.damage_classification_counts[
            "unknown" if damage_target is None else str(int(damage_target))
        ] += 1
        self.early_freeze_evidence_counts[
            str(row.get("early_freeze_evidence_level", "unknown"))
        ] += 1
        self.requested_early_freeze_evidence_counts[
            str(row.get("requested_early_freeze_evidence_level", "none"))
        ] += 1
        self.scenario_sets[label][
            str(row.get("observation_scenario_id", row.get("scenario_id")))
        ] += 1
        self.damage_scenario_sets[label][str(row.get("damage_scenario_id"))] += 1
        self.profiles[label][str(row.get("scenario_profile"))] += 1
        self.qc_status_counts[str(row.get("qc_status"))] += 1
        self.observability_counts[str(row.get("generic_observability"))] += 1
        self.sample_kind_counts[str(row.get("sample_kind"))] += 1
        for damage_type in row.get("injected_damage_types", []) or []:
            self.damage_type_counts[str(damage_type)] += 1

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
        damage_maximum_frequency_delta = 0.0
        damage_labels = sorted(self.damage_scenario_sets)
        if len(damage_labels) > 1:
            identifiers = sorted(
                {
                    key
                    for counter in self.damage_scenario_sets.values()
                    for key in counter
                }
            )
            base_label = damage_labels[0]
            base_total = max(1, sum(self.damage_scenario_sets[base_label].values()))
            baseline = {
                identifier: self.damage_scenario_sets[base_label].get(identifier, 0)
                / base_total
                for identifier in identifiers
            }
            for label in damage_labels[1:]:
                total = max(1, sum(self.damage_scenario_sets[label].values()))
                for identifier in identifiers:
                    frequency = self.damage_scenario_sets[label].get(identifier, 0) / total
                    damage_maximum_frequency_delta = max(
                        damage_maximum_frequency_delta,
                        abs(frequency - baseline[identifier]),
                    )
        return {
            "record_count": self.record_count,
            "class_counts": dict(self.class_counts),
            "damage_classification_target_counts": dict(
                self.damage_classification_counts
            ),
            "early_freeze_evidence_level_counts": dict(
                self.early_freeze_evidence_counts
            ),
            "requested_early_freeze_evidence_level_counts": dict(
                self.requested_early_freeze_evidence_counts
            ),
            "scenario_counts_by_class": {
                label: dict(counter) for label, counter in scenario_sets.items()
            },
            "profile_counts_by_class": {
                label: dict(counter) for label, counter in profiles.items()
            },
            "scenario_frequency_balance_across_classes": scenario_balance,
            "maximum_scenario_frequency_delta": round(maximum_frequency_delta, 12),
            "damage_scenario_frequency_balance_across_classes": (
                damage_maximum_frequency_delta <= 1e-12
            ),
            "maximum_damage_scenario_frequency_delta": round(
                damage_maximum_frequency_delta, 12
            ),
            "qc_status_counts": dict(self.qc_status_counts),
            "generic_observability_counts": dict(self.observability_counts),
            "sample_kind_counts": dict(self.sample_kind_counts),
            "injected_damage_type_counts": dict(self.damage_type_counts),
        }


def distribution_audit(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    accumulator = DistributionAuditAccumulator()
    for row in records:
        accumulator.update(row)
    return accumulator.finalize()
