from __future__ import annotations

import hashlib
import itertools
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

import numpy as np

from .constants import FACTORS
from .errors import InputContractError
from .records import AssetRecord, RawSampleRecord


_ASSET_KINDS: tuple[str, str] = ("factor_patch", "composite_patch")
_RETENTION_PROFILES: tuple[str, ...] = (
    "C_ONLY",
    "C_WITH_SURFACE",
    "SURFACE_ONLY",
)
_SURFACE_FACTORS: tuple[str, ...] = ("F", "G", "D")


@dataclass(frozen=True)
class _SpecimenGeometry:
    x_min: int
    x_max: int
    y_min: int
    y_max: int
    center_x: float
    center_y: float
    radius_x: float
    radius_y: float
    periphery_radius_threshold: float


def derive_seed(run_seed: int, synthetic_id: str, stage: str, attempt: int = 0) -> int:
    payload = f"{run_seed}|{synthetic_id}|{stage}|{attempt}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


@dataclass(frozen=True)
class RetentionTarget:
    policy_id: str
    profile: str
    surface_factor: str | None
    required_factors: tuple[str, ...]
    forbidden_factors: tuple[str, ...]
    target_seed: int
    placement_count: int = 0
    surface_roi_sizes: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_factors"] = list(self.required_factors)
        data["forbidden_factors"] = list(self.forbidden_factors)
        data["surface_roi_sizes"] = list(self.surface_roi_sizes)
        return data


_NO_INJECTION_RETENTION_TARGET = RetentionTarget(
    policy_id="no_injection_retention_target_v1",
    profile="NO_INJECTION",
    surface_factor=None,
    required_factors=(),
    forbidden_factors=(),
    target_seed=0,
)


@dataclass(frozen=True)
class PlacementRecipe:
    asset_id: str
    donor_sample_id: str
    semantic_factors: tuple[str, ...]
    semantic_factor_scores: dict[str, float]
    center_x_fraction: float
    center_y_fraction: float
    roi_size: int
    rotation_degrees: float
    residual_strength: float
    z_order: int
    asset_kind: str | None = None
    donor_dataset_fingerprint: str | None = None
    donor_bank_id: str | None = None
    source_asset_id: str | None = None
    donor_image_sha256: str | None = None
    target_factor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["semantic_factors"] = list(self.semantic_factors)
        for key in (
            "asset_kind",
            "donor_dataset_fingerprint",
            "donor_bank_id",
            "source_asset_id",
            "donor_image_sha256",
            "target_factor",
        ):
            if data[key] is None:
                data.pop(key)
        return data


@dataclass(frozen=True)
class SampleRecipe:
    synthetic_id: str
    synthetic_index: int
    background_sample_id: str
    synthesis_mode: str
    recipe_seed: int
    attempt: int
    placements: tuple[PlacementRecipe, ...]
    observation: dict[str, float | bool]
    retention_target: RetentionTarget = _NO_INJECTION_RETENTION_TARGET
    surface_periphery_slot_count: int = 0
    c_surface_spatial_coupling_applied: bool = False
    background_schedule: str = ""
    background_schedule_round: int = 0
    background_schedule_position: int = 0
    mode_seed: int = 0
    observation_seed: int = 0
    observation_noise_seed: int = 0
    local_luminance_auxiliary_seed: int = 0
    local_luminance_selector_unit: float = 1.0
    local_luminance_magnitude_unit: float = 0.0
    local_luminance_gamma_unit: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["placements"] = [placement.to_dict() for placement in self.placements]
        data["retention_target"] = self.retention_target.to_dict()
        return data


class RecipeSampler:
    """Pure CPU recipe selection keyed only by stable sampling IDs."""

    def __init__(
        self,
        samples: Iterable[RawSampleRecord],
        assets: Iterable[AssetRecord],
        *,
        dataset_fingerprint: str,
        sampling_fingerprint: str | None = None,
        background_dataset_fingerprint: str | None = None,
        config: dict[str, Any],
        specimen_roi_provider: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.samples = tuple(sorted(samples, key=lambda item: item.sample_id))
        self.assets = tuple(sorted(assets, key=lambda item: item.asset_id))
        if not self.samples:
            raise InputContractError("no raw samples are available")
        self.sample_image_sha256 = {
            sample.sample_id: str(sample.image_sha256) for sample in self.samples
        }
        self.dataset_prefix = dataset_fingerprint[:12]
        self.sampling_prefix = (
            sampling_fingerprint or dataset_fingerprint
        )[:12]
        self.background_dataset_fingerprint = (
            background_dataset_fingerprint or dataset_fingerprint
        )
        self.config = config
        self.specimen_roi_provider = specimen_roi_provider
        self._specimen_geometry_cache: dict[str, _SpecimenGeometry] = {}
        self.run_seed = int(config["seed"])
        self.synthesis = config["synthesis"]
        self.background_schedule = str(
            self.synthesis.get("background_schedule", "")
        )
        if self.background_schedule != "round_robin_v1":
            raise InputContractError(
                "unsupported synthesis background schedule: "
                f"{self.background_schedule!r}"
            )
        self.observation_config = config["observation"]
        self.assets_by_id = {asset.asset_id: asset for asset in self.assets}
        self.assets_by_factor = {
            factor: tuple(
                asset for asset in self.assets if asset.primary_factor == factor
            )
            for factor in FACTORS
        }
        self.assets_by_primary_kind = {
            (factor, kind): tuple(
                asset
                for asset in self.assets_by_factor[factor]
                if asset.asset_kind == kind
            )
            for factor in FACTORS
            for kind in _ASSET_KINDS
        }
        source_primary: dict[tuple[str, str, str], list[AssetRecord]] = {}
        for asset in self.assets:
            source_primary.setdefault(
                (*self._source_identity(asset), asset.primary_factor), []
            ).append(asset)
        self.assets_by_source_primary = {
            key: tuple(sorted(value, key=lambda item: item.asset_id))
            for key, value in source_primary.items()
        }
        self.available_factors = tuple(
            factor for factor in FACTORS if self.assets_by_factor[factor]
        )
        self.retention_config = self.synthesis["retention_targets"]

    @property
    def total_samples(self) -> int:
        return len(self.samples) * int(self.synthesis["samples_per_background"])

    def _synthetic_id(self, index: int) -> str:
        return f"syn_{self.dataset_prefix}_{index:09d}"

    def _sampling_id(self, index: int) -> str:
        return f"syn_{self.sampling_prefix}_{index:09d}"

    def _choose_weighted(
        self,
        rng: np.random.Generator,
        candidates: Iterable[AssetRecord],
        *,
        background_sample_id: str,
        background_image_sha256: str,
        used_asset_ids: set[str],
        used_donor_ids: set[tuple[str, str]],
        target_factor: str | None = None,
    ) -> AssetRecord:
        pool = [asset for asset in candidates if asset.asset_id not in used_asset_ids]
        if bool(self.synthesis["avoid_self_donor"]):
            pool = [
                asset
                for asset in pool
                if not self._is_self_asset(
                    asset,
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                )
            ]
            if not pool:
                raise InputContractError(
                    "no eligible non-self factor asset satisfies this recipe"
                )
            preferred = [
                asset
                for asset in pool
                if (
                    (
                        asset.source_dataset_fingerprint
                        or self.background_dataset_fingerprint
                    ),
                    asset.source_sample_id,
                )
                not in used_donor_ids
            ]
            if preferred:
                pool = preferred
        if not pool:
            raise InputContractError("no eligible factor asset satisfies this recipe")
        density_power = float(
            self.retention_config["semantic_density_weight_power"]
        )
        weights = np.asarray(
            [
                max(asset.sampling_weight, 1e-6)
                * (
                    max(self._semantic_density(asset, target_factor), 1e-6)
                    ** density_power
                    if target_factor in _SURFACE_FACTORS
                    else 1.0
                )
                for asset in pool
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        return pool[int(rng.choice(len(pool), p=weights))]

    @staticmethod
    def _semantic_density(asset: AssetRecord, factor: str | None) -> float:
        if factor is None:
            return 1.0
        if factor in _SURFACE_FACTORS:
            return min(
                max(
                    asset.normalized_semantic_pixel_counts.get(factor, 0)
                    / float(max(asset.normalized_size * asset.normalized_size, 1)),
                    0.0,
                ),
                1.0,
            )
        return RecipeSampler._source_semantic_density(asset, factor)

    @staticmethod
    def _source_semantic_density(asset: AssetRecord, factor: str | None) -> float:
        if factor is None:
            return 1.0
        x0, y0, x1, y1 = asset.source_bbox_xyxy
        crop_pixels = max((x1 - x0) * (y1 - y0), 1)
        return min(
            max(asset.semantic_pixel_counts.get(factor, 0) / crop_pixels, 0.0),
            1.0,
        )

    def _source_identity(self, asset: AssetRecord) -> tuple[str, str]:
        return (
            asset.source_dataset_fingerprint
            or self.background_dataset_fingerprint,
            asset.source_sample_id,
        )

    def _eligible_assets(
        self,
        candidates: Iterable[AssetRecord],
        *,
        background_sample_id: str,
        background_image_sha256: str,
        used_asset_ids: set[str],
    ) -> tuple[AssetRecord, ...]:
        return tuple(
            asset
            for asset in candidates
            if asset.asset_id not in used_asset_ids
            and (
                not bool(self.synthesis["avoid_self_donor"])
                or not self._is_self_asset(
                    asset,
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                )
            )
        )

    def _is_self_asset(
        self,
        asset: AssetRecord,
        *,
        background_sample_id: str,
        background_image_sha256: str,
    ) -> bool:
        """Match source identity by bytes first, then dataset-local sample ID."""
        if asset.source_image_sha256:
            return asset.source_image_sha256 == background_image_sha256
        return (
            (
                asset.source_dataset_fingerprint
                or self.background_dataset_fingerprint
            )
            == self.background_dataset_fingerprint
            and asset.source_sample_id == background_sample_id
        )

    def _synthesis_mode(self, rng: np.random.Generator) -> str:
        probabilities = self.synthesis["recipe_probabilities"]
        labels = ("inject", "no_injection")
        weights = np.asarray([float(probabilities[label]) for label in labels])
        return str(rng.choice(labels, p=weights))

    @staticmethod
    def _choose_available_label(
        rng: np.random.Generator,
        *,
        order: tuple[str, ...],
        probabilities: dict[str, float],
        available: set[str],
        label: str,
    ) -> str:
        choices = [
            item
            for item in order
            if item in available and float(probabilities[item]) > 0.0
        ]
        if not choices:
            raise InputContractError(
                f"no positive-probability available {label} satisfies this recipe"
            )
        weights = np.asarray(
            [float(probabilities[item]) for item in choices], dtype=np.float64
        )
        weights /= weights.sum()
        return str(rng.choice(choices, p=weights))

    def _eligible_primary_assets(
        self,
        factor: str,
        *,
        background_sample_id: str,
        background_image_sha256: str,
        used_asset_ids: set[str] | None = None,
        kind: str | None = None,
        forbid_c_semantic: bool = False,
        source_identity: tuple[str, str] | None = None,
    ) -> tuple[AssetRecord, ...]:
        if source_identity is None:
            if kind is None:
                candidates = self.assets_by_factor[factor]
            else:
                candidates = self.assets_by_primary_kind[(factor, kind)]
        else:
            candidates = self.assets_by_source_primary.get(
                (*source_identity, factor), ()
            )
            if kind is not None:
                candidates = tuple(
                    asset for asset in candidates if asset.asset_kind == kind
                )
        if factor in _SURFACE_FACTORS:
            candidates = tuple(
                asset
                for asset in candidates
                if self._is_eligible_surface_anchor(asset)
            )
        if forbid_c_semantic:
            candidates = tuple(
                asset for asset in candidates if "C" not in asset.semantic_factors
            )
        return self._eligible_assets(
            candidates,
            background_sample_id=background_sample_id,
            background_image_sha256=background_image_sha256,
            used_asset_ids=used_asset_ids or set(),
        )

    def _is_eligible_surface_anchor(self, asset: AssetRecord) -> bool:
        """Select local, compacted F/G/D assets with score headroom.

        Specimen-scale or crop-filling masks can transfer circular/sector
        donor boundaries.  The v6 bank first compacts bounded local semantics
        with one common transform, then this gate excludes global geometry and
        assets whose exact post-compact primary support cannot reach the
        physical factor thresholds.  C assets are intentionally unaffected.
        """

        return not self._surface_anchor_rejection_reasons(asset)

    def _surface_anchor_rejection_reasons(
        self, asset: AssetRecord
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        minimum_support = float(
            self.retention_config[
                "surface_asset_minimum_normalized_primary_support_fraction"
            ][asset.primary_factor]
        )
        if float(asset.normalized_primary_support_fraction) < minimum_support:
            reasons.append("normalized_primary_support")
        maximum_area = float(
            self.retention_config[
                "surface_asset_maximum_source_specimen_area_fraction"
            ]
        )
        if float(asset.source_specimen_area_fraction) > maximum_area:
            reasons.append("source_specimen_area")
        x0, y0, x1, y1 = asset.source_bbox_xyxy
        maximum_dimension = float(
            self.retention_config[
                "surface_asset_maximum_source_dimension_fraction"
            ]
        )
        width_fraction = max(x1 - x0, 0) / float(max(asset.source_width, 1))
        height_fraction = max(y1 - y0, 0) / float(max(asset.source_height, 1))
        if max(width_fraction, height_fraction) > maximum_dimension:
            reasons.append("source_dimension_span")
        maximum_density = float(
            self.retention_config[
                "surface_asset_maximum_semantic_bbox_fraction"
            ]
        )
        if self._source_semantic_density(asset, asset.primary_factor) > (
            maximum_density
        ):
            reasons.append("semantic_bbox_density")
        maximum_edge_run = float(
            self.retention_config[
                "surface_asset_maximum_content_edge_run_fraction"
            ]
        )
        if (
            float(asset.primary_normalized_frame_maximum_run_fraction)
            > maximum_edge_run
        ):
            reasons.append("content_edge_run")
        return tuple(reasons)

    @property
    def surface_asset_geometry_summary(self) -> dict[str, Any]:
        """Expose the compact-local donor pool and every fail-closed gate."""

        by_factor: dict[str, dict[str, Any]] = {}
        for factor in _SURFACE_FACTORS:
            candidates = self.assets_by_factor[factor]
            rejection_counts = {
                "normalized_primary_support": 0,
                "source_specimen_area": 0,
                "source_dimension_span": 0,
                "semantic_bbox_density": 0,
                "content_edge_run": 0,
            }
            eligible_count = 0
            for asset in candidates:
                reasons = self._surface_anchor_rejection_reasons(asset)
                if not reasons:
                    eligible_count += 1
                for reason in reasons:
                    rejection_counts[reason] += 1
            by_factor[factor] = {
                "total_primary_asset_count": len(candidates),
                "eligible_primary_asset_count": eligible_count,
                "rejected_primary_asset_count": len(candidates) - eligible_count,
                "rejection_count_by_reason": rejection_counts,
            }
        return {
            "policy_id": self.retention_config["surface_asset_locality_policy_id"],
            "minimum_normalized_primary_support_fraction": dict(
                self.retention_config[
                    "surface_asset_minimum_normalized_primary_support_fraction"
                ]
            ),
            "maximum_source_specimen_area_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_source_specimen_area_fraction"
                ]
            ),
            "maximum_source_dimension_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_source_dimension_fraction"
                ]
            ),
            "maximum_semantic_bbox_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_semantic_bbox_fraction"
                ]
            ),
            "maximum_content_edge_run_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_content_edge_run_fraction"
                ]
            ),
            "by_factor": by_factor,
        }

    def _profile_placement_count(
        self, rng: np.random.Generator, profile: str
    ) -> int:
        low, high = map(
            int,
            self.retention_config["asset_count_by_profile"][profile],
        )
        return int(rng.integers(low, high + 1))

    def _surface_roi_plan(
        self,
        rng: np.random.Generator,
        slot_count: int,
        surface_factor: str,
    ) -> tuple[int, ...]:
        """Choose a fixed, feasible multiscale plan for every retry.

        The previous geometry forced every surface slot to 512 px.  Sampling
        the scale plan from the target seed preserves retry semantics while
        allowing 256/384/512-like buckets.  The aggregate nominal ROI-area
        floor prevents a small/peripheral plan from being predictably unable
        to reach the physical F/G area-retention threshold.
        """

        if slot_count <= 0:
            return ()
        output_height = int(self.synthesis["output_height"])
        output_width = int(self.synthesis["output_width"])
        output_min = min(output_height, output_width)
        scale_fractions = np.asarray(
            self.retention_config["surface_target_scale_fractions"],
            dtype=np.float64,
        )
        probabilities = np.asarray(
            self.retention_config["surface_target_scale_probabilities"],
            dtype=np.float64,
        )
        available_sizes = tuple(
            self._bucket_size(float(scale) * output_min)
            for scale in scale_fractions
        )
        minimum_area = float(
            self.retention_config[
                "surface_target_minimum_total_roi_area_fraction_by_factor"
            ][surface_factor]
        )
        denominator = float(output_height * output_width)
        feasible: list[tuple[int, ...]] = []
        feasible_weights: list[float] = []
        indexed_sizes = tuple(enumerate(available_sizes))
        for indexed_plan in itertools.product(indexed_sizes, repeat=slot_count):
            plan = tuple(int(value[1]) for value in indexed_plan)
            weight = float(
                np.prod([probabilities[value[0]] for value in indexed_plan])
            )
            if weight <= 0.0:
                continue
            if sum(value * value for value in plan) / denominator < minimum_area:
                continue
            feasible.append(plan)
            feasible_weights.append(weight)
        if not feasible:
            raise InputContractError(
                f"SURFACE_ROI_PLAN_UNREACHABLE: {surface_factor}/{slot_count}"
            )
        normalized_weights = np.asarray(feasible_weights, dtype=np.float64)
        normalized_weights /= normalized_weights.sum()
        return feasible[int(rng.choice(len(feasible), p=normalized_weights))]

    def _retention_target(
        self,
        rng: np.random.Generator,
        *,
        mode: str,
        background_sample_id: str,
        target_seed: int,
    ) -> RetentionTarget:
        policy_id = str(self.retention_config["policy_id"])
        if mode == "no_injection":
            return RetentionTarget(
                policy_id=policy_id,
                profile="NO_INJECTION",
                surface_factor=None,
                required_factors=(),
                forbidden_factors=(),
                target_seed=target_seed,
                placement_count=0,
                surface_roi_sizes=(),
            )
        if mode != "inject":
            raise InputContractError(f"unsupported synthesis mode: {mode}")
        background_image_sha256 = self.sample_image_sha256[background_sample_id]
        c_factor_assets = self._eligible_primary_assets(
            "C",
            kind="factor_patch",
            background_sample_id=background_sample_id,
            background_image_sha256=background_image_sha256,
        )
        surface_by_profile: dict[str, set[str]] = {
            "C_WITH_SURFACE": set(),
            "SURFACE_ONLY": set(),
        }
        count_ranges = self.retention_config["asset_count_by_profile"]
        c_only_required = int(count_ranges["C_ONLY"][1])
        c_with_surface_required = int(count_ranges["C_WITH_SURFACE"][1]) - 1
        surface_only_required = int(count_ranges["SURFACE_ONLY"][1])
        surface_probabilities = self.retention_config[
            "surface_factor_probabilities"
        ]
        for factor in _SURFACE_FACTORS:
            if float(surface_probabilities[factor]) <= 0.0:
                continue
            c_with_candidates = self._eligible_primary_assets(
                factor,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                forbid_c_semantic=True,
            )
            if c_factor_assets and len(c_with_candidates) >= c_with_surface_required:
                surface_by_profile["C_WITH_SURFACE"].add(factor)
            surface_only_candidates = self._eligible_primary_assets(
                factor,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                forbid_c_semantic=True,
            )
            if len(surface_only_candidates) >= surface_only_required:
                surface_by_profile["SURFACE_ONLY"].add(factor)

        available_profiles: set[str] = set()
        if len(c_factor_assets) >= c_only_required:
            available_profiles.add("C_ONLY")
        for profile in ("C_WITH_SURFACE", "SURFACE_ONLY"):
            if surface_by_profile[profile]:
                available_profiles.add(profile)
        if not available_profiles and bool(self.synthesis["avoid_self_donor"]):
            raise InputContractError(
                "no eligible non-self factor asset satisfies this recipe"
            )
        profile = self._choose_available_label(
            rng,
            order=_RETENTION_PROFILES,
            probabilities=self.retention_config["profile_probabilities"],
            available=available_profiles,
            label="retention profile",
        )
        surface_factor: str | None = None
        if profile != "C_ONLY":
            surface_factor = self._choose_available_label(
                rng,
                order=_SURFACE_FACTORS,
                probabilities=surface_probabilities,
                available=surface_by_profile[profile],
                label=f"{profile} surface factor",
            )
        if profile == "C_ONLY":
            required_factors = ("C",)
            forbidden_factors = _SURFACE_FACTORS
        elif profile == "C_WITH_SURFACE":
            required_factors = ("C", str(surface_factor))
            forbidden_factors = ()
        else:
            required_factors = (str(surface_factor),)
            forbidden_factors = ("C",)
        placement_count = self._profile_placement_count(rng, profile)
        surface_slot_count = (
            placement_count - 1
            if profile == "C_WITH_SURFACE"
            else placement_count if profile == "SURFACE_ONLY" else 0
        )
        return RetentionTarget(
            policy_id=policy_id,
            profile=profile,
            surface_factor=surface_factor,
            required_factors=required_factors,
            forbidden_factors=forbidden_factors,
            target_seed=target_seed,
            placement_count=placement_count,
            surface_roi_sizes=(
                self._surface_roi_plan(
                    rng,
                    surface_slot_count,
                    str(surface_factor),
                )
                if surface_factor is not None
                else ()
            ),
        )

    def _choose_kind_pool(
        self,
        rng: np.random.Generator,
        pools: dict[str, tuple[AssetRecord, ...]],
    ) -> tuple[AssetRecord, ...]:
        available_kinds = [kind for kind in _ASSET_KINDS if pools.get(kind)]
        if not available_kinds:
            return ()
        preferred_kind = (
            "composite_patch"
            if rng.random()
            < float(self.synthesis["composite_asset_probability"])
            else "factor_patch"
        )
        selected_kind = (
            preferred_kind
            if preferred_kind in available_kinds
            else next(kind for kind in _ASSET_KINDS if kind in available_kinds)
        )
        return pools[selected_kind]

    def _select_assets(
        self,
        rng: np.random.Generator,
        mode: str,
        background_sample_id: str,
        retention_target: RetentionTarget,
    ) -> list[tuple[AssetRecord, str]]:
        if mode == "no_injection":
            return []
        if mode != "inject":
            raise InputContractError(f"unsupported synthesis mode: {mode}")
        if not self.available_factors:
            raise InputContractError("inject mode requires at least one factor asset")
        count = int(retention_target.placement_count)
        selected: list[tuple[AssetRecord, str]] = []
        used_assets: set[str] = set()
        used_donors: set[tuple[str, str]] = set()
        background_image_sha256 = self.sample_image_sha256[background_sample_id]
        surface_factor = retention_target.surface_factor

        def append_asset(asset: AssetRecord, target_factor: str) -> None:
            selected.append((asset, target_factor))
            used_assets.add(asset.asset_id)
            used_donors.add(self._source_identity(asset))

        if retention_target.profile == "C_ONLY":
            for _ in range(count):
                candidates = self._eligible_primary_assets(
                    "C",
                    kind="factor_patch",
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                    used_asset_ids=used_assets,
                )
                if not candidates:
                    break
                append_asset(
                    self._choose_weighted(
                        rng,
                        candidates,
                        background_sample_id=background_sample_id,
                        background_image_sha256=background_image_sha256,
                        used_asset_ids=used_assets,
                        used_donor_ids=used_donors,
                        target_factor="C",
                    ),
                    "C",
                )
            return selected

        if retention_target.profile == "C_WITH_SURFACE":
            # Primary-C assets intentionally bypass surface tight-cropping so
            # that crack geometry remains byte-identical.  A C composite could
            # therefore carry an uncompacted F/G/D specimen footprint through
            # this bypass.  Keep the dedicated C anchor factor-only; the three
            # local surface slots provide the requested companion evidence.
            anchor_candidates = self._eligible_primary_assets(
                "C",
                kind="factor_patch",
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
            )
            if not anchor_candidates:
                raise InputContractError(
                    "no eligible C anchor satisfies the retention target"
                )
            anchor = self._choose_weighted(
                rng,
                anchor_candidates,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                used_asset_ids=used_assets,
                used_donor_ids=used_donors,
                target_factor="C",
            )
            append_asset(anchor, "C")

        if surface_factor is None:
            raise InputContractError(
                "surface retention profile does not define a surface factor"
            )
        first_surface_slot = True
        while len(selected) < count:
            source_identity = None
            if (
                retention_target.profile == "C_WITH_SURFACE"
                and first_surface_slot
                and bool(self.retention_config["prefer_same_source_companion"])
            ):
                source_identity = self._source_identity(selected[0][0])
            # Every surface slot excludes C semantics.  C_WITH_SURFACE already
            # has a dedicated, unmodified primary-C anchor; allowing a compacted
            # surface composite to carry extra C would make C geometry depend
            # on the surface transfer policy.
            forbid_c = True

            def pools_for(
                preferred_source: tuple[str, str] | None,
            ) -> dict[str, tuple[AssetRecord, ...]]:
                return {
                    kind: self._eligible_primary_assets(
                        surface_factor,
                        kind=kind,
                        background_sample_id=background_sample_id,
                        background_image_sha256=background_image_sha256,
                        used_asset_ids=used_assets,
                        forbid_c_semantic=forbid_c,
                        source_identity=preferred_source,
                    )
                    for kind in _ASSET_KINDS
                }

            pools = pools_for(source_identity)
            if source_identity is not None and not any(pools.values()):
                pools = pools_for(None)
            candidates = self._choose_kind_pool(rng, pools)
            if not candidates:
                break
            append_asset(
                self._choose_weighted(
                    rng,
                    candidates,
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                    used_asset_ids=used_assets,
                    used_donor_ids=used_donors,
                    target_factor=surface_factor,
                ),
                surface_factor,
            )
            first_surface_slot = False
        return selected

    def _bucket_size(self, desired: float, *, round_up: bool = False) -> int:
        output_limit = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        buckets = [
            int(value)
            for value in self.synthesis["roi_buckets"]
            if int(value) <= output_limit
        ]
        if not buckets:
            return output_limit
        if round_up:
            return next(
                (value for value in buckets if value >= desired),
                output_limit,
            )
        return min(buckets, key=lambda value: abs(value - desired))

    def _specimen_geometry(
        self, sample_id: str
    ) -> tuple[np.ndarray, _SpecimenGeometry] | None:
        if self.specimen_roi_provider is None:
            return None
        mask = np.asarray(self.specimen_roi_provider(sample_id), dtype=bool)
        expected_shape = (
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        if mask.shape != expected_shape:
            raise InputContractError(
                f"SPECIMEN_ROI_PROVIDER_SHAPE_MISMATCH: {sample_id}: "
                f"{mask.shape} != {expected_shape}"
            )
        cached = self._specimen_geometry_cache.get(sample_id)
        if cached is not None:
            return mask, cached
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            raise InputContractError(
                f"SPECIMEN_ROI_PROVIDER_EMPTY: {sample_id}"
            )
        center_x = float(xs.mean())
        center_y = float(ys.mean())
        radius_x = max(
            center_x - float(xs.min()), float(xs.max()) - center_x, 1.0
        )
        radius_y = max(
            center_y - float(ys.min()), float(ys.max()) - center_y, 1.0
        )
        normalized_radius = np.hypot(
            (xs.astype(np.float64) - center_x) / radius_x,
            (ys.astype(np.float64) - center_y) / radius_y,
        )
        band_fraction = float(
            self.retention_config["surface_target_periphery_band_fraction"]
        )
        geometry = _SpecimenGeometry(
            x_min=int(xs.min()),
            x_max=int(xs.max()),
            y_min=int(ys.min()),
            y_max=int(ys.max()),
            center_x=center_x,
            center_y=center_y,
            radius_x=radius_x,
            radius_y=radius_y,
            periphery_radius_threshold=float(
                np.quantile(normalized_radius, 1.0 - band_fraction)
            ),
        )
        self._specimen_geometry_cache[sample_id] = geometry
        return mask, geometry

    def _sample_specimen_center(
        self,
        rng: np.random.Generator,
        sample_id: str,
        *,
        band: str | None = None,
    ) -> tuple[float, float]:
        provided = self._specimen_geometry(sample_id)
        if provided is None:
            low, high = map(float, self.synthesis["center_fraction"])
            return float(rng.uniform(low, high)), float(rng.uniform(low, high))
        mask, geometry = provided
        height, width = mask.shape
        for _ in range(512):
            x = int(rng.integers(geometry.x_min, geometry.x_max + 1))
            y = int(rng.integers(geometry.y_min, geometry.y_max + 1))
            if not mask[y, x]:
                continue
            radius = float(
                np.hypot(
                    (x - geometry.center_x) / geometry.radius_x,
                    (y - geometry.center_y) / geometry.radius_y,
                )
            )
            if band == "periphery" and (
                radius < geometry.periphery_radius_threshold
            ):
                continue
            if band == "core" and radius >= geometry.periphery_radius_threshold:
                continue
            return x / max(width - 1, 1), y / max(height - 1, 1)
        raise InputContractError(
            f"SPECIMEN_ROI_CENTER_SAMPLING_EXHAUSTED: {sample_id}/{band}"
        )

    def _sample_coupled_center(
        self,
        rng: np.random.Generator,
        sample_id: str,
        anchor: tuple[float, float],
    ) -> tuple[float, float]:
        distance_low, distance_high = map(
            float,
            self.retention_config[
                "c_surface_spatial_coupling_distance_fraction"
            ],
        )
        provided = self._specimen_geometry(sample_id)
        if provided is None:
            low, high = map(float, self.synthesis["center_fraction"])
            for _ in range(128):
                angle = float(rng.uniform(0.0, 2.0 * np.pi))
                distance = float(rng.uniform(distance_low, distance_high))
                candidate = (
                    anchor[0] + np.cos(angle) * distance,
                    anchor[1] + np.sin(angle) * distance,
                )
                if low <= candidate[0] <= high and low <= candidate[1] <= high:
                    return float(candidate[0]), float(candidate[1])
            return anchor
        mask, _ = provided
        height, width = mask.shape
        anchor_x = anchor[0] * max(width - 1, 1)
        anchor_y = anchor[1] * max(height - 1, 1)
        reference = float(min(height, width) - 1)
        for _ in range(128):
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            distance = float(rng.uniform(distance_low, distance_high)) * reference
            x = int(round(anchor_x + np.cos(angle) * distance))
            y = int(round(anchor_y + np.sin(angle) * distance))
            if 0 <= x < width and 0 <= y < height and mask[y, x]:
                return x / max(width - 1, 1), y / max(height - 1, 1)
        return anchor

    def _sample_separated_surface_center(
        self,
        rng: np.random.Generator,
        sample_id: str,
        existing: list[tuple[float, float]],
        *,
        band: str,
    ) -> tuple[float, float]:
        """Sample a specimen-safe center without predictable ROI pile-up."""

        minimum_distance = float(
            self.retention_config[
                "surface_target_minimum_center_distance_fraction"
            ]
        )
        for _ in range(512):
            candidate = self._sample_specimen_center(
                rng,
                sample_id,
                band=band,
            )
            if all(
                float(np.hypot(candidate[0] - x, candidate[1] - y))
                >= minimum_distance
                for x, y in existing
            ):
                return candidate
        raise InputContractError(
            "SURFACE_CENTER_SEPARATION_EXHAUSTED: "
            f"{sample_id}/{band}/{len(existing)}"
        )

    def sample(
        self,
        synthetic_index: int,
        *,
        attempt: int = 0,
        synthesis_mode_override: str | None = None,
    ) -> SampleRecipe:
        if not 0 <= synthetic_index < self.total_samples:
            raise IndexError("synthetic index is outside the configured run")
        synthetic_id = self._synthetic_id(synthetic_index)
        sampling_id = self._sampling_id(synthetic_index)
        mode_seed = derive_seed(self.run_seed, sampling_id, "synthesis_mode")
        mode_rng = np.random.default_rng(mode_seed)
        composition_seed = derive_seed(
            self.run_seed, sampling_id, "composition", attempt
        )
        composition_rng = np.random.default_rng(composition_seed)
        observation_seed = derive_seed(self.run_seed, sampling_id, "observation")
        observation_rng = np.random.default_rng(observation_seed)
        background_round, background_position = divmod(
            synthetic_index, len(self.samples)
        )
        background = self.samples[background_position]
        mode = (
            synthesis_mode_override
            if synthesis_mode_override is not None
            else self._synthesis_mode(mode_rng)
        )
        target_seed = derive_seed(
            self.run_seed, sampling_id, "retention_target"
        )
        target_rng = np.random.default_rng(target_seed)
        retention_target = self._retention_target(
            target_rng,
            mode=mode,
            background_sample_id=background.sample_id,
            target_seed=target_seed,
        )
        selected_assets = self._select_assets(
            composition_rng,
            mode,
            background.sample_id,
            retention_target,
        )
        if len(selected_assets) != int(retention_target.placement_count):
            raise InputContractError(
                "RETENTION_TARGET_ASSET_COUNT_UNREACHABLE: "
                f"{synthetic_id}/{retention_target.profile}/"
                f"{len(selected_assets)}/{retention_target.placement_count}"
            )
        min_scale, max_scale = map(float, self.synthesis["placement_scale_fraction"])
        min_rotation, max_rotation = map(float, self.synthesis["rotation_degrees"])
        min_strength, max_strength = map(float, self.synthesis["residual_strength"])
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        surface_centers: list[tuple[float, float]] = []
        placement_centers: list[tuple[float, float]] = []
        placement_roi_sizes: list[int] = []
        surface_slot = 0
        surface_periphery_slot_count = 0
        for _, target_factor in selected_assets:
            if target_factor in _SURFACE_FACTORS:
                periphery = bool(
                    composition_rng.random()
                    < float(
                        self.retention_config[
                            "surface_target_periphery_probability"
                        ]
                    )
                )
                surface_periphery_slot_count += int(periphery)
                center = self._sample_separated_surface_center(
                    composition_rng,
                    background.sample_id,
                    surface_centers,
                    band="periphery" if periphery else "core",
                )
                surface_centers.append(center)
                placement_centers.append(center)
                placement_roi_sizes.append(
                    int(retention_target.surface_roi_sizes[surface_slot])
                )
                surface_slot += 1
            else:
                placement_centers.append(
                    self._sample_specimen_center(
                        composition_rng, background.sample_id
                    )
                )
                scale_fraction = float(
                    composition_rng.uniform(min_scale, max_scale)
                )
                placement_roi_sizes.append(
                    self._bucket_size(scale_fraction * output_min)
                )
        c_surface_spatial_coupling_applied = bool(
            retention_target.profile == "C_WITH_SURFACE"
            and surface_centers
            and composition_rng.random()
            < float(
                self.retention_config[
                    "c_surface_spatial_coupling_probability"
                ]
            )
        )
        if c_surface_spatial_coupling_applied:
            c_index = next(
                index
                for index, (_, target_factor) in enumerate(selected_assets)
                if target_factor == "C"
            )
            anchor = surface_centers[
                int(composition_rng.integers(0, len(surface_centers)))
            ]
            placement_centers[c_index] = self._sample_coupled_center(
                composition_rng, background.sample_id, anchor
            )
        placements_list: list[PlacementRecipe] = []
        for z_order, (asset, target_factor) in enumerate(selected_assets):
            center_x, center_y = placement_centers[z_order]
            placements_list.append(
                PlacementRecipe(
                    asset_id=asset.asset_id,
                    donor_sample_id=asset.source_sample_id,
                    semantic_factors=asset.semantic_factors,
                    semantic_factor_scores=dict(asset.semantic_factor_scores),
                    center_x_fraction=center_x,
                    center_y_fraction=center_y,
                    roi_size=placement_roi_sizes[z_order],
                    rotation_degrees=float(
                        composition_rng.uniform(min_rotation, max_rotation)
                    ),
                    residual_strength=float(
                        composition_rng.uniform(min_strength, max_strength)
                    ),
                    z_order=z_order,
                    asset_kind=asset.asset_kind,
                    donor_dataset_fingerprint=(
                        asset.source_dataset_fingerprint
                    ),
                    donor_bank_id=asset.source_bank_id,
                    source_asset_id=asset.source_asset_id,
                    donor_image_sha256=asset.source_image_sha256,
                    target_factor=target_factor,
                )
            )
        placements = tuple(placements_list)
        observation = {
            "brightness": float(
                observation_rng.uniform(*self.observation_config["brightness"])
            ),
            "contrast": float(
                observation_rng.uniform(*self.observation_config["contrast"])
            ),
            "gamma": float(
                observation_rng.uniform(*self.observation_config["gamma"])
            ),
            "white_balance_r": float(
                observation_rng.uniform(*self.observation_config["white_balance"])
            ),
            "white_balance_g": float(
                observation_rng.uniform(*self.observation_config["white_balance"])
            ),
            "white_balance_b": float(
                observation_rng.uniform(*self.observation_config["white_balance"])
            ),
            "noise_std": float(
                observation_rng.uniform(
                    *self.observation_config["gaussian_noise_std"]
                )
            ),
            "apply_blur": bool(
                observation_rng.random()
                < float(self.observation_config["blur_probability"])
            ),
        }
        auxiliary_seed = derive_seed(
            self.run_seed,
            sampling_id,
            "local_luminance_auxiliary",
        )
        observation_noise_seed = derive_seed(
            self.run_seed,
            sampling_id,
            "observation_noise",
        )
        auxiliary_rng = np.random.default_rng(auxiliary_seed)
        selector_unit, magnitude_unit, gamma_unit = map(
            float, auxiliary_rng.random(3)
        )
        return SampleRecipe(
            synthetic_id=synthetic_id,
            synthetic_index=synthetic_index,
            background_sample_id=background.sample_id,
            synthesis_mode=mode,
            recipe_seed=composition_seed,
            attempt=attempt,
            placements=placements,
            observation=observation,
            retention_target=retention_target,
            surface_periphery_slot_count=surface_periphery_slot_count,
            c_surface_spatial_coupling_applied=(
                c_surface_spatial_coupling_applied
            ),
            background_schedule=self.background_schedule,
            background_schedule_round=background_round,
            background_schedule_position=background_position,
            mode_seed=mode_seed,
            observation_seed=observation_seed,
            observation_noise_seed=observation_noise_seed,
            local_luminance_auxiliary_seed=auxiliary_seed,
            local_luminance_selector_unit=selector_unit,
            local_luminance_magnitude_unit=magnitude_unit,
            local_luminance_gamma_unit=gamma_unit,
        )
