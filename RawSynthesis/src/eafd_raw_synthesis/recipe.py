from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

import numpy as np

from .constants import DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID, FACTORS
from .errors import InputContractError
from .records import AssetRecord, RawSampleRecord


_ASSET_KINDS: tuple[str, ...] = (
    "factor_patch",
    "composite_patch",
    "surface_atlas",
)
_RETENTION_PROFILES: tuple[str, ...] = (
    "C_ONLY",
    "C_WITH_SURFACE",
    "SURFACE_ONLY",
)
_SURFACE_FACTORS: tuple[str, ...] = ("F", "G", "D")
_SURFACE_ATLAS_POLICY = "whole_specimen_surface_atlas_v1"
_SURFACE_ATLAS_RETRY_SWEEP_SEED_NAMESPACE = (
    # Regression-pinned independently from the public policy label so a
    # provenance wording correction cannot silently reorder donor recipes.
    "deterministic_surface_atlas_full_pool_sweep_max_strength_v1"
)


def _semantic_pattern(label: str) -> tuple[str, ...]:
    """Decode a validated compact semantic pattern such as ``CFGD``."""

    return tuple(label)


def surface_atlas_semantic_pattern(
    profile: str,
    required_factors: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve the exact atlas plane set for one retained target.

    The all-factor CFGD target keeps one physically coherent donor atlas.  The
    rarer CF/CFG targets instead pair an exact F/FG atlas with a local C patch;
    this preserves the requested label set without repeatedly drawing from the
    very small coherent CF/CFG pools.
    """

    if profile == "C_WITH_SURFACE" and required_factors != FACTORS:
        return tuple(
            factor for factor in required_factors if factor != "C"
        )
    return required_factors


def _uses_decomposed_c_surface_pair(
    profile: str,
    required_factors: tuple[str, ...],
) -> bool:
    return (
        profile == "C_WITH_SURFACE"
        and surface_atlas_semantic_pattern(profile, required_factors)
        != required_factors
    )


def surface_atlas_roi_buckets(synthesis: dict[str, Any]) -> tuple[int, ...]:
    """Return atlas buckets, including bounded above-output overscan sizes.

    ``roi_buckets`` is primarily a set of reusable execution sizes.  A
    whole-specimen atlas must place the donor specimen edge outside the
    recipient.  Sizes above the output are valid because the lossless rotation
    canvas is pasted with ordinary output clipping.  Adding deterministic
    step-sized buckets up to the configured overscan limit preserves batching
    without forcing a near-frame specimen back to an under-sized ROI.
    """

    output_extent = max(
        int(synthesis["output_height"]),
        int(synthesis["output_width"]),
    )
    overscan = float(synthesis["surface_atlas_overscan_fraction"])
    step = int(synthesis["surface_atlas_bucket_step"])
    overscan_limit = int(math.ceil((output_extent * overscan) / step) * step)
    first_above_output = int(math.ceil((output_extent + 1) / step) * step)
    dynamic_overscan = range(
        first_above_output,
        overscan_limit + 1,
        step,
    )
    return tuple(
        sorted(
            {
                *(
                    int(value)
                    for value in synthesis["roi_buckets"]
                    if int(value) <= overscan_limit
                ),
                output_extent,
                *dynamic_overscan,
            }
        )
    )


def resolve_surface_atlas_roi_size(
    synthesis: dict[str, Any], specimen_diameter: float
) -> int:
    """Resolve the smallest bucket covering the overscanned specimen domain.

    The nominal donor canvas is intentionally larger than the recipient so its
    physical specimen boundary cannot become a circular/rounded-square stamp.
    A later pixel-exact source-domain gate proves complete recipient coverage;
    this resolver supplies the bounded geometry needed to make that possible.
    """

    buckets = surface_atlas_roi_buckets(synthesis)
    required = specimen_diameter * float(
        synthesis["surface_atlas_overscan_fraction"]
    )
    return next(
        (value for value in buckets if value >= required),
        buckets[-1],
    )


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
    c_surface_spatial_relation_policy_id: str = "not_applicable"
    c_surface_spatial_relation_mode: str = "not_applicable"
    c_surface_spatial_relation_seed: int = 0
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
        self.surface_atlases = tuple(
            asset for asset in self.assets if asset.asset_kind == "surface_atlas"
        )
        self.surface_atlases_by_primary_factor = {
            factor: tuple(
                asset
                for asset in self.surface_atlases
                if asset.primary_factor == factor
                and factor in asset.semantic_factors
            )
            for factor in _SURFACE_FACTORS
        }
        surface_atlases_by_primary_pattern: dict[
            tuple[str, tuple[str, ...]], list[AssetRecord]
        ] = {}
        for factor in _SURFACE_FACTORS:
            for asset in self.surface_atlases_by_primary_factor[factor]:
                surface_atlases_by_primary_pattern.setdefault(
                    (factor, tuple(asset.semantic_factors)), []
                ).append(asset)
        self.surface_atlases_by_primary_pattern = {
            key: tuple(value)
            for key, value in surface_atlases_by_primary_pattern.items()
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
        # Surface locality and magnification gates depend only on immutable
        # asset metadata plus the configured target ROI.  Keep those static
        # pools separate from the per-recipe self/used-asset exclusions so the
        # expensive geometry scan is paid once per factor/kind/ROI contract,
        # not once per synthetic sample.
        self._primary_geometry_pool_cache: dict[
            tuple[str, str | None, bool, int | None],
            tuple[AssetRecord, ...],
        ] = {}
        source_hash_assets: dict[str, set[str]] = {}
        legacy_source_assets: dict[tuple[str, str], set[str]] = {}
        for asset in self.assets:
            if asset.source_image_sha256:
                source_hash_assets.setdefault(
                    asset.source_image_sha256, set()
                ).add(asset.asset_id)
            else:
                legacy_source_assets.setdefault(
                    self._source_identity(asset), set()
                ).add(asset.asset_id)
        self._asset_ids_by_source_image_sha256 = {
            key: frozenset(value) for key, value in source_hash_assets.items()
        }
        self._legacy_asset_ids_by_source_identity = {
            key: frozenset(value) for key, value in legacy_source_assets.items()
        }
        self._self_asset_ids_cache: dict[
            tuple[str, str], frozenset[str]
        ] = {}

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
        weights = np.asarray(
            [
                (
                    self._surface_atlas_sampling_weight(asset)
                    if asset.asset_kind == "surface_atlas"
                    else max(asset.sampling_weight, 1e-6)
                )
                for asset in pool
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        return pool[int(rng.choice(len(pool), p=weights))]

    def _choose_source_balanced_c_patch(
        self,
        rng: np.random.Generator,
        candidates: Iterable[AssetRecord],
        *,
        used_donor_ids: set[tuple[str, str]],
    ) -> AssetRecord:
        """Choose a C source before its component so crack-rich donors do not dominate."""

        grouped: dict[tuple[str, str], list[AssetRecord]] = {}
        for asset in candidates:
            grouped.setdefault(self._source_identity(asset), []).append(asset)
        if not grouped:
            raise InputContractError("no eligible C factor patch satisfies this recipe")
        preferred_sources = tuple(
            sorted(source for source in grouped if source not in used_donor_ids)
        )
        source_pool = preferred_sources or tuple(sorted(grouped))
        source_identity = source_pool[int(rng.integers(0, len(source_pool)))]
        patches = tuple(sorted(grouped[source_identity], key=lambda item: item.asset_id))
        weights = np.asarray(
            [max(float(asset.sampling_weight), 1e-6) for asset in patches],
            dtype=np.float64,
        )
        weights /= weights.sum()
        return patches[int(rng.choice(len(patches), p=weights))]

    @staticmethod
    def _surface_atlas_sampling_weight(asset: AssetRecord) -> float:
        """Return bounded, primary-alias-invariant atlas clarity weight."""

        semantic_scores = [
            min(max(float(asset.semantic_factor_scores[factor]), 0.0), 1.0)
            for factor in asset.semantic_factors
            if factor in asset.semantic_factor_scores
        ]
        weakest_semantic_score = min(semantic_scores, default=0.0)
        return 0.5 + (0.5 * weakest_semantic_score)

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
        pool = candidates if isinstance(candidates, tuple) else tuple(candidates)
        self_asset_ids: frozenset[str] = frozenset()
        if bool(self.synthesis["avoid_self_donor"]):
            identity = (background_sample_id, background_image_sha256)
            self_asset_ids = self._self_asset_ids_cache.get(identity, frozenset())
            if identity not in self._self_asset_ids_cache:
                # Preserve the byte-first legacy semantics of _is_self_asset:
                # records with an image hash match only by hash; records from
                # older banks without one fall back to dataset-local identity.
                self_asset_ids = frozenset(
                    self._asset_ids_by_source_image_sha256.get(
                        background_image_sha256, ()
                    )
                ) | frozenset(
                    self._legacy_asset_ids_by_source_identity.get(
                        (
                            self.background_dataset_fingerprint,
                            background_sample_id,
                        ),
                        (),
                    )
                )
                self._self_asset_ids_cache[identity] = self_asset_ids
        if not used_asset_ids and not self_asset_ids:
            # This is the common cross-dataset path.  Returning the cached
            # tuple itself makes retention availability effectively O(1).
            return pool
        excluded_asset_ids = set(used_asset_ids)
        excluded_asset_ids.update(self_asset_ids)
        return tuple(
            asset for asset in pool if asset.asset_id not in excluded_asset_ids
        )

    def _primary_geometry_pool(
        self,
        factor: str,
        *,
        kind: str | None,
        forbid_c_semantic: bool,
        target_roi_size: int | None,
    ) -> tuple[AssetRecord, ...]:
        """Return one immutable static pool for a geometry-selection key."""

        key = (factor, kind, bool(forbid_c_semantic), target_roi_size)
        cached = self._primary_geometry_pool_cache.get(key)
        if cached is not None:
            return cached
        if kind is None:
            candidates = self.assets_by_factor[factor]
        else:
            candidates = self.assets_by_primary_kind[(factor, kind)]
        if factor in _SURFACE_FACTORS and kind != "surface_atlas":
            candidates = tuple(
                asset
                for asset in candidates
                if self._is_eligible_surface_anchor(
                    asset,
                    target_roi_size=target_roi_size,
                )
            )
        if forbid_c_semantic:
            candidates = tuple(
                asset for asset in candidates if "C" not in asset.semantic_factors
            )
        self._primary_geometry_pool_cache[key] = candidates
        return candidates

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
        target_roi_size: int | None = None,
    ) -> tuple[AssetRecord, ...]:
        candidates = self._primary_geometry_pool(
            factor,
            kind=kind,
            forbid_c_semantic=forbid_c_semantic,
            target_roi_size=target_roi_size,
        )
        if source_identity is not None:
            source_asset_ids = {
                asset.asset_id
                for asset in self.assets_by_source_primary.get(
                    (*source_identity, factor), ()
                )
            }
            candidates = tuple(
                asset
                for asset in candidates
                if asset.asset_id in source_asset_ids
            )
        return self._eligible_assets(
            candidates,
            background_sample_id=background_sample_id,
            background_image_sha256=background_image_sha256,
            used_asset_ids=used_asset_ids or set(),
        )

    def _eligible_surface_atlases(
        self,
        factor: str,
        *,
        background_sample_id: str,
        background_image_sha256: str,
        semantic_factors: tuple[str, ...],
        used_asset_ids: set[str] | None = None,
    ) -> tuple[AssetRecord, ...]:
        """Return atlases matching one exact retained semantic pattern.

        The semantic pattern is fixed before donor selection and therefore
        remains stable across composition retries.  The primary alias is then
        chosen only among factors present in that pattern.  No local-patch
        geometry or density gate applies.
        """

        candidates = self.surface_atlases_by_primary_pattern.get(
            (factor, semantic_factors),
            (),
        )
        return self._eligible_assets(
            candidates,
            background_sample_id=background_sample_id,
            background_image_sha256=background_image_sha256,
            used_asset_ids=used_asset_ids or set(),
        )

    def _is_eligible_surface_anchor(
        self,
        asset: AssetRecord,
        *,
        target_roi_size: int | None = None,
    ) -> bool:
        """Select local, compacted F/G/D assets with score headroom.

        Specimen-scale or crop-filling masks can transfer circular/sector
        donor boundaries.  The v9 bank first compacts bounded local semantics
        with one common transform, then this gate excludes global geometry and
        assets whose exact post-compact primary support cannot reach the
        physical factor thresholds.  C assets are intentionally unaffected.
        """

        return not self._surface_anchor_rejection_reasons(
            asset,
            target_roi_size=target_roi_size,
        )

    def _surface_effective_linear_magnification(
        self,
        asset: AssetRecord,
        target_roi_size: int,
    ) -> float:
        """Estimate source-to-output enlargement after tight-crop compaction.

        ``source_bbox_xyxy`` describes the expanded source crop before the v9
        transfer crop.  Tight-cropping reduces the represented source span by
        ``transfer_zoom_factor``; placing that normalized tensor into a target
        ROI then enlarges it by ``target_roi_size / output_min``.  Source and
        recipient images use the same normalized full-frame reference, so the
        resulting ratio is a deterministic conservative linear-magnification
        proxy.  C never calls this surface-only contract.
        """

        x0, y0, x1, y1 = asset.source_bbox_xyxy
        source_span = max(
            max(x1 - x0, 0) / float(max(asset.source_width, 1)),
            max(y1 - y0, 0) / float(max(asset.source_height, 1)),
        )
        if source_span <= 0.0:
            return float("inf")
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        return (
            (float(target_roi_size) / float(max(output_min, 1)))
            * float(asset.transfer_zoom_factor)
            / source_span
        )

    def _surface_anchor_rejection_reasons(
        self,
        asset: AssetRecord,
        *,
        target_roi_size: int | None = None,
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
        maximum_axis_aligned_boundary_run = float(
            self.retention_config[
                "surface_asset_maximum_axis_aligned_boundary_run_fraction"
            ]
        )
        boundary_run = (
            asset.normalized_semantic_union_maximum_axis_aligned_boundary_run_fraction
        )
        try:
            boundary_run_value = float(boundary_run)
        except (TypeError, ValueError):
            boundary_run_value = float("nan")
        if (
            isinstance(boundary_run, bool)
            or not math.isfinite(boundary_run_value)
            or not 0.0 <= boundary_run_value <= 1.0
            or boundary_run_value > maximum_axis_aligned_boundary_run
        ):
            reasons.append("axis_aligned_boundary_run")
        maximum_rotation_invariant_straight_boundary = float(
            self.retention_config[
                "surface_asset_maximum_rotation_invariant_straight_boundary_fraction"
            ]
        )
        straight_boundary = (
            asset.normalized_semantic_union_maximum_rotation_invariant_straight_boundary_fraction
        )
        try:
            straight_boundary_value = float(straight_boundary)
        except (TypeError, ValueError):
            straight_boundary_value = float("nan")
        if (
            isinstance(straight_boundary, bool)
            or not math.isfinite(straight_boundary_value)
            or straight_boundary_value < 0.0
            or straight_boundary_value > math.sqrt(2.0)
            or straight_boundary_value
            > maximum_rotation_invariant_straight_boundary
        ):
            reasons.append("rotation_invariant_straight_boundary")
        primitive_metadata = (
            asset.normalized_semantic_union_robust_straight_boundary_fraction,
            asset.normalized_semantic_union_oriented_aspect_ratio,
            asset.normalized_semantic_union_solidity,
            asset.normalized_semantic_union_convexity,
            asset.normalized_semantic_union_maximum_convexity_defect_depth_over_feret,
        )
        try:
            (
                robust_straight_boundary,
                oriented_aspect_ratio,
                solidity,
                convexity,
                convexity_defect_depth_over_feret,
            ) = tuple(float(value) for value in primitive_metadata)
        except (TypeError, ValueError):
            robust_straight_boundary = float("nan")
            oriented_aspect_ratio = float("nan")
            solidity = float("nan")
            convexity = float("nan")
            convexity_defect_depth_over_feret = float("nan")
        primitive_geometry_valid = (
            all(
                math.isfinite(value)
                for value in (
                    robust_straight_boundary,
                    oriented_aspect_ratio,
                    solidity,
                    convexity,
                    convexity_defect_depth_over_feret,
                )
            )
            and robust_straight_boundary >= 0.0
            and oriented_aspect_ratio >= 1.0
            and 0.0 <= solidity <= 1.0
            and 0.0 <= convexity <= 1.0
            and 0.0 <= convexity_defect_depth_over_feret <= 1.0
        )
        if not primitive_geometry_valid:
            reasons.append("primitive_geometry_invalid")
        elif robust_straight_boundary > float(
            self.retention_config[
                "surface_asset_maximum_robust_straight_boundary_fraction"
            ]
        ):
            reasons.append("robust_straight_boundary")
        try:
            compactness = float(asset.normalized_semantic_union_compactness)
            feret_over_thickness = float(
                asset.normalized_semantic_union_feret_over_mean_interior_thickness
            )
        except (TypeError, ValueError):
            compactness = float("nan")
            feret_over_thickness = float("nan")
        if not (
            math.isfinite(compactness)
            and compactness >= 0.0
            and math.isfinite(feret_over_thickness)
            and feret_over_thickness >= 0.0
        ):
            reasons.append("compact_thin_geometry_invalid")
        elif (
            compactness
            >= float(
                self.retention_config[
                    "surface_asset_compact_thin_guard_minimum_compactness"
                ]
            )
            and feret_over_thickness
            >= float(
                self.retention_config[
                    "surface_asset_compact_thin_guard_minimum_feret_over_mean_interior_thickness"
                ]
            )
        ):
            reasons.append("compact_thin_geometry")
        if (
            asset.primary_factor == "D"
            and math.isfinite(compactness)
            and math.isfinite(feret_over_thickness)
            and compactness
            >= float(
                self.retention_config[
                    "surface_asset_thin_d_guard_minimum_compactness"
                ]
            )
            and feret_over_thickness
            >= float(
                self.retention_config[
                    "surface_asset_thin_d_guard_minimum_feret_over_mean_interior_thickness"
                ]
            )
        ):
            reasons.append("thin_d_geometry")
        if target_roi_size is not None:
            maximum_magnification = float(
                self.retention_config[
                    "surface_asset_maximum_effective_linear_magnification"
                ]
            )
            effective_magnification = (
                self._surface_effective_linear_magnification(
                    asset,
                    target_roi_size,
                )
            )
            if effective_magnification > maximum_magnification:
                reasons.append("effective_linear_magnification")
            if (
                primitive_geometry_valid
                and effective_magnification
                >= float(
                    self.retention_config[
                        "surface_asset_primitive_guard_minimum_effective_linear_magnification"
                    ]
                )
            ):
                if (
                    compactness
                    <= float(
                        self.retention_config[
                            "surface_asset_capsule_guard_maximum_compactness"
                        ]
                    )
                    and oriented_aspect_ratio
                    >= float(
                        self.retention_config[
                            "surface_asset_capsule_guard_minimum_oriented_aspect_ratio"
                        ]
                    )
                    and solidity
                    >= float(
                        self.retention_config[
                            "surface_asset_capsule_guard_minimum_solidity"
                        ]
                    )
                    and convexity
                    >= float(
                        self.retention_config[
                            "surface_asset_capsule_guard_minimum_convexity"
                        ]
                    )
                ):
                    reasons.append("capsule_geometry")
                if (
                    compactness
                    <= float(
                        self.retention_config[
                            "surface_asset_u_guard_maximum_compactness"
                        ]
                    )
                    and float(
                        self.retention_config[
                            "surface_asset_u_guard_minimum_solidity"
                        ]
                    )
                    <= solidity
                    <= float(
                        self.retention_config[
                            "surface_asset_u_guard_maximum_solidity"
                        ]
                    )
                    and convexity
                    >= float(
                        self.retention_config[
                            "surface_asset_u_guard_minimum_convexity"
                        ]
                    )
                    and convexity_defect_depth_over_feret
                    >= float(
                        self.retention_config[
                            "surface_asset_u_guard_minimum_convexity_defect_depth_over_feret"
                        ]
                    )
                    and oriented_aspect_ratio
                    >= float(
                        self.retention_config[
                            "surface_asset_u_guard_minimum_oriented_aspect_ratio"
                        ]
                    )
                ):
                    reasons.append("u_geometry")
                if (
                    oriented_aspect_ratio
                    >= float(
                        self.retention_config[
                            "surface_asset_ribbon_guard_minimum_oriented_aspect_ratio"
                        ]
                    )
                    and solidity
                    >= float(
                        self.retention_config[
                            "surface_asset_ribbon_guard_minimum_solidity"
                        ]
                    )
                    and feret_over_thickness
                    >= float(
                        self.retention_config[
                            "surface_asset_ribbon_guard_minimum_feret_over_mean_interior_thickness"
                        ]
                    )
                ):
                    reasons.append("ribbon_geometry")
        return tuple(reasons)

    @property
    def surface_asset_geometry_summary(self) -> dict[str, Any]:
        """Expose generic and actual ROI-specific surface donor eligibility."""

        if (
            self.retention_config["surface_asset_locality_policy_id"]
            == _SURFACE_ATLAS_POLICY
        ):
            physical_by_pattern: dict[str, set[tuple[str, ...]]] = {}
            for asset in self.surface_atlases:
                pattern = "".join(asset.semantic_factors)
                physical_by_pattern.setdefault(pattern, set()).add(
                    (
                        str(asset.source_dataset_fingerprint or ""),
                        str(asset.source_sample_id),
                        str(asset.source_image_sha256 or ""),
                        str(asset.path),
                        str(asset.sha256),
                    )
                )
            return {
                "policy_id": _SURFACE_ATLAS_POLICY,
                "asset_kind": "surface_atlas",
                "placement_center_policy_id": (
                    "recipient_specimen_bbox_center_parity_aware_v2"
                ),
                "roi_size_policy_id": (
                    "overscanned_smallest_covering_bucket_for_recipient_specimen_bbox_v1"
                ),
                "local_surface_geometry_gates_applied": False,
                "physical_atlas_count_by_semantic_pattern": {
                    pattern: len(identities)
                    for pattern, identities in sorted(
                        physical_by_pattern.items()
                    )
                },
                "by_factor": {
                    factor: {
                        "semantic_atlas_count": len(
                            self.surface_atlases_by_primary_factor[factor]
                        ),
                        "with_c_semantic_count": sum(
                            "C" in asset.semantic_factors
                            for asset in self.surface_atlases_by_primary_factor[
                                factor
                            ]
                        ),
                        "without_c_semantic_count": sum(
                            "C" not in asset.semantic_factors
                            for asset in self.surface_atlases_by_primary_factor[
                                factor
                            ]
                        ),
                    }
                    for factor in _SURFACE_FACTORS
                },
            }

        by_factor: dict[str, dict[str, Any]] = {}
        configured_roi_sizes = self._configured_surface_roi_sizes()
        for factor in _SURFACE_FACTORS:
            candidates = self.assets_by_factor[factor]
            rejection_counts = {
                "normalized_primary_support": 0,
                "source_specimen_area": 0,
                "source_dimension_span": 0,
                "semantic_bbox_density": 0,
                "content_edge_run": 0,
                "axis_aligned_boundary_run": 0,
                "rotation_invariant_straight_boundary": 0,
                "robust_straight_boundary": 0,
                "primitive_geometry_invalid": 0,
                "compact_thin_geometry": 0,
                "compact_thin_geometry_invalid": 0,
                "thin_d_geometry": 0,
                "capsule_geometry": 0,
                "u_geometry": 0,
                "ribbon_geometry": 0,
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
                "by_configured_roi_size": {},
            }
            for roi_size in configured_roi_sizes:
                roi_rejection_counts = {
                    **{key: 0 for key in rejection_counts},
                    "effective_linear_magnification": 0,
                    "contains_c_semantic": 0,
                }
                roi_eligible_count = 0
                for asset in candidates:
                    reasons = list(
                        self._surface_anchor_rejection_reasons(
                            asset,
                            target_roi_size=roi_size,
                        )
                    )
                    if "C" in asset.semantic_factors:
                        reasons.append("contains_c_semantic")
                    if not reasons:
                        roi_eligible_count += 1
                    for reason in reasons:
                        roi_rejection_counts[reason] += 1
                cached_eligible_count = len(
                    self._primary_geometry_pool(
                        factor,
                        kind=None,
                        forbid_c_semantic=True,
                        target_roi_size=roi_size,
                    )
                )
                if cached_eligible_count != roi_eligible_count:  # pragma: no cover
                    raise RuntimeError(
                        "surface geometry summary/cache eligibility mismatch"
                    )
                by_factor[factor]["by_configured_roi_size"][str(roi_size)] = {
                    "total_primary_asset_count": len(candidates),
                    "eligible_primary_asset_count": roi_eligible_count,
                    "rejected_primary_asset_count": (
                        len(candidates) - roi_eligible_count
                    ),
                    "rejection_count_by_reason": roi_rejection_counts,
                }
        return {
            "policy_id": self.retention_config["surface_asset_locality_policy_id"],
            "configured_surface_roi_sizes": list(configured_roi_sizes),
            "roi_specific_counts_include_c_semantic_exclusion": True,
            "background_specific_self_and_used_asset_exclusions_included": False,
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
            "maximum_axis_aligned_boundary_run_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_axis_aligned_boundary_run_fraction"
                ]
            ),
            "maximum_rotation_invariant_straight_boundary_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_rotation_invariant_straight_boundary_fraction"
                ]
            ),
            "maximum_robust_straight_boundary_fraction": float(
                self.retention_config[
                    "surface_asset_maximum_robust_straight_boundary_fraction"
                ]
            ),
            "compact_thin_guard_minimum_compactness": float(
                self.retention_config[
                    "surface_asset_compact_thin_guard_minimum_compactness"
                ]
            ),
            "compact_thin_guard_minimum_feret_over_mean_interior_thickness": float(
                self.retention_config[
                    "surface_asset_compact_thin_guard_minimum_feret_over_mean_interior_thickness"
                ]
            ),
            "rotation_invariant_contour_epsilon_pixels": 2.0,
            "robust_straight_contour_epsilon_pixels": 3.0,
            "maximum_effective_linear_magnification": float(
                self.retention_config[
                    "surface_asset_maximum_effective_linear_magnification"
                ]
            ),
            "primitive_guard": {
                key.removeprefix("surface_asset_"): float(
                    self.retention_config[key]
                )
                for key in (
                    "surface_asset_primitive_guard_minimum_effective_linear_magnification",
                    "surface_asset_capsule_guard_maximum_compactness",
                    "surface_asset_capsule_guard_minimum_oriented_aspect_ratio",
                    "surface_asset_capsule_guard_minimum_solidity",
                    "surface_asset_capsule_guard_minimum_convexity",
                    "surface_asset_u_guard_maximum_compactness",
                    "surface_asset_u_guard_minimum_solidity",
                    "surface_asset_u_guard_maximum_solidity",
                    "surface_asset_u_guard_minimum_convexity",
                    "surface_asset_u_guard_minimum_convexity_defect_depth_over_feret",
                    "surface_asset_u_guard_minimum_oriented_aspect_ratio",
                    "surface_asset_ribbon_guard_minimum_oriented_aspect_ratio",
                    "surface_asset_ribbon_guard_minimum_solidity",
                    "surface_asset_ribbon_guard_minimum_feret_over_mean_interior_thickness",
                    "surface_asset_thin_d_guard_minimum_compactness",
                    "surface_asset_thin_d_guard_minimum_feret_over_mean_interior_thickness",
                )
            },
            "by_factor": by_factor,
        }

    def _configured_surface_roi_sizes(self) -> tuple[int, ...]:
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        return tuple(
            sorted(
                {
                    self._bucket_size(float(scale) * output_min)
                    for scale in self.retention_config[
                        "surface_target_scale_fractions"
                    ]
                }
            )
        )

    def _profile_placement_count(
        self,
        rng: np.random.Generator,
        profile: str,
        *,
        maximum_available: int | None = None,
    ) -> int:
        low, high = map(
            int,
            self.retention_config["asset_count_by_profile"][profile],
        )
        if maximum_available is not None:
            high = min(high, int(maximum_available))
        if high < low:
            configured_high = int(
                self.retention_config["asset_count_by_profile"][profile][1]
            )
            raise InputContractError(
                "no feasible placement count for retention profile: "
                f"{profile}: configured=[{low},{configured_high}], "
                f"available={maximum_available}"
            )
        return int(rng.integers(low, high + 1))

    def _surface_roi_plan_options(
        self,
        slot_count: int,
        surface_factor: str,
        *,
        eligible_asset_counts_by_size: dict[int, int] | None = None,
    ) -> tuple[tuple[tuple[int, ...], float], ...]:
        """Enumerate nominal-area and candidate-cardinality feasible plans.

        Plans are canonicalized largest-ROI first.  Effective-magnification
        eligibility is monotonic with ROI size, so this order prevents a small
        slot from consuming an asset that is required by a later large slot.
        For each ordered prefix, the corresponding eligible pool must contain
        at least as many distinct asset IDs as the prefix length.
        """

        if slot_count <= 0:
            return ((((), 1.0)),)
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
        weighted_plans: dict[tuple[int, ...], float] = {}
        indexed_sizes = tuple(enumerate(available_sizes))
        for indexed_plan in itertools.product(indexed_sizes, repeat=slot_count):
            plan = tuple(
                sorted((int(value[1]) for value in indexed_plan), reverse=True)
            )
            weight = float(
                np.prod([probabilities[value[0]] for value in indexed_plan])
            )
            if weight <= 0.0:
                continue
            if sum(value * value for value in plan) / denominator < minimum_area:
                continue
            if eligible_asset_counts_by_size is not None and any(
                int(eligible_asset_counts_by_size.get(size, 0)) < index + 1
                for index, size in enumerate(plan)
            ):
                continue
            weighted_plans[plan] = weighted_plans.get(plan, 0.0) + weight
        return tuple(sorted(weighted_plans.items()))

    def _surface_roi_plan(
        self,
        rng: np.random.Generator,
        slot_count: int,
        surface_factor: str,
        *,
        eligible_asset_counts_by_size: dict[int, int] | None = None,
    ) -> tuple[int, ...]:
        """Choose a fixed, feasible multiscale plan for every retry.

        The previous geometry forced every surface slot to 512 px.  Sampling
        the scale plan from the target seed preserves retry semantics while
        allowing 256/384/512-like buckets.  The aggregate nominal ROI-area
        floor prevents a small/peripheral plan from being predictably unable
        to reach the physical F/G area-retention threshold.
        """

        options = self._surface_roi_plan_options(
            slot_count,
            surface_factor,
            eligible_asset_counts_by_size=eligible_asset_counts_by_size,
        )
        if not options:
            raise InputContractError(
                f"SURFACE_ROI_PLAN_UNREACHABLE: {surface_factor}/{slot_count}"
            )
        feasible = [value[0] for value in options]
        normalized_weights = np.asarray(
            [value[1] for value in options], dtype=np.float64
        )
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
        if (
            self.retention_config["surface_asset_locality_policy_id"]
            == _SURFACE_ATLAS_POLICY
        ):
            c_factor_assets = self._eligible_primary_assets(
                "C",
                kind="factor_patch",
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
            )
            count_ranges = self.retention_config["asset_count_by_profile"]
            available_profiles: set[str] = set()
            if len(c_factor_assets) >= int(count_ranges["C_ONLY"][0]):
                available_profiles.add("C_ONLY")
            surface_probabilities = self.retention_config[
                "surface_factor_probabilities"
            ]
            pattern_probabilities = self.retention_config[
                "semantic_pattern_probabilities"
            ]
            available_patterns_by_profile: dict[str, set[str]] = {
                "C_WITH_SURFACE": set(),
                "SURFACE_ONLY": set(),
            }
            surface_factors_by_profile_pattern: dict[
                tuple[str, str], set[str]
            ] = {}
            for profile in ("C_WITH_SURFACE", "SURFACE_ONLY"):
                for pattern_label, probability in pattern_probabilities[
                    profile
                ].items():
                    if float(probability) <= 0.0:
                        continue
                    semantic_factors = _semantic_pattern(pattern_label)
                    atlas_factors = surface_atlas_semantic_pattern(
                        profile, semantic_factors
                    )
                    if (
                        _uses_decomposed_c_surface_pair(
                            profile, semantic_factors
                        )
                        and not c_factor_assets
                    ):
                        continue
                    available_surface_factors = {
                        factor
                        for factor in _SURFACE_FACTORS
                        if factor in atlas_factors
                        and float(surface_probabilities[factor]) > 0.0
                        and self._eligible_surface_atlases(
                            factor,
                            background_sample_id=background_sample_id,
                            background_image_sha256=background_image_sha256,
                            semantic_factors=atlas_factors,
                        )
                    }
                    if available_surface_factors:
                        available_patterns_by_profile[profile].add(
                            pattern_label
                        )
                        surface_factors_by_profile_pattern[
                            (profile, pattern_label)
                        ] = available_surface_factors
                if available_patterns_by_profile[profile]:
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
            selected_pattern: tuple[str, ...] | None = None
            if profile != "C_ONLY":
                pattern_label = self._choose_available_label(
                    rng,
                    # The configuration fingerprint canonicalizes mapping
                    # keys. Sampling must do the same so YAML insertion order
                    # cannot change a synthetic sample under the same ID.
                    order=tuple(sorted(pattern_probabilities[profile])),
                    probabilities=pattern_probabilities[profile],
                    available=available_patterns_by_profile[profile],
                    label=f"{profile} semantic pattern",
                )
                selected_pattern = _semantic_pattern(pattern_label)
                surface_factor = self._choose_available_label(
                    rng,
                    order=_SURFACE_FACTORS,
                    probabilities=surface_probabilities,
                    available=surface_factors_by_profile_pattern[
                        (profile, pattern_label)
                    ],
                    label=f"{profile} surface factor",
                )
            if profile == "C_ONLY":
                required_factors = ("C",)
                forbidden_factors = _SURFACE_FACTORS
                placement_count = self._profile_placement_count(
                    rng,
                    profile,
                    maximum_available=len(c_factor_assets),
                )
                selected_surface_roi_sizes: tuple[int, ...] = ()
            else:
                if selected_pattern is None:
                    raise InputContractError(
                        f"{profile} retention target is missing its pattern"
                    )
                required_factors = selected_pattern
                forbidden_factors = tuple(
                    factor for factor in FACTORS if factor not in selected_pattern
                )
                placement_count = (
                    2
                    if _uses_decomposed_c_surface_pair(
                        profile, selected_pattern
                    )
                    else 1
                )
                selected_surface_roi_sizes = (
                    self._surface_atlas_roi_size(background_sample_id),
                )
            return RetentionTarget(
                policy_id=policy_id,
                profile=profile,
                surface_factor=surface_factor,
                required_factors=required_factors,
                forbidden_factors=forbidden_factors,
                target_seed=target_seed,
                placement_count=placement_count,
                surface_roi_sizes=selected_surface_roi_sizes,
            )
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
        surface_probabilities = self.retention_config[
            "surface_factor_probabilities"
        ]
        surface_roi_sizes = self._configured_surface_roi_sizes()
        surface_asset_counts_by_factor: dict[str, dict[int, int]] = {}
        feasible_counts_by_profile_factor: dict[
            tuple[str, str], tuple[int, ...]
        ] = {}
        for factor in _SURFACE_FACTORS:
            if float(surface_probabilities[factor]) <= 0.0:
                continue
            eligible_asset_counts_by_size = {
                size: len(
                    self._eligible_primary_assets(
                        factor,
                        background_sample_id=background_sample_id,
                        background_image_sha256=background_image_sha256,
                        forbid_c_semantic=True,
                        target_roi_size=size,
                    )
                )
                for size in surface_roi_sizes
            }
            surface_asset_counts_by_factor[factor] = (
                eligible_asset_counts_by_size
            )
            for candidate_profile in ("C_WITH_SURFACE", "SURFACE_ONLY"):
                low, high = map(int, count_ranges[candidate_profile])
                feasible_counts = tuple(
                    placement_count
                    for placement_count in range(low, high + 1)
                    if (
                        candidate_profile != "C_WITH_SURFACE"
                        or bool(c_factor_assets)
                    )
                    and self._surface_roi_plan_options(
                        (
                            placement_count - 1
                            if candidate_profile == "C_WITH_SURFACE"
                            else placement_count
                        ),
                        factor,
                        eligible_asset_counts_by_size=(
                            eligible_asset_counts_by_size
                        ),
                    )
                )
                feasible_counts_by_profile_factor[
                    (candidate_profile, factor)
                ] = feasible_counts
                if feasible_counts:
                    surface_by_profile[candidate_profile].add(factor)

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
        if profile == "C_ONLY":
            placement_count = self._profile_placement_count(rng, profile)
        else:
            feasible_counts = feasible_counts_by_profile_factor[
                (profile, str(surface_factor))
            ]
            placement_count = int(rng.choice(feasible_counts))
        surface_slot_count = (
            placement_count - 1
            if profile == "C_WITH_SURFACE"
            else placement_count if profile == "SURFACE_ONLY" else 0
        )
        selected_surface_roi_sizes = (
            self._surface_roi_plan(
                rng,
                surface_slot_count,
                str(surface_factor),
                eligible_asset_counts_by_size=surface_asset_counts_by_factor[
                    str(surface_factor)
                ],
            )
            if surface_factor is not None
            else ()
        )
        return RetentionTarget(
            policy_id=policy_id,
            profile=profile,
            surface_factor=surface_factor,
            required_factors=required_factors,
            forbidden_factors=forbidden_factors,
            target_seed=target_seed,
            placement_count=placement_count,
            surface_roi_sizes=selected_surface_roi_sizes,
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
        *,
        surface_atlas_recovery_attempt_rank: int | None = None,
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

        if (
            self.retention_config["surface_asset_locality_policy_id"]
            == _SURFACE_ATLAS_POLICY
        ):
            if surface_factor is None:
                raise InputContractError(
                    "surface retention profile does not define a surface factor"
                )
            if retention_target.profile not in {
                "C_WITH_SURFACE",
                "SURFACE_ONLY",
            }:
                raise InputContractError(
                    "unsupported surface-atlas retention profile: "
                    f"{retention_target.profile}"
                )
            atlas_factors = surface_atlas_semantic_pattern(
                retention_target.profile,
                retention_target.required_factors,
            )
            candidates = self._eligible_surface_atlases(
                surface_factor,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                semantic_factors=atlas_factors,
            )
            if not candidates:
                raise InputContractError(
                    "no eligible coherent surface atlas satisfies the "
                    f"{retention_target.profile}/{surface_factor} target"
                )
            selected_atlas = self._choose_weighted(
                rng,
                candidates,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                used_asset_ids=used_assets,
                used_donor_ids=used_donors,
                target_factor=surface_factor,
            )
            if surface_atlas_recovery_attempt_rank is not None:
                # Keep the weighted draw above even when recovery overrides
                # its result.  Consuming the same RNG draw preserves every
                # downstream geometry/rotation draw from the v13 stream.
                # The target-seeded order visits the complete exact-pattern
                # pool once before modulo starts the next sweep.
                ordered_candidates = tuple(
                    sorted(
                        candidates,
                        key=lambda asset: (
                            derive_seed(
                                self.run_seed,
                                (
                                    f"{retention_target.target_seed}:"
                                    f"{asset.asset_id}"
                                ),
                                _SURFACE_ATLAS_RETRY_SWEEP_SEED_NAMESPACE,
                            ),
                            asset.asset_id,
                        ),
                    )
                )
                selected_atlas = ordered_candidates[
                    surface_atlas_recovery_attempt_rank
                    % len(ordered_candidates)
                ]
            append_asset(selected_atlas, surface_factor)
            if _uses_decomposed_c_surface_pair(
                retention_target.profile,
                retention_target.required_factors,
            ):
                c_candidates = self._eligible_primary_assets(
                    "C",
                    kind="factor_patch",
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                    used_asset_ids=used_assets,
                )
                c_patch = self._choose_source_balanced_c_patch(
                    rng,
                    c_candidates,
                    used_donor_ids=used_donors,
                )
                # Surface appearance is composed first.  The thin C patch is
                # deliberately z-top so the atlas cannot erase its visibility.
                append_asset(c_patch, "C")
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
        surface_slot_index = 0
        while len(selected) < count:
            if surface_slot_index >= len(retention_target.surface_roi_sizes):
                raise InputContractError(
                    "surface retention target has fewer ROI sizes than slots"
                )
            target_roi_size = int(
                retention_target.surface_roi_sizes[surface_slot_index]
            )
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
                        target_roi_size=target_roi_size,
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
            surface_slot_index += 1
        return selected

    def _bucket_size(self, desired: float, *, round_up: bool = False) -> int:
        output_limit = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        # Local factor patches keep the explicitly configured execution
        # buckets.  Only whole-specimen surface atlases may use the implicit
        # output-size bucket resolved by ``resolve_surface_atlas_roi_size``.
        buckets = tuple(
            int(value)
            for value in self.synthesis["roi_buckets"]
            if int(value) <= output_limit
        )
        if not buckets:
            buckets = (output_limit,)
        if round_up:
            return next(
                (value for value in buckets if value >= desired),
                output_limit,
            )
        return min(buckets, key=lambda value: abs(value - desired))

    def _surface_atlas_roi_size(self, sample_id: str) -> int:
        """Resolve and preflight the atlas bucket for one recipient specimen.

        The exact transformed-domain check can reject an unlucky donor/angle,
        but retrying can never repair a nominal ROI ratio that is outside the
        configured geometry contract.  Detect that structural condition before
        composition so it cannot consume every inject attempt.
        """

        provided = self._specimen_geometry(sample_id)
        if provided is None:
            # Without a specimen geometry provider the only safe conservative
            # proxy is the full output extent.  Use the longer side so a
            # rectangular canvas cannot silently resolve an atlas bucket that
            # is too small to cover its recipient domain.
            diameter = max(
                int(self.synthesis["output_height"]),
                int(self.synthesis["output_width"]),
            )
        else:
            _, geometry = provided
            diameter = max(
                geometry.x_max - geometry.x_min + 1,
                geometry.y_max - geometry.y_min + 1,
            )
        roi_size = resolve_surface_atlas_roi_size(
            self.synthesis,
            float(diameter),
        )
        geometry_policy = self.synthesis["label_consistency"][
            "retained_injected_surface_union_geometry"
        ]
        minimum_ratio = float(
            geometry_policy["minimum_roi_to_specimen_diameter_ratio"]
        )
        maximum_ratio = float(
            geometry_policy["maximum_roi_to_specimen_diameter_ratio"]
        )
        ratio = roi_size / float(diameter)
        if not minimum_ratio <= ratio <= maximum_ratio:
            raise InputContractError(
                "SURFACE_ATLAS_ROI_RATIO_UNREACHABLE: "
                f"{sample_id}: specimen_diameter={diameter}, "
                f"resolved_roi_size={roi_size}, ratio={ratio:.12g}, "
                f"configured=[{minimum_ratio:.12g},{maximum_ratio:.12g}]"
            )
        return roi_size

    def _surface_atlas_center(self, sample_id: str) -> tuple[float, float]:
        """Return the exact recipient specimen bounding-box center."""

        provided = self._specimen_geometry(sample_id)
        if provided is None:
            return 0.5, 0.5
        mask, geometry = provided
        height, width = mask.shape
        return (
            ((geometry.x_min + geometry.x_max) * 0.5)
            / float(max(width - 1, 1)),
            ((geometry.y_min + geometry.y_max) * 0.5)
            / float(max(height - 1, 1)),
        )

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
        retry_recovery = self.synthesis["label_consistency"][
            "retry_recovery"
        ]
        retry_recovery_start_attempt = int(
            retry_recovery["start_attempt"]
        )
        surface_atlas_recovery_attempt_rank = (
            attempt - retry_recovery_start_attempt
            if attempt >= retry_recovery_start_attempt
            else None
        )
        selected_assets = self._select_assets(
            composition_rng,
            mode,
            background.sample_id,
            retention_target,
            surface_atlas_recovery_attempt_rank=(
                surface_atlas_recovery_attempt_rank
            ),
        )
        if len(selected_assets) != int(retention_target.placement_count):
            raise InputContractError(
                "RETENTION_TARGET_ASSET_COUNT_UNREACHABLE: "
                f"{synthetic_id}/{retention_target.profile}/"
                f"{len(selected_assets)}/{retention_target.placement_count}"
            )
        c_surface_relation_policy = self.synthesis["label_consistency"][
            "decomposed_c_surface_relation"
        ]
        c_surface_spatial_relation_seed = derive_seed(
            self.run_seed,
            sampling_id,
            "decomposed_c_surface_relation",
        )
        c_surface_spatial_relation_mode = "not_applicable"
        if _uses_decomposed_c_surface_pair(
            retention_target.profile,
            retention_target.required_factors,
        ):
            relation_rng = np.random.default_rng(
                c_surface_spatial_relation_seed
            )
            relation_modes = ("overlap", "adjacent", "independent")
            relation_probabilities = np.asarray(
                [
                    c_surface_relation_policy["mode_probabilities"][mode]
                    for mode in relation_modes
                ],
                dtype=np.float64,
            )
            c_surface_spatial_relation_mode = str(
                relation_rng.choice(
                    relation_modes,
                    p=relation_probabilities,
                )
            )
        min_scale, max_scale = map(float, self.synthesis["placement_scale_fraction"])
        min_rotation, max_rotation = map(float, self.synthesis["rotation_degrees"])
        min_strength, max_strength = map(float, self.synthesis["residual_strength"])
        retry_min_strength = float(
            self.synthesis["label_consistency"][
                "retry_min_residual_strength"
            ]
        )
        sampled_min_strength = (
            min_strength
            if attempt == 0
            else max(min_strength, retry_min_strength)
        )
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        local_c_geometry_policy = self.synthesis["placement_transform"][
            "local_c_factor_patch_geometry"
        ]
        c_with_surface_minimum_roi_size = int(
            local_c_geometry_policy[
                "c_with_surface_minimum_roi_size_pixels"
            ]
        )
        surface_centers: list[tuple[float, float]] = []
        placement_centers: list[tuple[float, float]] = []
        placement_roi_sizes: list[int] = []
        surface_slot = 0
        surface_periphery_slot_count = 0
        for asset, target_factor in selected_assets:
            if asset.asset_kind == "surface_atlas":
                placement_centers.append(
                    self._surface_atlas_center(background.sample_id)
                )
                if surface_slot >= len(retention_target.surface_roi_sizes):
                    raise InputContractError(
                        "surface-atlas retention target is missing its ROI size"
                    )
                placement_roi_sizes.append(
                    int(retention_target.surface_roi_sizes[surface_slot])
                )
                surface_slot += 1
            elif target_factor in _SURFACE_FACTORS:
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
                local_c_band = None
                if (
                    retention_target.profile == "C_WITH_SURFACE"
                    and target_factor == "C"
                    and c_surface_spatial_relation_mode == "adjacent"
                    and attempt >= retry_recovery_start_attempt
                    and c_surface_relation_policy["proposal_policy_id"]
                    == DECOMPOSED_C_SURFACE_PROPOSAL_POLICY_ID
                ):
                    # Preserve uniform early proposals for spatial diversity.
                    # Once retry recovery begins, a periphery draw remains the
                    # first candidate.  If it satisfies every non-relation
                    # quality gate, the resolver can deterministically
                    # translate this exact retained C mask against the actual
                    # retained F/G/D support before final revalidation.
                    local_c_band = "periphery"
                placement_centers.append(
                    self._sample_specimen_center(
                        composition_rng,
                        background.sample_id,
                        band=local_c_band,
                    )
                )
                scale_fraction = float(
                    composition_rng.uniform(min_scale, max_scale)
                )
                local_roi_size = self._bucket_size(
                    scale_fraction * output_min
                )
                if (
                    retention_target.profile == "C_WITH_SURFACE"
                    and target_factor == "C"
                ):
                    # Hybrid CF/CFG uses a local thin-crack label.  Its
                    # configured minimum execution bucket avoids the measured
                    # raster thickening of small downscales without expanding
                    # appearance beyond the annotated C support.
                    local_roi_size = max(
                        min(c_with_surface_minimum_roi_size, output_min),
                        local_roi_size,
                    )
                placement_roi_sizes.append(local_roi_size)
        c_surface_spatial_coupling_applied = (
            c_surface_spatial_relation_mode in {"overlap", "adjacent"}
        )
        placements_list: list[PlacementRecipe] = []
        for z_order, (asset, target_factor) in enumerate(selected_assets):
            center_x, center_y = placement_centers[z_order]
            sampled_rotation_degrees = float(
                composition_rng.uniform(min_rotation, max_rotation)
            )
            sampled_residual_strength = float(
                composition_rng.uniform(
                    sampled_min_strength, max_strength
                )
            )
            if (
                surface_atlas_recovery_attempt_rank is not None
                and asset.asset_kind == "surface_atlas"
            ):
                # This bounded recovery applies only to the coherent surface
                # atlas.  A paired local C patch keeps its sampled strength.
                sampled_residual_strength = max_strength
            placements_list.append(
                PlacementRecipe(
                    asset_id=asset.asset_id,
                    donor_sample_id=asset.source_sample_id,
                    semantic_factors=asset.semantic_factors,
                    semantic_factor_scores=dict(asset.semantic_factor_scores),
                    center_x_fraction=center_x,
                    center_y_fraction=center_y,
                    roi_size=placement_roi_sizes[z_order],
                    rotation_degrees=sampled_rotation_degrees,
                    residual_strength=sampled_residual_strength,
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
            c_surface_spatial_relation_policy_id=str(
                c_surface_relation_policy["policy_id"]
                if c_surface_spatial_relation_mode != "not_applicable"
                else "not_applicable"
            ),
            c_surface_spatial_relation_mode=(
                c_surface_spatial_relation_mode
            ),
            c_surface_spatial_relation_seed=(
                c_surface_spatial_relation_seed
                if c_surface_spatial_relation_mode != "not_applicable"
                else 0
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
