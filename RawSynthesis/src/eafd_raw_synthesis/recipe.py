from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Iterable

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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_factors"] = list(self.required_factors)
        data["forbidden_factors"] = list(self.forbidden_factors)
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
        any_c_anchors = self._eligible_primary_assets(
            "C",
            background_sample_id=background_sample_id,
            background_image_sha256=background_image_sha256,
        )
        surface_by_profile: dict[str, set[str]] = {
            "C_WITH_SURFACE": set(),
            "SURFACE_ONLY": set(),
        }
        surface_probabilities = self.retention_config[
            "surface_factor_probabilities"
        ]
        for factor in _SURFACE_FACTORS:
            if float(surface_probabilities[factor]) <= 0.0:
                continue
            if any_c_anchors and self._eligible_primary_assets(
                factor,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
            ):
                surface_by_profile["C_WITH_SURFACE"].add(factor)
            if self._eligible_primary_assets(
                factor,
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                forbid_c_semantic=True,
            ):
                surface_by_profile["SURFACE_ONLY"].add(factor)

        available_profiles: set[str] = set()
        if c_factor_assets:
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
        return RetentionTarget(
            policy_id=policy_id,
            profile=profile,
            surface_factor=surface_factor,
            required_factors=required_factors,
            forbidden_factors=forbidden_factors,
            target_seed=target_seed,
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
        injected_low, injected_high = map(
            int, self.synthesis["injected_asset_count"]
        )
        count = (
            injected_low
            if retention_target.profile == "C_ONLY"
            else injected_high
        )
        if retention_target.profile == "C_WITH_SURFACE":
            count = max(count, 2)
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
            matching_composites = tuple(
                asset
                for asset in self._eligible_primary_assets(
                    "C",
                    kind="composite_patch",
                    background_sample_id=background_sample_id,
                    background_image_sha256=background_image_sha256,
                )
                if surface_factor in asset.semantic_factors
            )
            anchor_candidates = matching_composites or self._eligible_primary_assets(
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
            forbid_c = retention_target.profile == "SURFACE_ONLY"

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
        min_scale, max_scale = map(float, self.synthesis["placement_scale_fraction"])
        min_center, max_center = map(float, self.synthesis["center_fraction"])
        min_rotation, max_rotation = map(float, self.synthesis["rotation_degrees"])
        min_strength, max_strength = map(float, self.synthesis["residual_strength"])
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        surface_center_min = min_center
        surface_center_max = max_center
        surface_scale = max_scale
        if retention_target.surface_factor is not None:
            target_center_min, target_center_max = map(
                float,
                self.retention_config["surface_target_center_fraction"],
            )
            surface_center_min = max(min_center, target_center_min)
            surface_center_max = min(max_center, target_center_max)
            if surface_center_min > surface_center_max:
                raise InputContractError(
                    "surface target center range does not intersect the base range"
                )
            surface_scale = min(
                max(
                    max_scale,
                    float(
                        self.retention_config[
                            "surface_target_min_scale_fraction"
                        ]
                    ),
                ),
                1.0,
            )
        placements_list: list[PlacementRecipe] = []
        for z_order, (asset, target_factor) in enumerate(selected_assets):
            is_surface_target = target_factor in _SURFACE_FACTORS
            center_low = surface_center_min if is_surface_target else min_center
            center_high = surface_center_max if is_surface_target else max_center
            scale_fraction = (
                surface_scale
                if is_surface_target
                else float(composition_rng.uniform(min_scale, max_scale))
            )
            placements_list.append(
                PlacementRecipe(
                    asset_id=asset.asset_id,
                    donor_sample_id=asset.source_sample_id,
                    semantic_factors=asset.semantic_factors,
                    semantic_factor_scores=dict(asset.semantic_factor_scores),
                    center_x_fraction=float(
                        composition_rng.uniform(center_low, center_high)
                    ),
                    center_y_fraction=float(
                        composition_rng.uniform(center_low, center_high)
                    ),
                    roi_size=self._bucket_size(
                        scale_fraction * output_min,
                        round_up=is_surface_target,
                    ),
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
