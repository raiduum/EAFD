from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

from .constants import FACTORS
from .errors import InputContractError
from .records import AssetRecord, RawSampleRecord


def derive_seed(run_seed: int, synthetic_id: str, stage: str, attempt: int = 0) -> int:
    payload = f"{run_seed}|{synthetic_id}|{stage}|{attempt}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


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
    donor_dataset_fingerprint: str | None = None
    donor_bank_id: str | None = None
    source_asset_id: str | None = None
    donor_image_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["semantic_factors"] = list(self.semantic_factors)
        for key in (
            "donor_dataset_fingerprint",
            "donor_bank_id",
            "source_asset_id",
            "donor_image_sha256",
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
    observation_noise_seed: int = 0
    local_luminance_auxiliary_seed: int = 0
    local_luminance_selector_unit: float = 1.0
    local_luminance_magnitude_unit: float = 0.0
    local_luminance_gamma_unit: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["placements"] = [placement.to_dict() for placement in self.placements]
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
        self.observation_config = config["observation"]
        self.assets_by_id = {asset.asset_id: asset for asset in self.assets}
        self.assets_by_factor = {
            factor: tuple(
                asset for asset in self.assets if factor in asset.semantic_factors
            )
            for factor in FACTORS
        }
        self.available_factors = tuple(
            factor for factor in FACTORS if self.assets_by_factor[factor]
        )

    @property
    def total_samples(self) -> int:
        return len(self.samples) * int(self.synthesis["samples_per_background"])

    def _synthetic_id(self, index: int) -> str:
        return f"syn_{self.dataset_prefix}_{index:09d}"

    def _sampling_id(self, index: int) -> str:
        return f"syn_{self.sampling_prefix}_{index:09d}"

    @staticmethod
    def _integer_range(rng: np.random.Generator, value: list[int]) -> int:
        low, high = int(value[0]), int(value[1])
        return int(rng.integers(low, high + 1))

    def _choose_weighted(
        self,
        rng: np.random.Generator,
        candidates: Iterable[AssetRecord],
        *,
        background_sample_id: str,
        background_image_sha256: str,
        used_asset_ids: set[str],
        used_donor_ids: set[tuple[str, str]],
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
            [max(asset.sampling_weight, 1e-6) for asset in pool], dtype=np.float64
        )
        weights /= weights.sum()
        return pool[int(rng.choice(len(pool), p=weights))]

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

    def _select_assets(
        self,
        rng: np.random.Generator,
        mode: str,
        background_sample_id: str,
    ) -> list[AssetRecord]:
        if mode == "no_injection":
            return []
        if mode != "inject":
            raise InputContractError(f"unsupported synthesis mode: {mode}")
        if not self.available_factors:
            raise InputContractError("inject mode requires at least one factor asset")
        count = self._integer_range(rng, self.synthesis["injected_asset_count"])
        selected: list[AssetRecord] = []
        used_assets: set[str] = set()
        used_donors: set[tuple[str, str]] = set()
        background_image_sha256 = self.sample_image_sha256[background_sample_id]
        for _ in range(count):
            eligible_factors = [
                factor
                for factor in self.available_factors
                if any(
                    asset.asset_id not in used_assets
                    and (
                        not bool(self.synthesis["avoid_self_donor"])
                        or not self._is_self_asset(
                            asset,
                            background_sample_id=background_sample_id,
                            background_image_sha256=background_image_sha256,
                        )
                    )
                    for asset in self.assets_by_factor[factor]
                )
            ]
            if not eligible_factors:
                if not selected and bool(self.synthesis["avoid_self_donor"]):
                    raise InputContractError(
                        "no eligible non-self factor asset satisfies this recipe"
                    )
                break
            factor = str(rng.choice(eligible_factors))
            asset = self._choose_weighted(
                rng,
                self.assets_by_factor[factor],
                background_sample_id=background_sample_id,
                background_image_sha256=background_image_sha256,
                used_asset_ids=used_assets,
                used_donor_ids=used_donors,
            )
            selected.append(asset)
            used_assets.add(asset.asset_id)
            used_donors.add(
                (
                    asset.source_dataset_fingerprint
                    or self.background_dataset_fingerprint,
                    asset.source_sample_id,
                )
            )
        return selected

    def _bucket_size(self, desired: float) -> int:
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
        seed = derive_seed(self.run_seed, sampling_id, "recipe", attempt)
        rng = np.random.default_rng(seed)
        per_background = int(self.synthesis["samples_per_background"])
        background = self.samples[synthetic_index // per_background]
        mode = (
            synthesis_mode_override
            if synthesis_mode_override is not None
            else self._synthesis_mode(rng)
        )
        assets = self._select_assets(rng, mode, background.sample_id)
        min_scale, max_scale = map(float, self.synthesis["placement_scale_fraction"])
        min_center, max_center = map(float, self.synthesis["center_fraction"])
        min_rotation, max_rotation = map(float, self.synthesis["rotation_degrees"])
        min_strength, max_strength = map(float, self.synthesis["residual_strength"])
        output_min = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        placements = tuple(
            PlacementRecipe(
                asset_id=asset.asset_id,
                donor_sample_id=asset.source_sample_id,
                semantic_factors=asset.semantic_factors,
                semantic_factor_scores=dict(asset.semantic_factor_scores),
                center_x_fraction=float(rng.uniform(min_center, max_center)),
                center_y_fraction=float(rng.uniform(min_center, max_center)),
                roi_size=self._bucket_size(
                    float(rng.uniform(min_scale, max_scale)) * output_min
                ),
                rotation_degrees=float(rng.uniform(min_rotation, max_rotation)),
                residual_strength=float(rng.uniform(min_strength, max_strength)),
                z_order=z_order,
                donor_dataset_fingerprint=asset.source_dataset_fingerprint,
                donor_bank_id=asset.source_bank_id,
                source_asset_id=asset.source_asset_id,
                donor_image_sha256=asset.source_image_sha256,
            )
            for z_order, asset in enumerate(assets)
        )
        observation = {
            "brightness": float(rng.uniform(*self.observation_config["brightness"])),
            "contrast": float(rng.uniform(*self.observation_config["contrast"])),
            "gamma": float(rng.uniform(*self.observation_config["gamma"])),
            "white_balance_r": float(rng.uniform(*self.observation_config["white_balance"])),
            "white_balance_g": float(rng.uniform(*self.observation_config["white_balance"])),
            "white_balance_b": float(rng.uniform(*self.observation_config["white_balance"])),
            "noise_std": float(rng.uniform(*self.observation_config["gaussian_noise_std"])),
            "apply_blur": bool(
                rng.random() < float(self.observation_config["blur_probability"])
            ),
        }
        auxiliary_seed = derive_seed(
            self.run_seed,
            sampling_id,
            "local_luminance_auxiliary",
            attempt,
        )
        observation_noise_seed = derive_seed(
            self.run_seed,
            sampling_id,
            "observation_noise",
            attempt,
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
            recipe_seed=seed,
            attempt=attempt,
            placements=placements,
            observation=observation,
            observation_noise_seed=observation_noise_seed,
            local_luminance_auxiliary_seed=auxiliary_seed,
            local_luminance_selector_unit=selector_unit,
            local_luminance_magnitude_unit=magnitude_unit,
            local_luminance_gamma_unit=gamma_unit,
        )
