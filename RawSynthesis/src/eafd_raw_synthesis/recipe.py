from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

from .constants import NONCRACK_FACTORS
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
    center_x_fraction: float
    center_y_fraction: float
    roi_size: int
    rotation_degrees: float
    residual_strength: float
    z_order: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["semantic_factors"] = list(self.semantic_factors)
        return data


@dataclass(frozen=True)
class SampleRecipe:
    synthetic_id: str
    synthetic_index: int
    background_sample_id: str
    requested_evidence_level: str
    recipe_seed: int
    attempt: int
    placements: tuple[PlacementRecipe, ...]
    observation: dict[str, float | bool]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["placements"] = [placement.to_dict() for placement in self.placements]
        return data


class RecipeSampler:
    """Pure CPU recipe selection keyed only by stable synthetic IDs."""

    def __init__(
        self,
        samples: Iterable[RawSampleRecord],
        assets: Iterable[AssetRecord],
        *,
        dataset_fingerprint: str,
        config: dict[str, Any],
    ) -> None:
        self.samples = tuple(sorted(samples, key=lambda item: item.sample_id))
        self.assets = tuple(sorted(assets, key=lambda item: item.asset_id))
        if not self.samples:
            raise InputContractError("no raw samples are available")
        self.dataset_prefix = dataset_fingerprint[:12]
        self.config = config
        self.run_seed = int(config["seed"])
        self.synthesis = config["synthesis"]
        self.observation_config = config["observation"]
        self.assets_by_id = {asset.asset_id: asset for asset in self.assets}
        self.assets_by_factor = {
            factor: tuple(asset for asset in self.assets if factor in asset.semantic_factors)
            for factor in ("connected_microcracks", *NONCRACK_FACTORS)
        }
        self.noncrack_only_assets = tuple(
            asset
            for asset in self.assets
            if "connected_microcracks" not in asset.semantic_factors
            and any(factor in asset.semantic_factors for factor in NONCRACK_FACTORS)
        )

    @property
    def total_samples(self) -> int:
        return len(self.samples) * int(self.synthesis["samples_per_background"])

    def _synthetic_id(self, index: int) -> str:
        return f"syn_{self.dataset_prefix}_{index:09d}"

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
        used_asset_ids: set[str],
        used_donor_ids: set[str],
    ) -> AssetRecord:
        pool = [asset for asset in candidates if asset.asset_id not in used_asset_ids]
        if bool(self.synthesis["avoid_self_donor"]):
            preferred = [
                asset
                for asset in pool
                if asset.source_sample_id != background_sample_id
                and asset.source_sample_id not in used_donor_ids
            ]
            if preferred:
                pool = preferred
        if not pool:
            raise InputContractError("no eligible factor asset satisfies this recipe")
        weights = np.asarray(
            [max(asset.confidence_weight, 1e-6) for asset in pool], dtype=np.float64
        )
        weights /= weights.sum()
        return pool[int(rng.choice(len(pool), p=weights))]

    def _requested_level(self, rng: np.random.Generator) -> str:
        probabilities = self.synthesis["recipe_probabilities"]
        labels = ("definite", "possible", "observation_only")
        weights = np.asarray([float(probabilities[label]) for label in labels])
        return str(rng.choice(labels, p=weights))

    def _select_assets(
        self,
        rng: np.random.Generator,
        requested_level: str,
        background_sample_id: str,
    ) -> list[AssetRecord]:
        maximum = int(self.synthesis["max_injected_assets"])
        if requested_level == "observation_only":
            return []
        selected: list[AssetRecord] = []
        used_assets: set[str] = set()
        used_donors: set[str] = set()

        def add(candidates: Iterable[AssetRecord]) -> None:
            if len(selected) >= maximum:
                return
            asset = self._choose_weighted(
                rng,
                candidates,
                background_sample_id=background_sample_id,
                used_asset_ids=used_assets,
                used_donor_ids=used_donors,
            )
            selected.append(asset)
            used_assets.add(asset.asset_id)
            used_donors.add(asset.source_sample_id)

        if requested_level == "definite":
            crack_assets = self.assets_by_factor["connected_microcracks"]
            if not crack_assets:
                raise InputContractError(
                    "definite synthesis requires at least one connected-microcrack asset"
                )
            crack_count = min(
                maximum,
                self._integer_range(rng, self.synthesis["definite_crack_count"]),
            )
            for _ in range(crack_count):
                add(crack_assets)
            companion_count = min(
                maximum - len(selected),
                self._integer_range(
                    rng, self.synthesis["definite_companion_count"]
                ),
            )
            for _ in range(companion_count):
                add(self.noncrack_only_assets)
        elif requested_level == "possible":
            if not self.noncrack_only_assets:
                raise InputContractError(
                    "possible synthesis requires a non-crack factor asset"
                )
            count = min(
                maximum,
                self._integer_range(rng, self.synthesis["possible_factor_count"]),
            )
            for _ in range(count):
                add(self.noncrack_only_assets)
        else:
            raise InputContractError(f"unsupported requested level: {requested_level}")
        return selected

    def _bucket_size(self, desired: float) -> int:
        output_limit = min(
            int(self.synthesis["output_height"]),
            int(self.synthesis["output_width"]),
        )
        buckets = [
            int(value) for value in self.synthesis["roi_buckets"] if int(value) <= output_limit
        ]
        if not buckets:
            return output_limit
        return min(buckets, key=lambda value: abs(value - desired))

    def sample(
        self,
        synthetic_index: int,
        *,
        attempt: int = 0,
        requested_level_override: str | None = None,
    ) -> SampleRecipe:
        if not 0 <= synthetic_index < self.total_samples:
            raise IndexError("synthetic index is outside the configured run")
        synthetic_id = self._synthetic_id(synthetic_index)
        seed = derive_seed(self.run_seed, synthetic_id, "recipe", attempt)
        rng = np.random.default_rng(seed)
        per_background = int(self.synthesis["samples_per_background"])
        background = self.samples[synthetic_index // per_background]
        requested = (
            requested_level_override
            if requested_level_override is not None
            else self._requested_level(rng)
        )
        if requested not in {"definite", "possible", "observation_only"}:
            raise InputContractError(f"invalid requested-level override: {requested}")
        assets = self._select_assets(rng, requested, background.sample_id)
        min_scale, max_scale = map(
            float, self.synthesis["placement_scale_fraction"]
        )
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
                center_x_fraction=float(rng.uniform(min_center, max_center)),
                center_y_fraction=float(rng.uniform(min_center, max_center)),
                roi_size=self._bucket_size(
                    float(rng.uniform(min_scale, max_scale)) * output_min
                ),
                rotation_degrees=float(rng.uniform(min_rotation, max_rotation)),
                residual_strength=float(rng.uniform(min_strength, max_strength)),
                z_order=z_order,
            )
            for z_order, asset in enumerate(assets)
        )
        observation = {
            "brightness": float(rng.uniform(*self.observation_config["brightness"])),
            "contrast": float(rng.uniform(*self.observation_config["contrast"])),
            "gamma": float(rng.uniform(*self.observation_config["gamma"])),
            "white_balance_r": float(
                rng.uniform(*self.observation_config["white_balance"])
            ),
            "white_balance_g": float(
                rng.uniform(*self.observation_config["white_balance"])
            ),
            "white_balance_b": float(
                rng.uniform(*self.observation_config["white_balance"])
            ),
            "noise_std": float(
                rng.uniform(*self.observation_config["gaussian_noise_std"])
            ),
            "apply_blur": bool(
                rng.random() < float(self.observation_config["blur_probability"])
            ),
        }
        return SampleRecipe(
            synthetic_id=synthetic_id,
            synthetic_index=synthetic_index,
            background_sample_id=background.sample_id,
            requested_evidence_level=requested,
            recipe_seed=seed,
            attempt=attempt,
            placements=placements,
            observation=observation,
        )
