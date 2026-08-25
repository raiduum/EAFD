from __future__ import annotations

import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .errors import BackendUnavailableError
from .recipe import SampleRecipe, derive_seed
from .records import AssetRecord


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailableError(
            "PyTorch is required for synthesis; install the matching CUDA build"
        ) from exc
    return torch


def resolve_device(config: dict[str, Any]) -> Any:
    torch = _torch()
    requested = str(config["synthesis"]["device"])
    if requested.startswith("cuda") and not torch.cuda.is_available():
        if bool(config["synthesis"]["require_cuda"]):
            raise BackendUnavailableError(
                "CUDA was required but torch.cuda.is_available() is false"
            )
        requested = "cpu"
    return torch.device(requested)


def _srgb_to_linear_torch(value: Any) -> Any:
    torch = _torch()
    return torch.where(
        value <= 0.04045,
        value / 12.92,
        torch.pow((value + 0.055) / 1.055, 2.4),
    )


def _linear_to_srgb_torch(value: Any) -> Any:
    torch = _torch()
    value = value.clamp(0.0, 1.0)
    return torch.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * torch.pow(value, 1.0 / 2.4) - 0.055,
    )


class AssetTensorStore:
    def __init__(
        self,
        asset_root: str | Path,
        assets: Iterable[AssetRecord],
        *,
        cache_items: int,
    ) -> None:
        self.root = Path(asset_root)
        self.assets = {asset.asset_id: asset for asset in assets}
        self.cache_items = max(1, int(cache_items))
        self.cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = (
            OrderedDict()
        )

    def _load(self, asset_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        record = self.assets[asset_id]
        with np.load(self.root / record.path, allow_pickle=False) as payload:
            residual = np.asarray(payload["residual_linear"], dtype=np.float32)
            alpha = np.asarray(payload["soft_alpha"], dtype=np.float32)
            semantic = np.asarray(payload["semantic_masks"], dtype=np.uint8)
        return (
            np.ascontiguousarray(residual.transpose(2, 0, 1)),
            np.ascontiguousarray(alpha[None]),
            np.ascontiguousarray(semantic),
        )

    def get(self, asset_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if asset_id in self.cache:
            value = self.cache.pop(asset_id)
            self.cache[asset_id] = value
            return value
        value = self._load(asset_id)
        self.cache[asset_id] = value
        while len(self.cache) > self.cache_items:
            self.cache.popitem(last=False)
        return value

    def batch(self, asset_ids: list[str], device: Any) -> tuple[Any, Any, Any]:
        torch = _torch()
        values = [self.get(asset_id) for asset_id in asset_ids]
        residual = torch.from_numpy(np.stack([value[0] for value in values]))
        alpha = torch.from_numpy(np.stack([value[1] for value in values]))
        semantic = torch.from_numpy(np.stack([value[2] for value in values]))
        if device.type == "cuda":
            residual = residual.pin_memory()
            alpha = alpha.pin_memory()
            semantic = semantic.pin_memory()
        return (
            residual.to(device=device, non_blocking=True),
            alpha.to(device=device, non_blocking=True),
            semantic.to(device=device, non_blocking=True),
        )


@dataclass
class CompositeBatch:
    recipes: tuple[SampleRecipe, ...]
    rgb: Any
    raw_factor_visible: Any
    injected_factor_visible: Any
    combined_factor_masks: Any
    raw_total_visible: Any
    final_total_mask: Any
    surface_mask: Any
    occlusion_mask: Any
    verified_clean: Any

    def cpu_numpy(self) -> dict[str, Any]:
        return {
            "rgb": self.rgb.detach().cpu().permute(0, 2, 3, 1).numpy(),
            "raw_factor_visible": self.raw_factor_visible.detach().cpu().numpy(),
            "injected_factor_visible": self.injected_factor_visible.detach().cpu().numpy(),
            "combined_factor_masks": self.combined_factor_masks.detach().cpu().numpy(),
            "raw_total_visible": self.raw_total_visible.detach().cpu().numpy(),
            "final_total_mask": self.final_total_mask.detach().cpu().numpy(),
            "surface_mask": self.surface_mask.detach().cpu().numpy(),
            "occlusion_mask": self.occlusion_mask.detach().cpu().numpy(),
            "verified_clean": self.verified_clean.detach().cpu().numpy(),
        }


class BatchCompositor:
    """ROI-bucketed, device-agnostic Torch compositor with no hidden RNG."""

    def __init__(
        self,
        asset_store: AssetTensorStore,
        *,
        config: dict[str, Any],
        device: Any | None = None,
    ) -> None:
        self.torch = _torch()
        self.functional = __import__("torch.nn.functional", fromlist=["functional"])
        self.asset_store = asset_store
        self.config = config
        self.device = resolve_device(config) if device is None else device

    def _rotate_bucket(
        self,
        asset_ids: list[str],
        angles_degrees: list[float],
        roi_size: int,
    ) -> tuple[Any, Any, Any]:
        torch = self.torch
        F = self.functional
        residual, alpha, semantic = self.asset_store.batch(asset_ids, self.device)
        residual = F.interpolate(
            residual, size=(roi_size, roi_size), mode="bilinear", align_corners=False
        )
        alpha = F.interpolate(
            alpha, size=(roi_size, roi_size), mode="bilinear", align_corners=False
        )
        semantic = F.interpolate(
            semantic.float(), size=(roi_size, roi_size), mode="nearest"
        )
        radians = torch.tensor(
            [math.radians(value) for value in angles_degrees],
            dtype=torch.float32,
            device=self.device,
        )
        cosine, sine = torch.cos(radians), torch.sin(radians)
        theta = torch.zeros((len(asset_ids), 2, 3), device=self.device)
        theta[:, 0, 0] = cosine
        theta[:, 0, 1] = -sine
        theta[:, 1, 0] = sine
        theta[:, 1, 1] = cosine
        grid = F.affine_grid(
            theta,
            size=(len(asset_ids), 1, roi_size, roi_size),
            align_corners=False,
        )
        return (
            F.grid_sample(
                residual,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ),
            F.grid_sample(
                alpha,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).clamp(0.0, 1.0),
            F.grid_sample(
                semantic,
                grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            )
            > 0.5,
        )

    def _apply_observation(self, rgb_linear: Any, recipes: tuple[SampleRecipe, ...]) -> Any:
        torch = self.torch
        F = self.functional
        rgb = _linear_to_srgb_torch(rgb_linear)
        brightness = torch.tensor(
            [recipe.observation["brightness"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        contrast = torch.tensor(
            [recipe.observation["contrast"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        gamma = torch.tensor(
            [recipe.observation["gamma"] for recipe in recipes],
            device=self.device,
            dtype=torch.float32,
        )[:, None, None, None]
        white_balance = torch.tensor(
            [
                [
                    recipe.observation["white_balance_r"],
                    recipe.observation["white_balance_g"],
                    recipe.observation["white_balance_b"],
                ]
                for recipe in recipes
            ],
            device=self.device,
            dtype=torch.float32,
        )[:, :, None, None]
        mean = rgb.mean(dim=(2, 3), keepdim=True)
        rgb = ((rgb - mean) * contrast + mean) * brightness * white_balance
        rgb = rgb.clamp(0.0, 1.0).pow(gamma)
        blurred = F.avg_pool2d(rgb, kernel_size=3, stride=1, padding=1)
        blur_selector = torch.tensor(
            [bool(recipe.observation["apply_blur"]) for recipe in recipes],
            device=self.device,
            dtype=torch.bool,
        )[:, None, None, None]
        rgb = torch.where(blur_selector, blurred, rgb)
        for index, recipe in enumerate(recipes):
            noise_std = float(recipe.observation["noise_std"])
            if noise_std <= 0:
                continue
            generator = torch.Generator(device=self.device)
            generator.manual_seed(
                derive_seed(
                    int(self.config["seed"]), recipe.synthetic_id, "observation_noise"
                )
                % (2**63 - 1)
            )
            noise = torch.randn(
                rgb[index].shape,
                generator=generator,
                device=self.device,
                dtype=rgb.dtype,
            )
            rgb[index] = (rgb[index] + noise * noise_std).clamp(0.0, 1.0)
        return rgb.clamp(0.0, 1.0)

    def compose(
        self,
        backgrounds: dict[str, Any],
        recipes: Iterable[SampleRecipe],
    ) -> CompositeBatch:
        torch = self.torch
        recipes_tuple = tuple(recipes)
        if len(recipes_tuple) != len(backgrounds["sample_ids"]):
            raise ValueError("recipe and background batch sizes differ")
        with torch.inference_mode():
            rgb = torch.from_numpy(backgrounds["rgb"]).to(
                device=self.device, dtype=torch.float32
            )
            rgb = rgb.permute(0, 3, 1, 2).contiguous() / 255.0
            rgb_linear = _srgb_to_linear_torch(rgb)
            raw_factor = torch.from_numpy(backgrounds["factor_masks"]).to(
                device=self.device, dtype=torch.bool
            )
            raw_total = torch.from_numpy(backgrounds["overall_mask"]).to(
                device=self.device, dtype=torch.bool
            )
            surface = torch.from_numpy(backgrounds["surface_mask"]).to(
                device=self.device, dtype=torch.bool
            )
            verified_clean = torch.from_numpy(backgrounds["verified_clean"]).to(
                device=self.device, dtype=torch.bool
            )
            raw_factor &= surface[:, None]
            raw_total &= surface
            injected = torch.zeros_like(raw_factor)
            occlusion = torch.zeros_like(raw_total)
            height, width = rgb_linear.shape[-2:]
            maximum_slots = max(
                (len(recipe.placements) for recipe in recipes_tuple), default=0
            )
            threshold = float(
                self.config["synthesis"]["occlusion_alpha_threshold"]
            )
            for slot in range(maximum_slots):
                grouped: dict[int, list[tuple[int, Any]]] = defaultdict(list)
                for batch_index, recipe in enumerate(recipes_tuple):
                    if slot < len(recipe.placements):
                        placement = recipe.placements[slot]
                        grouped[int(placement.roi_size)].append((batch_index, placement))
                for roi_size, entries in grouped.items():
                    residual, alpha, semantic = self._rotate_bucket(
                        [entry[1].asset_id for entry in entries],
                        [entry[1].rotation_degrees for entry in entries],
                        roi_size,
                    )
                    for local_index, (batch_index, placement) in enumerate(entries):
                        center_x = int(round(placement.center_x_fraction * (width - 1)))
                        center_y = int(round(placement.center_y_fraction * (height - 1)))
                        x0 = center_x - roi_size // 2
                        y0 = center_y - roi_size // 2
                        x1, y1 = x0 + roi_size, y0 + roi_size
                        source_x0, source_y0 = max(0, -x0), max(0, -y0)
                        source_x1 = roi_size - max(0, x1 - width)
                        source_y1 = roi_size - max(0, y1 - height)
                        target_x0, target_y0 = max(0, x0), max(0, y0)
                        target_x1, target_y1 = min(width, x1), min(height, y1)
                        if target_x0 >= target_x1 or target_y0 >= target_y1:
                            continue
                        target_surface = surface[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ]
                        local_alpha = alpha[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ] * target_surface[None]
                        local_semantic = semantic[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ] & target_surface[None]
                        opaque = (
                            local_alpha[0] >= threshold
                        ) & local_semantic.any(dim=0)
                        raw_factor[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] &= ~opaque[None]
                        injected[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] &= ~opaque[None]
                        raw_total[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ] &= ~opaque
                        occlusion[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ] |= opaque
                        current = rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ]
                        local_residual = residual[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ]
                        rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] = (
                            current
                            + local_residual
                            * local_alpha
                            * float(placement.residual_strength)
                        ).clamp(0.0, 1.0)
                        injected[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] |= local_semantic

            combined = raw_factor | injected
            injected_total = injected.any(dim=1)
            final_total = raw_total | injected_total | combined.any(dim=1)
            output_rgb = self._apply_observation(rgb_linear, recipes_tuple)
            return CompositeBatch(
                recipes=recipes_tuple,
                rgb=output_rgb,
                raw_factor_visible=raw_factor,
                injected_factor_visible=injected,
                combined_factor_masks=combined,
                raw_total_visible=raw_total,
                final_total_mask=final_total,
                surface_mask=surface,
                occlusion_mask=occlusion,
                verified_clean=verified_clean,
            )
