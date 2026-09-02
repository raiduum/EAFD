from __future__ import annotations

import hashlib
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import FACTORS
from .evidence import evaluate_connected_microcrack
from .errors import BackendUnavailableError, InputContractError
from .recipe import SampleRecipe, derive_seed
from .records import AssetRecord
from .utils import sha256_file, stable_digest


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


def _gated_c_contributor_score(
    visible_mask: np.ndarray,
    source_score: float,
    *,
    policy: dict[str, Any],
    reference_shape: tuple[int, int],
) -> float:
    geometry = evaluate_connected_microcrack(
        visible_mask,
        policy,
        reference_shape=reference_shape,
    )
    return float(source_score) if geometry["passed"] else 0.0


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


_CIE_EPSILON = 216.0 / 24389.0
_CIE_KAPPA = 24389.0 / 27.0
RETAINED_EAFD_APPEARANCE_CLIP_POLICY_ID = (
    "clip_injected_appearance_outside_retained_eafd_v1"
)


def _linear_luminance_to_lstar_torch(value: Any) -> Any:
    """Convert normalized linear luminance Y to CIE L* with Yn=1."""

    torch = _torch()
    luminance = value.clamp(0.0, 1.0)
    return torch.where(
        luminance <= _CIE_EPSILON,
        luminance * _CIE_KAPPA,
        116.0 * torch.pow(luminance, 1.0 / 3.0) - 16.0,
    )


def _lstar_to_linear_luminance_torch(value: Any) -> Any:
    """Convert CIE L* with Yn=1 to normalized linear luminance Y."""

    torch = _torch()
    lstar = value.clamp(0.0, 100.0)
    return torch.where(
        lstar <= 8.0,
        lstar / _CIE_KAPPA,
        torch.pow((lstar + 16.0) / 116.0, 3.0),
    ).clamp(0.0, 1.0)


class AssetTensorStore:
    def __init__(
        self,
        asset_root: str | Path,
        assets: Iterable[AssetRecord],
        *,
        cache_items: int,
        asset_roots_by_id: dict[str, str | Path] | None = None,
    ) -> None:
        self.root = Path(asset_root).resolve()
        records = tuple(assets)
        self.assets = {asset.asset_id: asset for asset in records}
        if len(self.assets) != len(records):
            raise InputContractError("DUPLICATE_ASSET_ID")
        supplied_roots = asset_roots_by_id or {}
        unknown_roots = set(supplied_roots).difference(self.assets)
        if unknown_roots:
            raise InputContractError("ASSET_ROOT_WITHOUT_RECORD")
        self.roots = {
            record.asset_id: Path(
                supplied_roots.get(record.asset_id, self.root)
            ).resolve()
            for record in records
        }
        for record in records:
            record_root = self.roots[record.asset_id]
            resolved = (record_root / record.path).resolve()
            if Path(record.path).is_absolute() or not resolved.is_relative_to(
                record_root
            ):
                raise InputContractError(f"UNSAFE_ASSET_PATH: {record.path}")
            asset_sha256 = str(record.sha256 or "")
            if (
                len(asset_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in asset_sha256
                )
            ):
                raise InputContractError(f"INVALID_ASSET_SHA256: {record.asset_id}")
            if record.source_image_sha256 is not None and (
                len(record.source_image_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in record.source_image_sha256
                )
            ):
                raise InputContractError(
                    f"INVALID_ASSET_SOURCE_IMAGE_SHA256: {record.asset_id}"
                )
            if (
                record.primary_factor not in FACTORS
                or record.primary_factor not in record.semantic_factors
                or not set(record.semantic_factors).issubset(FACTORS)
            ):
                raise InputContractError(
                    f"INVALID_ASSET_FACTOR_CONTRACT: {record.asset_id}"
                )
        self.cache_items = max(1, int(cache_items))
        self.cache: OrderedDict[
            str,
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = OrderedDict()

    def _load(
        self, asset_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        record = self.assets[asset_id]
        asset_path = self.roots[asset_id] / record.path
        if not asset_path.is_file():
            raise InputContractError(f"ASSET_FILE_MISSING: {record.path}")
        if sha256_file(asset_path) != record.sha256:
            raise InputContractError(f"ASSET_HASH_MISMATCH: {record.path}")
        with np.load(asset_path, allow_pickle=False) as payload:
            required = {
                "relative_log_luminance",
                "relative_log_chroma",
                "soft_alpha",
                "semantic_masks",
            }
            missing = required.difference(payload.files)
            if missing:
                raise InputContractError(
                    "factor asset bank predates relative color harmonization; "
                    "rebuild it with build-assets (missing: "
                    + ", ".join(sorted(missing))
                    + ")"
                )
            luminance = np.asarray(
                payload["relative_log_luminance"], dtype=np.float32
            )
            chroma = np.asarray(payload["relative_log_chroma"], dtype=np.float32)
            alpha = np.asarray(payload["soft_alpha"], dtype=np.float32)
            semantic_raw = np.asarray(payload["semantic_masks"])
            semantic = np.asarray(semantic_raw, dtype=np.uint8)
        size = int(record.normalized_size)
        expected_shapes = {
            "relative_log_luminance": ((size, size), luminance.shape),
            "relative_log_chroma": ((size, size, 3), chroma.shape),
            "soft_alpha": ((size, size), alpha.shape),
            "semantic_masks": ((len(FACTORS), size, size), semantic.shape),
        }
        for name, (expected, actual) in expected_shapes.items():
            if actual != expected:
                raise InputContractError(
                    f"ASSET_SHAPE_MISMATCH: {record.path}/{name}: "
                    f"{actual} != {expected}"
                )
        if not (
            np.isfinite(luminance).all()
            and np.isfinite(chroma).all()
            and np.isfinite(alpha).all()
        ):
            raise InputContractError(f"ASSET_NONFINITE_VALUES: {record.path}")
        if not np.all((semantic_raw == 0) | (semantic_raw == 1)):
            raise InputContractError(f"ASSET_NONBINARY_SEMANTIC_MASK: {record.path}")
        normalized_counts = {
            factor: int(np.count_nonzero(semantic[index]))
            for index, factor in enumerate(FACTORS)
            if semantic[index].any()
        }
        if normalized_counts != record.normalized_semantic_pixel_counts:
            raise InputContractError(
                f"ASSET_NORMALIZED_SEMANTIC_COUNT_MISMATCH: {record.path}"
            )
        union = np.any(semantic > 0, axis=0)
        if int(np.count_nonzero(union)) != int(
            record.normalized_semantic_union_pixel_count
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_UNION_COUNT_MISMATCH: {record.path}"
            )
        if np.any(np.asarray(alpha[~union], dtype=np.float32) != 0.0):
            raise InputContractError(
                f"ASSET_ALPHA_OUTSIDE_SEMANTIC_UNION: {record.path}"
            )
        primary = semantic[FACTORS.index(record.primary_factor)] > 0
        frame_run = max(
            self._longest_true_run(primary[0]) / max(size, 1),
            self._longest_true_run(primary[-1]) / max(size, 1),
            self._longest_true_run(primary[:, 0]) / max(size, 1),
            self._longest_true_run(primary[:, -1]) / max(size, 1),
        )
        if not math.isclose(
            float(record.primary_normalized_frame_maximum_run_fraction),
            float(frame_run),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise InputContractError(
                f"ASSET_NORMALIZED_FRAME_RUN_MISMATCH: {record.path}"
            )
        geometry_sha256 = stable_digest(
            {
                "policy_id": record.transfer_geometry_policy_id,
                "crop_xyxy": list(record.transfer_crop_xyxy),
                "zoom_factor": record.transfer_zoom_factor,
                "normalized_semantic_geometry_sha256": hashlib.sha256(
                    np.ascontiguousarray(semantic, dtype=np.uint8).tobytes()
                ).hexdigest(),
            }
        )
        if geometry_sha256 != record.transfer_geometry_sha256:
            raise InputContractError(
                f"ASSET_TRANSFER_GEOMETRY_HASH_MISMATCH: {record.path}"
            )
        return (
            np.ascontiguousarray(luminance[None]),
            np.ascontiguousarray(chroma.transpose(2, 0, 1)),
            np.ascontiguousarray(alpha[None]),
            np.ascontiguousarray(semantic),
        )

    @staticmethod
    def _longest_true_run(values: np.ndarray) -> int:
        line = np.asarray(values, dtype=bool).reshape(-1)
        if not line.any():
            return 0
        padded = np.pad(line.astype(np.int8), (1, 1))
        transitions = np.diff(padded)
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        return int(np.max(stops - starts, initial=0))

    def get(
        self, asset_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if asset_id in self.cache:
            value = self.cache.pop(asset_id)
            self.cache[asset_id] = value
            return value
        value = self._load(asset_id)
        self.cache[asset_id] = value
        while len(self.cache) > self.cache_items:
            self.cache.popitem(last=False)
        return value

    def batch(self, asset_ids: list[str], device: Any) -> tuple[Any, Any, Any, Any]:
        torch = _torch()
        values = [self.get(asset_id) for asset_id in asset_ids]
        luminance = torch.from_numpy(np.stack([value[0] for value in values]))
        chroma = torch.from_numpy(np.stack([value[1] for value in values]))
        alpha = torch.from_numpy(np.stack([value[2] for value in values]))
        semantic = torch.from_numpy(np.stack([value[3] for value in values]))
        if device.type == "cuda":
            luminance = luminance.pin_memory()
            chroma = chroma.pin_memory()
            alpha = alpha.pin_memory()
            semantic = semantic.pin_memory()
        return (
            luminance.to(device=device, non_blocking=True),
            chroma.to(device=device, non_blocking=True),
            alpha.to(device=device, non_blocking=True),
            semantic.to(device=device, non_blocking=True),
        )


@dataclass
class CompositeBatch:
    recipes: tuple[SampleRecipe, ...]
    rgb_linear: Any
    background_linear: Any
    raw_factor_visible: Any
    injected_factor_visible: Any
    injected_factor_strength: Any
    combined_factor_masks: Any
    raw_total_visible: Any
    candidate_total_mask: Any
    surface_mask: Any
    occlusion_mask: Any
    verified_clean: Any
    source_factor_scores: Any
    visible_source_factor_scores: Any

    def cpu_numpy(self) -> dict[str, Any]:
        return {
            "raw_factor_visible": self.raw_factor_visible.detach().cpu().numpy(),
            "injected_factor_visible": (
                self.injected_factor_visible.detach().cpu().numpy()
            ),
            "combined_factor_masks": self.combined_factor_masks.detach().cpu().numpy(),
            "raw_total_visible": self.raw_total_visible.detach().cpu().numpy(),
            "candidate_total_mask": self.candidate_total_mask.detach().cpu().numpy(),
            "surface_mask": self.surface_mask.detach().cpu().numpy(),
            "occlusion_mask": self.occlusion_mask.detach().cpu().numpy(),
            "verified_clean": self.verified_clean.detach().cpu().numpy(),
            "source_factor_scores": self.source_factor_scores.detach().cpu().numpy(),
            "visible_source_factor_scores": self.visible_source_factor_scores.detach().cpu().numpy(),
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
        self._background_c_score_cache: dict[str, float] = {}

    def _rotate_bucket(
        self,
        asset_ids: list[str],
        angles_degrees: list[float],
        roi_size: int,
    ) -> tuple[Any, Any, Any, Any]:
        torch = self.torch
        F = self.functional
        luminance, chroma, alpha, semantic = self.asset_store.batch(
            asset_ids, self.device
        )
        luminance = F.interpolate(
            luminance,
            size=(roi_size, roi_size),
            mode="bilinear",
            align_corners=False,
        )
        chroma = F.interpolate(
            chroma, size=(roi_size, roi_size), mode="bilinear", align_corners=False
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
                luminance,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ),
            F.grid_sample(
                chroma,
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

    def _apply_relative_appearance(
        self,
        target_linear: Any,
        log_luminance_ratio: Any,
        log_chroma_ratio: Any,
        effect_strength: Any,
    ) -> Any:
        """Anchor donor damage changes to the target's own luminance and color."""

        torch = self.torch
        policy = self.config["harmonization"]
        epsilon = float(policy["epsilon"])
        luminance_low, luminance_high = map(
            float, policy["luminance_log_ratio_clip"]
        )
        chroma_low, chroma_high = map(
            float, policy["chroma_log_ratio_clip"]
        )
        chroma_strength = float(policy["chroma_strength"])
        weights = target_linear.new_tensor([0.2126, 0.7152, 0.0722])[
            :, None, None
        ]
        target_luminance = (target_linear * weights).sum(
            dim=0, keepdim=True
        )
        target_log_chroma = torch.log(
            (target_linear + epsilon) / (target_luminance + epsilon)
        )
        luminance_effect = log_luminance_ratio.clamp(
            luminance_low, luminance_high
        ) * effect_strength
        chroma_effect = log_chroma_ratio.clamp(
            chroma_low, chroma_high
        ) * (effect_strength * chroma_strength)
        output_luminance = (
            target_luminance * torch.exp(luminance_effect)
        ).clamp(0.0, 1.0)
        normalized_chroma = torch.exp(target_log_chroma + chroma_effect)
        chroma_luminance = (normalized_chroma * weights).sum(
            dim=0, keepdim=True
        ).clamp_min(epsilon)
        normalized_chroma = normalized_chroma / chroma_luminance

        # Preserve luminance while reducing only excess chroma into RGB gamut.
        chroma_delta = normalized_chroma - 1.0
        available = (1.0 - output_luminance) / output_luminance.clamp_min(
            epsilon
        )
        limits = torch.where(
            chroma_delta > 0.0,
            available / chroma_delta.clamp_min(epsilon),
            torch.ones_like(chroma_delta),
        )
        gamut_scale = limits.amin(dim=0, keepdim=True).clamp(0.0, 1.0)
        candidate = output_luminance * (
            1.0 + gamut_scale * chroma_delta
        )
        active = (effect_strength > 0.0) & (
            (log_luminance_ratio.abs() > 0.0)
            | (log_chroma_ratio.abs().amax(dim=0, keepdim=True) > 0.0)
        )
        return torch.where(active, candidate.clamp(0.0, 1.0), target_linear)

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
            noise_seed = int(recipe.observation_noise_seed)
            if noise_seed == 0:
                # Backward-compatible fallback for hand-authored recipes. The
                # recipe seed is composition-sampling stable, unlike the full
                # output identity, so appearance-only policy toggles cannot
                # change the realized observation noise.
                noise_seed = derive_seed(
                    int(self.config["seed"]),
                    str(recipe.recipe_seed),
                    "observation_noise",
                    int(recipe.attempt),
                )
            generator.manual_seed(
                noise_seed % (2**63 - 1)
            )
            noise = torch.randn(
                rgb[index].shape,
                generator=generator,
                device=self.device,
                dtype=rgb.dtype,
            )
            rgb[index] = (rgb[index] + noise * noise_std).clamp(0.0, 1.0)
        return rgb.clamp(0.0, 1.0)

    def _apply_local_luminance_auxiliary(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Apply one bounded L* auxiliary pass on final retained injected damage.

        The scoring results are read-only eligibility inputs. This operation
        never feeds back into masks or scores, and it runs exactly once after
        all donor appearances have been accumulated.
        """

        torch = self.torch
        recipes = composite.recipes
        if len(scoring_results) != len(recipes):
            raise ValueError("scoring and composite batch sizes differ")
        policy = self.config["harmonization"]["local_luminance_auxiliary"]
        output = composite.rgb_linear.clone()
        weights = output.new_tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        enabled = bool(policy["enabled"])
        headroom_limit = float(
            policy["total_darkening_headroom_delta_lstar"]
        )
        gamma_low, gamma_high = map(float, policy["local_severity_gamma"])
        metadata: list[dict[str, Any]] = []

        for index, (recipe, scoring) in enumerate(
            zip(recipes, scoring_results, strict=True)
        ):
            level = scoring["eafd_level"]
            probability = (
                float(policy["reinforce_probability_by_level"][level])
                if level in {"L", "M", "H"}
                else 0.0
            )
            magnitude_unit = float(recipe.local_luminance_magnitude_unit)
            gamma_unit = float(recipe.local_luminance_gamma_unit)
            severity_gamma = gamma_low + gamma_unit * (gamma_high - gamma_low)
            retained = torch.from_numpy(
                np.asarray(scoring["retained_factor_masks"], dtype=bool)
            ).to(device=self.device, dtype=torch.bool)
            retained_eafd = torch.from_numpy(
                np.asarray(scoring["eafd_mask"], dtype=bool)
            ).to(device=self.device, dtype=torch.bool)
            retained = retained & retained_eafd[None]
            retained_strength = (
                composite.injected_factor_strength[index] * retained
            )
            factor_scores = output.new_tensor(
                [float(scoring["factor_scores"][factor]) for factor in FACTORS]
            )[:, None, None]
            factor_evidence = (retained_strength * factor_scores).clamp(0.0, 1.0)
            # D is a required subset of F, not an independent overlap signal.
            # Merge those two planes before combining explicit factor evidence
            # so every D pixel is not structurally counted twice.
            f_or_d = torch.maximum(factor_evidence[1], factor_evidence[3])
            independent_evidence = torch.stack(
                (factor_evidence[0], f_or_d, factor_evidence[2]), dim=0
            )
            severity = (
                1.0
                - torch.prod(
                    1.0 - independent_evidence, dim=0, keepdim=True
                )
            ).clamp(0.0, 1.0)
            severity = severity.pow(severity_gamma)
            support = severity[0] > 0.0
            support_pixels = int(support.count_nonzero().item())

            if not enabled:
                reason = "policy_disabled"
            elif recipe.synthesis_mode != "inject":
                reason = "no_injection"
            elif level not in {"L", "M", "H"}:
                reason = "eafd_omitted_below_0.25"
            elif support_pixels == 0:
                reason = "no_retained_injected_support"
            elif float(recipe.local_luminance_selector_unit) >= probability:
                reason = "stochastic_preserve"
            else:
                reason = "reinforce"
            selected_for_reinforcement = reason == "reinforce"

            requested_cap = 0.0
            realized_max = 0.0
            realized_mean = 0.0
            headroom_limited_pixels = 0
            active_pixels = 0
            if selected_for_reinforcement:
                delta_low, delta_high = map(
                    float,
                    policy["reinforce_delta_lstar_by_level"][level],
                )
                requested_cap = delta_low + magnitude_unit * (
                    delta_high - delta_low
                )
                current = output[index]
                background = composite.background_linear[index]
                current_y = (current * weights).sum(dim=0, keepdim=True)
                background_y = (background * weights).sum(dim=0, keepdim=True)
                current_lstar = _linear_luminance_to_lstar_torch(current_y)
                background_lstar = _linear_luminance_to_lstar_torch(
                    background_y
                )
                existing_darkening = (
                    background_lstar - current_lstar
                ).clamp_min(0.0)
                requested = severity * requested_cap
                available_headroom = (
                    headroom_limit - existing_darkening
                ).clamp_min(0.0)
                available_delta = torch.minimum(
                    available_headroom, current_lstar
                )
                added = torch.minimum(requested, available_delta)
                headroom_limited_pixels = int(
                    ((requested > available_delta) & support[None])
                    .count_nonzero()
                    .item()
                )
                output_lstar = (current_lstar - added).clamp(0.0, 100.0)
                output_y = _lstar_to_linear_luminance_torch(output_lstar)
                positive = current_y > 0.0
                safe_y = torch.where(
                    positive, current_y, torch.ones_like(current_y)
                )
                scale = (output_y / safe_y).clamp(0.0, 1.0)
                active = (added > 0.0) & positive
                active_pixels = int(active.count_nonzero().item())
                candidate = current * scale
                output[index] = torch.where(
                    active.expand_as(current), candidate, current
                )
                realized = torch.where(active, added, torch.zeros_like(added))
                if support_pixels:
                    realized_max = float(realized.max().item())
                    realized_mean = float(realized[0][support].mean().item())
            effect_applied = active_pixels > 0
            if selected_for_reinforcement:
                reason = (
                    "reinforce_applied"
                    if effect_applied
                    else "reinforce_headroom_exhausted"
                )

            metadata.append(
                {
                    "policy_id": str(policy["policy_id"]),
                    "eligible": bool(
                        enabled
                        and recipe.synthesis_mode == "inject"
                        and level in {"L", "M", "H"}
                        and support_pixels > 0
                    ),
                    "selected_for_reinforcement": selected_for_reinforcement,
                    "effect_applied": effect_applied,
                    "resolved_mode": (
                        "reinforce" if effect_applied else "preserve"
                    ),
                    "resolution_reason": reason,
                    "eafd_level": level,
                    "selector_unit": float(
                        recipe.local_luminance_selector_unit
                    ),
                    "application_probability": probability if enabled else 0.0,
                    "magnitude_unit": magnitude_unit,
                    "gamma_unit": gamma_unit,
                    "local_severity_gamma": severity_gamma,
                    "requested_delta_lstar_cap": requested_cap,
                    "total_darkening_headroom_delta_lstar": headroom_limit,
                    "realized_added_delta_lstar_max": realized_max,
                    "realized_added_delta_lstar_mean": realized_mean,
                    "headroom_limited_pixel_count": headroom_limited_pixels,
                    "active_pixel_count": active_pixels,
                    "support_pixel_count": support_pixels,
                }
            )
        return output, tuple(metadata)

    def _clip_unretained_injected_appearance(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Restore the untouched background outside the final retained EAFD.

        ``rgb_linear`` differs from ``background_linear`` only through donor
        injection at this stage. Restoring those differences before appearance
        augmentation prevents a subthreshold semantic plane (or a resampling
        halo around it) from surviving without final EAFD supervision.
        """

        torch = self.torch
        if len(scoring_results) != len(composite.recipes):
            raise ValueError("scoring and composite batch sizes differ")
        output = composite.rgb_linear.clone()
        metadata: list[dict[str, Any]] = []
        expected_shape = tuple(int(value) for value in output.shape[-2:])
        for index, scoring in enumerate(scoring_results):
            retained_eafd_values = np.asarray(scoring["eafd_mask"], dtype=bool)
            if retained_eafd_values.shape != expected_shape:
                raise ValueError("retained EAFD and composite dimensions differ")
            retained_eafd = torch.from_numpy(retained_eafd_values).to(
                device=self.device,
                dtype=torch.bool,
            )
            background = composite.background_linear[index]
            preclip_changed = torch.any(output[index] != background, dim=0)
            clipped = preclip_changed & ~retained_eafd
            output[index] = torch.where(
                retained_eafd[None],
                output[index],
                background,
            )
            postclip_outside = torch.any(
                output[index] != background,
                dim=0,
            ) & ~retained_eafd
            metadata.append(
                {
                    "policy_id": RETAINED_EAFD_APPEARANCE_CLIP_POLICY_ID,
                    "preclip_injected_appearance_pixel_count": int(
                        preclip_changed.count_nonzero().item()
                    ),
                    "clipped_pixel_count": int(clipped.count_nonzero().item()),
                    "postclip_outside_retained_eafd_pixel_count": int(
                        postclip_outside.count_nonzero().item()
                    ),
                }
            )
        return output, tuple(metadata)

    def finalize(
        self,
        composite: CompositeBatch,
        scoring_results: tuple[dict[str, Any], ...],
    ) -> tuple[Any, tuple[dict[str, Any], ...]]:
        """Clip unretained injection and seal the label after observation.

        Observation effects such as contrast (global mean) and blur can carry
        an otherwise clipped injection across the retained EAFD boundary.  We
        therefore observe the augmented composite and its untouched background
        with the same deterministic recipe, then keep the composite result only
        inside the retained EAFD union.  Outside the label, output pixels are
        exactly the observed-background baseline.
        """

        with self.torch.inference_mode():
            clipped, clip_metadata = self._clip_unretained_injected_appearance(
                composite,
                scoring_results,
            )
            clipped_composite = replace(composite, rgb_linear=clipped)
            augmented, luminance_metadata = self._apply_local_luminance_auxiliary(
                clipped_composite,
                scoring_results,
            )
            observed_candidate = self._apply_observation(
                augmented,
                composite.recipes,
            )
            observed_background = self._apply_observation(
                composite.background_linear,
                composite.recipes,
            )
            observed = observed_candidate.clone()
            observation_clip_metadata: list[dict[str, int]] = []
            for index, scoring in enumerate(scoring_results):
                retained_values = np.asarray(scoring["eafd_mask"], dtype=bool)
                retained = self.torch.from_numpy(retained_values).to(
                    device=self.device,
                    dtype=self.torch.bool,
                )
                difference = self.torch.any(
                    observed_candidate[index] != observed_background[index],
                    dim=0,
                )
                outside_before = difference & ~retained
                observed[index] = self.torch.where(
                    retained[None],
                    observed_candidate[index],
                    observed_background[index],
                )
                outside_after = self.torch.any(
                    observed[index] != observed_background[index],
                    dim=0,
                ) & ~retained
                observation_clip_metadata.append(
                    {
                        "post_observation_preseal_outside_retained_eafd_pixel_count": int(
                            outside_before.count_nonzero().item()
                        ),
                        "post_observation_postseal_outside_retained_eafd_pixel_count": int(
                            outside_after.count_nonzero().item()
                        ),
                    }
                )
            metadata = tuple(
                {
                    **luminance,
                    "unretained_injected_pixel_count_clipped": clip[
                        "clipped_pixel_count"
                    ],
                    "retained_eafd_appearance_clip": {
                        **clip,
                        **observation_clip,
                    },
                }
                for luminance, clip, observation_clip in zip(
                    luminance_metadata,
                    clip_metadata,
                    observation_clip_metadata,
                    strict=True,
                )
            )
        return observed, metadata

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
            background_linear = _srgb_to_linear_torch(rgb)
            rgb_linear = background_linear.clone()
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
            # Factor scores are four scalar provenance values per background;
            # they never participate in image-tensor math.  Keep them on CPU
            # in float64 so Apple MPS (which has no float64 tensor support)
            # can run the compositor without reducing score precision.
            source_factor_scores = torch.from_numpy(
                backgrounds["factor_scores"]
            ).to(dtype=torch.float64)
            visible_source_factor_scores = source_factor_scores.clone()
            raw_factor &= surface[:, None]
            raw_total &= surface
            injected = torch.zeros_like(raw_factor)
            injected_factor_strength = torch.zeros_like(
                raw_factor, dtype=torch.float32
            )
            occlusion = torch.zeros_like(raw_total)
            height, width = rgb_linear.shape[-2:]
            c_geometry_policy = self.config["scoring"]["c_geometry"]
            output_reference_shape = (height, width)
            for batch_index, sample_id in enumerate(backgrounds["sample_ids"]):
                if sample_id not in self._background_c_score_cache:
                    background_c = raw_factor[batch_index, 0]
                    gated_background_c_score = _gated_c_contributor_score(
                        background_c.detach().cpu().numpy(),
                        float(source_factor_scores[batch_index, 0].item()),
                        policy=c_geometry_policy,
                        reference_shape=output_reference_shape,
                    )
                    self._background_c_score_cache[
                        sample_id
                    ] = gated_background_c_score
                visible_source_factor_scores[batch_index, 0] = (
                    self._background_c_score_cache[sample_id]
                )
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
                    luminance, chroma, alpha, semantic = self._rotate_bucket(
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
                        for factor_index, factor in enumerate(FACTORS):
                            if bool(local_semantic[factor_index].any()):
                                source_score = float(
                                    placement.semantic_factor_scores.get(factor, 0.0)
                                )
                                if factor == "C":
                                    source_score = _gated_c_contributor_score(
                                        local_semantic[factor_index]
                                        .detach()
                                        .cpu()
                                        .numpy(),
                                        source_score,
                                        policy=c_geometry_policy,
                                        reference_shape=output_reference_shape,
                                    )
                                    if source_score == 0.0:
                                        continue
                                visible_source_factor_scores[
                                    batch_index, factor_index
                                ] = torch.maximum(
                                    visible_source_factor_scores[
                                        batch_index, factor_index
                                    ],
                                    visible_source_factor_scores.new_tensor(source_score),
                                )
                        opaque = (
                            local_alpha[0] >= threshold
                        ) & local_semantic.any(dim=0)
                        existing_raw = raw_factor[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ].any(dim=0)
                        existing_injected = injected[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ].any(dim=0)
                        existing_damage = (
                            raw_total[
                                batch_index,
                                target_y0:target_y1,
                                target_x0:target_x1,
                            ]
                            | existing_raw
                            | existing_injected
                        )
                        occlusion[
                            batch_index, target_y0:target_y1, target_x0:target_x1
                        ] |= opaque & existing_damage
                        current = rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ]
                        target_base = background_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ]
                        local_luminance = luminance[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ]
                        local_chroma = chroma[
                            local_index,
                            :,
                            source_y0:source_y1,
                            source_x0:source_x1,
                        ]
                        harmonized = self._apply_relative_appearance(
                            target_base,
                            local_luminance,
                            local_chroma,
                            local_alpha * float(placement.residual_strength),
                        )
                        local_effect = harmonized - target_base
                        rgb_linear[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] = (current + local_effect).clamp(0.0, 1.0)
                        local_strength = (
                            local_alpha[0] * float(placement.residual_strength)
                        ).clamp(0.0, 1.0)
                        strength_region = injected_factor_strength[
                            batch_index,
                            :,
                            target_y0:target_y1,
                            target_x0:target_x1,
                        ]
                        strength_region.copy_(
                            torch.maximum(
                                strength_region,
                                local_semantic.to(dtype=torch.float32)
                                * local_strength[None],
                            )
                        )
                        injected[
                            batch_index, :, target_y0:target_y1, target_x0:target_x1
                        ] |= local_semantic

            combined = raw_factor | injected
            # This is the pre-threshold candidate union. The scoring stage builds
            # the final EAFD mask from retained factor planes only.
            candidate_total = combined.any(dim=1)
            return CompositeBatch(
                recipes=recipes_tuple,
                rgb_linear=rgb_linear,
                background_linear=background_linear,
                raw_factor_visible=raw_factor,
                injected_factor_visible=injected,
                injected_factor_strength=injected_factor_strength,
                combined_factor_masks=combined,
                raw_total_visible=raw_total,
                candidate_total_mask=candidate_total,
                surface_mask=surface,
                occlusion_mask=occlusion,
                verified_clean=verified_clean,
                source_factor_scores=source_factor_scores,
                visible_source_factor_scores=visible_source_factor_scores,
            )
