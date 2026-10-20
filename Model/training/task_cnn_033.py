"""Task-specific whole-ROI grayscale CNN with no pretrained/generic backbone.

All four factors access fine detail, every context scale, global context and
current-image FP32 brightness. Width/depth are independent design choices;
this implementation does not establish accuracy, speed or mobile OOM safety.
The 031 execution/prevalidation interfaces are retained for the bound runner.
"""
from dataclasses import asdict, dataclass
import math
from types import SimpleNamespace
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

MODEL_SCHEMA = "task_cnn_033_v1"
BATCH_PADDING_CONTRACT = "whole_gray_roi_grouped_original_shapes_033_v1"
FACTOR_ORDER = ("C", "F", "G", "D")


@dataclass(frozen=True)
class _ValidatedInputs031:
    issuer: object
    image: Tensor
    feature_valid: Tensor
    image_version: int
    feature_valid_version: int
    spatial_shapes: tuple
    image_signature: tuple
    feature_valid_signature: tuple


@dataclass(frozen=True)
class TaskCNNConfig:
    detail_channels: int = 12
    detail_depth: int = 2
    context_channels: Tuple[int, ...] = (32, 64, 128)
    context_depths: Tuple[int, ...] = (2, 3, 3)
    context_dilations: Tuple[int, ...] = (1, 2, 4)
    pyramid_channels: int = 24
    factor_hidden: int = 16
    factor_depth: int = 1
    raw_signal_hidden: int = 4
    score_hidden: int = 128
    local_mean_kernel: int = 9
    gray_mean: float = .5
    gray_std: float = .5
    activation_checkpointing: bool = True
    randominit_only: bool = True

    def __post_init__(self):
        for key in ("context_channels", "context_depths", "context_dilations"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
            if len(getattr(self, key)) != 3:
                raise ValueError("exactly three /2,/4,/8 context stages required")
        positive = (self.detail_channels, self.detail_depth, *self.context_channels,
                    *self.context_depths, *self.context_dilations, self.pyramid_channels,
                    self.factor_hidden, self.factor_depth, self.raw_signal_hidden,
                    self.score_hidden)
        if any(type(x) is not int or x < 1 for x in positive):
            raise ValueError("independent widths, depths and dilations must be positive integers")
        if type(self.local_mean_kernel) is not int or self.local_mean_kernel < 3 or self.local_mean_kernel % 2 != 1:
            raise ValueError("local_mean_kernel must be odd and >=3")
        if not math.isfinite(self.gray_mean) or not math.isfinite(self.gray_std) or self.gray_std <= 0:
            raise ValueError("fixed finite grayscale normalization required")
        if type(self.activation_checkpointing) is not bool or self.randominit_only is not True:
            raise ValueError("explicit random initialization and checkpoint flag required")


def brightness_features(image: Tensor, roi: Tensor, kernel: int) -> Tensor:
    """Retain FP32 current-image Y and signed valid-ROI local darkening."""
    with torch.autocast(device_type=image.device.type, enabled=False):
        y = image.float() * roi
        weight = roi.float()
        total = F.avg_pool2d(y, kernel, stride=1, padding=kernel // 2)
        count = F.avg_pool2d(weight, kernel, stride=1, padding=kernel // 2)
        mean = total / count.clamp_min(1e-12)
        return torch.cat((y, (mean - y) * weight), dim=1)


def masked_pool(value: Tensor, original_roi: Tensor) -> Tensor:
    """FP32 original-ROI area-weighted global readout, excluding padding."""
    with torch.autocast(device_type=value.device.type, enabled=False):
        weights = F.adaptive_avg_pool2d(original_roi.float(), value.shape[-2:])
        return (value.float() * weights).sum((2, 3)) / weights.sum((2, 3)).clamp_min(1e-12)


class PixelChannelNorm(nn.Module):
    """Normalize channels at each pixel; spatial padding cannot enter moments."""
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, value):
        dtype = value.dtype
        with torch.autocast(device_type=value.device.type, enabled=False):
            x = value.float()
            mean = x.mean(1, keepdim=True)
            var = (x - mean).square().mean(1, keepdim=True)
            x = (x - mean) * torch.rsqrt(var + 1e-5)
            x = x * self.weight.float() + self.bias.float()
        return x.to(dtype)


class SpatialResidual(nn.Module):
    def __init__(self, channels, dilation=1, normalize=True):
        super().__init__()
        self.first = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.last = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = PixelChannelNorm(channels) if normalize else nn.Identity()
        self.norm2 = PixelChannelNorm(channels) if normalize else nn.Identity()

    def forward(self, value, valid):
        weight = valid.to(value.dtype)
        x = F.silu(self.norm1(self.first(value * weight))) * weight
        x = self.norm2(self.last(x)) * weight
        return F.silu(value + x) * weight


class FineDetail(nn.Module):
    def __init__(self, channels, depth):
        super().__init__()
        self.input = nn.Conv2d(2, channels, 3, padding=1)
        self.blocks = nn.ModuleList(SpatialResidual(channels, normalize=False) for _ in range(depth))

    def forward(self, brightness, valid):
        value = F.silu(self.input(brightness)) * valid
        for block in self.blocks:
            value = block(value, valid)
        return value


class ContextStage(nn.Module):
    def __init__(self, inputs, outputs, depth, dilation):
        super().__init__()
        self.down = nn.Conv2d(inputs, outputs, 3, stride=2, padding=1)
        self.norm = PixelChannelNorm(outputs)
        self.blocks = nn.ModuleList(SpatialResidual(outputs, dilation) for _ in range(depth))

    def forward(self, value, valid):
        # Coarse feature support follows the convolution footprint, never GT.
        support = F.max_pool2d(valid.float(), 3, stride=2, padding=1) > 0
        value = F.silu(self.norm(self.down(value * valid))) * support
        for block in self.blocks:
            value = block(value, support)
        return value, support


class FactorHead(nn.Module):
    """Every factor learns from fine + all-scale/global context + raw signals."""
    def __init__(self, fine_channels, context_channels, hidden, depth, raw_hidden):
        super().__init__()
        self.fine = nn.Conv2d(fine_channels, hidden, 1)
        self.context = nn.Conv2d(context_channels, hidden, 1)
        self.refine = nn.ModuleList(SpatialResidual(hidden, normalize=False) for _ in range(depth))
        self.output = nn.Conv2d(hidden, 1, 1)
        self.raw_first = nn.Conv2d(2, raw_hidden, 1)
        self.raw_output = nn.Conv2d(raw_hidden, 1, 1)

    def forward(self, fine, context, brightness, valid):
        value = self.fine(fine) + F.interpolate(self.context(context), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        value = F.silu(value) * valid
        for block in self.refine:
            value = block(value, valid)
        learned = self.output(value)
        # Raw current brightness/local darkening never passes through autocast.
        with torch.autocast(device_type=brightness.device.type, enabled=False):
            raw = F.silu(self.raw_first(brightness.float())) * valid
            raw = self.raw_output(raw)
            return (learned.float() + raw) * valid


class TaskCNN033(nn.Module):
    schema = MODEL_SCHEMA
    factor_order = FACTOR_ORDER

    def __init__(self, factor_weights, config=None):
        super().__init__()
        if isinstance(config, dict):
            config = TaskCNNConfig(**config)
        self.config = config or TaskCNNConfig()
        if not isinstance(self.config, TaskCNNConfig):
            raise TypeError("config must be TaskCNNConfig")
        self._validation_issuer_031 = object()
        self._execution_grouping_031 = "original"
        weights = torch.as_tensor(factor_weights, dtype=torch.float32)
        if weights.shape != (4,) or not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
            raise ValueError("four finite positive CFGD weights required")
        self.register_buffer("factor_weights", weights.clone())
        cfg = self.config
        self.detail_full = FineDetail(cfg.detail_channels, cfg.detail_depth)
        inputs = (cfg.detail_channels + 2, *cfg.context_channels[:-1])
        self.context_stages = nn.ModuleList(ContextStage(a, b, d, r) for a,b,d,r in
            zip(inputs, cfg.context_channels, cfg.context_depths, cfg.context_dilations))
        self.context_projections = nn.ModuleList(nn.Conv2d(c, cfg.pyramid_channels, 1) for c in cfg.context_channels)
        self.global_context = nn.Sequential(nn.Linear(cfg.context_channels[-1], cfg.pyramid_channels), nn.SiLU())
        self.pyramid_refine = SpatialResidual(cfg.pyramid_channels)
        self.factor_heads = nn.ModuleList(FactorHead(cfg.detail_channels, cfg.pyramid_channels,
            cfg.factor_hidden, cfg.factor_depth, cfg.raw_signal_hidden) for _ in FACTOR_ORDER)
        score_inputs = cfg.detail_channels + sum(cfg.context_channels) + cfg.pyramid_channels + 4
        self.score_heads = nn.ModuleList(nn.Sequential(nn.Linear(score_inputs, cfg.score_hidden),
            nn.SiLU(), nn.Linear(cfg.score_hidden, 1)) for _ in FACTOR_ORDER)
        self.apply(self._initialize)
        for head in self.factor_heads:
            nn.init.normal_(head.output.weight, std=.01)
            nn.init.normal_(head.raw_output.weight, std=.01)
        for head in self.score_heads:
            nn.init.normal_(head[-1].weight, std=.01)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def architecture_metadata(self):
        config = asdict(self.config)
        for key in ("context_channels", "context_depths", "context_dilations"):
            config[key] = list(config[key])
        return dict(schema=self.schema, config=config,
            factor_weights=self.factor_weights.detach().cpu().tolist(),
            factor_order=list(FACTOR_ORDER), initialization="random_only",
            backbone="none_task_specific_conv_stages", external_model_dependency=None,
            whole_image_input=True, external_tiles=False, input_channels=1,
            raw_detail_skip_dtype="float32", context_reductions=[2,4,8],
            factor_access="all_factors_fine_all_scales_masked_global_and_raw_brightness",
            score_source="independent_direct_heads_not_mask_area",
            normalization="fixed_affine_context_pixel_channel_norm_raw_brightness_preserved",
            batch_padding_contract=BATCH_PADDING_CONTRACT)

    def configure_execution_031(self, *, grouping="original"):
        """Explicit execution policy, separately bound by the 031 runner.

        Model metadata and parameter names/shapes remain unchanged. A wider
        grouped batch may change floating-point kernels and reduction order;
        no bitwise continuation claim is made.
        """
        if grouping not in {"original", "padded32"}:
            raise ValueError("grouping must be original or padded32")
        self._execution_grouping_031 = grouping
        return self.execution_metadata_031()

    def execution_metadata_031(self):
        return dict(schema="task_cnn_execution_033_v1", grouping=self._execution_grouping_031,
                    normalization_canvas="per_image_ceil32_unchanged", external_tiles=False,
                    checkpoint_policy=self.config.activation_checkpointing,
                    parameter_names_and_shapes_unchanged=True,
                    stochastic_layers=False,
                    
                    bitwise_reference_continuation_claimed=False,
                    input_memory_format="caller_controlled_before_validation")

    def _apply(self, fn, *args, **kwargs):
        result = super()._apply(fn, *args, **kwargs)
        # Device/dtype/layout changes invalidate already issued proofs, even
        # when the same module is moved away and then back to its old device.
        self._validation_issuer_031 = object()
        return result

    @staticmethod
    def _input_signature_031(value):
        return (tuple(value.shape), value.dtype, value.device, tuple(value.stride()), value.data_ptr())

    def _prevalidate_inputs_031(self, image, feature_valid, spatial_shapes=None):
        shapes = self._validate_inputs(image, feature_valid, spatial_shapes)
        if image.device != self.factor_weights.device:
            raise ValueError("input and model must share a device")
        return self._issue_validation_031(image, feature_valid, shapes)

    def _prevalidate_transferred_inputs_031(self, batch):
        """Reuse an owned CPU validation + bound async-transfer proof.

        This private path does no GPU value reduction. The pipeline proof has
        already validated every value/ROI/shape condition on the exact CPU
        tensors, and binds unchanged host and target identities/versions. The
        caller must have waited for its copy event before invoking forward.
        """
        from pipeline_runtime_031 import validated_transfer_shapes031
        shapes = validated_transfer_shapes031(batch)
        if shapes is None:
            raise ValueError("private validated CPU-transfer proof required")
        image, roi = batch["image"], batch["feature_valid"]
        if (image.ndim != 4 or image.shape[1] != 1 or min(image.shape) < 1
                or not image.is_floating_point() or roi.dtype != torch.bool
                or roi.shape != image.shape or roi.device != image.device
                or image.device != self.factor_weights.device):
            raise ValueError("transferred image/ROI/model structure differs")
        return self._issue_validation_031(image, roi, shapes)

    def _issue_validation_031(self, image, feature_valid, shapes):
        # Inference-mode tensors lack version counters: token issuance fails
        # closed; ordinary inference still works through the public forward.
        return _ValidatedInputs031(self._validation_issuer_031, image, feature_valid,
            image._version, feature_valid._version, shapes,
            self._input_signature_031(image), self._input_signature_031(feature_valid))

    def _checked_shapes_031(self, image, feature_valid, spatial_shapes, token):
        if token is None:
            return self._validate_inputs(image, feature_valid, spatial_shapes)
        if (not isinstance(token, _ValidatedInputs031)
                or token.issuer is not self._validation_issuer_031
                or token.image is not image or token.feature_valid is not feature_valid
                or token.image_version != image._version
                or token.feature_valid_version != feature_valid._version
                or token.image_signature != self._input_signature_031(image)
                or token.feature_valid_signature != self._input_signature_031(feature_valid)
                or image.device != self.factor_weights.device
                or not isinstance(spatial_shapes, tuple) or spatial_shapes != token.spatial_shapes):
            raise ValueError("stale or mismatched internal input-validation proof")
        return token.spatial_shapes

    def _run(self, module, *args):
        if self.config.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    @staticmethod
    def _validate_inputs(image, feature_valid, spatial_shapes=None):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape) < 1 or not image.is_floating_point():
            raise ValueError("nonempty floating B1HW grayscale image required")
        if not bool(torch.isfinite(image).all()) or not bool(((image >= 0) & (image <= 1)).all()):
            raise ValueError("grayscale input must be finite in[0,1]")
        if feature_valid.dtype != torch.bool or feature_valid.shape != image.shape or feature_valid.device != image.device:
            raise ValueError("explicit same-device boolean B1HW ROI required")
        if not bool(feature_valid.flatten(1).any(1).all()):
            raise ValueError("every image must have a nonempty ROI")
        batch, _, height, width = image.shape
        if spatial_shapes is None:
            if batch != 1:
                raise ValueError("B>1 requires original spatial_shapes")
            return ((height, width),)
        if isinstance(spatial_shapes, Tensor):
            if spatial_shapes.dtype not in (torch.int32, torch.int64) or spatial_shapes.shape != (batch, 2):
                raise ValueError("spatial_shapes must be integer Bx2")
            spatial_shapes = spatial_shapes.detach().cpu().tolist()
        if not isinstance(spatial_shapes, (tuple, list)) or len(spatial_shapes) != batch:
            raise ValueError("one original H/W pair per image required")
        shapes = []
        for i, item in enumerate(spatial_shapes):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each original shape must be a pair")
            h, w = item
            if type(h) is not int or type(w) is not int or not (1 <= h <= height and 1 <= w <= width):
                raise ValueError("original shape must fit the batch canvas")
            if bool(feature_valid[i, :, h:, :].any()) or bool(feature_valid[i, :, :, w:].any()):
                raise ValueError("ROI cannot extend into batch padding")
            shapes.append((h, w))
        return tuple(shapes)

    def _prevalidate_inputs_028(self, image, feature_valid, spatial_shapes=None):
        # Compatibility with the existing engine's before-DDP validation.
        # 030 does NOT trust this object to bypass validation in forward.
        return SimpleNamespace(spatial_shapes=self._validate_inputs(image, feature_valid, spatial_shapes))

    def _group_forward(self, image, roi, return_masks):
        height, width = image.shape[-2:]
        with torch.autocast(device_type=image.device.type, enabled=False):
            image = F.pad(image.float() * roi, (0, (-width) % 32, 0, (-height) % 32))
            roi = F.pad(roi, (0, (-width) % 32, 0, (-height) % 32), value=False)
            brightness = brightness_features(image, roi, self.config.local_mean_kernel)
            standardized = torch.cat((((image - self.config.gray_mean) / self.config.gray_std) * roi,
                brightness[:, 1:2] / self.config.gray_std), dim=1)
        fine = self._run(self.detail_full, brightness, roi)
        value = torch.cat((fine, standardized.to(fine.dtype)), dim=1)
        valid = roi
        contexts, supports = [], []
        for stage in self.context_stages:
            value, valid = self._run(stage, value, valid)
            contexts.append(value)
            supports.append(valid)
        # All score heads receive the same unrestricted source feature groups.
        with torch.autocast(device_type=image.device.type, enabled=False):
            pooled = [masked_pool(x, roi) for x in contexts]
            fine_pool = masked_pool(fine, roi)
            count = roi.float().sum((2,3))
            raw_means = brightness.sum((2,3)) / count
            mean = raw_means[:, :1]
            variance = ((image - mean[:,:,None,None]).square() * roi).sum((2,3)) / count
            std = torch.sqrt(variance.clamp_min(1e-12))
            abs_dark = brightness[:,1:2].abs().sum((2,3)) / count
            global_context = self.global_context(pooled[-1])
            score_input = torch.cat((fine_pool, *pooled, global_context, raw_means, std, abs_dark), dim=1)
            scores = torch.cat([head(score_input) for head in self.score_heads], dim=1).sigmoid()
            total = (scores * self.factor_weights).sum(1)
        output = dict(scores=scores, score_sum=total)
        if return_masks:
            target_hw = contexts[0].shape[-2:]
            projected = [layer(x) for layer, x in zip(self.context_projections, contexts)]
            pyramid = sum(F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
                          for x in projected) / len(projected)
            pyramid = (pyramid + global_context.to(pyramid.dtype)[:,:,None,None]) * supports[0]
            pyramid = self._run(self.pyramid_refine, pyramid, supports[0])
            # Evaluate factor heads sequentially; no giant full-resolution
            # concatenation of all context scales is required.
            logits = torch.cat([self._run(head, fine, pyramid, brightness, roi)
                                for head in self.factor_heads], dim=1)
            output["mask_logits"] = logits[:,:,:height,:width].masked_fill(~roi[:,:,:height,:width], -1e4)
        return output

    def forward(self, image, feature_valid, *, return_masks=True, spatial_shapes=None, _validation_token=None):
        if type(return_masks) is not bool:
            raise TypeError("return_masks must be a boolean")
        # Public calls retain all validation. The private proof only avoids
        # repeating validated CUDA reductions after the engine's rank consensus.
        shapes = self._checked_shapes_031(image, feature_valid, spatial_shapes, _validation_token)
        groups = {}
        for i, shape in enumerate(shapes):
            canvas = tuple((n + 31) // 32 * 32 for n in shape) if self._execution_grouping_031 == "padded32" else shape
            groups.setdefault(canvas, []).append(i)
        rows = [None] * len(shapes)
        canvas_h, canvas_w = image.shape[-2:]
        for (h, w), indices in groups.items():
            index = torch.tensor(indices, device=image.device, dtype=torch.long)
            group_image = image.index_select(0, index)[:, :, :h, :w]
            group_roi = feature_valid.index_select(0, index)[:, :, :h, :w]
            # ceil32 may exceed the caller's rectangular batch canvas. Padding
            # here produces exactly the tensor each reference group would have
            # produced inside _group_forward; invalid source values are gated.
            pad = (0, max(0, w-canvas_w), 0, max(0, h-canvas_h))
            if any(pad):
                group_image = F.pad(group_image, pad)
                group_roi = F.pad(group_roi, pad, value=False)
            result = self._group_forward(group_image, group_roi, return_masks)
            for j, i in enumerate(indices):
                row = dict(scores=result["scores"][j:j+1], score_sum=result["score_sum"][j:j+1])
                if return_masks:
                    original_h, original_w = shapes[i]
                    row["mask_logits"] = F.pad(result["mask_logits"][j:j+1, :, :original_h, :original_w],
                                               (0, canvas_w-original_w, 0, canvas_h-original_h), value=-1e4)
                rows[i] = row
        return {key: torch.cat([row[key] for row in rows], dim=0) for key in rows[0]}

    def score(self, image, feature_valid, *, spatial_shapes=None):
        return self.forward(image, feature_valid, return_masks=False, spatial_shapes=spatial_shapes)

    def segment(self, image, *, feature_valid, spatial_shapes=None):
        return self.forward(image, feature_valid, return_masks=True, spatial_shapes=spatial_shapes)["mask_logits"]
