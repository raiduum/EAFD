"""Whole-ROI AMP/DDP training and strict boundary-resume for the 030 grayscale CNN.

One run_update consumes an entire accumulation window on every rank. Target
availability counts are reduced BEFORE forwards, so different missing labels,
ROI sizes and local sample counts cannot silently change the DDP objective.
No target is passed to the model. Checkpoints are this module's own schema;
Transformer/other CNN checkpoints and changed data/transform bindings are rejected.
"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Mapping

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


CHECKPOINT_SCHEMA = "task_cnn_whole_roi_training_22000_v1"
LOSS_SCHEMA = "class_factor_observed_mean_score_and_image_mask_22000_v1_complete_negative_C_zero"


@dataclass(frozen=True)
class EngineConfig030:
    precision: str = "bf16"
    learning_rate: float = 2e-4
    weight_decay: float = .01
    total_updates: int = 1000
    warmup_updates: int = 10
    min_lr_ratio: float = .1
    max_grad_norm: float = 1.
    score_weight: float = 1.
    mask_weight: float = 1.
    sum_weight: float = 1.
    smooth_l1_beta: float = .05
    class_balanced: bool = True
    c_aux_weight: float = .25
    c_aux_hard_pixels: int = 4096
    channels_last: bool = False
    model_grouping: str = 'original'
    timing_enabled: bool = False

    def __post_init__(self):
        for name in ('total_updates','warmup_updates','c_aux_hard_pixels'):
            if type(getattr(self,name)) is not int: raise TypeError(name+' must be an integer')
        if self.model_grouping not in ('original','padded32'): raise ValueError('explicit031 grouping required')
        if type(self.channels_last) is not bool or type(self.timing_enabled) is not bool: raise TypeError('031 layout/timing flags must be bool')
        if type(self.class_balanced) is not bool: raise TypeError('class_balanced must be boolean')
        for name,value in asdict(self).items():
            if isinstance(value,float) and not math.isfinite(value): raise ValueError('nonfinite config:'+name)
        if self.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("precision must be fp32, bf16, or fp16")
        if not self.learning_rate > 0 or self.weight_decay < 0:
            raise ValueError("invalid AdamW settings")
        if self.total_updates < 1 or not 0 <= self.warmup_updates < self.total_updates:
            raise ValueError("require 0 <= warmup_updates < total_updates")
        if not 0 <= self.min_lr_ratio <= 1 or self.max_grad_norm <= 0 or self.smooth_l1_beta <= 0:
            raise ValueError("invalid schedule, clipping, or loss settings")
        if min(self.score_weight, self.mask_weight, self.sum_weight, self.c_aux_weight) < 0 or self.c_aux_hard_pixels < 1:
            raise ValueError("loss weights must be nonnegative and hard-pixel cap positive")


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(v) for v in value)
    return value


def _validate_model_state(model, state):
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError('checkpoint model parameter keys mismatch')
    for key, value in state.items():
        reference = expected[key]
        if not isinstance(value, torch.Tensor) or value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(f'checkpoint tensor contract mismatch: {key}')
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f'checkpoint has nonfinite model tensor: {key}')
    if not torch.equal(state['factor_weights'].cpu(), expected['factor_weights'].detach().cpu()):
        raise ValueError('checkpoint fixed factor weights differ from metadata')


def _rng_state(device):
    state = dict(python=random.getstate(), torch_cpu=torch.get_rng_state())
    try:
        import numpy as np
        n = np.random.get_state()
        state['numpy'] = [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])]
    except ImportError:
        state['numpy'] = None
    state['torch_cuda'] = torch.cuda.get_rng_state(device).cpu() if device.type == 'cuda' else None
    return state


def _restore_rng(state, device):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch_cpu'])
    if state['numpy'] is not None:
        import numpy as np
        n = state['numpy']
        np.random.set_state((n[0], np.asarray(n[1], dtype='uint32'), n[2], n[3], n[4]))
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['torch_cuda'], device)



def _read_checkpoint_bytes(path, expected_ref):
    from data_030 import raw_pin
    path=Path(path)
    if str(path)!=expected_ref.get('path'): raise ValueError('checkpoint path is not the exact bound path')
    _,raw=raw_pin(path,expected_ref,return_raw=True)
    return raw


def validate_counters(engine):
    values=(engine.successful_updates,engine.attempted_updates,engine.skipped_updates)
    if any(type(x) is not int or x<0 for x in values) or values[1]!=values[0]+values[2]:
        raise ValueError('attempted must equal successful+skipped, all nonnegative integers')

def finite_tensors031(tensors):
    """Infinity-norm finite is equivalent to elementwise finite, no sum overflow."""
    if not tensors:return torch.tensor(True)
    with torch.no_grad():
        values=torch._foreach_norm(tensors,float('inf'))
        return torch.isfinite(torch.stack(values)).all()


class TrainingEngine030:
    def __init__(self, model, device, config=None, *, optimizer=None, scheduler=None):
        self.config = config or EngineConfig030()
        self.device = torch.device(device)
        if self.device.type not in {'cpu', 'cuda'}:
            raise ValueError("030 trainer supports CPU and CUDA only")
        if self.config.precision == 'fp16' and self.device.type != 'cuda':
            raise ValueError("FP16 GradScaler training requires CUDA")
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
            if self.config.precision == 'bf16' and not torch.cuda.is_bf16_supported():
                raise ValueError("CUDA device does not support BF16")
        self.distributed = dist.is_available() and dist.is_initialized()
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.rank = dist.get_rank() if self.distributed else 0
        if isinstance(model, DDP):
            self.model, self.module = model, model.module
        else:
            self.module = model.to(self.device)
            if self.config.channels_last:self.module.to(memory_format=torch.channels_last)
            self.model = DDP(self.module, device_ids=[self.device.index] if self.device.type == 'cuda' else None,
                             broadcast_buffers=False) if self.distributed else self.module
        if hasattr(self.module,'configure_execution_031'):self.module.configure_execution_031(grouping=self.config.model_grouping)
        elif self.config.model_grouping!='original':raise ValueError('model does not support031 grouping')
        if getattr(self.module, 'schema', '') != 'task_cnn_033_v1':
            raise ValueError("only the explicit random-initialized 033 task CNN schema is supported")
        if any(p.dtype != torch.float32 for p in self.module.parameters()):
            raise ValueError("model master parameters must remain FP32; use autocast for AMP")
        self.optimizer = optimizer or torch.optim.AdamW(self.module.parameters(),
            lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        self.scheduler = scheduler or torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_multiplier)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.device.type == 'cuda' and self.config.precision == 'fp16')
        self.successful_updates = 0
        self.attempted_updates = 0
        self.skipped_updates = 0
        self._at_boundary = True

    @property
    def global_step(self):
        return self.successful_updates

    def _lr_multiplier(self, step):
        cfg = self.config
        if cfg.warmup_updates and step < cfg.warmup_updates:
            return (step + 1) / cfg.warmup_updates
        progress = min(1., max(0., (step - cfg.warmup_updates) / (cfg.total_updates - cfg.warmup_updates)))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * .5 * (1 + math.cos(math.pi * progress))

    def _all_sum(self, value):
        if self.distributed:
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    def _all_true(self, value):
        flag = value.detach().to(device=self.device,dtype=torch.int32) if isinstance(value,torch.Tensor) else torch.tensor(int(value),device=self.device,dtype=torch.int32)
        if self.distributed:
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _agree_errors(self, error):
        errors = [error]
        if self.distributed:
            errors = [None] * self.world_size
            dist.all_gather_object(errors, error)
        if any(e is not None for e in errors):
            raise ValueError("rank validation failed: " + repr(errors))

    def _prepare(self, batches):
        from pipeline_runtime_031 import (validate_cpu_batch031,validated_transfer_shapes031,c_aux_metadata031,_attach_transfer_proof031,validate_complete_targets22000_torch)
        prepared,error=[],None
        try:
            if not isinstance(batches,(list,tuple)) or not batches:raise ValueError('nonempty microbatches required')
            for batch in batches:
                shapes=validated_transfer_shapes031(batch)
                validated=shapes is not None
                meta=batch['_validated_transfer_031'].c_aux_meta if validated else None
                if not validated and batch['image'].device.type=='cpu':
                    shapes=validate_cpu_batch031(batch);meta=c_aux_metadata031(batch);validated=True
                keys=('image','feature_valid','scores_target','scores_valid','mask_target','mask_valid','image_class')
                b={k:batch[k].to(self.device,non_blocking=True,**({'memory_format':torch.channels_last} if k=='image' and self.config.channels_last else {})) for k in keys}
                image,roi=b['image'],b['feature_valid'];size,_,h,w=image.shape
                shape_value=shapes if shapes is not None else batch.get('spatial_shapes')
                if validated and hasattr(self.module,'_prevalidate_transferred_inputs_031'):
                    # .to/layout conversion preserves the validated values; bind
                    # the resulting owned tensors before trusting model input.
                    host=batch['_validated_transfer_031'].host if '_validated_transfer_031' in batch else batch
                    b['spatial_shapes']=batch.get('spatial_shapes',shapes)
                    _attach_transfer_proof031(host,b,shapes,c_aux_meta=meta)
                    proof=self.module._prevalidate_transferred_inputs_031(b)
                    b['spatial_shapes']=proof.spatial_shapes;b['_validation_token']=proof
                elif hasattr(self.module,'_prevalidate_inputs_031'):
                    proof=self.module._prevalidate_inputs_031(image,roi,shape_value)
                    b['spatial_shapes']=proof.spatial_shapes;b['_validation_token']=proof
                else:
                    # Unoptimized public models (CPU oracle) retain the same validation.
                    if image.ndim!=4 or image.shape[1]!=1 or not bool(torch.isfinite(image).all()) or not bool(((image>=0)&(image<=1)).all()):raise ValueError('finite B1HW gray in[0,1] required')
                    if roi.shape!=image.shape or roi.dtype!=torch.bool or not bool(roi.flatten(1).any(1).all()):raise ValueError('boolean nonempty ROI required')
                    value=shape_value.tolist() if isinstance(shape_value,torch.Tensor) else shape_value
                    if value is None:value=[list(image.shape[-2:])]
                    if len(value)!=size:raise ValueError('B2 original shapes required')
                    for i,(ih,iw) in enumerate(value):
                        if type(ih) is not int or type(iw) is not int or not(0<ih<=h and 0<iw<=w) or bool(roi[i,:,ih:,:].any()) or bool(roi[i,:,:,iw:].any()):raise ValueError('original shape/padding differs')
                    b['spatial_shapes']=value
                if not validated:
                    st,sv=b['scores_target'],b['scores_valid'];mt,mv=b['mask_target'],b['mask_valid'];cls=b['image_class']
                    if st.shape!=sv.shape or tuple(st.shape)!=(size,5) or sv.dtype!=torch.bool:raise ValueError('B5 score contract required')
                    if mt.shape!=mv.shape or tuple(mt.shape)!=(size,4,h,w) or mv.dtype!=torch.bool:raise ValueError('B4HW mask contract required')
                    if cls.shape!=(size,) or cls.dtype not in (torch.int32,torch.int64) or not bool(((cls==0)|(cls==1)).all()):raise ValueError('binary class required')
                    for target,valid in ((st,sv),(mt,mv)):
                        if bool((valid&(~torch.isfinite(target)|(target<0)|(target>1))).any()):raise ValueError('observed targets must be finite[0,1]')
                    if bool((mv&~roi).any()) or bool((mv&(mt!=0)&(mt!=1)).any()):raise ValueError('binary supervision inside ROI required')
                    validate_complete_targets22000_torch(st,sv,mt,mv,cls,roi)
                    positive=(mv[:,0]&(mt[:,0]>.5)).flatten(1).sum(1).detach().cpu().tolist()
                    count=mv[:,0].flatten(1).sum(1).detach().cpu().tolist()
                    meta=tuple((int(c)==1 and pos>0,int(pos),int(total-pos)) for c,pos,total in zip(cls.detach().cpu().tolist(),positive,count))
                b['_c_aux_meta031']=meta
                prepared.append(b)
        except Exception as exc:error=type(exc).__name__+': '+str(exc)
        self._agree_errors(error)
        sizes=torch.tensor([len(prepared),-len(prepared)],device=self.device,dtype=torch.int64)
        if self.distributed:dist.all_reduce(sizes,op=dist.ReduceOp.MAX)
        if sizes[0].item()!=-sizes[1].item():raise ValueError('same accumulation length required on all ranks')
        return prepared

    def _counts(self, batches):
        counts = torch.zeros(19, device=self.device, dtype=torch.float64)
        score_counts, mask_counts = counts[:10].view(2, 5), counts[10:18].view(2, 4)
        for b in batches:
            classes = b['image_class'].long() if self.config.class_balanced else torch.zeros_like(b['image_class']).long()
            eligible = b['mask_valid'].flatten(2).any(2)
            for c in range(2):
                selected = classes == c
                score_counts[c] += b['scores_valid'][selected].sum(0)
                mask_counts[c] += eligible[selected].sum(0)
            counts[18] += sum(row[0] for row in b['_c_aux_meta031'])
        return self._all_sum(counts)

    @staticmethod
    def _group_mean(numerators, counts):
        means = numerators / counts.clamp_min(1)
        return means.sum(0) / (counts > 0).sum(0).clamp_min(1)

    def _loss(self, prediction, b, counts):
        cfg = self.config
        scores = torch.cat((prediction['scores'].float(),
            (prediction['score_sum'].float() / self.module.factor_weights.sum())[:, None]), dim=1)
        valid = b['scores_valid']
        safe = torch.where(valid, b['scores_target'].float(), torch.zeros_like(scores))
        score_error = F.smooth_l1_loss(scores, safe, beta=cfg.smooth_l1_beta, reduction='none') * valid
        logits = prediction['mask_logits'].float()
        mv = b['mask_valid']
        target = torch.where(mv, b['mask_target'].float(), torch.zeros_like(logits))
        pixels = mv.sum((2, 3))
        mask_bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * mv).sum((2, 3)) / pixels.clamp_min(1)
        p = logits.sigmoid()
        positive = target.sum((2, 3))
        dice = 1 - (2 * (p * target * mv).sum((2, 3)) + 1e-6) / ((p + target).mul(mv).sum((2, 3)) + 1e-6)
        per_mask = (mask_bce + torch.where(positive > 0, dice, 0.)) * (pixels > 0)
        classes = b['image_class'].long() if cfg.class_balanced else torch.zeros_like(b['image_class']).long()
        score_n = torch.stack([score_error[classes == c].sum(0) for c in range(2)])
        mask_n = torch.stack([per_mask[classes == c].sum(0) for c in range(2)])
        score_factors = self._group_mean(score_n, counts[:10].view(2, 5).to(scores.dtype))
        mask_factors = self._group_mean(mask_n, counts[10:18].view(2, 4).to(scores.dtype))
        score_loss = score_factors[:4].mean() + cfg.sum_weight * score_factors[4]
        mask_loss = mask_factors.mean()
        c_loss = logits.sum() * 0.
        for i in range(len(logits)):
            pos = mv[i, 0] & (target[i, 0] > .5)
            eligible,positive_count,negative_count=b['_c_aux_meta031'][i]
            if not eligible:continue
            neg = mv[i, 0] & ~pos
            c = logits[i, 0]
            positive_bce = F.softplus(-c[pos]).mean()
            if negative_count:
                hard = c[neg].topk(min(cfg.c_aux_hard_pixels,negative_count),sorted=False).values
                balanced_bce = .5 * (positive_bce + F.softplus(hard).mean())
            else:
                balanced_bce = positive_bce
            pc = p[i, 0]
            tp, fp, fn = pc[pos].sum(), pc[neg].sum(), (1 - pc[pos]).sum()
            c_loss = c_loss + balanced_bce + 1 - (tp + 1e-6) / (tp + .7 * fp + .3 * fn + 1e-6)
        c_loss = c_loss / counts[18].to(logits.dtype).clamp_min(1)
        components = torch.stack((score_loss, mask_loss, c_loss))
        loss = cfg.score_weight * score_loss + cfg.mask_weight * mask_loss + cfg.c_aux_weight * c_loss
        # DDP averages gradients. Local sums divided by GLOBAL denominators
        # must be multiplied by world_size, including accumulation no_sync.
        return loss * self.world_size, components

    def _skip(self, reason, counts, loss_components):
        self.optimizer.zero_grad(set_to_none=True)
        self.skipped_updates += 1
        self._at_boundary = True
        if self.scaler.is_enabled() and reason.startswith('nonfinite_'):
            self.scaler.scale(torch.zeros((), device=self.device))
            self.scaler.update(new_scale=self.scaler.get_scale() * self.scaler.get_backoff_factor())
        return dict(updated=False, reason=reason, successful_updates=self.successful_updates,
                    attempted_updates=self.attempted_updates, skipped_updates=self.skipped_updates, global_counts=counts.cpu().tolist(),
                    loss_components=loss_components.cpu().tolist())

    def run_update(self, microbatches):
        if not self._at_boundary:
            raise RuntimeError("previous update did not finish; recover from a boundary checkpoint")
        timing=self.config.timing_enabled
        host_started=time.perf_counter();events={}
        def mark(name):
            if timing and self.device.type=='cuda':
                event=torch.cuda.Event(enable_timing=True);event.record(torch.cuda.current_stream(self.device));events[name]=event
        mark('start')
        batches = self._prepare(microbatches)
        prepared_host=time.perf_counter();mark('prepared')
        counts = self._counts(batches)
        counted_host=time.perf_counter();mark('counted')
        self.attempted_updates += 1
        self._at_boundary = False
        self.optimizer.zero_grad(set_to_none=True)
        components = torch.zeros(3, device=self.device, dtype=torch.float64)
        if not bool(counts[:18].any()):
            return self._skip('no_observed_targets', counts, components)
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        self.model.train()
        amp_dtype = torch.bfloat16 if self.config.precision == 'bf16' else torch.float16
        for index, b in enumerate(batches):
            sync = self.model.no_sync() if isinstance(self.model, DDP) and index + 1 < len(batches) else nullcontext()
            with sync:
                with torch.autocast(self.device.type, dtype=amp_dtype, enabled=self.config.precision != 'fp32'):
                    prediction = self.model(b['image'],b['feature_valid'],return_masks=True,spatial_shapes=b['spatial_shapes'],
                        **({'_validation_token':b['_validation_token']} if '_validation_token' in b else {}))
                # Regression and BCE/Dice reductions run FP32; 030 itself also
                # disables autocast for raw patch packing and pixel decoding.
                with torch.autocast(self.device.type, enabled=False):
                    loss, part = self._loss(prediction, b, counts)
                if not self._all_true(torch.isfinite(loss)):
                    # Complete any active DDP reducer transaction on every
                    # rank before discarding this window. No optimizer sees
                    # these gradients, but the next update remains usable.
                    self.scaler.scale(loss).backward()
                    return self._skip('nonfinite_loss_consensus', counts, components)
                components += part.detach().double()
                self.scaler.scale(loss).backward()
        backward_host=time.perf_counter();mark('backward_complete')
        self.scaler.unscale_(self.optimizer)
        parameters = [p for p in self.module.parameters() if p.grad is not None]
        # A finite pre-clip global norm implies every gradient is finite.
        # Finite positive max_norm gives a clipping coefficient in[0,1], so
        # clipping cannot turn a finite gradient into inf/NaN. This replaces
        # two full gradient scans while preserving the update/skip decision.
        norm=nn.utils.clip_grad_norm_(parameters,self.config.max_grad_norm,error_if_nonfinite=False)
        if not self._all_true(torch.isfinite(norm)):
            return self._skip('nonfinite_gradient_or_norm_consensus',counts,components)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.successful_updates += 1
        validate_counters(self)
        finite_parameters = finite_tensors031(list(self.module.parameters()))
        if not self._all_true(finite_parameters): raise RuntimeError('nonfinite updated model parameters; restore boundary checkpoint')
        self._at_boundary = True
        self.optimizer.zero_grad(set_to_none=True)
        self._all_sum(components)
        result = dict(updated=True, successful_updates=self.successful_updates,
            attempted_updates=self.attempted_updates, skipped_updates=self.skipped_updates, global_counts=counts.cpu().tolist(),
            loss_components=dict(score=components[0].item(), mask=components[1].item(), c_aux=components[2].item()),
            loss=float(components @ components.new_tensor([self.config.score_weight, self.config.mask_weight, self.config.c_aux_weight])),
            gradient_norm=float(norm), learning_rate=self.optimizer.param_groups[0]['lr'],
            finite_gradient_consensus=True, finite_postclip_consensus=True, finite_parameter_consensus=True,
            finite_postclip_method='finite_preclip_global_norm_and_clip_coefficient_in_zero_one',
            finite_parameter_method='foreach_infinity_norm_every_update', precision=self.config.precision, scaler_enabled=self.scaler.is_enabled())
        mark('finished')
        if timing:
            if events:events['finished'].synchronize()
            from pipeline_runtime_031 import transfer_metrics031
            device_intervals={}
            for a,z in [('start','prepared'),('prepared','counted'),('counted','backward_complete'),('backward_complete','finished'),('start','finished')]:
                if events:device_intervals[a+'_to_'+z+'_seconds']=events[a].elapsed_time(events[z])/1000.
            result['timing_031']=dict(enabled=True,host_update_seconds=time.perf_counter()-host_started,
                prepare_host_seconds=prepared_host-host_started,count_host_seconds=counted_host-prepared_host,
                forward_loss_backward_host_seconds=backward_host-counted_host,main_stream_intervals=device_intervals,
                transfer=[transfer_metrics031(b) for b in microbatches],
                explicit_end_synchronization=bool(events),per_update_parameter_digest_performed=False,
                scope='host and device timelines overlap; not additive; timing enabled for bounded QA')
        else:result['timing_031']=dict(enabled=False,explicit_end_synchronization=False,per_update_parameter_digest_performed=False)
        if self.device.type == 'cuda':
            result.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return result

    def save_checkpoint(self, path, cursor, binding):
        error = None
        try:
            if not self._at_boundary:
                raise ValueError("checkpoint only at completed accumulation/update boundary")
            if not isinstance(binding, Mapping) or not binding:
                raise ValueError("explicit nonempty data/transform binding required")
            canonical_digest(binding)
            canonical_digest(cursor)
            validate_counters(self)
        except Exception as exc:
            error = str(exc)
        self._agree_errors(error)
        local = dict(rank=self.rank, rng=_rng_state(self.device), cursor=cursor,
                     binding_digest=canonical_digest(binding), successful_updates=self.successful_updates,
                     attempted_updates=self.attempted_updates, skipped_updates=self.skipped_updates)
        ranks = [local]
        if self.distributed:
            ranks = [None] * self.world_size
            dist.all_gather_object(ranks, local)
        if len({r['binding_digest'] for r in ranks}) != 1 or len({r['successful_updates'] for r in ranks}) != 1 or len({canonical_digest(r['cursor']) for r in ranks}) != 1 or len({(r['attempted_updates'],r['skipped_updates']) for r in ranks}) != 1:
            raise ValueError("ranks disagree on checkpoint binding or update counter")
        error = None
        if self.rank == 0:
            try:
                checkpoint = dict(schema=CHECKPOINT_SCHEMA, loss_schema=LOSS_SCHEMA,
                    model_metadata=self.module.architecture_metadata(), engine_config=asdict(self.config),
                    model_state=_cpu_tree(self.module.state_dict()), optimizer_state=_cpu_tree(self.optimizer.state_dict()),
                    scheduler_state=self.scheduler.state_dict(), scaler_state=self.scaler.state_dict(),
                    optimizer_type=type(self.optimizer).__qualname__, scheduler_type=type(self.scheduler).__qualname__,
                    world_size=self.world_size, ranks=ranks, binding=dict(binding), binding_digest=canonical_digest(binding),
                    successful_updates=self.successful_updates, attempted_updates=self.attempted_updates,
                    skipped_updates=self.skipped_updates, boundary=True)
                path = Path(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError(f'checkpoint is immutable and already exists: {path}')
                temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
                try:
                    with temporary.open('xb') as handle:
                        torch.save(checkpoint, handle)
                        handle.flush()
                        os.fsync(handle.fileno())
                    # link() atomically publishes without replacing a racing
                    # writer's destination, unlike replace()/rename().
                    os.link(temporary, path)
                    directory_fd = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                finally:
                    if temporary.exists():
                        temporary.unlink()
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        self._agree_errors(error)
        return dict(path=str(path), successful_updates=self.successful_updates,
                    binding_digest=canonical_digest(binding), schema=CHECKPOINT_SCHEMA)

    def load_checkpoint(self, path, binding, *, expected_ref):
        saved, error = None, None
        try:
            if not self._at_boundary:
                raise ValueError("cannot resume during an unfinished update")
            raw = _read_checkpoint_bytes(path, expected_ref)
            saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            expected = dict(schema=CHECKPOINT_SCHEMA, loss_schema=LOSS_SCHEMA, world_size=self.world_size,
                model_metadata=self.module.architecture_metadata(), engine_config=asdict(self.config),
                optimizer_type=type(self.optimizer).__qualname__, scheduler_type=type(self.scheduler).__qualname__, boundary=True)
            for key, value in expected.items():
                if saved.get(key) != value:
                    raise ValueError(f'checkpoint contract mismatch: {key}')
            if saved.get('binding_digest') != canonical_digest(binding) or saved.get('binding') != dict(binding):
                raise ValueError("checkpoint data/transform binding mismatch")
            if canonical_digest(saved['binding']) != saved['binding_digest']:
                raise ValueError("checkpoint binding digest is corrupt")
            if len(saved['ranks']) != self.world_size or saved['ranks'][self.rank]['rank'] != self.rank:
                raise ValueError("checkpoint per-rank RNG/cursor layout mismatch")
            _validate_model_state(self.module, saved['model_state'])
            a,u,k=(saved.get('attempted_updates'),saved.get('successful_updates'),saved.get('skipped_updates'))
            if any(type(v) is not int or v<0 for v in (a,u,k)) or a!=u+k:
                raise ValueError('saved counter arithmetic mismatch')
            if saved['scheduler_state'].get('last_epoch')!=u:
                raise ValueError('saved successful-update scheduler clock mismatch')
            for row in saved['ranks']:
                if row.get('successful_updates')!=u or row.get('attempted_updates')!=a or row.get('skipped_updates')!=k:
                    raise ValueError('saved per-rank counter mismatch')
            if len({canonical_digest(row['cursor']) for row in saved['ranks']})!=1:
                raise ValueError('saved per-rank cursor mismatch')
            expected_groups=self.optimizer.state_dict()['param_groups']
            groups=saved['optimizer_state'].get('param_groups')
            if not isinstance(groups,list) or len(groups)!=len(expected_groups):raise ValueError('optimizer group mismatch')
            for group,expected_group in zip(groups,expected_groups):
                if group.get('params')!=expected_group['params']:raise ValueError('optimizer parameter layout mismatch')
                for key,value in expected_group.items():
                    if key not in ('lr','initial_lr') and group.get(key)!=value:raise ValueError('optimizer config mismatch:'+key)
                expected_lr=self.config.learning_rate*self._lr_multiplier(u)
                if not math.isclose(group.get('lr',float('nan')),expected_lr,rel_tol=1e-12,abs_tol=1e-15):raise ValueError('optimizer LR/scheduler mismatch')
            states=saved['optimizer_state'].get('state')
            ids=set(pid for group in groups for pid in group['params'])
            if not isinstance(states,dict) or not set(states)<=ids:raise ValueError('optimizer state IDs mismatch')
            flat_params=list(self.module.parameters())
            for pid,state in states.items():
                if set(state)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('AdamW state fields mismatch')
                parameter=flat_params[pid]
                for field in ('exp_avg','exp_avg_sq'):
                    value=state[field]
                    if not isinstance(value,torch.Tensor) or value.shape!=parameter.shape or value.dtype!=parameter.dtype or not bool(torch.isfinite(value).all()):raise ValueError('invalid AdamW moment')
                step=state['step']
                if not isinstance(step,torch.Tensor) or step.numel()!=1 or not bool(torch.isfinite(step).all()) or float(step)!=u:raise ValueError('AdamW successful step mismatch')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        self._agree_errors(error)
        self.module.load_state_dict(saved['model_state'], strict=True)
        self.optimizer.load_state_dict(saved['optimizer_state'])
        self.scheduler.load_state_dict(saved['scheduler_state'])
        self.scaler.load_state_dict(saved['scaler_state'])
        self.successful_updates = saved['successful_updates']
        self.attempted_updates = saved['attempted_updates']
        self.skipped_updates = saved['skipped_updates']
        validate_counters(self)
        if self.scheduler.last_epoch != self.successful_updates:
            raise ValueError('scheduler must count successful optimizer updates')
        self.optimizer.zero_grad(set_to_none=True)
        _restore_rng(saved['ranks'][self.rank]['rng'], self.device)
        return saved['ranks'][self.rank]['cursor']


def _model_types():
    from task_cnn_033 import TaskCNN033, TaskCNNConfig
    return TaskCNN033, TaskCNNConfig


def build_engine(model_config, factor_weights, device, config=None):
    Model, Config = _model_types()
    if isinstance(model_config, dict):
        model_config = Config(**model_config)
    return TrainingEngine030(Model(factor_weights, model_config), device, config)


def load_inference_model_030(path, expected_ref, expected_binding, device='cpu'):
    """Inference-only strict grayscale CNN checkpoint load, bound to exact bytes."""
    raw = _read_checkpoint_bytes(path, expected_ref)
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if saved.get('schema') != CHECKPOINT_SCHEMA or saved.get('loss_schema') != LOSS_SCHEMA or saved.get('boundary') is not True:
        raise ValueError('030 inference checkpoint schema mismatch')
    if not isinstance(expected_binding, Mapping) or not expected_binding:
        raise ValueError('inference requires explicit binding')
    if saved.get('binding') != dict(expected_binding) or saved.get('binding_digest') != canonical_digest(expected_binding):
        raise ValueError('inference checkpoint binding mismatch')
    metadata=saved['model_metadata']
    if metadata.get('schema')!='task_cnn_033_v1' or metadata.get('initialization')!='random_only':
        raise ValueError('CNN030 random-only metadata required')
    Model,Config=_model_types()
    with torch.random.fork_rng(devices=[]): model=Model(metadata['factor_weights'],Config(**metadata['config']))
    if model.architecture_metadata()!=metadata: raise ValueError('canonical model metadata differs')
    _validate_model_state(model,saved['model_state'])
    model.load_state_dict(saved['model_state'],strict=True)
    model=model.to(device).eval();model._checkpoint_ref=dict(expected_ref);model._transform_ref=expected_binding.get('transform_ref')
    return model,dict(checkpoint_ref=dict(expected_ref),binding=saved['binding'],model_metadata=metadata,
                      schema=CHECKPOINT_SCHEMA,successful_updates=saved['successful_updates'])
