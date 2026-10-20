"""Batched detached score collection; no mask decoder, native metrics or PNGs.

The dataset still supplies its unchanged whole-gray-ROI transform. Collation
copies only image/ROI tensors and small identity metadata; mask tensors/native
RGB do not travel to the model. Output is the evaluate_030 readout contract used
by the train-only probability fit, with canonical float64/Python fsum weights.
"""
import math
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

FACTORS = ('C', 'F', 'G', 'D')


def collate_scores_031(items):
    """Spawn-picklable whole-image collation, no targets/native payload transfer."""
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError('NONEMPTY_SCORE_ITEMS_REQUIRED')
    shapes = []
    for item in items:
        image, roi = item['image'], item['feature_valid']
        if (not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 1
                or min(image.shape) < 1 or image.device.type != 'cpu' or not image.is_floating_point()
                or image.dtype != items[0]['image'].dtype or not isinstance(roi, torch.Tensor)
                or roi.device.type != 'cpu' or roi.dtype != torch.bool or roi.shape != image.shape):
            raise ValueError('CPU_GRAY_IMAGE_BOOLEAN_ROI_REQUIRED')
        shapes.append(tuple(image.shape[-2:]))
    height, width = max(h for h, w in shapes), max(w for h, w in shapes)
    image = torch.zeros((len(items), 1, height, width), dtype=items[0]['image'].dtype)
    roi = torch.zeros_like(image, dtype=torch.bool)
    for i, (item, (h, w)) in enumerate(zip(items, shapes)):
        image[i, :, :h, :w].copy_(item['image'])
        roi[i, :, :h, :w].copy_(item['feature_valid'])
    return dict(image=image, feature_valid=roi, spatial_shapes=torch.tensor(shapes, dtype=torch.int64),
                sample_ids=[item['sample_id'] for item in items],
                image_class=[int(item['image_class']) for item in items],
                ancestor_groups=[list(item['ancestor_groups']) for item in items])


def _source_targets(record):
    targets = list(record['factor_target'])
    total = record['sum_target']
    if len(targets) != 4 or type(record['image_class']) is not int or record['image_class'] not in (0, 1):
        raise ValueError('BOUND_FOUR_TARGETS_BINARY_CLASS_REQUIRED')
    if record['image_class'] == 0 and (targets[0] is not None or total is not None):
        raise ValueError('NEGATIVE_C_SUM_TARGETS_MUST_BE_NULL')
    if any(v is not None and (not math.isfinite(float(v)) or not 0 <= float(v) <= 1) for v in targets):
        raise ValueError('OBSERVED_TARGETS_MUST_BE_FINITE_NORMALIZED')
    if total is not None and not math.isfinite(float(total)):
        raise ValueError('OBSERVED_SUM_MUST_BE_FINITE')
    return targets, total


@torch.inference_mode()
def readout_scores(module, dataset, *, device, precision, checkpoint_ref, transform_ref,
                   batch_size=4, workers=0, worker_init_fn=None, loader_multiprocessing_context=None,
                   pin_memory=True, prefetch_factor=1, channels_last=False):
    """Return (legacy-compatible numerical readout, score-only diagnostics).

    No calibration is fit here. Unequal final per-rank batch sizes are safe:
    the unwrapped module performs independent inference, then small rows are
    gathered once and sorted by source ID, as in evaluate_030. All GPU speed or
    memory benefits require actual bounded measurement; none is assumed here.
    """
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda') or precision not in ('fp32', 'bf16', 'fp16'):
        raise ValueError('EXPLICIT_SUPPORTED_DEVICE_AND_PRECISION_REQUIRED')
    if type(batch_size) is not int or batch_size not in (1, 4, 8):
        raise ValueError('EXPLICIT_SCORE_BATCH1_4_OR8_REQUIRED')
    if type(workers) is not int or workers < 0 or type(prefetch_factor) is not int or prefetch_factor not in (1, 2):
        raise ValueError('NONNEGATIVE_WORKERS_BOUNDED_PREFETCH_REQUIRED')
    if type(pin_memory) is not bool or type(channels_last) is not bool:
        raise ValueError('EXPLICIT_LAYOUT_AND_PIN_FLAGS_REQUIRED')
    if workers and (loader_multiprocessing_context != 'spawn' or worker_init_fn is None):
        raise ValueError('THREADSAFE031_READOUT_REQUIRES_SPAWN_AND_WORKER_INIT')
    if isinstance(module, torch.nn.parallel.DistributedDataParallel):
        raise ValueError('UNWRAPPED_MODEL_REQUIRED_FOR_UNEVEN_INFERENCE_SHARDS')
    if dataset.split not in ('train', 'validation') or not len(dataset) or len(dataset.records) != len(dataset):
        raise ValueError('BOUND_NONEMPTY_DATASET_MEMBERSHIP_REQUIRED')
    weights = [float(dataset.bundle.weights[f]) for f in FACTORS]
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError('FOUR_FINITE_POSITIVE_FIXED_WEIGHTS_REQUIRED')
    model_weights = module.factor_weights.detach().float().cpu()
    if model_weights.shape != (4,) or not torch.equal(model_weights, torch.tensor(weights, dtype=torch.float32)):
        raise ValueError('MODEL_AND_SOURCE_FIXED_WEIGHTS_DIFFER')
    expected_ids = [r['sample_id'] for r in dataset.records]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError('UNIQUE_BOUND_DATASET_IDS_REQUIRED')
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    indices = list(range(rank, len(dataset), world))
    loader = DataLoader(dataset, batch_size=batch_size, sampler=indices, num_workers=workers,
        generator=torch.Generator().manual_seed(24000+rank), collate_fn=collate_scores_031,
        worker_init_fn=worker_init_fn, pin_memory=pin_memory,
        **({'prefetch_factor':prefetch_factor, 'multiprocessing_context':loader_multiprocessing_context} if workers else {}))
    module.eval()
    dtype = {'fp32':torch.float32, 'bf16':torch.bfloat16, 'fp16':torch.float16}[precision]
    local = []; actual_batches = []; cursor = 0; started = time.perf_counter()
    iterator = iter(loader)
    try:
        for batch in iterator:
            n = len(batch['sample_ids'])
            selected = indices[cursor:cursor+n]
            if batch['sample_ids'] != [expected_ids[i] for i in selected] or not n:
                raise ValueError('READOUT_SOURCE_ID_ORDER_DIFFERS')
            image = batch['image'].to(device, non_blocking=True,
                memory_format=torch.channels_last if channels_last else torch.contiguous_format)
            roi = batch['feature_valid'].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=precision != 'fp32'):
                prediction = module(image, roi, return_masks=False, spatial_shapes=batch['spatial_shapes'])
            if set(prediction) != {'scores', 'score_sum'}:
                raise ValueError('SCORE_ONLY_MODEL_OUTPUT_REQUIRED')
            scores = prediction['scores'].detach().float().cpu()
            sums = prediction['score_sum'].detach().float().cpu()
            if (scores.shape != (n,4) or sums.shape != (n,) or not bool(torch.isfinite(scores).all())
                    or not bool(((scores>=0)&(scores<=1)).all()) or not bool(torch.isfinite(sums).all())):
                raise ValueError('FINITE_FOUR_FACTOR_SCORE_OUTPUT_REQUIRED')
            for j, index in enumerate(selected):
                record = dataset.records[index]
                if (batch['image_class'][j] != record['image_class']
                        or batch['ancestor_groups'][j] != list(record['ancestor_groups'])
                        or record.get('split',dataset.split) != dataset.split):
                    raise ValueError('READOUT_SOURCE_CLASS_ANCESTRY_OR_SPLIT_DIFFERS')
                values = scores[j].tolist()
                expected_raw = float((scores[j]*model_weights).sum())
                if not math.isclose(float(sums[j]),expected_raw,abs_tol=2e-6,rel_tol=2e-6):
                    raise ValueError('SCORE_SUM_DRIFT')
                targets, sum_target = _source_targets(record)
                local.append(dict(sample_id=record['sample_id'], image_class=record['image_class'],
                    ancestor_groups=list(record['ancestor_groups']), scores=values,
                    score_sum=math.fsum(values[k]*weights[k] for k in range(4)),
                    targets=targets, sum_target=sum_target))
            cursor += n; actual_batches.append(n)
    finally:
        if hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
    if cursor != len(indices):
        raise ValueError('EXACT_LOCAL_READOUT_COVERAGE_REQUIRED')
    shards = [None]*world
    payload = dict(rows=local,rank=rank,images=len(local),actual_batches=actual_batches,
                   observed_readout_wall_seconds=time.perf_counter()-started)
    if dist.is_initialized():dist.all_gather_object(shards,payload)
    else:shards=[payload]
    rows = sorted([row for shard in shards for row in shard['rows']],key=lambda row:row['sample_id'])
    if len(rows) != len(dataset) or [r['sample_id'] for r in rows] != sorted(expected_ids):
        raise ValueError('READOUT_EXACT_BOUND_MEMBERSHIP_REQUIRED')
    readout = dict(scores=[r['scores'] for r in rows], score_sum=[r['score_sum'] for r in rows],
        image_class=[r['image_class'] for r in rows], sample_ids=[r['sample_id'] for r in rows],
        ancestor_groups=[r['ancestor_groups'] for r in rows], split=dataset.split,
        checkpoint_ref=checkpoint_ref, transform_ref=transform_ref, inference_precision=precision,
        targets=[r['targets'] for r in rows], target_mask=[[v is not None for v in r['targets']] for r in rows],
        sum_target=[r['sum_target'] for r in rows], sum_mask=[r['sum_target'] is not None for r in rows])
    diagnostics = dict(status='PASS_COMPLETE_DETACHED_SCORE_ONLY_READOUT_031', images=len(rows),
        class_counts={str(c):sum(r['image_class']==c for r in rows) for c in (0,1)},
        checkpoint_ref=checkpoint_ref, transform_ref=transform_ref, inference_precision=precision,
        batch_size=batch_size, rank_counts=[{k:v for k,v in shard.items() if k!='rows'} for shard in shards],
        native_mask_metrics_computed=False, mask_decoder_executed=False, PNG_export_performed=False,
        probability_fit_performed=False, original_dataset_geometry_preserved=True,
        execution=module.execution_metadata_031() if hasattr(module,'execution_metadata_031') else None,
        throughput_claim='code path only until bound actual device measurement; not a full90k guarantee')
    return readout, diagnostics
