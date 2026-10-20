"""Bounded shape-aware batching and explicit asynchronous H2D for whole ROI.

Callers supply ONLY their remaining per-rank indices. A saved old cursor must
never be applied to a newly sorted plan. Freeze the returned plan and persist
its digest plus next_batch when adopting it in a production checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import torch
from collections import Counter

MODEL_KEYS = ('image', 'feature_valid', 'scores_target', 'scores_valid',
              'mask_target', 'mask_valid', 'image_class')


def _shape(shapes, index):
    value = shapes[index] if index in shapes else shapes[str(index)]
    h, w = value
    if type(h) is not int or type(w) is not int or min(h, w) <= 0:
        raise ValueError('positive integer H/W required')
    return h, w


def _cost(batch, shapes):
    values = [_shape(shapes, i) for i in batch]
    return len(batch) * max(h for h, w in values) * max(w for h, w in values)


def _pack_window(indices, shapes, batch_size):
    """Greedily group similar canvases; deterministic and exact membership."""
    remaining = list(indices)
    order = {index: pos for pos, index in enumerate(indices)}
    batches = []
    while remaining:
        first = max(remaining, key=lambda i: (_shape(shapes, i)[0] * _shape(shapes, i)[1], -order[i]))
        batch = [first]
        remaining.remove(first)
        while remaining and len(batch) < batch_size:
            h = max(_shape(shapes, i)[0] for i in batch)
            w = max(_shape(shapes, i)[1] for i in batch)
            # Added dense work minus the actual candidate canvas. This favors
            # matching both dimensions, not area alone (portrait vs landscape).
            def score(i):
                ih, iw = _shape(shapes, i)
                return ((len(batch) + 1) * max(h, ih) * max(w, iw)
                        - len(batch) * h * w - ih * iw, order[i])
            item = min(remaining, key=score)
            batch.append(item)
            remaining.remove(item)
        batches.append(batch)
    return sorted(batches, key=lambda b: (-_cost(b, shapes), tuple(order[i] for i in b)))


def build_paired_bucket_plans(indices_by_rank, shapes_by_rank, batch_size, window_batches=16):
    """Return equal-slot plans without swapping samples between DDP ranks.

    Each bounded full window is packed then cost-sorted, pairing costly rank0
    batches with costly rank1 batches. Original residual tails stay at the end.
    A candidate is used only if the paired dense-pixel proxy does not increase.
    This is a proxy, not a promise of lower measured training wall time.
    """
    if batch_size not in (4, 8) or type(window_batches) is not int or window_batches < 1:
        raise ValueError('batch4/8 and positive window_batches required')
    if len(indices_by_rank) != 2 or len(shapes_by_rank) != 2:
        raise ValueError('exactly two ranks required')
    ids = [list(x) for x in indices_by_rank]
    if len(ids[0]) != len(ids[1]) or not ids[0]:
        raise ValueError('nonempty equal remaining shard lengths required')
    for row in ids:
        if any(type(i) is not int or i < 0 for i in row) or len(set(row)) != len(row):
            raise ValueError('unique nonnegative integer indices required per rank')
    # Indices may refer to separate rank-local datasets. Global sample-ID
    # disjointness is checked and recorded by the caller using its bound index.
    plans = [[], []]
    decisions = []
    full_length = (len(ids[0]) // batch_size) * batch_size
    span = batch_size * window_batches
    for start in range(0, full_length, span):
        stop = min(start + span, full_length)
        windows = [row[start:stop] for row in ids]
        original = [[row[i:i + batch_size] for i in range(0, len(row), batch_size)] for row in windows]
        candidate = [_pack_window(windows[r], shapes_by_rank[r], batch_size) for r in range(2)]
        def paired_cost(p):
            return sum(max(_cost(p[0][i], shapes_by_rank[0]), _cost(p[1][i], shapes_by_rank[1]))
                       for i in range(len(p[0])))
        old_cost, new_cost = paired_cost(original), paired_cost(candidate)
        accepted = new_cost <= old_cost
        selected = candidate if accepted else original
        for r in range(2):
            plans[r].extend(selected[r])
        decisions.append(dict(start=start, stop=stop, accepted=accepted,
                              original_paired_pixel_cost=old_cost,
                              candidate_paired_pixel_cost=new_cost))
    if full_length < len(ids[0]):
        for r in range(2):
            plans[r].append(ids[r][full_length:])
    for r in range(2):
        if Counter(i for batch in plans[r] for i in batch) != Counter(ids[r]):
            raise AssertionError('coverage changed')
    if [len(b) for b in plans[0]] != [len(b) for b in plans[1]]:
        raise AssertionError('DDP batch lengths differ')
    payload = dict(schema='remaining_rank_shape_bucket_plan_031_v1',
                   batch_size=batch_size, window_batches=window_batches,
                   indices_by_rank=plans, input_remaining_indices_by_rank=ids,
                   shapes_by_rank=[{str(i): list(_shape(shapes_by_rank[r], i)) for i in ids[r]} for r in range(2)],
                   exact_remaining_coverage=True, cross_rank_membership_changed=False,
                   old_cursor_must_not_index_new_plan=True, window_decisions=decisions)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return dict(payload, plan_sha256=hashlib.sha256(canonical).hexdigest())


class PlannedBatchSampler031:
    """Resume only by this exact plan digest and an explicit next-batch index."""
    def __init__(self, plan, rank, *, next_batch=0, expected_plan_sha256=None):
        digest = plan['plan_sha256']
        raw = {k: v for k, v in plan.items() if k != 'plan_sha256'}
        actual = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if actual != digest or (expected_plan_sha256 is not None and expected_plan_sha256 != digest):
            raise ValueError('frozen batch plan identity mismatch')
        if type(rank) is not int or rank not in (0, 1) or type(next_batch) is not int or not 0 <= next_batch <= len(plan['indices_by_rank'][rank]):
            raise ValueError('invalid rank or next_batch')
        self.batches = tuple(tuple(batch) for batch in plan['indices_by_rank'][rank][next_batch:])
        self.plan_sha256 = digest
    def all_batches(self):
        return tuple(tuple(x) for x in self.batches)
    def __iter__(self):
        return iter([list(x) for x in self.batches])
    def __len__(self):
        return len(self.batches)



def build_epoch_plan(records, world_size, batch_size, seed, epoch, window_batches=16, scale=1.5):
    """Frozen exact epoch plan using already-bound native shape metadata only.

    Native dimensions are a conservative tensor-shape proxy, not actual ROI
    bounds. Rank membership is the original seeded strided permutation. Only
    bounded within-rank windows change order. Resume must use this plan's hash.
    """
    if world_size != 2 or type(world_size) is not int or type(seed) is not int or type(epoch) is not int or epoch < 1:
        raise ValueError('two ranks, integer seed and positive epoch required')
    if type(scale) not in (int,float) or not math.isfinite(scale) or scale < 1:
        raise ValueError('finite scale at least one required')
    if not records or len(records)%world_size:
        raise ValueError('nonempty evenly divisible immutable records required')
    ids=[];shapes={};metadata=[]
    for i,row in enumerate(records):
        sid=row['sample_id'];hw=row['native_shape_hw']
        if not isinstance(sid,str) or not sid or len(hw)!=2 or any(type(v) is not int or v<=0 for v in hw):
            raise ValueError('bound source ID and integer native H/W required')
        ids.append(sid);shapes[i]=tuple(4*math.ceil(math.ceil(v*scale)/4) for v in hw)
        metadata.append([sid,hw,row.get('split'),row.get('image_class')])
    if len(set(ids))!=len(ids):raise ValueError('duplicate sample IDs')
    order=torch.randperm(len(records),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    shards=[order[r::world_size] for r in range(world_size)]
    plan=build_paired_bucket_plans(shards,[shapes,shapes],batch_size,window_batches)
    plan.pop('plan_sha256')
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    plan.update(schema='grayscale_cnn_epoch_shape_plan_031_v1',epoch=epoch,seed=seed,world_size=world_size,
        record_count=len(records),record_ID_shape_order_sha256=digest(metadata),scale=float(scale),
        shape_source='native_shape_hw_scaled_proxy_not_actual_ROI',actual_ROI_array_read=False,
        original_global_permutation_sha256=digest(order),rank_sample_ID_set_sha256=[digest(sorted(ids[i] for i in row)) for row in shards],
        rank_ordered_sample_ID_sha256=[digest([ids[i] for batch in row for i in batch]) for row in plan['indices_by_rank']],
        exact_epoch_coverage=True,no_sample_duplicate_or_omission=True,cross_rank_membership_changed=False,
        requested_next_cursor='next_batch into this exact plan only; never a cursor from another ordering')
    plan['plan_sha256']=digest(plan)
    return plan
