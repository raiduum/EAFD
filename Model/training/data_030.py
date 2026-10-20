"""Current whole-ROI batching, disjoint DDP sampling and checkpoint byte verification. No legacy data loaders."""

from __future__ import annotations

import hashlib

import math

import os

from pathlib import Path

import stat

import torch

from torch.utils.data import Sampler

def require(ok, message):
    if not ok:
        raise ValueError(message)

def raw_pin(path, expected=None, *, return_raw=False):
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink(),
            'CANONICAL_REGULAR_FILE_REQUIRED')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    digest, total, chunks = hashlib.sha256(), 0, []
    def identity(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), 'REGULAR_FILE_REQUIRED')
        while True:
            block = os.read(fd, 8*1024*1024)
            if not block:
                break
            total += len(block); digest.update(block)
            if return_raw:
                chunks.append(block)
        require(identity(before) == identity(os.fstat(fd)) == identity(path.lstat()),
                'FILE_CHANGED_DURING_STABLE_READ')
    finally:
        os.close(fd)
    ref = dict(path=str(path), sha256=digest.hexdigest(), bytes=total)
    if expected is not None:
        require(ref['sha256'] == expected['sha256'] and ref['bytes'] == expected['bytes'],
                'RAW_SHA_OR_BYTES_DIFFER')
    return (ref, b''.join(chunks)) if return_raw else ref

def batch_whole_roi(items, device='cpu'):
    """Make ONE real B-image tensor, padding only bottom/right batch space.

    The model sees B images in one forward. These images are never spatial
    tiles. Each original geometry is carried in spatial_shapes, so context
    pooling cannot move its bins when a larger unrelated image joins the batch.
    Batch padding is zero RGB, false ROI, false factor validity, and therefore
    has no authority in model pooling, attention, supervision or metrics.
    """
    require(isinstance(items, (list, tuple)) and len(items)>0, 'NONEMPTY_WHOLE_ROI_BATCH_REQUIRED')
    shapes=[]
    for item in items:
        image=item['image'];h,w=image.shape[-2:]
        require(image.ndim==3 and image.shape[0]==1 and image.is_floating_point(), 'FLOAT_CHW_GRAYSCALE_REQUIRED')
        require(item['feature_valid'].shape==(1,h,w) and item['feature_valid'].dtype==torch.bool, 'MATCHED_BOOLEAN_ROI_REQUIRED')
        require(item['mask_target'].shape==item['mask_valid'].shape==(4,h,w) and item['mask_valid'].dtype==torch.bool, 'MATCHED_FACTOR_MASK_VALIDITY_REQUIRED')
        require(item['scores_target'].shape==item['scores_valid'].shape==(5,) and item['scores_valid'].dtype==torch.bool, 'FIVE_SCORE_FIELDS_REQUIRED')
        require(image.device.type=='cpu' and item['feature_valid'].device.type=='cpu', 'COLLATE_CPU_ITEMS_BEFORE_DEVICE_TRANSFER')
        require(image.dtype==items[0]['image'].dtype and item['mask_target'].dtype==items[0]['mask_target'].dtype, 'CONSISTENT_BATCH_STORAGE_DTYPES_REQUIRED')
        shapes.append((h,w))
    height=max(h for h,w in shapes);width=max(w for h,w in shapes);size=len(items)
    result=dict(image=torch.zeros((size,1,height,width),dtype=items[0]['image'].dtype),
        feature_valid=torch.zeros((size,1,height,width),dtype=torch.bool),
        mask_target=torch.zeros((size,4,height,width),dtype=items[0]['mask_target'].dtype),
        mask_valid=torch.zeros((size,4,height,width),dtype=torch.bool),
        scores_target=torch.stack([item['scores_target'] for item in items]),
        scores_valid=torch.stack([item['scores_valid'] for item in items]),
        image_class=torch.tensor([int(item['image_class']) for item in items],dtype=torch.int64),
        spatial_shapes=torch.tensor(shapes,dtype=torch.int64),
        sample_ids=[item['sample_id'] for item in items],
        batch_padding_contract='whole_gray_roi_grouped_original_shapes_030_v1')
    for i,(item,(height_i,width_i)) in enumerate(zip(items,shapes)):
        for key in ('image','feature_valid','mask_target','mask_valid'):
            result[key][i,:,:height_i,:width_i].copy_(item[key])
    for key in ('image','feature_valid','mask_target','mask_valid','scores_target','scores_valid','image_class'):
        result[key]=result[key].to(device,non_blocking=True)
    if any('exact_geometry_checked_034' in item for item in items):
        require(all(item.get('exact_geometry_checked_034') is True for item in items),'MIXED_OR_UNVERIFIED_EXACT_GEOMETRY_BATCH')
        result['exact_geometry_checked_034']=True
    # Keep tiny shape metadata on CPU; the model uses it to select context bins.
    return result

def collate_batched_whole_roi(items):
    """DataLoader worker-compatible true-batch collation (CPU tensors only)."""
    return batch_whole_roi(items, device='cpu')

class DisjointGlobalBatchSampler(Sampler):
    """Equal number of rank step slots, all real IDs exactly once, explicit tail.

    Last local batch lengths may differ. Empty rank slots are rejected by default.
    allow_empty_rank_slots=True requires trainer support for synchronized zero-weight
    work, matching collectives/backward and global valid-count normalization. Merely
    skipping an empty rank or averaging rank-local means is not supported/safe.
    """
    def __init__(self, dataset, num_replicas, rank, local_batch_size, *, shuffle=True,
                 seed=20261009, allow_empty_rank_slots=False):
        self.n=len(dataset)
        require(type(num_replicas) is int and num_replicas>0 and type(rank) is int and 0<=rank<num_replicas,
                'VALID_DISTRIBUTED_RANK_REQUIRED')
        require(type(local_batch_size) is int and local_batch_size>0 and self.n>0,'POSITIVE_GLOBAL_BATCH_REQUIRED')
        self.num_replicas,self.rank,self.local_batch_size=num_replicas,rank,local_batch_size
        self.shuffle,self.seed,self.epoch=shuffle,seed,0
        self.global_batch_size=num_replicas*local_batch_size
        self.allow_empty_rank_slots=allow_empty_rank_slots
        tail=self.n%self.global_batch_size
        require(allow_empty_rank_slots or not(0<tail<num_replicas), 'EMPTY_RANK_TAIL_REQUIRES_EXPLICIT_TRAINER_SUPPORT')
    def set_epoch(self, epoch):
        require(type(epoch) is int and epoch>=0,'NONNEGATIVE_EPOCH_REQUIRED');self.epoch=epoch
    def __len__(self):
        return math.ceil(self.n/self.global_batch_size)
    def __iter__(self):
        order=torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist() if self.shuffle else list(range(self.n))
        for start in range(0,self.n,self.global_batch_size):
            yield order[start:start+self.global_batch_size][self.rank::self.num_replicas]
    def batch_metadata(self, step):
        require(type(step) is int and 0<=step<len(self),'VALID_GLOBAL_STEP_REQUIRED')
        count=min(self.global_batch_size,self.n-step*self.global_batch_size)
        local=len(range(self.rank,count,self.num_replicas))
        return dict(global_sample_count=count,local_sample_count=local,empty_rank_slot=local==0,
                    normalize_losses_by_global_observed_target_counts=True,
                    requires_synchronized_empty_rank_work=0<count<self.num_replicas)
