"""CPU batch validation, one-batch CUDA copy-stream prefetch, reusable loaders.

Latest22k targets are complete for all five scores and all four ROI masks.
Negative C is observed zero with an empty C mask. Private proofs bind
owned tensors by identity/version/layout; public/unproven batches are validated
again. Copy events retain pinned sources until transfer completion; timing is
opt-in because explicit CUDA synchronization changes the measured schedule.
"""
from __future__ import annotations
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch

MODEL_KEYS=('image','feature_valid','scores_target','scores_valid','mask_target','mask_valid','image_class')
_ISSUER=object()


def tensor_identity(value):
    return (id(value),value._version,tuple(value.shape),value.dtype,value.device,tuple(value.stride()),value.data_ptr())


def _shapes(value,batch,height,width):
    if isinstance(value,torch.Tensor):
        if value.device.type!='cpu' or value.dtype not in (torch.int32,torch.int64) or tuple(value.shape)!=(batch,2):
            raise ValueError('CPU integer B2 original shapes required')
        value=value.tolist()
    if not isinstance(value,(list,tuple)) or len(value)!=batch:raise ValueError('one original shape per image required')
    result=[]
    for pair in value:
        if not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(type(x) is not int for x in pair):raise ValueError('integer HW required')
        h,w=pair
        if not (0<h<=height and 0<w<=width):raise ValueError('original shapes must fit canvas')
        result.append((h,w))
    return tuple(result)


@dataclass(frozen=True)
class _BatchProof031:
    issuer:object
    host:dict
    host_identity:tuple
    target_identity:tuple
    shapes:tuple
    shape_identity:tuple|None
    c_aux_meta:tuple


def validate_complete_targets22000_torch(st,sv,mt,mv,cls,roi):
    """Latest22k contract shared by CPU validation and unproven device batches."""
    if not bool(sv.all()):raise ValueError('latest22k all five scores must be observed')
    if not torch.equal(mv,roi.expand_as(mv)):raise ValueError('latest22k all four mask validity planes must equal ROI')
    negative=cls==0
    if bool((st[negative,0]!=0).any()):raise ValueError('latest22k negative C score must be observed zero')
    if bool((mt[negative,0]!=0).any()):raise ValueError('latest22k negative C mask must be empty')


def _validate_cpu_batch_torch031(batch):
    """Validate full observed-target/ROI/null domain on CPU BEFORE async H2D."""
    if not isinstance(batch,dict):raise TypeError('batch dict required')
    for key in MODEL_KEYS:
        if not isinstance(batch.get(key),torch.Tensor) or batch[key].device.type!='cpu':raise ValueError('CPU model tensor required:'+key)
    image=batch['image'];roi=batch['feature_valid']
    if image.ndim!=4 or image.shape[1]!=1 or not image.is_floating_point() or min(image.shape)<1:raise ValueError('floating nonempty B1HW required')
    if not bool(torch.isfinite(image).all()) or not bool(((image>=0)&(image<=1)).all()):raise ValueError('finite grayscale in[0,1] required')
    size,_,h,w=image.shape
    if roi.shape!=image.shape or roi.dtype!=torch.bool or not bool(roi.flatten(1).any(1).all()):raise ValueError('nonempty per-image B1HW boolean ROI required')
    shapes=batch.get('spatial_shapes')
    if shapes is None:
        if size!=1:raise ValueError('B>1 requires original shapes')
        shapes=((h,w),)
    shapes=_shapes(shapes,size,h,w)
    for i,(ih,iw) in enumerate(shapes):
        if bool(roi[i,:,ih:,:].any()) or bool(roi[i,:,:,iw:].any()):raise ValueError('ROI cannot extend into padding')
    st,sv=batch['scores_target'],batch['scores_valid'];mt,mv=batch['mask_target'],batch['mask_valid'];cls=batch['image_class']
    if st.shape!=sv.shape or tuple(st.shape)!=(size,5) or sv.dtype!=torch.bool:raise ValueError('B5 score/boolean availability required')
    if mt.shape!=mv.shape or tuple(mt.shape)!=(size,4,h,w) or mv.dtype!=torch.bool:raise ValueError('B4HW masks/boolean validity required')
    if tuple(cls.shape)!=(size,) or cls.dtype not in (torch.int32,torch.int64) or not bool(((cls==0)|(cls==1)).all()):raise ValueError('binary integer image_class required')
    for target,valid in ((st,sv),(mt,mv)):
        if bool((valid&(~torch.isfinite(target)|(target<0)|(target>1))).any()):raise ValueError('observed targets must be finite in[0,1]')
    if bool((mv&~roi).any()) or bool((mv&(mt!=0)&(mt!=1)).any()):raise ValueError('binary mask supervision inside ROI required')
    validate_complete_targets22000_torch(st,sv,mt,mv,cls,roi)
    return shapes


def _c_aux_metadata_torch031(batch):
    """CPU-only exact eligibility/counts; avoids per-image CUDA host branches."""
    target,valid,classes=batch['mask_target'],batch['mask_valid'],batch['image_class']
    if any(value.device.type!='cpu' for value in (target,valid,classes)):
        raise ValueError('Caux metadata must derive from validated CPU targets')
    positive=(valid[:,0]&(target[:,0]>.5)).flatten(1).sum(1).tolist()
    count=valid[:,0].flatten(1).sum(1).tolist()
    return tuple((int(cls)==1 and pos>0,int(pos),int(total-pos)) for cls,pos,total in zip(classes.tolist(),positive,count))


def _numpy_bool_path031(batch):
    """Only the actual data031 CPU storage contract takes the optimized path.

    Other floating dtypes, including BF16 and generic FP32 mask targets, retain
    the original Torch checks below. Eligibility alone never creates a proof.
    """
    if not isinstance(batch,dict):return False
    expected={'image':torch.float32,'feature_valid':torch.bool,'scores_target':torch.float32,
              'scores_valid':torch.bool,'mask_target':torch.bool,'mask_valid':torch.bool}
    for key in MODEL_KEYS:
        value=batch.get(key)
        if not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.layout!=torch.strided:return False
        if value.is_conj() or value.is_neg():return False
        if key in expected and value.dtype!=expected[key]:return False
    return batch['image_class'].dtype in (torch.int32,torch.int64)


def _validate_numpy_bool_and_caux031(batch,tile_rows=128):
    """Read-only NumPy views, bounded temporaries, full original domain checks.

    Boolean mask storage guarantees finite binary values. Observed scores and
    grayscale still receive finite/range checks, and ROI/padding/negative-C
    authority is checked in full. Caux counts share the mask-validity traversal.
    No values are rounded, changed, or used to choose image geometry.
    """
    image,roi=batch['image'],batch['feature_valid']
    if image.ndim!=4 or image.shape[1]!=1 or min(image.shape)<1:raise ValueError('floating nonempty B1HW required')
    size,_,h,w=image.shape
    if roi.shape!=image.shape:raise ValueError('nonempty per-image B1HW boolean ROI required')
    shapes=batch.get('spatial_shapes')
    if shapes is None:
        if size!=1:raise ValueError('B>1 requires original shapes')
        shapes=((h,w),)
    shapes=_shapes(shapes,size,h,w)
    st,sv=batch['scores_target'],batch['scores_valid'];mt,mv=batch['mask_target'],batch['mask_valid'];cls=batch['image_class']
    if st.shape!=sv.shape or tuple(st.shape)!=(size,5):raise ValueError('B5 score/boolean availability required')
    if mt.shape!=mv.shape or tuple(mt.shape)!=(size,4,h,w):raise ValueError('B4HW masks/boolean validity required')
    if tuple(cls.shape)!=(size,):raise ValueError('binary integer image_class required')
    # detach only exposes read-only usage here; no array or tensor is mutated.
    arrays={key:batch[key].detach().numpy() for key in MODEL_KEYS}
    x,r=arrays['image'],arrays['feature_valid'];scores,seen=arrays['scores_target'],arrays['scores_valid']
    target,valid,classes=arrays['mask_target'],arrays['mask_valid'],arrays['image_class']
    if not np.all((classes==0)|(classes==1)):raise ValueError('binary integer image_class required')
    if np.any(seen & (~np.isfinite(scores)|(scores<0)|(scores>1))):raise ValueError('observed targets must be finite in[0,1]')
    if not seen.all():raise ValueError('latest22k all five scores must be observed')
    if np.any(scores[classes==0,0]!=0):raise ValueError('latest22k negative C score must be observed zero')
    metadata=[]
    for i,(ih,iw) in enumerate(shapes):
        if not r[i].any():raise ValueError('nonempty per-image B1HW boolean ROI required')
        if r[i,:,ih:,:].any() or r[i,:,:,iw:].any():raise ValueError('ROI cannot extend into padding')
        positive=count=0
        for y in range(0,h,tile_rows):
            value=x[i,:,y:y+tile_rows]
            if not np.isfinite(value).all() or np.any((value<0)|(value>1)):raise ValueError('finite grayscale in[0,1] required')
            observed=valid[i,:,y:y+tile_rows]
            if np.any(observed & ~r[i,:,y:y+tile_rows]):raise ValueError('binary mask supervision inside ROI required')
            cvalid=observed[0]
            if not np.array_equal(observed,np.broadcast_to(r[i,:,y:y+tile_rows],observed.shape)):
                raise ValueError('latest22k all four mask validity planes must equal ROI')
            if classes[i]==0 and target[i,0,y:y+tile_rows].any():raise ValueError('latest22k negative C mask must be empty')
            count+=int(np.count_nonzero(cvalid))
            positive+=int(np.count_nonzero(cvalid & target[i,0,y:y+tile_rows]))
        metadata.append((int(classes[i])==1 and positive>0,positive,count-positive))
    return shapes,tuple(metadata)


def validate_cpu_batch031(batch):
    """Same shape/domain contract; bool CPU batches avoid redundant full scans."""
    if _numpy_bool_path031(batch):return _validate_numpy_bool_and_caux031(batch)[0]
    return _validate_cpu_batch_torch031(batch)


def c_aux_metadata031(batch):
    """Preserve standalone general behavior; producer uses the combined scan."""
    return _c_aux_metadata_torch031(batch)


def validate_cpu_batch_and_caux031(batch):
    """Internal producer entry: validation and counts share the bool scan."""
    if _numpy_bool_path031(batch):return _validate_numpy_bool_and_caux031(batch)
    return _validate_cpu_batch_torch031(batch),_c_aux_metadata_torch031(batch)


def _attach_transfer_proof031(host,target,shapes,*,c_aux_meta=None):
    host_refs={k:host[k] for k in MODEL_KEYS}
    shape_value=host.get('spatial_shapes')
    proof=_BatchProof031(_ISSUER,host_refs,tuple(tensor_identity(host[k]) for k in MODEL_KEYS),
        tuple(tensor_identity(target[k]) for k in MODEL_KEYS),shapes,
        tensor_identity(shape_value) if isinstance(shape_value,torch.Tensor) else None,
        c_aux_metadata031(host) if c_aux_meta is None else c_aux_meta)
    target['_validated_transfer_031']=proof
    return target


def validated_transfer_shapes031(batch):
    proof=batch.get('_validated_transfer_031')
    if proof is None:return None
    if not isinstance(proof,_BatchProof031) or proof.issuer is not _ISSUER:raise ValueError('invalid private CPU transfer proof')
    if tuple(tensor_identity(proof.host[k]) for k in MODEL_KEYS)!=proof.host_identity:raise ValueError('host batch changed after validation')
    if tuple(tensor_identity(batch[k]) for k in MODEL_KEYS)!=proof.target_identity:raise ValueError('transferred tensors changed after validation')
    value=batch.get('spatial_shapes')
    if proof.shape_identity is not None and (not isinstance(value,torch.Tensor) or tensor_identity(value)!=proof.shape_identity):raise ValueError('shape metadata changed after validation')
    if _shapes(value,len(batch['image']),*batch['image'].shape[-2:])!=proof.shapes:raise ValueError('shape values changed after validation')
    return proof.shapes


class BackgroundNext031:
    """One owned producer future, including errors and orderly shutdown."""
    def __init__(self,prepare_next):
        self.prepare_next=prepare_next;self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='roi031-prefetch')
        self.future=self.executor.submit(prepare_next);self.closed=False
    def next_and_schedule(self):
        if self.closed:raise StopIteration
        value=self.future.result()  # errors propagate to the consumer unchanged
        if value is None:self.close();raise StopIteration
        self.future=self.executor.submit(self.prepare_next)
        return value
    def close(self):
        if self.closed:return
        self.closed=True;self.future.cancel();self.executor.shutdown(wait=True,cancel_futures=True)


class CudaBatchPrefetcher031:
    """One background CPU-validation/copy producer; bounded two-batch lifetime.

    Producer owns loader-next and copy stream enqueue. The main thread never
    prepares the next CPU batch before returning current GPU data. Future errors
    propagate on consumption. Closing joins that producer before worker teardown.
    """
    def __init__(self,loader,device,*,enabled=True,timing_enabled=False,channels_last=False):
        if type(enabled) is not bool or type(timing_enabled) is not bool or type(channels_last) is not bool:raise TypeError('explicit bool switches required')
        self.iterator=iter(loader);self.device=torch.device(device);self.enabled=enabled
        if enabled and self.device.type!='cuda':raise ValueError('CUDA prefetch requires CUDA')
        self.timing_enabled=timing_enabled;self.channels_last=channels_last
        self.stream=torch.cuda.Stream(device=self.device) if enabled else None
        self.retained=[];self.closed=False
        self.background=BackgroundNext031(self._prepare_next) if enabled else None
    def _prepare_next(self):
        # Only this single producer touches retained and the DataLoader iterator.
        with torch.cuda.device(self.device):
            self.retained=[(event,host) for event,host in self.retained if not event.query()]
            while len(self.retained)>=2:
                self.retained.pop(0)[0].synchronize()
            started=time.perf_counter()
            try:host=next(self.iterator)
            except StopIteration:return None
            loader_wait=time.perf_counter()-started;validation_started=time.perf_counter()
            shapes,caux=validate_cpu_batch_and_caux031(host)
            validation_seconds=time.perf_counter()-validation_started
            for key in MODEL_KEYS:
                if not host[key].is_pinned():raise ValueError('pinned CPU tensor required:'+key)
            started=time.perf_counter()
            with torch.cuda.stream(self.stream):
                begin=torch.cuda.Event(enable_timing=self.timing_enabled);begin.record(self.stream)
                target=dict(host)
                for key in MODEL_KEYS:
                    kwargs={'non_blocking':True}
                    if key=='image' and self.channels_last:kwargs['memory_format']=torch.channels_last
                    target[key]=host[key].to(self.device,**kwargs)
                ready=torch.cuda.Event(enable_timing=self.timing_enabled);ready.record(self.stream)
            _attach_transfer_proof031(host,target,shapes,c_aux_meta=caux)
            target['_pipeline_031']=dict(loader_next_host_seconds=loader_wait,CPU_validation_host_seconds=validation_seconds,
                h2d_enqueue_host_seconds=time.perf_counter()-started,h2d_start_event=begin,h2d_end_event=ready,
                timing_enabled=self.timing_enabled,all_model_tensors_pinned=True,copy_stream=True,
                background_CPU_preparation=True,bounded_future_batches=1,
                transfer_wait_applied=False,record_stream_applied=False,
                timing_scope='background copy interval can overlap compute; not additive to main stream intervals')
            self.retained.append((ready,host));return target,ready
    def __iter__(self):return self
    def __next__(self):
        if self.closed:raise StopIteration
        if not self.enabled:
            started=time.perf_counter()
            try:batch=next(self.iterator)
            except StopIteration:self.close();raise
            batch=dict(batch);batch['_pipeline_031']=dict(loader_next_host_seconds=time.perf_counter()-started,copy_stream=False,timing_enabled=False,background_CPU_preparation=False)
            return batch
        waited=time.perf_counter()
        try:target,ready=self.background.next_and_schedule()
        except StopIteration:self.close();raise
        target['_pipeline_031']['ready_future_host_wait_seconds']=time.perf_counter()-waited
        current=torch.cuda.current_stream(self.device);current.wait_event(ready)
        for key in MODEL_KEYS:target[key].record_stream(current)
        target['_pipeline_031'].update(transfer_wait_applied=True,record_stream_applied=True)
        return target
    def close(self):
        if self.closed:return
        self.closed=True
        if self.enabled:
            try:self.background.close()
            finally:self.stream.synchronize();self.retained.clear()


def transfer_metrics031(batch, *, synchronize=False):
    """JSON-only copy/loader timing. Never waits unless explicitly requested.

    H2D is a copy-stream interval; it can overlap model work and is not an
    additive decomposition of host wall time. Private CUDA events stay private.
    """
    if type(synchronize) is not bool:raise TypeError('explicit synchronization bool required')
    meta=batch.get('_pipeline_031',{})
    result={k:v for k,v in meta.items() if k not in ('h2d_start_event','h2d_end_event')}
    begin,end=meta.get('h2d_start_event'),meta.get('h2d_end_event')
    result['h2d_device_seconds']=None
    if begin is not None and end is not None and meta.get('timing_enabled'):
        if synchronize:end.synchronize()
        if end.query():result['h2d_device_seconds']=begin.elapsed_time(end)/1000.
    result['timing_forced_synchronization']=synchronize
    return result


class _MutableBatchSampler031:
    def __init__(self,sampler):self.current=sampler
    def reset(self,sampler):self.current=sampler
    def __iter__(self):return iter(self.current)
    def __len__(self):return len(self.current)


class ReusableDataLoader031:
    """Caller resets only between completed epochs; worker pool remains owned."""
    def __init__(self,dataset,sampler,*,collate_fn,loader_kwargs):
        from torch.utils.data import DataLoader
        kwargs=dict(loader_kwargs);kwargs.pop('batch_size',None)
        if kwargs.get('num_workers',0)>0:kwargs['persistent_workers']=True
        self.sampler=_MutableBatchSampler031(sampler)
        self.loader=DataLoader(dataset,batch_sampler=self.sampler,collate_fn=collate_fn,**kwargs)
        self.closed=False
    def reset(self,sampler):
        if self.closed:raise ValueError('owned reusable loader is closed')
        self.sampler.reset(sampler)
    def __iter__(self):
        if self.closed:raise ValueError('owned reusable loader is closed')
        return iter(self.loader)
    def close(self):
        if self.closed:return
        iterator=getattr(self.loader,'_iterator',None)
        if iterator is not None and hasattr(iterator,'_shutdown_workers'):iterator._shutdown_workers()
        self.closed=True
