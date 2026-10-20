"""Read-only native22k cache -> native2048 whole grayscale CNN tensors.

No source PNG reads, cache writes, model execution, split assignment, or fallback.
The native cache stays uint8/Boolean at2048. Fixed FP32 grayscale conversion
uses scale1.0, preserving the native ROI and CFGD target pixels exactly.
The approved grayscale transform is applied only when an item is requested.
"""
from __future__ import annotations
import hashlib
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sqlite3

import numpy as np
from PIL import Image

SCHEMA = 'eafd.cnn034_native_cache22k.v1'
FACTORS = ('C', 'F', 'G', 'D')
SCORE_ORDER = (*FACTORS, 'normalized_weighted_sum')
WEIGHTS = (5.3907350237794, 2.3103150101911716, 2.3103150101911716, .7701050033970571)
ROI_PIXELS = 3294288
INPUT_SCALE = 1.0
INPUT_HW = (2048, 2048)
PREPROCESS_PINS = {
    'gray_roi_030.py': ('9baf69a6ff16835b4229780c590f095058deb8939d5fa58af6028b405479a5fa',10784),
    'whole_roi_float_023.py': ('b00e5671e6668d5b94af190248b9417f1186e87fb93869081e08c5c0781475d4',9664),
}


def require(value, message):
    if not value:
        raise ValueError(message)


def signature(path):
    s = Path(path).stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def raw_pin(path, expected=None, *, return_raw=False):
    path=Path(path)
    require(path.is_file() and not path.is_symlink(), 'REGULAR_UNLINKED_FILE_REQUIRED')
    before=signature(path);h=hashlib.sha256();pieces=[];size=0
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno())
        require((stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)==before,
                'FILE_CHANGED_BEFORE_READ')
        for block in iter(lambda:stream.read(8*1024**2),b''):
            h.update(block);size+=len(block)
            if return_raw:pieces.append(block)
        stat=os.fstat(stream.fileno())
        require((stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)==before,
                'FILE_CHANGED_DURING_READ')
    require(signature(path)==before,'FILE_CHANGED_AFTER_READ')
    ref={'path':str(path.resolve()),'sha256':h.hexdigest(),'bytes':size}
    if expected is not None:
        require(ref['sha256']==expected['sha256'] and ref['bytes']==expected['bytes'],'RAW_SHA_OR_BYTES_DIFFER')
    return (ref,b''.join(pieces)) if return_raw else ref


def parse_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
        return result
    return json.loads(raw,object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def score_values(payload):
    """Preserve latest metadata numbers; all five targets are observed."""
    cls=payload['image_class']
    require(type(cls) is int and cls in (0,1),'BINARY_CLASS_REQUIRED')
    require(payload['score_valid']==[True]*5 and all(type(x) is bool for x in payload['score_valid']),
            'LATEST_ALL_FIVE_SCORES_MUST_BE_OBSERVED')
    values=[payload['factor_scores'][factor] for factor in FACTORS]
    for value in [*values,payload['normalized_weighted_sum']]:
        require(type(value) in (int,float) and math.isfinite(value) and 0<=value<=1,'FINITE_NORMALIZED_SCORE_REQUIRED')
    total=payload['weighted_sum'];expected=math.fsum(w*v for w,v in zip(WEIGHTS,values))
    require(type(total) in (int,float) and math.isfinite(total)
            and math.isclose(total,expected,rel_tol=1e-12,abs_tol=1e-12)
            and math.isclose(payload['normalized_weighted_sum'],total/math.fsum(WEIGHTS),rel_tol=1e-12,abs_tol=1e-12),
            'LATEST_WEIGHTED_SUM_INCONSISTENT')
    require(cls!=0 or values[0]==0,'NEGATIVE_C_IS_OBSERVED_ZERO')
    return [*values,payload['normalized_weighted_sum']]


def align_native_masks(target, roi, geometry):
    """Same categorical NEAREST packing/geometry as approved034; C0 observed."""
    require(target.dtype==np.bool_ and target.shape==(4,*roi.shape)
            and roi.dtype==np.bool_,'NATIVE_BOOLEAN_MASKS_REQUIRED')
    require(not np.any(target & ~roi),'MASK_OUTSIDE_NATIVE_ROI')
    x0,y0,x1,y1=geometry['box_xyxy'];sh,sw=geometry['resized_hw'];ph,pw=geometry['padded_hw']
    foreground=roi[y0:y1,x0:x1]
    valid=np.broadcast_to(foreground,(4,*foreground.shape))
    planes=np.concatenate((target[:,y0:y1,x0:x1],valid),axis=0)
    codes=np.packbits(planes,axis=0,bitorder='little')[0]
    resized=np.asarray(Image.fromarray(codes).resize((sw,sh),Image.Resampling.NEAREST))
    mask_target=np.zeros((4,ph,pw),dtype=bool);mask_valid=np.zeros_like(mask_target)
    for channel in range(4):
        mask_target[channel,:sh,:sw]=(resized & (1<<channel))!=0
        mask_valid[channel,:sh,:sw]=(resized & (1<<(channel+4)))!=0
    return mask_target,mask_valid


def prepare_item(rgb, roi, target, payload):
    """No model or device work; preserves immutable034 image preprocessing."""
    import torch
    import gray_roi_030
    require(payload['mask_valid']=='complete_roi_all_four','COMPLETE_ROI_MASK_AUTHORITY_REQUIRED')
    require(payload['image_class']!=0 or not target[0].any(),'NEGATIVE_C_MASK_MUST_BE_EMPTY')
    # Deliberately image-only: frozen034 target API assumes negative C unobserved.
    # Align the latest complete masks separately without changing the image API.
    view=gray_roi_030.prepare_whole_roi(rgb,roi,scale=INPUT_SCALE,storage_dtype='float32')
    mask_target,mask_valid=align_native_masks(target,roi,view['geometry'])
    require(np.array_equal(mask_valid[0],view['feature_valid'][0]),'CNN_MASK_ROI_ALIGNMENT_DIFFERS')
    return {'image':torch.from_numpy(view['image']),
            'feature_valid':torch.from_numpy(view['feature_valid']),
            'mask_target':torch.from_numpy(mask_target),'mask_valid':torch.from_numpy(mask_valid),
            'scores_target':torch.tensor(score_values(payload),dtype=torch.float32,device='cpu'),
            'scores_valid':torch.ones(5,dtype=torch.bool,device='cpu'),'sample_id':payload['sample_id'],
            'image_class':payload['image_class'],'split':'unassigned',
            'geometry':view['geometry'],'source_refs':payload['source_refs'],
            'native_positive_pixels':[int(np.count_nonzero(target[c])) for c in range(4)],
            'native_valid_pixels':[int(roi.sum())]*4,
            'label_policy':'latest22k_complete_roi_CFGD_negative_C_observed_zero_all_five_scores',
            'latest_numeric_scores':{'factor_scores':dict(payload['factor_scores']),
                'weighted_sum':payload['weighted_sum'],
                'normalized_weighted_sum':payload['normalized_weighted_sum']}}


class NativeCacheDataset:
    """Map-style dataset; callers must provide explicit ordered IDs/split policy.

    Each worker hashes each native file on first access, then checks identity on
    every access. SQLite and completion authority are bound at construction.
    mmap RGB is readonly; no per-worker donor image cache is retained.
    """
    def __init__(self, root, sample_ids, *, completion_ref=None, include_native=False):
        self.root=Path(root).resolve()
        require(self.root.is_dir(),'CACHE_ROOT_REQUIRED')
        self.completion_path=self.root/'cache_completed.json'
        self.completion_ref,raw=raw_pin(self.completion_path,completion_ref,return_raw=True)
        self.completion=parse_json(raw);manifest=self.completion
        require(manifest['schema']==SCHEMA and manifest['status'] in ('CACHE22K_COMPLETE','CACHE22K_PILOT_COMPLETE'),
                'COMPLETED_NATIVE22K_CACHE_REQUIRED')
        self._completion_identity=signature(self.completion_path)
        self.index_path=self._resolve(manifest['index_ref']);raw_pin(self.index_path,manifest['index_ref'])
        self._index_identity=signature(self.index_path)
        with self._connection() as con:
            row=con.execute("SELECT value FROM metadata WHERE key='header'").fetchone()
            require(row is not None,'INDEX_HEADER_MISSING');self.header=parse_json(row[0])
            entries=con.execute('SELECT sample_id,ordinal FROM samples ORDER BY ordinal').fetchall()
        require(self.header['schema']==SCHEMA and self.header['factor_order']==list(FACTORS)
                and self.header['score_order']==list(SCORE_ORDER),'INDEX_SEMANTICS_DIFFER')
        require(len(entries)==manifest['total_rows']==self.header['total_rows']
                and [r[1] for r in entries]==list(range(len(entries)))
                and len({r[0] for r in entries})==len(entries),'INDEX_ROW_IDENTITY_DIFFERS')
        require(manifest['counts']==self.header['counts'] and sum(manifest['counts'].values())==len(entries),
                'CACHE_CLASS_COUNTS_DIFFER')
        if manifest['status']=='CACHE22K_COMPLETE':
            require(manifest['counts']=={'positive':20000,'negative':2000},'PRODUCTION_EXACT22K_REQUIRED')
        require(isinstance(sample_ids,(list,tuple)) and sample_ids
                and all(isinstance(sid,str) for sid in sample_ids) and len(sample_ids)==len(set(sample_ids)),
                'EXPLICIT_UNIQUE_ORDERED_SAMPLE_IDS_REQUIRED_NO_AUTO_SPLIT')
        require(set(sample_ids)<={r[0] for r in entries},'SELECTED_ID_NOT_IN_CACHE')
        self.sample_ids=tuple(sample_ids);self.include_native=bool(include_native)
        self._verified_files={};self._verified_RGB_pixels=set();self._roi=None;self._pid=os.getpid()
        self._preprocess_verified=False
        self._authority_stable()

    def _resolve(self, ref):
        rel=Path(ref['path'])
        require(not rel.is_absolute() and '..' not in rel.parts and str(rel) not in ('','.'),'CACHE_REF_MUST_BE_RELATIVE')
        path=self.root/rel
        require(all(not part.is_symlink() for part in [path,*path.parents] if part!=self.root.parent),
                'CACHE_REF_SYMLINK_FORBIDDEN')
        require(self.root in path.resolve().parents,'CACHE_REF_ESCAPES_ROOT')
        return path

    def _connection(self):
        return closing(sqlite3.connect(self.index_path.as_uri()+'?mode=ro&immutable=1',uri=True))

    def _authority_stable(self):
        require(signature(self.completion_path)==self._completion_identity
                and signature(self.index_path)==self._index_identity,'CACHE_AUTHORITY_CHANGED')

    def _file(self, ref):
        path=self._resolve(ref);key=str(path);expected=(ref['sha256'],ref['bytes'])
        if key not in self._verified_files:
            before=signature(path);raw_pin(path,ref);require(signature(path)==before,'CACHE_FILE_CHANGED')
            self._verified_files[key]=(before,expected)
        before,bound=self._verified_files[key]
        require(bound==expected and signature(path)==before,'VERIFIED_CACHE_FILE_CHANGED')
        return path

    def _native_roi(self):
        path=self._file(self.completion['roi_ref'])
        if self._roi is None:
            roi=np.load(path,mmap_mode='r',allow_pickle=False)
            yy,xx=np.ogrid[:2048,:2048];circle=(xx-1023.5)**2+(yy-1023.5)**2<=1024**2
            require(roi.dtype==np.bool_ and roi.shape==(2048,2048)
                    and int(roi.sum())==ROI_PIXELS and np.array_equal(roi,circle),'EXACT_NATIVE_CIRCLE_ROI_REQUIRED')
            self._roi=roi
        return self._roi

    def __len__(self):
        return len(self.sample_ids)

    def read_native(self, index):
        if self._pid!=os.getpid():
            self._verified_files={};self._verified_RGB_pixels=set();self._roi=None;self._pid=os.getpid()
        self._authority_stable();sid=self.sample_ids[index]
        with self._connection() as con:
            row=con.execute('SELECT payload,sha256 FROM samples WHERE sample_id=?',(sid,)).fetchone()
        require(row is not None,'CACHE_ROW_MISSING');raw=row[0].encode() if isinstance(row[0],str) else bytes(row[0])
        require(hashlib.sha256(raw).hexdigest()==row[1],'INDEX_PAYLOAD_SHA_DIFFERS');payload=parse_json(raw)
        require(payload['sample_id']==sid and payload['native_shape_hw']==[2048,2048]
                and payload['split']=='unassigned','CACHE_ROW_IDENTITY_OR_NATIVE_GEOMETRY_DIFFERS')
        require(bool(re.fullmatch('(positive|negative)_[0-9]{6}',sid))
                and (sid.startswith('positive_'))==bool(payload['image_class']),'CACHE_CLASS_ID_DIFFERS')
        score_values(payload);roi=self._native_roi()
        rgb_path=self._file(payload['native_rgb_ref']);mask_path=self._file(payload['masks_ref'])
        rgb=np.load(rgb_path,mmap_mode='r',allow_pickle=False)
        require(rgb.dtype==np.uint8 and rgb.shape==(2048,2048,3) and not rgb.flags.writeable,
                'NATIVE_READONLY_RGB_UINT8_REQUIRED')
        if sid not in self._verified_RGB_pixels:
            require(hashlib.sha256(memoryview(np.ascontiguousarray(rgb)).cast('B')).hexdigest()==payload['RGB_pixel_sha256'],
                    'DECODED_NATIVE_RGB_PIXEL_SHA_DIFFERS');self._verified_RGB_pixels.add(sid)
        with np.load(mask_path,allow_pickle=False) as packed:
            require(set(packed.files)=={'shape_hw','masks_packed'},'MASK_PACKING_SCHEMA_DIFFERS')
            require(np.array_equal(packed['shape_hw'],[2048,2048]),'PACKED_MASK_SHAPE_DIFFERS')
            bits=packed['masks_packed']
            require(bits.dtype==np.uint8 and bits.shape==(4,2048*2048//8),'PACKED_CF_GD_FOUR_PLANES_REQUIRED')
            masks=np.unpackbits(bits,axis=1,count=2048*2048,bitorder='little').reshape(4,2048,2048).astype(bool)
        require(not np.any(masks & ~roi),'MASK_OUTSIDE_NATIVE_ROI')
        require(payload['mask_valid']=='complete_roi_all_four'
                and (payload['image_class']!=0 or not masks[0].any()),'LATEST_MASK_AUTHORITY_DIFFERS')
        self._file(payload['native_rgb_ref']);self._file(payload['masks_ref']);self._file(self.completion['roi_ref'])
        self._authority_stable()
        return rgb,roi,masks,payload

    def __getitem__(self, index):
        if not self._preprocess_verified:
            for name,(sha,size) in PREPROCESS_PINS.items():
                raw_pin(Path(__file__).resolve().parent/name,{'sha256':sha,'bytes':size})
            self._preprocess_verified=True
        rgb,roi,target,payload=self.read_native(index)
        result=prepare_item(rgb,roi,target,payload)
        require(tuple(result['image'].shape)==(1,*INPUT_HW),'EXACT_NATIVE2048_CNN_INPUT_GEOMETRY_REQUIRED')
        result['cache_refs']={'completion':dict(self.completion_ref),
            'index':dict(self.completion['index_ref']),'native_RGB':dict(payload['native_rgb_ref']),
            'masks':dict(payload['masks_ref']),'ROI':dict(self.completion['roi_ref'])}
        if self.include_native:
            result['native']={'rgb':rgb,'roi':roi,'mask_target':target,
                              'mask_valid':np.broadcast_to(roi,(4,*roi.shape))}
        self._file(payload['native_rgb_ref']);self._file(payload['masks_ref']);self._authority_stable()
        return result


def collate_whole_roi(items):
    """Explicit list collation, compatible with existing whole-ROI batch adapters."""
    return items
