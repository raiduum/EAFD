"""Exact first-placement, pure-D fine-result reusable artifact cache.

No runtime mutation of placement or production files. The precompute function
is built by a guarded source split from the reference function to eliminate
transcription drift. A production integration should make this split explicit
in placement.py after review. The original RNG-dependent legacy search always
runs on use; only its deterministic fine competitor is cached. Artifact
fingerprints deliberately include source RGB even though geometry ignores it.
"""
from __future__ import annotations
import copy
import os
import re
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
import PIL
from eafd_synthesis import placement as P

SCHEMA = 'eafd.pure_D_empty_circle_fine_cache.v1'
_ORIGINAL = P._find_D_fine
_STATE = None
_STATS = {'hit': 0, 'miss': 0, 'bypass': 0}


def normal(v):
    if isinstance(v, np.ndarray):
        a=np.ascontiguousarray(v)
        return {'ndarray_dtype':a.dtype.str,'ndarray_shape':list(a.shape),
                'ndarray_sha256':hashlib.sha256(a.tobytes()).hexdigest()}
    if isinstance(v, np.generic):return v.item()
    if isinstance(v, dict):return {k:normal(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [normal(x) for x in v]
    if isinstance(v,Path):return str(v)
    return v


def canonical(v):return json.dumps(normal(v),sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def package_pins():
    root=Path(P.__file__).parent
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('placement.py','d_boundary_fill.py')}


@lru_cache(maxsize=1)
def runtime():
    import scipy.linalg._fblas as blas
    import numpy._core._multiarray_umath as core
    return {'python':sys.version,'machine':platform.machine(),
            'numpy':np.__version__,'scipy':scipy.__version__,'pillow':PIL.__version__,
            'blas_binary_sha256':hashlib.sha256(Path(blas.__file__).read_bytes()).hexdigest(),
            'numpy_core_binary_sha256':hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
            'thread_env':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
            'cache_module_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def fingerprint(asset,circle,config):
    if set(P._factor_masks(asset))!={'D'} or asset['factor']!='D':
        raise ValueError('Cache is strictly primary D-only')
    if circle.dtype!=bool or circle.ndim!=2 or circle.shape[0]!=circle.shape[1]:
        raise ValueError('Cache needs square bool circle')
    return {'schema':SCHEMA,'source_asset':normal(asset),'circle':normal(circle),
            'placement_config':normal(config),'reference_python_files':package_pins(),
            'runtime':runtime()}


def split_function():
    source=inspect.getsource(_ORIGINAL)
    source=source.replace('def _find_D_fine(', 'def _fine_only024(', 1)
    start=source.index('    fallback_config = dict(config, max_attempts=16, _bounded_D_legacy_scales=legacy_scales)\n')
    end=source.index('    cache = {}; rejected = {}; attempted=0; exact=0\n',start)
    source=source[:start]+'    best = None; best_key = None; legacy_error = None\n'+source[end:]
    old='''    if best is None:
        raise PlacementError(f"D fine and bounded legacy searches found no nonclipping component-preserving candidate: {fit_info}")
'''
    new='''    if best is None:
        return None, None, {"D_fine_fit_search": fit_info}
'''
    if source.count(old)!=1:raise ValueError('Reference no-fine return shape drift')
    source=source.replace(old,new,1)
    old='''    if view.rasterization is not None:
        view.rgb=_affine_valid_rgb(asset["rgb"],asset["context_mask"],view.mask.shape,
                                  view.rasterization["pillow_inverse_affine_coefficients"])
    else:
        _materialize_legacy_rgb(asset, view)
'''
    if source.count(old)!=1:raise ValueError('Reference RGB finalization drift')
    source=source.replace(old,'',1)
    scope=dict(P.__dict__)
    exec(compile(source,'<isolated-fine-only024>','exec'),scope)
    return scope['_fine_only024'],hashlib.sha256(source.encode()).hexdigest()


class NoRNG:
    def __getattr__(self,name):raise AssertionError('Deterministic fine path attempted RNG: '+name)


def describe_view(view):
    return {'mask':normal(view.mask),'context':normal(view.context),'anchors':normal(view.d_anchors),
            'affine':normal(view.affine),'hull':normal(view.hull),
            'scale':view.scale,'component_preservation':normal(view.component_preservation),
            'rasterization':normal(view.rasterization),
            'enclosing_center_xy':normal(view.enclosing_center_xy),'enclosing_radius':view.enclosing_radius}


def precompute(asset,circle,config):
    started=time.perf_counter();P._validate_asset(asset)
    fine,split_sha=split_function()
    view,origin,search=fine(asset,np.zeros_like(circle),circle,NoRNG(),config)
    result={'schema':SCHEMA,'fingerprint':fingerprint(asset,circle,config),
            'isolated_fine_split_sha256':split_sha,'search':normal(search),
            'fine_winner':None if view is None else
              {'scale':view.scale,'angle':view.rasterization['rotation_degrees_clockwise_image'],
               'origin_xy':list(origin),'view_evidence':describe_view(view)},
            'precompute_seconds':time.perf_counter()-started}
    result['fingerprint_sha256']=hashlib.sha256(canonical(result['fingerprint'])).hexdigest()
    # JSON round-trip is part of this prototype's tested persistence contract.
    return json.loads(json.dumps(result,allow_nan=False))


def cached_find(asset,occupied,circle,rng,config,artifact,*,_verified=False):
    if occupied.any():raise ValueError('Cannot reuse first-placement cache with occupied pixels')
    if not _verified:
        actual=fingerprint(asset,circle,config)
        if artifact.get('schema')!=SCHEMA or canonical(actual)!=canonical(artifact.get('fingerprint')):
            raise ValueError('Fine cache source/config/circle/code/runtime pin mismatch')
        expected_sha=hashlib.sha256(canonical(actual)).hexdigest()
        if artifact.get('fingerprint_sha256')!=expected_sha:raise ValueError('Fine cache fingerprint digest mismatch')
    # Always preserve original RNG use and original legacy diagnostics.
    minimum=float(config.get('d_min_scale',.65));legacy_scales=[1.]
    for scale in (.95,.90):
        if scale>=minimum:legacy_scales.append(scale)
    fallback=dict(config,max_attempts=16,_bounded_D_legacy_scales=legacy_scales)
    best=None;legacy_error=None
    try:
        vv,oo,ss=P._find_legacy(asset,occupied,circle,rng,fallback,defer_D_rgb=True)
        mm=P._D_rim_details(vv,oo,circle)
        best=(vv,oo,ss,mm)
    except P.PlacementError as exc:legacy_error=str(exc)
    fine_search=copy.deepcopy(artifact['search'])
    fit_info=fine_search['D_fine_fit_search'];fit_info['legacy_fallback_error']=legacy_error
    winner=artifact['fine_winner']
    if winner is not None:
        mm=fine_search['D_boundary_rim_before_fill']
        # Original loop only updates on strict improvement; legacy owns ties.
        if best is None or P._rim_rank(mm)<P._rim_rank(best[3]):
            vv=P._fine_view(asset,winner['scale'],winner['angle'],render_rgb=False)
            if canonical(describe_view(vv))!=canonical(winner['view_evidence']):
                raise ValueError('Reconstructed fine winner differs from pinned raster evidence')
            oo=tuple(winner['origin_xy'])
            py,px=vv.ys+oo[1],vv.xs+oo[0]
            if not P._inside_circle(vv,oo,len(circle)) or not circle[py,px].all() or occupied[py,px].any():
                raise ValueError('Cached fine winner failed exact containment')
            # The expensive deterministic radial metrics are artifact data.
            # Later production D preflight/final audit remain independent.
            ss={k:v for k,v in fine_search.items() if k not in
                ('D_fine_fit_search','D_boundary_rim_before_fill','D_boundary_exact_zero_rim_before_fill')}
            best=(vv,oo,ss,mm)
    if best is None:
        raise P.PlacementError(f'D fine and bounded legacy searches found no nonclipping component-preserving candidate: {fit_info}')
    view,origin,search,metrics=best
    if view.rasterization is not None:
        view.rgb=P._affine_valid_rgb(asset['rgb'],asset['context_mask'],view.mask.shape,
                                  view.rasterization['pillow_inverse_affine_coefficients'])
    else:
        P._materialize_legacy_rgb(asset, view)
    search['D_fine_fit_search']=fit_info
    search['D_boundary_rim_before_fill']=metrics
    search['D_boundary_exact_zero_rim_before_fill']=bool(metrics['strict_zero_rim'])
    return view,origin,search


def load_artifact(path, expected_raw_sha256):
    """Production caller must supply an independently pinned release-manifest SHA."""
    path=Path(path)
    if not isinstance(expected_raw_sha256,str) or len(expected_raw_sha256)!=64:
        raise ValueError('Independent raw artifact SHA256 is required')
    if path.is_symlink() or not path.is_file():raise ValueError('Artifact missing or symlink')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(
        after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):
        raise ValueError('Artifact changed during raw read')
    if hashlib.sha256(raw).hexdigest()!=expected_raw_sha256:
        raise ValueError('Fine cache raw artifact SHA256 mismatch')
    return json.loads(raw)


def _pin_ref(ref):
    if (not isinstance(ref,dict) or set(ref)!={'path','sha256','bytes'}
        or not isinstance(ref['path'],str) or not Path(ref['path']).is_absolute()
        or not isinstance(ref['sha256'],str) or re.fullmatch('[0-9a-f]{64}',ref['sha256']) is None
        or type(ref['bytes']) is not int or ref['bytes']<=0):
        raise ValueError('Invalid absolute fine-cache raw reference')
    return ref


def validate_control(config):
    spec=config.get('D_fine_cache024')
    if spec is None:return None
    if (not isinstance(spec,dict) or set(spec)!={'manifest','fallback_on_cache_miss'}
            or spec['fallback_on_cache_miss'] is not True):
        raise ValueError('Invalid D_fine_cache024 control')
    _pin_ref(spec['manifest'])
    return spec


def _read_ref(ref):
    _pin_ref(ref)
    value=load_artifact(ref['path'],ref['sha256'])
    if Path(ref['path']).stat().st_size!=ref['bytes']:raise ValueError('Fine cache raw byte count mismatch')
    return value


def install(config):
    global _STATE
    spec=validate_control(config)
    if spec is None:
        uninstall();return
    if P._find_D_fine not in (_ORIGINAL,_wrapper):raise RuntimeError('Unknown D fine wrapper already installed')
    if _STATE is not None and _STATE['spec']==spec:
        P._find_D_fine=_wrapper;return
    manifest=_read_ref(spec['manifest'])
    if (manifest.get('schema')!='eafd.D_fine_cache024.manifest.v1'
        or manifest.get('status')!='PASS_PRECOMPUTED_FINE_CACHE_EXACT_PARITY'
        or not isinstance(manifest.get('artifacts'),dict)):
        raise ValueError('Invalid D fine cache manifest')
    if manifest.get('cache_module_sha256')!=runtime()['cache_module_sha256']:
        raise ValueError('Fine cache module release pin mismatch')
    # Load all small geometry-only artifacts once per worker, stable/raw-pinned.
    artifacts={}
    for donor_id,ref in manifest['artifacts'].items():
        if not isinstance(donor_id,str) or not donor_id:raise ValueError('Invalid donor identity')
        artifact=_read_ref(ref)
        if artifact.get('schema')!=SCHEMA:raise ValueError('Fine artifact schema mismatch')
        fp=artifact.get('fingerprint')
        digest=hashlib.sha256(canonical(fp)).hexdigest()
        if artifact.get('fingerprint_sha256')!=digest:raise ValueError('Fine artifact content fingerprint mismatch')
        if fp.get('source_asset',{}).get('donor_id')!=donor_id:raise ValueError('Fine artifact donor mismatch')
        artifacts[donor_id]=(digest,artifact)
    _STATE={'spec':copy.deepcopy(spec),'artifacts':artifacts}
    P._find_D_fine=_wrapper


def _wrapper(asset,occupied,circle,rng,config):
    if (_STATE is None or occupied.any() or set(P._factor_masks(asset))!={'D'} or asset.get('factor')!='D'):
        _STATS['bypass']+=1;return _ORIGINAL(asset,occupied,circle,rng,config)
    found=_STATE['artifacts'].get(asset.get('donor_id'))
    if found is None:
        _STATS['miss']+=1;return _ORIGINAL(asset,occupied,circle,rng,config)
    digest=hashlib.sha256(canonical(fingerprint(asset,circle,config))).hexdigest()
    if digest!=found[0]:
        _STATS['miss']+=1;return _ORIGINAL(asset,occupied,circle,rng,config)
    _STATS['hit']+=1
    return cached_find(asset,occupied,circle,rng,config,found[1],_verified=True)


def uninstall():
    if P._find_D_fine is _wrapper:P._find_D_fine=_ORIGINAL
    elif P._find_D_fine is not _ORIGINAL:raise RuntimeError('Unknown D fine backend during uninstall')


def is_installed():return P._find_D_fine is _wrapper


def stats():return dict(_STATS)
