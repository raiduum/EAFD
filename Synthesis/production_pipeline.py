"""Fresh019 adapter: immutable approved014 geometry ->015 texture ->018 tone.

This module does not decide production counts or C score thresholds. A driver
builds a candidate, inspects its actual final-mask scores, and only then renders
and admits it. Original inputs and previous outputs are never modified.
"""
from __future__ import annotations
import copy
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
V014 = HERE / 'vendor014'
V015 = HERE / 'vendor015'
V018 = HERE / 'vendor018'
if 'eafd_synthesis' in sys.modules:
    loaded = Path(sys.modules['eafd_synthesis'].__file__).resolve()
    if V014 not in loaded.parents:
        raise RuntimeError('019 requires its pinned vendor014 namespace, not another loaded package')
sys.path.insert(0, str(V014))
from eafd_synthesis.catalog import Bundle, canonical_sha, file_ref
from eafd_synthesis.engine import generate_positive, generate_negative, publish_sample
from eafd_synthesis.cli import read_saved_sample
from eafd_synthesis.seam_cli import repair_one
from eafd_synthesis.final_D_cli import publish_positive, POLICY as TERMINAL_D_POLICY
from eafd_synthesis.surface import circle_mask
from eafd_synthesis.score_preflight import EarlyCRequired, validate_rejection_evidence
from eafd_synthesis.terminal_score_bound024 import (
    TerminalScoreUpperBoundRejected, require_terminal_total_possible,
    validate_rejection_evidence as validate_terminal_bound)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


TEXTURE = _module('eafd019_normal_texture', V015/'appearance_normal_texture.py')
NORMAL = _module('eafd019_normal', V015/'appearance_normal.py')
CONTEXT = _module('eafd019_context', V015/'appearance_context.py')
DAMAGE = _module('eafd019_D', V015/'appearance_D.py')
BRIDGE = _module('eafd019_bridge', V015/'appearance_D_normal_bridge.py')
SURFACE = _module('eafd019_surface018', V018/'appearance_surface.py')
REFERENCE = _module('eafd019_reference018', V018/'surface_reference.py')
FACTORS = 'CFGD'
_WORKER = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path, root=None):
    p = Path(path)
    raw = p.read_bytes()
    return {'path': str(p.relative_to(root) if root else p.resolve()),
            'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


def array_ref(a):
    a = np.ascontiguousarray(a)
    return {'shape': list(a.shape), 'dtype': a.dtype.str, 'bytes': a.nbytes,
            'sha256': hashlib.sha256(a.tobytes()).hexdigest()}


def write_json(path, value):
    path = Path(path)
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode()
    with path.open('xb') as handle:
        handle.write(raw); handle.flush(); os.fsync(handle.fileno())


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def read_masks(path):
    with Image.open(path) as im:
        a = np.array(im.convert('RGBA'))
    require(a.shape == (2048, 2048, 4) and set(np.unique(a)) <= {0, 255}, 'Invalid CFGD mask PNG')
    return {f: a[..., i] > 0 for i, f in enumerate(FACTORS)}


def checked(root, ref):
    p = (Path(root)/ref['path']).resolve()
    require(Path(root).resolve() in p.parents, 'Source ref escapes its root')
    actual = pin(p)
    require(all(actual[k] == ref[k] for k in ('sha256', 'bytes')), 'Source raw pin changed: '+str(p))
    return p


def _proof_summary(proof):
    return {k: array_ref(np.asarray(v)) for k, v in proof.items()}


def prepare_background(bundle_root, metadata):
    """Identical raw-selected-Background preparation used by approved018."""
    bundle_root = Path(bundle_root).resolve()
    refs = metadata['source']['background']
    paths = {k: checked(bundle_root, refs[k]) for k in ('original_ref','ROI_ref','metadata_ref')}
    rgb = read_rgb(paths['original_ref'])
    with Image.open(paths['ROI_ref']) as im:
        roi = np.array(im.convert('L')) > 0
    bg, _, meta = REFERENCE.prepare_surface(rgb, roi, {}, size=2048, seed=int(metadata['seed']))
    valid = meta.pop('_valid_surface')
    return bg, valid, meta, [pin(p) for p in paths.values()]


def render_018(rgb015, masks, roi, bundle_root, metadata):
    """Approved018 pixels; 016 was comparison authority, not rendering input."""
    bg, bgv, bgt, refs = prepare_background(bundle_root, metadata)
    protected = masks['D'] & (ndi.distance_transform_edt(np.pad(roi, 1, constant_values=False))[1:-1,1:-1] <= 12)
    before_masks = {f: array_ref(masks[f]) for f in FACTORS}
    out, proof, stats = SURFACE.harmonize(rgb015, masks, roi, bg, bgv)
    require(out.shape == rgb015.shape and out.dtype == np.uint8, '018 output frame changed')
    require(np.array_equal(out[protected], rgb015[protected]), '018 protected outer D rim changed')
    require(np.array_equal(out[~roi], rgb015[~roi]), '018 outside ROI changed')
    require(before_masks == {f: array_ref(masks[f]) for f in FACTORS}, '018 mutated masks')
    for r in refs:
        require(pin(r['path']) == r, 'Background source changed during018')
    return out, {'policy': copy.deepcopy(SURFACE.POLICY), 'stats': stats,
                 'input_RGB': array_ref(rgb015), 'output_RGB': array_ref(out),
                 'proof_array_hashes': _proof_summary(proof),
                 'background_transform': bgt, 'background_refs': refs,
                 'outer_D_rim_pixels': int(protected.sum()),
                 'outer_D_rim_RGB': array_ref(out[protected]),
                 'proof_scope': 'Exact approved function execution; full floating appearance arrays omitted; reproducible from pinned sources and frozen code.'}


def render_015(rgb, masks, roi, source_rgb, payload, valid, patches,
               bundle_root, baseline_metadata, seed):
    """Exact approved015 stage order, freeing large proofs after hashing."""
    mask_refs = {f: array_ref(masks[f]) for f in FACTORS}
    union = np.logical_or.reduce(list(masks.values()))
    cfg = masks['C']|masks['F']|masks['G']
    authorized_d = payload['refresh_mask'] & masks['D'] & ~cfg
    steps = []
    current = rgb
    calls = [
        ('normal_texture', lambda x: TEXTURE.repair_normal_texture(x,masks,roi,valid,patches)),
        ('normal', lambda x: NORMAL.repair_normal(x,masks,roi,valid,patches)),
        ('context', lambda x: CONTEXT.repair_context(x,masks,roi,bundle_root,baseline_metadata)),
        ('D', lambda x: DAMAGE.repair_D(x,source_rgb,masks,roi,payload,seed=int(seed)+15000,
                                      input_bundle_root=bundle_root,baseline_metadata=baseline_metadata)),
        ('D_normal_bridge', lambda x: BRIDGE.repair_D_normal_bridge(x,masks,roi,valid,payload['refresh_mask']&masks['D'],width=12)),
    ]
    for name, call in calls:
        input_ref = array_ref(current)
        current, proof, stats = call(current)
        if name in ('normal_texture','normal','context'):
            require(np.array_equal(current[union],rgb[union]), '015 '+name+' changed factors')
        steps.append({'stage': name, 'input_RGB': input_ref, 'output_RGB': array_ref(current),
                      'stats': stats, 'proof_array_hashes': _proof_summary(proof)})
        del proof
    require(mask_refs == {f: array_ref(masks[f]) for f in FACTORS}, '015 mutated masks')
    require(np.array_equal(current[cfg],rgb[cfg]), '015 changed protected CFG')
    require(np.array_equal(current[masks['D']&~authorized_d],rgb[masks['D']&~authorized_d]), '015 changed D outside refresh')
    require(np.array_equal(current[~roi],rgb[~roi]) and not current[~roi].any(), '015 outside ROI changed')
    luma_delta = np.sum((current.astype(np.int64)-rgb.astype(np.int64))*np.array([2126,7152,722],np.int64),axis=-1)
    require(int(luma_delta[masks['D']].sum()) <= 0, '015 mean D luminance increased')
    return current, {'stage_order':[s['stage'] for s in steps], 'stages':steps,
                     'input_RGB':array_ref(rgb),'output_RGB':array_ref(current),
                     'masks_unchanged':True,'scores_unchanged':True,
                     'proof_scope':'Pinned deterministic function execution and stage hashes; appearance arrays not persisted.'}


def worker_init(input_root, output_root, catalog, config):
    """Worker-local bounded Bundle caches; no catalog rebuild per sample."""
    global _WORKER
    if config.get('performance020', {}).get('exact_cuda') is True:
        import gpu_gaussian020
        import gpu_distance020
        gpu_gaussian020.install()
        gpu_distance020.install()
    source = Path(input_root).resolve(); root = Path(output_root).resolve()
    require(source != root and source not in root.parents and root not in source.parents,
            'Input and output roots must be disjoint')
    require(root.is_dir(), 'Driver must create a fresh output root')
    for name in ('attempts','samples'):
        (root/name).mkdir(exist_ok=True)
    roi = circle_mask(2048)
    rp = root/'ROI.png'
    if not rp.exists():
        raise ValueError('Driver must publish ROI.png before spawning workers')
    with Image.open(rp) as im:
        require(np.array_equal(np.array(im.convert('L'))>0,roi),'Driver ROI differs from frozen circle')
    import d_fine_cache024
    d_fine_cache024.install(config)
    _WORKER = {'bundle':Bundle(source),'source':source,'root':root,
               'catalog':catalog,'config':copy.deepcopy(config),'roi':roi}


def get_worker_bundle():
    require(_WORKER, 'worker_init must be called first')
    return _WORKER['bundle']


def set_admission_policy(policy):
    """Enable the early rejection only for a driver-validated positive policy."""
    from production_policy import validate_policy
    require(_WORKER,'worker_init must be called first')
    count=_WORKER['config'].get('positive_count',0)
    validate_policy(policy,count)
    require(policy['seed']==_WORKER['config']['seed'],'Admission policy seed differs')
    _WORKER['admission_policy']=copy.deepcopy(policy) if count else None


@contextmanager
def cpu_audit_backend():
    """Audit with original geometry search and SciPy, independent of renderer caches."""
    import d_fine_cache024 as df
    cache_active=df.is_installed()
    df.uninstall()
    active=_WORKER.get('config',{}).get('performance020',{}).get('exact_cuda') is True
    if active:
        import gpu_gaussian020 as gg
        import gpu_distance020 as gd
        gg.uninstall();gd.uninstall()
    try:
        yield
    finally:
        if active:
            gg.install();gd.install()
        if cache_active:
            df.install(_WORKER['config'])


def _candidate_paths(image_class, index, attempt):
    require(type(image_class) is int and image_class in (0,1), 'image_class must be0 or1')
    require(type(index) is int and index>=0 and type(attempt) is int and attempt>=1,'Invalid sample identity')
    sid = ('positive_' if image_class else 'negative_')+f'{index:06d}'
    path = _WORKER['root']/'attempts'/sid/f'attempt_{attempt:04d}'
    path.mkdir(parents=True,exist_ok=False)
    return sid,path


def build_candidate(image_class, index, attempt, seed_override=None, force_C=None):
    """Build final-mask scores, with an optional conservative pre-RGB rejection."""
    require(_WORKER, 'worker_init must be called first')
    require(force_C is None or type(force_C) is bool, 'force_C must be bool orNone')
    sid, attempt_root = _candidate_paths(image_class,index,attempt)
    config=copy.deepcopy(_WORKER['config']);bundle=_WORKER['bundle'];roi=_WORKER['roi']
    if force_C is not None:
        require(image_class==1,'force_C applies only to positive candidates')
        config['C_fraction']=float(force_C)
    seed = seed_override
    if seed is None:
        seed=int(config['seed'])+(attempt-1)*1000000007+index*100003+(17 if image_class else 991)
    require(type(seed) is int and seed>=0,'Invalid explicit sample seed')
    if not image_class:
        config['seed']=seed-index*100003-991
    admission=_WORKER.get('admission_policy')
    early_threshold=(admission['threshold_raw'] if image_class and force_C is False and admission else None)
    binding={'schema':'eafd.production019.attempt.v1','id':sid,'image_class':image_class,
             'index':index,'attempt':attempt,'seed':seed,'force_C':force_C,
             'config':config,'config_sha256':canonical_sha(config),'input_manifest_ref':bundle.manifest_ref}
    if early_threshold is not None:
        binding['early_C_preflight']={'threshold_raw':early_threshold,'admission_policy_sha256':canonical_sha(admission)}
    terminal_threshold=(admission['threshold_raw'] if image_class and force_C is True and admission else None)
    if terminal_threshold is not None:
        binding['terminal_total_preflight']={'threshold_raw':terminal_threshold,
            'admission_policy_sha256':canonical_sha(admission),
            'terminal_policy':copy.deepcopy(TERMINAL_D_POLICY)}
    write_json(attempt_root/'attempt_binding.json',binding)
    work=attempt_root/'transient';work.mkdir();stage='GENERATE';started=time.monotonic()
    try:
        baseline=work/'baseline011';baseline.mkdir();(baseline/'samples').mkdir();shutil.copy2(_WORKER['root']/'ROI.png',baseline/'ROI.png')
        if image_class:
            extra={'score_preflight_threshold':early_threshold} if early_threshold is not None else {}
            rgb,masks,meta=generate_positive(bundle,_WORKER['catalog'],index,config,seed_override=seed,**extra)
            if force_C is not None:
                require(meta['C_requested'] is force_C and bool(masks['C'].any()) is force_C,'Forced C presence differs')
        else:
            # Existing function has no seed_override; shift only its seed base.
            rgb,masks,meta=generate_negative(bundle,index,config)
            require(meta['seed']==seed,'Negative actual seed differs')
        stage='PUBLISH_BASELINE';bentry=publish_sample(baseline,rgb,masks,meta)
        read_saved_sample(baseline,bentry,bundle.rows,bundle)
        if terminal_threshold is not None:
            stage='BASELINE_TERMINAL_SCORE_PREFLIGHT'
            baseline_metadata=baseline/'samples'/sid/'metadata.json'
            require_terminal_total_possible(json.loads(baseline_metadata.read_text()),masks,roi,
                terminal_threshold,TERMINAL_D_POLICY,pin(baseline_metadata))
        if image_class:
            seam=work/'seam012';terminal=work/'terminal013'
            for p in (seam,terminal):
                p.mkdir();(p/'samples').mkdir();shutil.copy2(_WORKER['root']/'ROI.png',p/'ROI.png')
            stage='SEAM012';sentry=repair_one(baseline,seam,bentry,roi)
            sm=json.loads((seam/'samples'/sid/'metadata.json').read_text())
            stage='TERMINAL013';tentry=publish_positive(bundle,seam/'samples'/sid,terminal/'samples'/sid,terminal,sm,roi)
            source_sample=terminal/'samples'/sid
        else:
            source_sample=baseline/'samples'/sid
        final_meta=json.loads((source_sample/'metadata.json').read_text())
        final_masks=read_masks(source_sample/'masks_rgba.png')
        result={**{k:binding[k] for k in ('id','image_class','index','attempt','seed','force_C')},
                'status':'BUILT_SCORED_CANDIDATE','attempt_root':str(attempt_root),'transient_root':str(work),
                'baseline_root':str(baseline),'source_sample':str(source_sample),
                'scores':copy.deepcopy(final_meta['scores']),'C_requested':final_meta.get('C_requested',False),
                'factor_pixels':{f:int(final_masks[f].sum()) for f in FACTORS},
                'seconds':time.monotonic()-started}
        write_json(attempt_root/'built_candidate.json',result)
        return result
    except TerminalScoreUpperBoundRejected as exc:
        require(stage=='BASELINE_TERMINAL_SCORE_PREFLIGHT' and image_class==1
                and force_C is True and terminal_threshold is not None,
                'Terminal score rejection outside a verified C-present baseline')
        validate_terminal_bound(exc.evidence,terminal_threshold)
        snapshot=attempt_root/'terminal_bound_baseline_metadata.json'
        shutil.copy2(baseline_metadata,snapshot)
        require(all(pin(snapshot)[k]==exc.evidence['baseline_metadata_ref'][k]
                    for k in ('sha256','bytes')),'Terminal bound baseline snapshot differs')
        payloads={str(p.relative_to(work)):pin(p) for p in sorted(work.rglob('*')) if p.is_file()}
        require(not any(p.is_symlink() for p in work.rglob('*')),'Linked baseline transient')
        partial={**{k:binding[k] for k in ('id','image_class','index','attempt','seed','force_C')},
            'status':'REJECT_SCORE_POLICY','stage':stage,'scores':None,
            'upper_bound_not_final_score':True,'bound_evidence':exc.evidence,
            'attempt_root':str(attempt_root),'transient_root':str(work),
            'baseline_metadata_snapshot_ref':pin(snapshot),'transient_payload_refs':payloads,
            'seconds':time.monotonic()-started,'RGB_blending_started':True,
            'baseline_readback_passed':True,'seam012_or_terminal013_started':False}
        write_json(attempt_root/'terminal_score_preflight_rejection.json',partial)
        exc.partial_rejection=partial
        raise
    except EarlyCRequired as exc:
        require(stage=='GENERATE' and image_class==1 and force_C is False and early_threshold is not None,
                'Unexpected early-C signal outside configured C-absent generation')
        validate_rejection_evidence(exc.evidence,early_threshold)
        partial={**{k:binding[k] for k in ('id','image_class','index','attempt','seed','force_C')},
                 'status':'REJECT_SCORE_POLICY','stage':'GEOMETRY_SCORE_PREFLIGHT',
                 'scores':None,'upper_bound_not_final_score':True,'bound_evidence':exc.evidence,
                 'planned_sources':getattr(exc,'planned_sources',[]),
                 'attempt_root':str(attempt_root),'transient_root':str(work),
                 'seconds':time.monotonic()-started,'RGB_blending_started':False}
        write_json(attempt_root/'score_preflight_rejection.json',partial)
        exc.partial_rejection=partial
        raise
    except Exception as exc:
        write_json(attempt_root/'build_failure.json',{'status':'FAIL','stage':stage,'error_type':type(exc).__name__,
          'error':str(exc),'diagnostics':getattr(exc,'diagnostics',None),'traceback':traceback.format_exc(),
          'seconds':time.monotonic()-started,'transient_preserved':True})
        raise


def _copy_payloads(candidate, target):
    """Keep source/geometry maps; omit repeated RGB previews and float render proofs."""
    sample=Path(candidate['source_sample']);base=Path(candidate['baseline_root'])/'samples'/candidate['id']
    shutil.copy2(base/'metadata.json',target/'baseline_metadata.json')
    for name in ('contributions.npz','d_extensions.npz','gap_completion.npz'):
        if (base/name).exists():shutil.copy2(base/name,target/name)
    if candidate['image_class']:
        shutil.copy2(sample/'terminal_D_completion.npz',target/'terminal_D_completion.npz')
        shutil.copy2(sample/'parent012/metadata.json',target/'seam_metadata.json')
        shutil.copy2(sample/'parent012/parent_metadata.json',target/'baseline_source_metadata.json')
        shutil.copy2(sample/'metadata.json',target/'terminal_metadata.json')
    return {p.name:pin(p,target) for p in sorted(target.iterdir()) if p.is_file()}


def render_candidate(candidate, c_policy=None):
    """Return a read-back candidate directory. Driver still must admit it."""
    require(_WORKER,'worker_init must be called first')
    attempt_root=Path(candidate['attempt_root']).resolve()
    require(_WORKER['root'] in attempt_root.parents and (attempt_root/'built_candidate.json').is_file(),'Unknown candidate root')
    require(json.loads((attempt_root/'built_candidate.json').read_text())==candidate,'Candidate changed from build receipt')
    sample=Path(candidate['source_sample']);meta=json.loads((sample/'metadata.json').read_text())
    masks=read_masks(sample/'masks_rgba.png');roi=_WORKER['roi'];rgb=read_rgb(sample/'image.png')
    baseline=json.loads((Path(candidate['baseline_root'])/'samples'/candidate['id']/'metadata.json').read_text())
    started=time.monotonic();appearance={};candidate_root=attempt_root/'candidate';candidate_root.mkdir(exist_ok=False)
    (candidate_root/'samples').mkdir();shutil.copy2(_WORKER['root']/'ROI.png',candidate_root/'ROI.png')
    target=candidate_root/'samples'/candidate['id'];target.mkdir(exist_ok=False)
    try:
        if candidate['image_class']:
            with np.load(sample/'terminal_D_completion.npz',allow_pickle=False) as z:payload={k:z[k].copy() for k in z.files}
            with np.load(sample/'parent012/gap_completion.npz',allow_pickle=False) as z:valid=z['pre_fill_valid'].copy()
            old=json.loads((sample/'parent012/metadata.json').read_text())
            rgb015,s015=render_015(rgb,masks,roi,read_rgb(sample/'before_terminal_D.png'),payload,valid,
                                  old['gap_completion']['patches'],_WORKER['source'],baseline,meta['seed'])
            del payload,valid
            final,s018=render_018(rgb015,masks,roi,_WORKER['source'],meta)
            appearance={'stage_order':['015','018'],'015':s015,'018':s018,
                        '016_comparison_only_not_rendered':True}
        else:
            final=rgb
            appearance={'stage_order':[],'negative_policy':'accepted_original_whole_surface_rotation_gain_and_quilt; no positive-only appearance passes',
                        'output_RGB':array_ref(final)}
        require(np.array_equal(read_masks(sample/'masks_rgba.png')['D'],masks['D']),'Final mask source changed')
        require(not final[~roi].any(),'Final pixels outsideROI')
        packed=np.stack([masks[f].astype(np.uint8)*255 for f in FACTORS],axis=-1)
        Image.fromarray(final).save(target/'image.png')
        Image.fromarray(packed).save(target/'masks_rgba.png')
        thumb=Image.fromarray(final);thumb.thumbnail((320,320));thumb.save(target/'thumb.jpg',quality=90)
        proof_refs=_copy_payloads(candidate,target)
        # Historical snapshots deliberately retain their original raw refs. Only
        # payload_refs/artifact_refs below are active paths in this final package.
        retained_keys=('id','image_class','seed','source','C_requested','scores','final_score_evidence',
          'score_update_proof','geometry','mask_channel_order','mask_encoding','input_manifest_sha256',
          'source_reference_base','score_is_calibrated_probability','physical_ground_truth_claimed',
          'unmarked_pixels_are_exhaustive_physical_negative_GT','split','surface_transform','factors',
          'scores_recomputed_from_final_masks','geometry_changed_by_gap_copy','geometry_changed_by_gap_copy_scope',
          'surface_coverage_changed_by_gap_copy','gap_completion','gap_completion_policy','config_sha256',
          'parent_generation_config_sha256')
        final_meta={k:copy.deepcopy(meta[k]) for k in retained_keys if k in meta}
        final_meta.update(schema='eafd.production019.sample.v1',artifact_path_base='sample_directory',
          appearance=appearance,C_policy=copy.deepcopy(c_policy),production={'index':candidate['index'],'attempt':candidate['attempt'],
           'force_C':candidate['force_C'],'state':'VALIDATED_CANDIDATE_REQUIRES_ADMISSION_RECEIPT','threshold_policy_applied_by_driver':True,
           'source_geometry_stage':'terminal013' if candidate['image_class'] else 'baseline011',
           'historical_metadata_files':['baseline_metadata.json','seam_metadata.json','terminal_metadata.json'],
           'historical_refs_scope':'raw immutable source/stage provenance; transient RGB/proofs may be removed only after admission; do not resolve as active output artifacts'},
          payload_refs=proof_refs,
          validation={'status':'PASS_ADAPTER_SAVED_RGB_MASKS_AND_APPROVED_STAGE_INVARIANTS',
            'independent_audit_required':True,'visual_quality_certified':False,
            'scores_unchanged_after_terminal_geometry':True})
        final_meta['artifact_refs']={p.name:pin(p,target) for p in sorted(target.iterdir()) if p.is_file()}
        write_json(target/'metadata.json',final_meta)
        require(np.array_equal(read_rgb(target/'image.png'),final),'Final RGB readback differs')
        saved_masks=read_masks(target/'masks_rgba.png')
        require(all(np.array_equal(saved_masks[f],masks[f]) for f in FACTORS),'Final masks readback differ')
        require(json.loads((target/'metadata.json').read_text())['scores']==candidate['scores'],'Final scores changed')
        entry={**candidate,'status':'RENDERED_CANDIDATE_PENDING_ADMISSION','candidate_dir':str(target),'sample_dir':str(target),
               'metadata_ref':pin(target/'metadata.json'),'RGB_pixel_sha256':array_ref(final)['sha256'],
               'appearance_seconds':time.monotonic()-started,'artifact_refs':final_meta['artifact_refs']}
        write_json(attempt_root/'rendered_candidate.json',entry)
        return entry
    except Exception as exc:
        write_json(attempt_root/'render_failure.json',{'status':'FAIL','error_type':type(exc).__name__,
          'error':str(exc),'traceback':traceback.format_exc(),'seconds':time.monotonic()-started,
          'transient_preserved':True})
        raise


def publish_candidate(candidate, final_samples_root=None):
    """Driver calls only after score, C-policy and duplicate admission checks."""
    src=Path(candidate['candidate_dir']).resolve();attempt=Path(candidate['attempt_root']).resolve()
    require(src==attempt/'candidate'/'samples'/candidate['id'] and _WORKER['root'] in attempt.parents,'Unexpected candidate path')
    require(json.loads((attempt/'rendered_candidate.json').read_text())==candidate,'Rendered candidate receipt changed')
    require(pin(src/'metadata.json')==candidate['metadata_ref'],'Candidate metadata changed')
    root=Path(final_samples_root).resolve() if final_samples_root else _WORKER['root']/'samples'
    require(root==_WORKER['root']/'samples','Publication must stay in current run samples')
    target=root/candidate['id'];require(not target.exists(),'Refusing to replace existing sample')
    os.rename(src,target)
    entry={k:copy.deepcopy(candidate[k]) for k in ('id','image_class','index','attempt','seed','scores','C_requested','factor_pixels','RGB_pixel_sha256')}
    entry.update(status='PUBLISHED_REQUIRES_COORDINATOR_RECEIPT',metadata_ref=pin(target/'metadata.json',_WORKER['root']),
                 artifact_refs={p.name:pin(p,_WORKER['root']) for p in sorted(target.iterdir()) if p.is_file()},
                 sample_dir=str(target),attempt_root=str(attempt))
    write_json(attempt/'publication.json',entry)
    return entry


def cleanup_terminal_score_preflight(partial):
    """Delete this rejected baseline only after matching durable driver evidence."""
    require(isinstance(partial,dict),'Missing terminal score rejection')
    root=_WORKER['root'];attempt=Path(partial['attempt_root']).resolve()
    expected=root/'attempts'/partial['id']/f"attempt_{partial['attempt']:04d}"
    require(attempt==expected and not expected.is_symlink(),'Terminal rejection path differs')
    binding=json.loads((attempt/'attempt_binding.json').read_text())
    saved=json.loads((attempt/'terminal_score_preflight_rejection.json').read_text())
    require(saved==partial and all(binding[k]==partial[k] for k in
        ('id','image_class','index','attempt','seed','force_C')),'Terminal rejection binding differs')
    require(partial['image_class']==1 and partial['force_C'] is True and partial['scores'] is None
        and partial['upper_bound_not_final_score'] is True and partial['baseline_readback_passed'] is True
        and partial['seam012_or_terminal013_started'] is False,'Terminal rejection scope differs')
    validate_terminal_bound(partial['bound_evidence'],binding['terminal_total_preflight']['threshold_raw'])
    require(partial['bound_evidence']['max_terminal_D_extension_fraction']==
        binding['terminal_total_preflight']['terminal_policy']['max_extension_fraction'],
        'Terminal cap differs from attempt-bound policy')
    snapshot=attempt/'terminal_bound_baseline_metadata.json'
    require(pin(snapshot)==partial['baseline_metadata_snapshot_ref'],'Baseline snapshot changed')
    rejection=root/'rejections'/partial['id']/f"{partial['attempt']:04d}.json"
    rejected=json.loads(rejection.read_text())
    require(rejected.get('status')=='REJECT_SCORE_POLICY' and rejected.get('scores') is None
        and rejected.get('upper_bound_not_final_score') is True
        and rejected.get('bound_evidence')==partial['bound_evidence']
        and rejected.get('C_policy',{}).get('next_force_C') is True
        and all(rejected[k]==partial[k] for k in ('id','attempt','seed')),
        'Terminal rejection lacks matching durable driver evidence')
    work=attempt/'transient'
    require(str(work)==partial['transient_root'] and work.is_dir() and not work.is_symlink(),
        'Unexpected terminal rejection transient path')
    require(not any(p.is_symlink() for p in work.rglob('*')),'Linked terminal transient')
    actual={str(p.relative_to(work)):pin(p) for p in sorted(work.rglob('*')) if p.is_file()}
    require(actual==partial['transient_payload_refs'],'Baseline transient changed after rejection')
    require({p.name for p in work.iterdir()}=={'baseline011'},'Later stage exists unexpectedly')
    shutil.rmtree(work)
    write_json(attempt/'transient_cleanup.json',{'scope':'terminal_bound_rejected_own_baseline_only',
        'removed_path':str(work),'authority':pin(rejection),'preserved_attempt_JSON':True,
        'baseline_metadata_snapshot_ref':pin(snapshot),'RGB_was_generated':True})


def cleanup_score_preflight(partial):
    """Remove only the bound, still-empty baseline after a durable rejection."""
    require(isinstance(partial,dict),'Missing partial score rejection')
    attempt=Path(partial['attempt_root']).resolve();root=_WORKER['root']
    expected=root/'attempts'/partial['id']/f"attempt_{partial['attempt']:04d}"
    require(attempt==expected and not expected.is_symlink(),'Early rejection attempt path differs')
    binding=json.loads((attempt/'attempt_binding.json').read_text())
    saved=json.loads((attempt/'score_preflight_rejection.json').read_text())
    require(saved==partial and all(binding[k]==partial[k] for k in ('id','image_class','index','attempt','seed','force_C')),
            'Early rejection attempt binding differs')
    require(partial['image_class']==1 and partial['force_C'] is False and partial['scores'] is None
            and partial['upper_bound_not_final_score'] is True and not partial['RGB_blending_started'],
            'Early rejection scope differs')
    validate_rejection_evidence(partial['bound_evidence'],binding['early_C_preflight']['threshold_raw'])
    rejection=root/'rejections'/partial['id']/f"{partial['attempt']:04d}.json"
    rejected=json.loads(rejection.read_text())
    require(rejected.get('status')=='REJECT_SCORE_POLICY' and rejected.get('scores') is None
            and rejected.get('upper_bound_not_final_score') is True
            and rejected.get('bound_evidence')==partial['bound_evidence']
            and all(rejected[k]==partial[k] for k in ('id','attempt','seed')),
            'Early rejection has no matching durable driver authority')
    work=attempt/'transient';baseline=work/'baseline011';samples=baseline/'samples';roi=baseline/'ROI.png'
    require(str(work)==partial['transient_root'] and work.is_dir() and not work.is_symlink(),
            'Unexpected early-rejection transient directory')
    children=list(work.rglob('*'))
    require({str(p.relative_to(work)) for p in children}=={'baseline011','baseline011/samples','baseline011/ROI.png'}
            and not any(p.is_symlink() for p in children) and baseline.is_dir() and samples.is_dir() and roi.is_file(),
            'Early rejection transient is not an empty unpublished baseline')
    before=pin(roi);original=pin(root/'ROI.png')
    require(all(before[k]==original[k] for k in ('sha256','bytes')),'Early baseline ROI differs')
    # Delete only the known file and empty directories. Unexpected/racing new
    # files make rmdir fail; no recursive deletion can remove unknown payloads.
    roi.unlink();samples.rmdir();baseline.rmdir();work.rmdir()
    write_json(attempt/'transient_cleanup.json',{'scope':'early_C_unpublished_empty_baseline_only',
        'removed_path':str(work),'authority':pin(rejection),'preserved_attempt_JSON':True,
        'removed_ROI_ref':before,'RGB_was_not_generated':True})


def cleanup_transient(candidate):
    """Remove only new work after publication or explicit score-policy rejection."""
    attempt=Path(candidate['attempt_root']).resolve();work=attempt/'transient'
    require(_WORKER['root'] in attempt.parents, 'Attempt lies outside current run')
    require((attempt/'attempt_binding.json').is_file() and (attempt/'built_candidate.json').is_file(),'Own attempt binding missing')
    built=json.loads((attempt/'built_candidate.json').read_text())
    require(all(built[k]==candidate[k] for k in ('id','attempt','seed','scores')),'Cleanup candidate binding differs')
    authority={}
    if (attempt/'publication.json').is_file():
        publication=json.loads((attempt/'publication.json').read_text())
        sample=Path(publication['sample_dir']).resolve()
        require(sample==_WORKER['root']/'samples'/candidate['id'],'Unexpected published sample path')
        for ref in publication['artifact_refs'].values():checked(_WORKER['root'],ref)
        authority={'kind':'published_candidate','receipt':pin(attempt/'publication.json')}
    else:
        rejection=_WORKER['root']/'rejections'/candidate['id']/f"{candidate['attempt']:04d}.json"
        require(rejection.is_file(),'No matching publication or explicit score-policy rejection')
        rejected=json.loads(rejection.read_text())
        require(rejected.get('status')=='REJECT_SCORE_POLICY' and
                all(rejected[k]==candidate[k] for k in ('id','attempt','seed','scores')),
                'Score rejection binding differs')
        authority={'kind':'explicit_score_policy_rejection','receipt':pin(rejection)}
    require(work.is_dir() and not work.is_symlink(),'Unexpected transient directory')
    # Compact stage metadata remain available even for discarded low-score trials.
    snapshot=attempt/'transient_metadata';snapshot.mkdir(exist_ok=False)
    for p in sorted(work.glob('*/samples/*/metadata.json')):
        name=p.parents[2].name+'_metadata.json';shutil.copy2(p,snapshot/name)
    refs={str(p.relative_to(snapshot)):pin(p,snapshot) for p in snapshot.iterdir()}
    shutil.rmtree(work)
    write_json(attempt/'transient_cleanup.json',{'scope':'new019_own_attempt_transient_only','removed_path':str(work),
               'authority':authority,'preserved_attempt_JSON':True,'stage_metadata_snapshots':refs})


def run_sample(image_class,index,attempt,seed_override=None,force_C=None):
    """Convenience wrapper; no implicit production admission or cleanup."""
    return render_candidate(build_candidate(image_class,index,attempt,seed_override,force_C))
