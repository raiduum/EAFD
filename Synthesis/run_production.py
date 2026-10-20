"""020 driver: preserve admitted019 artifacts and continue pinned attempts."""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import fcntl
import hashlib
import json
import multiprocessing
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
for part in ('vendor018', 'vendor015', 'vendor014'):
    sys.path.insert(0, str(HERE / part))
from eafd_synthesis.catalog import Bundle, build_catalog, canonical_sha, file_ref, verify_bundle
from eafd_synthesis.cfgd100_policy import retryable_geometry
from eafd_synthesis.score_preflight import EarlyCRequired, validate_rejection_evidence
from eafd_synthesis.terminal_score_bound024 import (
    TerminalScoreUpperBoundRejected, rejection_policy as terminal_bound_policy)
from production_policy import validate_policy, optional_c, decision
from import_completed020 import (import_completed, semantic_config,
                                 STATUS as IMPORT_STATUS, same_pin as same_import_pin,
                                 resolve as resolve_import_path, pin as import_pin)

STATUS = 'PASS_EXACT_COUNTS_AND_INDEPENDENT_SAMPLE_AUDIT'
MAX_WORKERS = 192
WORK = {}


def validate_workers(workers):
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError('Workers must be an integer in1..192')


def retryable_candidate_error(exc, image_class):
    """Retry only documented geometry failures, never admit erased components."""
    if retryable_geometry(exc):
        return True
    return (type(image_class) is int and image_class == 0
            and isinstance(exc, ValueError)
            and re.fullmatch(
                r'[CFGD] source components disappeared under nearest-neighbor resolution matching: '
                r'\[[1-9][0-9]*(?:, [1-9][0-9]*)*\]', str(exc)) is not None)


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    with temp.open('xb') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    os.link(temp, path)
    temp.unlink()


def replace_progress(path, value):
    path = Path(path); temp = path.with_name('.progress.' + uuid.uuid4().hex)
    with temp.open('x') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def init_worker(bundle, root, catalog, config, policy, max_attempts, continuation=None):
    import production_pipeline as pipeline
    pipeline.worker_init(bundle, root, catalog, config)
    pipeline.set_admission_policy(policy)
    WORK.update(bundle=bundle, root=Path(root), config=config, policy=policy,
                max_attempts=max_attempts, pipeline=pipeline, continuation=continuation or {})


def early_C_policy(evidence, index, policy):
    validate_rejection_evidence(evidence,policy['threshold_raw'])
    return {'accepted':False,'FGD_weighted_sum':None,'final_weighted_sum':None,
            'threshold_raw':policy['threshold_raw'],'FGD_below_threshold':True,
            'optional_C_slot':optional_c(policy['seed'],index),'C_required':True,'C_present':False,
            'next_force_C':True,'reason':'MANDATORY_C_PROVEN_BY_CONSERVATIVE_UPPER_BOUND',
            'total_floor_met':False,'upper_bound_not_final_score':True,
            'FGD_upper_bound_raw':evidence['FGD_upper_bound_raw']}


def next_job_state(root, sid, image_class, index, policy, imported=None, max_attempts=64):
    """Keep both attempt numbering and the last score-policy C transition."""
    root = Path(root); prior = imported or {}
    first = prior.get('next_attempt', 1)
    if type(first) is not int or first < 1:
        raise ValueError('Invalid imported next attempt: '+sid)
    force = prior.get('force_C_for_next_attempt', optional_c(policy['seed'], index) if image_class else None)
    maximum = first-1
    records = {}
    for kind in ('failures', 'rejections'):
        for path in sorted((root/kind/sid).glob('*.json')):
            number = int(path.stem); row = json.loads(path.read_text())
            if row.get('status') == 'FAIL_INTEGRITY':
                raise ValueError('Previous integrity failure requires explicit repair/new binding: '+sid)
            if row.get('id') != sid or row.get('attempt') != number:
                raise ValueError('Failure/rejection identity mismatch: '+str(path))
            records.setdefault(number, {})[kind] = row; maximum = max(maximum, number)
    for directory in sorted((root/'attempts'/sid).glob('attempt_*')):
        if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r'attempt_[0-9]{4}', directory.name):
            raise ValueError('Invalid attempt directory: '+str(directory))
        number = int(directory.name[-4:]); maximum = max(maximum, number)
        bp = directory/'attempt_binding.json'
        if bp.exists():
            row = json.loads(bp.read_text())
            if row.get('id') != sid or row.get('attempt') != number:
                raise ValueError('Attempt binding identity mismatch: '+str(bp))
            records.setdefault(number, {})['binding'] = row
        pp=directory/'score_preflight_rejection.json'
        if pp.exists():
            partial=json.loads(pp.read_text())
            if (not bp.exists() or partial.get('id')!=sid or partial.get('attempt')!=number
                    or partial.get('image_class')!=1 or image_class!=1 or partial.get('force_C') is not False
                    or partial.get('status')!='REJECT_SCORE_POLICY' or partial.get('scores') is not None
                    or partial.get('upper_bound_not_final_score') is not True
                    or any(partial.get(k)!=row.get(k) for k in ('id','image_class','index','attempt','seed','force_C'))):
                raise ValueError('Invalid durable early-C rejection: '+str(pp))
            early_C_policy(partial['bound_evidence'],index,policy)
            records.setdefault(number,{})['preflight_rejection']=partial
        tp=directory/'terminal_score_preflight_rejection.json'
        if tp.exists():
            partial=json.loads(tp.read_text())
            if (not bp.exists() or image_class!=1 or partial.get('force_C') is not True
                    or partial.get('status')!='REJECT_SCORE_POLICY' or partial.get('scores') is not None
                    or partial.get('upper_bound_not_final_score') is not True
                    or partial.get('baseline_readback_passed') is not True
                    or partial.get('seam012_or_terminal013_started') is not False
                    or any(partial.get(k)!=row.get(k) for k in ('id','image_class','index','attempt','seed','force_C'))):
                raise ValueError('Invalid durable terminal-total rejection: '+str(tp))
            terminal_bound_policy(partial['bound_evidence'],index,policy)
            cap=row['terminal_total_preflight']['terminal_policy']['max_extension_fraction']
            if partial['bound_evidence']['max_terminal_D_extension_fraction']!=cap:
                raise ValueError('Terminal rejection cap differs from attempt binding')
            records.setdefault(number,{})['terminal_preflight_rejection']=partial
    for number, state in sorted(records.items()):
        if number < first:
            raise ValueError('New attempt overlaps imported history: '+sid)
        if 'binding' in state:
            force = state['binding'].get('force_C')
        if 'preflight_rejection' in state or 'terminal_preflight_rejection' in state:
            force=True  # Covers a crash after pipeline receipt but before driver receipt.
        if 'rejections' in state:
            rejection = state['rejections']
            if rejection.get('status') != 'REJECT_SCORE_POLICY':
                raise ValueError('Unrecognized score rejection')
            if 'preflight_rejection' in state and (rejection.get('bound_evidence')!=state['preflight_rejection']['bound_evidence']
                                                   or rejection['C_policy'].get('next_force_C') is not True):
                raise ValueError('Early-C driver and partial receipts disagree')
            if 'terminal_preflight_rejection' in state and (
                    rejection.get('bound_evidence')!=state['terminal_preflight_rejection']['bound_evidence']
                    or rejection['C_policy'].get('next_force_C') is not True):
                raise ValueError('Terminal driver and partial receipts disagree')
            force = rejection['C_policy']['next_force_C']
    if (image_class and type(force) is not bool) or (not image_class and force is not None):
        raise ValueError('Invalid continued C state: '+sid)
    if maximum+1 > max_attempts:
        raise ValueError('Existing attempt bound exhausted: '+sid)
    return {'next_attempt': maximum+1, 'force_C_for_next_attempt': force,
            'last_source_attempt': prior.get('last_source_attempt'),
            'prior_history_preserved': bool(prior) or bool(records)}


def load_import_state(root, config, *, fresh):
    """Only a finished, pinned import can contribute to final completed counts."""
    root = Path(root); spec = config.get('import_completed020')
    if spec is None:
        if (root/'import_completed020.json').exists() or (root/'source_imports').exists():
            raise ValueError('Unconfigured imported data present')
        return {}, None
    rp = root/'import_completed020.json'; bp = root/'import_completed020_binding.json'
    if not rp.is_file():
        raise ValueError('Source import did not finish; workers may not start')
    report = json.loads(rp.read_text())
    if (report.get('status') != IMPORT_STATUS or report.get('source_root') != str(Path(spec['source_root']).resolve())
            or report.get('target_root') != str(root.resolve())):
        raise ValueError('Import report authority differs')
    if fresh:
        write_new(bp, {'schema':'eafd.import020.local_binding.v1', 'import_report_ref':file_ref(rp,root),
                      'configured_source':spec,'prior_independent_audit_reused_not_rerun':True})
    bound = json.loads(bp.read_text())
    if bound.get('configured_source') != spec:
        raise ValueError('Import source configuration differs on resume')
    same_import_pin(file_ref(rp),bound['import_report_ref'],'Pinned import report')
    for name in ('continuation_ref','source_snapshot_ref','source_binding_ref','source_stop_ref'):
        ref=report[name]; path=resolve_import_path(root.resolve(),ref['path'])
        same_import_pin(import_pin(path),ref,'Pinned '+name)
    continuation=json.loads((root/report['continuation_ref']['path']).read_text())['by_id']
    for row in report['samples']:
        ref=row['target_completed_ref']
        same_import_pin(import_pin(resolve_import_path(root.resolve(),ref['path'])),ref,'Imported completed receipt')
    return continuation, report


def run_job(job):
    image_class, index, first_attempt = job
    from audit_production import audit_saved_sample
    pipeline = WORK['pipeline']; root = WORK['root']; policy = WORK['policy']
    sid = f"{'positive' if image_class else 'negative'}_{index:06d}"
    continued = WORK.get('continuation', {}).get(sid)
    if continued and continued['next_attempt'] != first_attempt:
        raise ValueError('Worker attempt differs from verified continuation')
    force_c = (continued['force_C_for_next_attempt'] if continued else
               optional_c(policy['seed'], index) if image_class else None)
    started = time.monotonic(); failures = []
    retry_stride = 1000000007 * (1 if image_class else len(pipeline.get_worker_bundle().groups['negative']))
    for attempt in range(first_attempt, WORK['max_attempts'] + 1):
        seed = int(WORK['config']['seed']) + (attempt-1)*retry_stride + index*100003 + (17 if image_class else 29)
        candidate = None
        try:
            if shutil.disk_usage(root).free < 80_000_000_000:
                raise RuntimeError('Disk reserve below80GB; no new synthesis attempt started')
            candidate = pipeline.build_candidate(image_class, index, attempt, seed_override=seed, force_C=force_c)
            cpolicy = None
            if image_class:
                cpolicy = decision(candidate['scores'], candidate['C_requested'], index, policy)
                if not cpolicy['accepted']:
                    force_c = cpolicy['next_force_C']
                    reject = {'id':sid,'attempt':attempt,'seed':seed,'status':'REJECT_SCORE_POLICY',
                              'C_policy':cpolicy,'scores':candidate['scores']}
                    write_new(root/'rejections'/sid/f'{attempt:04d}.json', reject)
                    pipeline.cleanup_transient(candidate)
                    failures.append({'attempt':attempt,'status':'REJECT_SCORE_POLICY'})
                    continue
            final = pipeline.render_candidate(candidate, c_policy=cpolicy)
            # This reader is independent of producer policy and final-score aggregation.
            with pipeline.cpu_audit_backend():
                audit = audit_saved_sample(final['sample_dir'], WORK['bundle'], policy, entry=final,
                                           bundle=pipeline.get_worker_bundle())
            if audit.get('status') != 'PASS':
                raise ValueError('Independent sample audit failed: ' + json.dumps(audit, ensure_ascii=False)[:3000])
            return {'status':'PASS','prepared_candidate':final,'admission_details':{
                        'C_policy':cpolicy, 'index':index, 'image_class':image_class,
                        'attempt':attempt, 'attempt_seed':seed, 'seconds':time.monotonic()-started,
                        'prior_attempts':failures, 'continued_history':continued, 'independent_audit':audit}}
        except Exception as exc:
            if isinstance(exc,TerminalScoreUpperBoundRejected):
                try:
                    if image_class!=1 or force_c is not True or candidate is not None:
                        raise ValueError('Terminal total rejection outside C-present positive build')
                    cpolicy=terminal_bound_policy(exc.evidence,index,policy)
                    reject={'id':sid,'attempt':attempt,'seed':seed,'status':'REJECT_SCORE_POLICY',
                        'C_policy':cpolicy,'scores':None,'upper_bound_not_final_score':True,
                        'bound_evidence':exc.evidence,'stage':'BASELINE_TERMINAL_SCORE_PREFLIGHT'}
                    write_new(root/'rejections'/sid/f'{attempt:04d}.json',reject)
                    pipeline.cleanup_terminal_score_preflight(exc.partial_rejection)
                    force_c=True
                    failures.append({'attempt':attempt,'status':'REJECT_SCORE_POLICY',
                        'upper_bound_not_final_score':True,'stage':'BASELINE_TERMINAL_SCORE_PREFLIGHT'})
                except Exception as invalid:
                    exc=invalid
                else:
                    continue
            if isinstance(exc,EarlyCRequired):
                try:
                    if image_class!=1 or force_c is not False or candidate is not None:
                        raise ValueError('Early-C rejection outside a C-absent positive build')
                    cpolicy=early_C_policy(exc.evidence,index,policy)
                    reject={'id':sid,'attempt':attempt,'seed':seed,'status':'REJECT_SCORE_POLICY',
                            'C_policy':cpolicy,'scores':None,'upper_bound_not_final_score':True,
                            'bound_evidence':exc.evidence,'stage':'GEOMETRY_SCORE_PREFLIGHT'}
                    write_new(root/'rejections'/sid/f'{attempt:04d}.json',reject)
                    pipeline.cleanup_score_preflight(exc.partial_rejection)
                    force_c=True
                    failures.append({'attempt':attempt,'status':'REJECT_SCORE_POLICY',
                                     'upper_bound_not_final_score':True})
                except Exception as invalid:
                    exc=invalid  # Fail closed on evidence, cleanup or receipt problems.
                else:
                    continue
            retry = retryable_candidate_error(exc, image_class)
            failure = {'id':sid,'image_class':image_class,'index':index,'attempt':attempt,'seed':seed,
                       'status':'RETRY_GEOMETRY' if retry else 'FAIL_INTEGRITY',
                       'error_type':type(exc).__name__,'error':str(exc),
                       'traceback':''.join(traceback.format_exception(type(exc),exc,exc.__traceback__)),
                       'seconds':time.monotonic()-started}
            write_new(root/'failures'/sid/f'{attempt:04d}.json', failure)
            failures.append({k:failure[k] for k in ('attempt','status','error_type','error')})
            if not retry:
                return {'status':'FAIL','failure':failure}
    return {'status':'FAIL','failure':{'id':sid,'error':'Bounded attempts exhausted',
             'status':'FAIL_ATTEMPTS_EXHAUSTED','attempts':failures,'seconds':time.monotonic()-started}}


def code_pins():
    return {str(p.relative_to(HERE)):file_ref(p) for p in sorted(HERE.rglob('*.py'))}


def recover_renamed_publications(root, bundle_root, policy, audit_sample, worker_bundle):
    """Repair only the rename -> publication receipt crash window, after raw/audit checks."""
    root = Path(root).resolve()
    for target in sorted((root/'samples').iterdir()):
        if not target.is_dir() or target.is_symlink():
            raise ValueError('Unexpected entry in samples during recovery: '+str(target))
        sid = target.name
        publications = list((root/'attempts'/sid).glob('attempt_*/publication.json'))
        if publications:
            if len(publications) != 1:
                raise ValueError('Ambiguous existing publications: '+sid)
            continue
        if (root/'completed'/f'{sid}.json').exists():
            raise ValueError('Completed receipt has no publication: '+sid)
        matches = []
        for rp in sorted((root/'attempts'/sid).glob('attempt_*/rendered_candidate.json')):
            c = json.loads(rp.read_text()); attempt = rp.parent.resolve()
            source = attempt/'candidate'/'samples'/sid
            if (c.get('id') != sid or c.get('status') != 'RENDERED_CANDIDATE_PENDING_ADMISSION'
                    or root not in attempt.parents
                    or Path(c['attempt_root']).resolve() != attempt
                    or Path(c['candidate_dir']).resolve() != source
                    or Path(c['sample_dir']).resolve() != source):
                raise ValueError('Rendered candidate recovery binding differs: '+sid)
            if source.exists():
                continue  # This attempt was not the one atomically renamed.
            binding = json.loads((attempt/'attempt_binding.json').read_text())
            built = json.loads((attempt/'built_candidate.json').read_text())
            identity = ('id','image_class','index','attempt','seed','force_C')
            if any(c[k] != binding[k] or c[k] != built[k] for k in identity):
                raise ValueError('Attempt identity differs during recovery: '+sid)
            expected_sid = f"{'positive' if c['image_class'] else 'negative'}_{c['index']:06d}"
            if (c['image_class'] not in (0, 1) or expected_sid != sid
                    or attempt.name != f"attempt_{c['attempt']:04d}"
                    or c['scores'] != built['scores']
                    or Path(c['metadata_ref']['path']).resolve() != source/'metadata.json'):
                raise ValueError('Unbound renamed sample: '+sid)
            if (target/'metadata.json').is_symlink():
                raise ValueError('Renamed metadata may not be a symlink: '+sid)
            actual = file_ref(target/'metadata.json')
            if any(actual[k] != c['metadata_ref'][k] for k in ('sha256','bytes')):
                continue
            meta = json.loads((target/'metadata.json').read_text())
            if meta['artifact_refs'] != c['artifact_refs']:
                raise ValueError('Renamed candidate artifact table changed: '+sid)
            for name, ref in c['artifact_refs'].items():
                p = target/name
                if (Path(name).name != name or ref['path'] != name
                        or p.is_symlink() or not p.is_file()):
                    raise ValueError('Unsafe renamed candidate artifact: '+sid)
                pin = file_ref(p)
                if any(pin[k] != ref[k] for k in ('sha256','bytes')):
                    raise ValueError('Renamed candidate raw artifact changed: '+sid+'/'+name)
            expected_files = set(c['artifact_refs']) | {'metadata.json'}
            if {p.name for p in target.iterdir()} != expected_files:
                raise ValueError('Unexpected renamed candidate files: '+sid)
            entry = {k:c[k] for k in ('id','image_class','index','attempt','seed','scores',
                                      'C_requested','factor_pixels','RGB_pixel_sha256')}
            entry.update(status='PUBLISHED_REQUIRES_COORDINATOR_RECEIPT',
                         metadata_ref=file_ref(target/'metadata.json',root),
                         artifact_refs={p.name:file_ref(p,root) for p in sorted(target.iterdir())},
                         sample_dir=str(target),attempt_root=str(attempt))
            matches.append((attempt,entry))
        if len(matches) != 1:
            raise ValueError('No unique raw-bound rendered candidate for renamed sample: '+sid)
        attempt, entry = matches[0]
        audit = audit_sample(target,bundle_root,policy,entry=entry,bundle=worker_bundle)
        if audit.get('status') != 'PASS':
            raise ValueError('Renamed sample failed independent recovery audit: '+sid)
        # Atomic create preserves any previous publication, including conflicting ones.
        write_new(attempt/'publication.json',entry)


def finalize_receipts(root, counts, rows, unique_count, elapsed):
    """Idempotently close a verified run; never replace a conflicting closure."""
    root = Path(root)
    manifest = {'schema':'eafd.production019.manifest.v1','status':STATUS,
                'counts':counts,'requested_counts':counts,'samples':rows,
                'run_binding_ref':file_ref(root/'run_binding.json',root)}
    if (root/'import_completed020.json').is_file():
        imported = json.loads((root/'import_completed020.json').read_text())
        manifest['execution_lineage'] = {
            'import_report_ref':file_ref(root/'import_completed020.json',root),
            'imported_counts':imported['counts'],
            'newly_generated_counts':{k:counts[k]-imported['counts'][k] for k in counts},
            'imported_samples_keep_original_producer_metadata':True,
            'import_reused_raw_bound_prior_admission_audit_without_rerunning':True}
    mp = root/'manifest.json'
    if mp.exists():
        if canonical_sha(json.loads(mp.read_text())) != canonical_sha(manifest):
            raise ValueError('Existing final manifest differs from verified receipts')
    else:
        write_new(mp,manifest)
    expected = {'status':STATUS,'counts':counts,'requested_counts':counts,'failed_count':0,
                'unique_RGB_count':unique_count,'manifest_ref':file_ref(mp,root)}
    cp = root/'completion.json'
    if cp.exists():
        previous = json.loads(cp.read_text())
        old_elapsed = previous.pop('elapsed_seconds',None)
        if (isinstance(old_elapsed,bool) or not isinstance(old_elapsed,(int,float))
                or not math.isfinite(old_elapsed) or old_elapsed < 0
                or canonical_sha(previous) != canonical_sha(expected)):
            raise ValueError('Existing completion differs from verified closure')
    else:
        write_new(cp,{**expected,'elapsed_seconds':elapsed})


def main():
    ap=argparse.ArgumentParser()
    for name in ('bundle','output','config','policy'): ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--workers',type=int,required=True)
    ap.add_argument('--positive',type=int,required=True);ap.add_argument('--negative',type=int,required=True)
    ap.add_argument('--mode',choices=('profile','production','negative'),required=True)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--max-attempts',type=int,default=64)
    a=ap.parse_args(); root=a.output.resolve(); bundle=a.bundle.resolve()
    validate_workers(a.workers)
    if a.max_attempts!=64: raise ValueError('Invalid retry bound')
    if a.mode=='production' and (a.positive,a.negative)!=(20000,2000): raise ValueError('Exact production counts required')
    if a.mode=='negative' and (a.positive,a.negative)!=(0,2000): raise ValueError('Exact negative phase count required')
    if min(a.positive,a.negative)<0:raise ValueError('Counts cannot be negative')
    if a.mode=='profile' and not 0<a.positive+a.negative<=64: raise ValueError('Profile must be bounded to64')
    config=json.loads(a.config.read_text()); policy=json.loads(a.policy.read_text())
    semantic_config(config)  # Reject unknown execution-control exclusions.
    validate_policy(policy,a.positive)
    config['positive_count']=a.positive;config['negative_count']=a.negative
    if config['seed']!=policy['seed'] or config['size']!=2048: raise ValueError('Seed/size mismatch')
    if bundle==root or bundle in root.parents or root in bundle.parents: raise ValueError('Input/output overlap')
    minimum_free=300_000_000_000 if a.mode=='production' else 80_000_000_000
    if shutil.disk_usage(root.parent if root.parent.exists() else bundle).free<minimum_free:
        raise RuntimeError('Insufficient free storage for this run and reserve')
    if not a.resume: root.mkdir(parents=True,exist_ok=False)
    elif not root.is_dir(): raise ValueError('No existing output for resume')
    lock=(root/'.driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('samples','completed','failures','rejections'): (root/name).mkdir(exist_ok=True)
    if not a.resume:
        import numpy as np
        from PIL import Image
        from eafd_synthesis.surface import circle_mask
        Image.fromarray(circle_mask(2048).astype(np.uint8)*255).save(root/'ROI.png')
    binding={'schema':'eafd.production019.binding.v1','mode':a.mode,'bundle':str(bundle),
             'bundle_manifest_ref':file_ref(bundle/'manifest.json'),'config':config,'policy':policy,
             'code_pins':code_pins(),'requested_counts':{'positive':a.positive,'negative':a.negative},
             'max_attempts':a.max_attempts}
    if a.resume:
        old=json.loads((root/'run_binding.json').read_text())
        if canonical_sha(old)!=canonical_sha(binding): raise ValueError('Resume binding differs')
    else:
        write_new(root/'run_binding.json',binding)
        verification=verify_bundle(bundle);write_new(root/'input_verification.json',verification)
        from catalog_cache_019 import load_verified_catalog_cache
        catalog,cache_receipt=load_verified_catalog_cache(bundle,config)
        if catalog is None:catalog=build_catalog(Bundle(bundle),None)
        if cache_receipt is not None:write_new(root/'catalog_cache_verification.json',cache_receipt)
        write_new(root/'catalog.json',catalog)
    catalog=json.loads((root/'catalog.json').read_text())
    import_spec=config.get('import_completed020')
    if import_spec is not None:
        if a.mode!='production':raise ValueError('Completed-import migration is restricted to the exact22,000 production run')
        if not a.resume:
            import_completed(import_spec['source_root'],root,bundle,policy,import_spec['stop_receipt_path'],
                             config=config,counts=binding['requested_counts'],acquire_target_lock=False)
    imported_continuation,import_report=load_import_state(root,config,fresh=not a.resume)
    # Coordinator publishes only after the global duplicate check.
    import production_pipeline as pipeline
    pipeline.worker_init(str(bundle),str(root),catalog,config)
    if a.resume:
        from audit_production import audit_saved_sample
        def cpu_recovery_audit(*args, **kwargs):
            with pipeline.cpu_audit_backend():
                return audit_saved_sample(*args, **kwargs)
        recover_renamed_publications(root,bundle,policy,cpu_recovery_audit,pipeline.get_worker_bundle())
        for publication_path in sorted((root/'attempts').glob('*/attempt_*/publication.json')):
            published=json.loads(publication_path.read_text());sid=published['id']
            if (root/'completed'/f'{sid}.json').exists():continue
            sample=Path(published['sample_dir'])
            if sample!=root/'samples'/sid:raise ValueError('Recovery path escaped current output')
            audit=cpu_recovery_audit(sample,bundle,policy,entry=published,bundle=pipeline.get_worker_bundle())
            if audit.get('status')!='PASS':raise ValueError('Orphaned publication failed recovery audit')
            meta=json.loads((sample/'metadata.json').read_text())
            cp=decision(meta['scores'],meta.get('C_requested',False),published['index'],policy) if published['image_class'] else None
            recovered={**published,'C_policy':cp,'independent_audit':audit,'recovered_publication':True,
                       'seconds':0,'attempt_seed':published['seed']}
            if not (sample/'admission.json').exists():write_new(sample/'admission.json',recovered)
            recovered['admission_ref']=file_ref(sample/'admission.json',root)
            write_new(root/'completed'/f'{sid}.json',recovered)
    done={}; seen=set(); jobs=[]; worker_continuation={}
    for cls,count in ((0,a.negative),(1,a.positive)):
        for index in range(count):
            sid=f"{'positive' if cls else 'negative'}_{index:06d}"
            receipt=root/'completed'/f'{sid}.json'
            if receipt.exists():
                entry=json.loads(receipt.read_text());ref=entry['metadata_ref']
                p=root/ref['path'];actual=file_ref(p)
                if any(actual[k]!=ref[k] for k in ('sha256','bytes')): raise ValueError('Completed metadata changed')
                for artifact in [*entry['artifact_refs'].values(),entry['admission_ref']]:
                    current=file_ref(root/artifact['path'])
                    if any(current[k]!=artifact[k] for k in ('sha256','bytes')):
                        raise ValueError('Completed artifact changed: '+artifact['path'])
                if entry['RGB_pixel_sha256'] in seen: raise ValueError('Duplicate completed RGB')
                seen.add(entry['RGB_pixel_sha256']);done[sid]=entry
            else:
                state=next_job_state(root,sid,cls,index,policy,imported_continuation.get(sid),a.max_attempts)
                worker_continuation[sid]=state
                jobs.append((cls,index,state['next_attempt']))
    started=time.monotonic(); initial_done=len(done); failed=[]
    def progress(state):
        counts={label:sum(e['image_class']==cls for e in done.values()) for cls,label in ((1,'positive'),(0,'negative'))}
        elapsed=time.monotonic()-started; delta=len(done)-initial_done
        replace_progress(root/'progress.json',{'state':state,'time_unix':time.time(),
            'completed_counts':counts,'requested_counts':binding['requested_counts'],
            'failed_count':len(failed),'workers':a.workers,'elapsed_seconds':elapsed,
            'completed_this_invocation':delta,'images_per_second':delta/elapsed if elapsed else None,
            'imported_counts':import_report['counts'] if import_report else {'positive':0,'negative':0},
            'disk_free_bytes':shutil.disk_usage(root).free})
    progress('RUNNING')
    # Bounded submission leaves at most two jobs per worker resident in coordinator.
    with futures.ProcessPoolExecutor(max_workers=a.workers,
            mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,
            initargs=(str(bundle),str(root),catalog,config,policy,a.max_attempts,worker_continuation)) as pool:
        iterator=iter(jobs); pending={}
        def submit():
            for _ in range(max(0,2*a.workers-len(pending))):
                job=next(iterator,None)
                if job is None:break
                pending[pool.submit(run_job,job)]=job
        submit()
        while pending:
            ready,_=futures.wait(pending,timeout=20,return_when=futures.FIRST_COMPLETED)
            for f in ready:
                job=pending.pop(f)
                try: result=f.result()
                except Exception as exc: result={'status':'FAIL','failure':{'job':job,'error':str(exc),'traceback':traceback.format_exc()}}
                if result['status']=='PASS':
                    candidate=result['prepared_candidate']; digest=candidate['RGB_pixel_sha256']
                    if digest in seen:
                        failed.append({'id':candidate['id'],'error':'Duplicate RGB rejected'})
                    else:
                        entry=pipeline.publish_candidate(candidate,root/'samples')
                        entry.update(result['admission_details'])
                        write_new(Path(entry['sample_dir'])/'admission.json',result['admission_details'])
                        entry['admission_ref']=file_ref(Path(entry['sample_dir'])/'admission.json',root)
                        seen.add(digest);write_new(root/'completed'/f"{entry['id']}.json",entry);done[entry['id']]=entry
                        pipeline.cleanup_transient(candidate)
                        print(json.dumps({'status':'ADMITTED','id':entry['id'],'completed':len(done),'seconds':entry['seconds']}),flush=True)
                else: failed.append(result['failure'])
            progress('FAIL_DRAINING_RUNNING_JOBS' if failed else 'RUNNING')
            if failed:
                for future in pending:future.cancel()
                # Running workers finish independent candidate publication; the fatal state stays explicit.
                break
            if shutil.disk_usage(root).free<80_000_000_000:
                failed.append({'error':'Disk reserve below80GB'});break
            submit()
    counts={label:sum(e['image_class']==cls for e in done.values()) for cls,label in ((1,'positive'),(0,'negative'))}
    if failed or counts!=binding['requested_counts']:
        progress('FAILED');write_new(root/f'failed_run_{time.time_ns()}.json',{'failures':failed,'counts':counts,'requested':binding['requested_counts']})
        raise RuntimeError('Production incomplete; retained receipts permit an explicit resume')
    rows=sorted(done.values(),key=lambda e:e['id'])
    finalize_receipts(root,counts,rows,len(seen),time.monotonic()-started)
    progress('COMPLETE')


if __name__=='__main__': main()
