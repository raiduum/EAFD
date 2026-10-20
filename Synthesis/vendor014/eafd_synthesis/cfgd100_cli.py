"""Authorized014: exactly100 new CFGD-positive samples through all saved stages.

Every failed attempt is retained. Only fully checked terminal outputs are admitted;
resume requires identical source, config, contract, code, catalog and retry policy.
"""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import copy
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import uuid
from types import SimpleNamespace
import numpy as np
from PIL import Image

from .catalog import Bundle, build_catalog, canonical_sha, file_ref, verify_bundle
from .cli import code_refs, load_config, read_saved_sample, assert_disjoint_roots
from .engine import generate_positive, publish_sample
from .seam_cli import repair_one
from .final_D_cli import publish_positive, POLICY, pin, relative_pin, verify_ref
from .surface import circle_mask
from .cfgd100_policy import retryable_geometry

COUNT=100
SEED_STRIDE=1000000007
_WORKER={}


def require(ok,message):
    if not ok: raise ValueError(message)


def durable_json(path,value):
    """Publish one new JSON atomically without replacing any existing pathname."""
    path=Path(path); tmp=path.with_name('.pending_'+path.name+'_'+uuid.uuid4().hex)
    raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    with tmp.open('xb') as f: f.write(raw);f.flush();os.fsync(f.fileno())
    os.link(tmp,path)
    # The tiny pending witness is intentionally retained; no source/output cleanup.
    return file_ref(path)


def actual_seed(config,index,attempt):
    return int(config['seed'])+(attempt-1)*SEED_STRIDE+index*100003+17


def load_authorized_config(args):
    requested=json.loads(Path(args.config).read_text())
    require(requested.get('positive_count')==100 and requested.get('negative_count')==0 and
            requested.get('C_fraction')==1,'014 requires explicit C_fraction1, positive100, negative0')
    cfg=load_config(SimpleNamespace(command='cfgd100',positive=100,negative=0,
                                   config=str(args.config),seed=None))
    require(cfg['C_fraction']==1 and cfg['positive_count']==100 and cfg['negative_count']==0,
            '014 requires explicit C_fraction1, positive100, negative0')
    require(1<=args.workers<=96 and args.max_sample_attempts==16,
            '014 requires1..96 workers and exactly16 bounded attempts')
    return cfg


def entry_from_final(root,attempt_root,index,attempt,seed,stage_entries,final_meta):
    sid=f'positive_{index:06d}'; stages={s:str((attempt_root/s).relative_to(root)) for s in ('baseline011','seam012','terminal013')}
    terminal=attempt_root/'terminal013'; sample=terminal/'samples'/sid
    refs={name:relative_pin(terminal/r['path'],root) for name,r in final_meta['artifact_refs'].items()
          if name in ('image.png','masks_rgba.png','overlay.jpg','before_terminal_D.png',
                      'added_D.png','refreshed_D.png','terminal_D_completion.npz')}
    rgb=np.array(Image.open(sample/'image.png').convert('RGB'))
    rgba=np.array(Image.open(sample/'masks_rgba.png').convert('RGBA'))
    require(rgb.shape==(2048,2048,3) and rgba.shape==(2048,2048,4),'Terminal dimensions invalid')
    counts={f:int(np.count_nonzero(rgba[...,i])) for i,f in enumerate('CFGD')}
    require(all(counts.values()) and final_meta.get('C_requested') is True,'Required C/F/G/D is missing')
    return {'id':sid,'index':index,'image_class':1,'C_requested':True,'attempt':attempt,
        'attempt_seed':seed,'stage_roots':stages,'stage_entries':stage_entries,
        'metadata_ref':relative_pin(sample/'metadata.json',root),'artifact_refs':refs,
        'scores':final_meta['scores'],'source':final_meta['source'],'factor_pixels':counts,
        'RGB_pixel_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
        'terminal_dense_zero_gap':final_meta['terminal_D_completion']['after_dense_original_reference']['dense_zero_gap'],
        'terminal_digital_zero_gap':final_meta['terminal_D_completion']['after_radial']['strict_zero_rim']}


def worker_init(input_root,output_root,catalog,config,binding_ref,max_attempts):
    global _WORKER
    _WORKER={'bundle':Bundle(input_root),'root':Path(output_root),'catalog':catalog,
             'config':config,'binding_ref':binding_ref,'max_attempts':max_attempts}


def run_attempt(index,attempt):
    bundle=_WORKER['bundle'];root=_WORKER['root'];config=_WORKER['config']
    sid=f'positive_{index:06d}'; attempt_root=root/'attempts'/sid/f'attempt_{attempt:04d}'
    attempt_root.mkdir(parents=True,exist_ok=False); stage='SETUP';start=time.monotonic()
    seed=actual_seed(_WORKER['config'],index,attempt)
    durable_json(attempt_root/'attempt_binding.json',{'id':sid,'index':index,'attempt':attempt,
        'attempt_seed':seed,'explicit_attempt_seed_override':seed,'generation_config':config,'generation_config_sha256':canonical_sha(config),
        'run_binding_ref':_WORKER['binding_ref'],'input_manifest_ref':bundle.manifest_ref,
        'stage_order':['baseline011','seam012','terminal013']})
    try:
        roi=circle_mask(2048)
        for name in ('baseline011','seam012','terminal013'):
            p=attempt_root/name;p.mkdir();(p/'samples').mkdir();shutil.copy2(root/'ROI.png',p/'ROI.png')
        baseline,seam,terminal=[attempt_root/s for s in ('baseline011','seam012','terminal013')]
        stage='GENERATE_BASELINE011';rgb,masks,meta=generate_positive(bundle,_WORKER['catalog'],index,config,seed_override=seed)
        require(meta['seed']==seed and meta['C_requested'] is True,'Actual seed or C requirement drifted')
        require(all(masks[f].any() for f in 'CFGD'),'Required C/F/G/D is missing')
        donors=[meta['source']['donors'][f]['id'] for f in 'FGD'];require(len(set(donors))==3,'FGD donor originals are not distinct')
        stage='PUBLISH_VERIFY_BASELINE011';bentry=publish_sample(baseline,rgb,masks,meta)
        read_saved_sample(baseline,bentry,bundle.rows,bundle)
        durable_json(baseline/'manifest.json',{'schema':'eafd.single_verified_stage.v1',
            'status':'PASS_REQUESTED_COUNTS_AND_SAVED_PIXEL_LABEL_VERIFICATION','stage_scope':'one_saved_sample_of_authorized100',
            'samples':[bentry],'requested_counts':{'positive':1,'negative':0}})
        stage='SEAM012';sentry=repair_one(baseline,seam,bentry,roi)
        durable_json(seam/'manifest.json',{'schema':'eafd.seam_repaired_preview.v1',
            'status':'PASS_BOUNDED_SEAM_REPAIR_REPLAY_PARENT_UNCHANGED','stage_scope':'one_saved_sample_of_authorized100',
            'samples':[sentry],'parent_manifest_ref':pin(baseline/'manifest.json')})
        stage='TERMINAL013';sm=json.loads((seam/'samples'/sid/'metadata.json').read_text())
        tentry=publish_positive(bundle,seam/'samples'/sid,terminal/'samples'/sid,terminal,sm,roi)
        durable_json(terminal/'manifest.json',{'schema':'eafd.terminal_D_preview.v1',
            'status':'PASS_BOUNDED_TERMINAL_D_COMPLETION_AND_SCORE_REPLAY_PARENT_UNCHANGED',
            'stage_scope':'one_saved_sample_of_authorized100','policy':POLICY,'samples':[tentry],
            'parent_manifest_ref':pin(seam/'manifest.json'),'production_22000_started':False})
        stage='FINAL_ADMISSION_CHECK';fm=json.loads((terminal/'samples'/sid/'metadata.json').read_text())
        entry=entry_from_final(root,attempt_root,index,attempt,seed,
            {'baseline011':bentry,'seam012':sentry,'terminal013':tentry},fm)
        require(entry['terminal_dense_zero_gap'] and entry['terminal_digital_zero_gap'],'Final D-bearing arc retains outer gap')
        result={'id':sid,'index':index,'attempt':attempt,'attempt_seed':seed,'status':'PASS_PIPELINE',
            'all_stages_verified':True,'retryable':False,'entry':entry,'seconds':time.monotonic()-start,
            'stage':stage,'outputs_preserved':True,'attempt_root':str(attempt_root.relative_to(root))}
    except Exception as exc:
        retry=retryable_geometry(exc)
        result={'id':sid,'index':index,'attempt':attempt,'attempt_seed':seed,'status':'FAIL',
            'all_stages_verified':False,'retryable':retry,
            'failure_class':'GEOMETRY_OR_DONOR_ELIGIBILITY' if retry else 'INTEGRITY_OR_UNCLASSIFIED_FATAL',
            'stage':stage,'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),
            'diagnostics':getattr(exc,'diagnostics',None),'seconds':time.monotonic()-start,
            'outputs_preserved':True,'attempt_root':str(attempt_root.relative_to(root))}
    durable_json(attempt_root/'attempt_result.json',result)
    result['attempt_result_ref']=relative_pin(attempt_root/'attempt_result.json',root)
    return result


def worker_job(job):
    index,first=job;results=[]
    for attempt in range(first,_WORKER['max_attempts']+1):
        result=run_attempt(index,attempt);results.append(result)
        if result['status']=='PASS_PIPELINE' or not result['retryable']:break
    return {'index':index,'results':results}


def verify_entry(root,entry):
    require(entry['id']==f"positive_{entry['index']:06d}" and 0<=entry['index']<100,'Selected identity invalid')
    require(entry['image_class']==1 and entry['C_requested'] is True and all(entry['factor_pixels'].values()),'Selected CFGD absent')
    for stage in ('baseline011','seam012','terminal013'):
        sr=(root/entry['stage_roots'][stage]).resolve();require(root in sr.parents,'Stage root escapes run')
        se=entry['stage_entries'][stage];mp=verify_ref(sr,se['metadata_ref']);meta=json.loads(mp.read_text())
        require(meta['id']==entry['id'] and meta['image_class']==1,'Stage identity differs')
        for ref in meta['artifact_refs'].values():verify_ref(sr,ref)
    mp=verify_ref(root,entry['metadata_ref']);meta=json.loads(mp.read_text())
    require(meta['scores']==entry['scores'],'Selected final score differs')
    for ref in entry['artifact_refs'].values():verify_ref(root,ref)
    rgb=np.array(Image.open(root/entry['artifact_refs']['image.png']['path']).convert('RGB'))
    rgba=np.array(Image.open(root/entry['artifact_refs']['masks_rgba.png']['path']).convert('RGBA'))
    require(hashlib.sha256(rgb.tobytes()).hexdigest()==entry['RGB_pixel_sha256'],'Selected RGB pixel digest changed')
    require(all(int(np.count_nonzero(rgba[...,i]))==entry['factor_pixels'][f]>0 for i,f in enumerate('CFGD')),'Selected mask count changed')
    require(meta['terminal_D_completion']['after_dense_original_reference']['dense_zero_gap'] and
            meta['terminal_D_completion']['after_radial']['strict_zero_rim'],'Selected final D gap is nonzero')


def mark_admission(root,result,seen):
    attempt_root=root/result['attempt_root'];r=copy.deepcopy(result)
    if r['status']=='PASS_PIPELINE':
        entry=r['entry'];digest=entry['RGB_pixel_sha256']
        if digest in seen:
            r.update(status='FAIL',retryable=True,failure_class='DUPLICATE_RGB_ADMISSION_REJECTION',
                     error='Exact duplicate terminal RGB',all_stages_verified=True)
        else:
            try:
                verify_entry(root,entry)
            except Exception as exc:
                r.update(status='FAIL',retryable=False,failure_class='INTEGRITY_OR_UNCLASSIFIED_FATAL',
                         stage='ADMISSION_RAW_READBACK',error_type=type(exc).__name__,error=str(exc),
                         traceback=traceback.format_exc(),all_stages_verified=False)
            else:
                r['status']='PASS';seen.add(digest)
    durable_json(attempt_root/'admission.json',r)
    if r['status']=='PASS':durable_json(root/'completed'/f"{r['id']}.json",r)
    return r


def recover(root,config,max_attempts):
    entries={};seen=set();ready={};fatal=[]
    for index in range(100):
        sid=f'positive_{index:06d}';receipt=root/'completed'/f'{sid}.json'
        if receipt.exists():
            r=json.loads(receipt.read_text());verify_entry(root,r['entry'])
            require(r['status']=='PASS' and r['attempt_seed']==actual_seed(config,index,r['attempt']),'Completed receipt binding differs')
            digest=r['entry']['RGB_pixel_sha256'];require(digest not in seen,'Duplicate admitted RGB');seen.add(digest);entries[index]=r['entry'];continue
        prior=root/'attempts'/sid;attempts=sorted(prior.glob('attempt_*')) if prior.exists() else []
        numbers=[int(p.name.split('_')[-1]) for p in attempts]
        require(numbers==list(range(1,len(numbers)+1)),'Attempt sequence has unexplained gaps')
        recovered=False
        for p in attempts:
            number=int(p.name.split('_')[-1])
            binding=json.loads((p/'attempt_binding.json').read_text()) if (p/'attempt_binding.json').exists() else {'attempt_seed':actual_seed(config,index,number)}
            require(binding['attempt_seed']==actual_seed(config,index,number),'Attempt seed binding differs')
            if (p/'admission.json').exists():
                r=json.loads((p/'admission.json').read_text())
                if r['status']=='PASS':
                    verify_entry(root,r['entry']);require(r['entry']['RGB_pixel_sha256'] not in seen,'Duplicate admitted RGB')
                    seen.add(r['entry']['RGB_pixel_sha256']);durable_json(receipt,r);entries[index]=r['entry'];recovered=True;break
                if not r['retryable']:fatal.append(r)
            elif (p/'attempt_result.json').exists():
                r=json.loads((p/'attempt_result.json').read_text());r['attempt_result_ref']=relative_pin(p/'attempt_result.json',root)
                r=mark_admission(root,r,seen)
                if r['status']=='PASS':entries[index]=r['entry'];recovered=True;break
                if not r['retryable']:fatal.append(r)
            else:
                r={'id':sid,'index':index,'attempt':number,'attempt_seed':binding['attempt_seed'],
                    'status':'INTERRUPTED','retryable':True,'failure_class':'INTERRUPTED_NO_COMPLETION',
                    'all_stages_verified':False,'outputs_preserved':True,'attempt_root':str(p.relative_to(root)),
                    'note':'Previous process did not publish an atomic result; preserved without inferring data failure.'}
                durable_json(p/'admission.json',r)
        if not recovered:
            if len(numbers)>=max_attempts:fatal.append({'id':sid,'error':'bounded16 attempts exhausted'})
            else:ready[index]=len(numbers)+1
    return entries,seen,ready,fatal


def collect_ledger(root):
    rows=[]
    for p in sorted((root/'attempts').glob('*/attempt_*/admission.json')):
        r=json.loads(p.read_text());r['admission_ref']=relative_pin(p,root);rows.append(r)
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','output','config','contract'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--max-sample-attempts',type=int,default=16)
    p.add_argument('--resume',action='store_true');args=p.parse_args(argv)
    config=load_authorized_config(args);root=args.output.resolve();source=args.input.resolve();assert_disjoint_roots(source,root)
    # Verify complete source pins once in the parent process, then reuse worker Bundles.
    source_check=verify_bundle(source);bundle=Bundle(source);current_codes=code_refs()
    if args.resume:
        require(root.is_dir(),'Resume output missing');lock=(root/'writer.lock').open('a')
    else:
        root.mkdir(parents=True,exist_ok=False);lock=(root/'writer.lock').open('x')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.resume:
        binding=json.loads((root/'run_binding.json').read_text())
        require(binding['config_sha256']==canonical_sha(config),'Resume config differs')
        require(binding['input_manifest_ref']['sha256']==bundle.manifest_ref['sha256'] and
                binding['input_index_ref']['sha256']==bundle.index_ref['sha256'],'Resume source binding differs')
        require(binding['workers']==args.workers and binding['max_sample_attempts']==args.max_sample_attempts,'Resume runtime policy differs')
        require(binding['code_refs']==current_codes,'Resume implementation differs')
        for name,current in [('authorized_config014.json',args.config),('contract018.json',args.contract)]:
            require((root/'source_authority'/name).read_bytes()==current.read_bytes(),'Resume authority bytes differ')
        for ref in binding['code_snapshot_refs']+list(binding['authority_refs'].values()):verify_ref(root,ref)
        saved_config=json.loads((root/'config.json').read_text());require(canonical_sha(saved_config)==binding['config_sha256'],'Saved config changed')
        catalog=json.loads((root/'catalog.json').read_text());require(canonical_sha(catalog)==binding['catalog_sha256'],'Saved catalog changed')
    else:
        for name in ('attempts','completed','source_authority','code_snapshot','sessions'):(root/name).mkdir()
        print(json.dumps({'stage':'BUILD_CATALOG','source_status':source_check['status']}),flush=True)
        catalog=build_catalog(bundle,config['max_source_cross_factor_overlap'])
        require(all(catalog['eligible'][f] for f in 'FGD'),'Required donor catalog empty')
        Image.fromarray(circle_mask(2048).astype(np.uint8)*255).save(root/'ROI.png')
        durable_json(root/'config.json',config);durable_json(root/'catalog.json',catalog)
        for name,current in [('authorized_config014.json',args.config),('contract018.json',args.contract)]:shutil.copy2(current,root/'source_authority'/name)
        snapshots=[];code_root=Path(__file__).parent.parent
        for ref in current_codes:
            dest=root/'code_snapshot'/ref['path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(code_root/ref['path'],dest)
            snapshots.append(relative_pin(dest,root))
        binding={'schema':'eafd.cfgd100_run_binding.v1','mode':'authorized_cfgd100',
            'config_sha256':canonical_sha(config),'catalog_sha256':canonical_sha(catalog),
            'input_manifest_ref':bundle.manifest_ref,'input_index_ref':bundle.index_ref,'input_raw_verification':source_check,
            'code_refs':current_codes,'code_snapshot_refs':snapshots,'authority_refs':{
                'config':relative_pin(root/'source_authority'/'authorized_config014.json',root),
                'contract':relative_pin(root/'source_authority'/'contract018.json',root)},
            'requested_counts':{'positive':100,'negative':0},'required_positive_C_count':100,
            'workers':args.workers,'max_sample_attempts':16,'max_attempts_per_output':16,'attempt_seed_stride':SEED_STRIDE,
            'terminal_policy':POLICY,'python':sys.version,'platform':platform.platform(),
            'start_unix_time':time.time(),'production_22000_started':False}
        durable_json(root/'run_binding.json',binding)
    binding_ref=pin(root/'run_binding.json');entries,seen,ready,fatal=recover(root,config,args.max_sample_attempts)
    require(not fatal,'Existing fatal or exhausted attempts require inspection: '+json.dumps(fatal))
    if (root/'manifest.json').exists():
        require(len(entries)==100,'Completion manifest exists without100 verified receipts');print('Already complete:100 source-pinned CFGD samples');return 0
    session=uuid.uuid4().hex;started=time.monotonic();durable_json(root/'sessions'/f'{session}_start.json',{'resume':args.resume,'completed':len(entries),'pending':len(ready),'time':time.time()})
    jobs=iter(sorted(ready.items()));ctx=multiprocessing.get_context('spawn')
    with futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx,initializer=worker_init,
            initargs=(str(source),str(root),catalog,config,binding_ref,args.max_sample_attempts)) as pool:
        pending={}
        def submit(job=None):
            if job is None:job=next(jobs,None)
            if job is not None:pending[pool.submit(worker_job,job)]=job
        for _ in range(args.workers):submit()
        while pending:
            done,_=futures.wait(pending,return_when=futures.FIRST_COMPLETED)
            for future in done:
                job=pending.pop(future)
                try:result=future.result()
                except Exception as exc:
                    fatal.append({'index':job[0],'stage':'WORKER_CRASH','error':str(exc)});continue
                last=None
                for record in result['results']:
                    last=mark_admission(root,record,seen)
                    if last['status']=='PASS':entries[result['index']]=last['entry']
                    elif not last['retryable']:fatal.append(last)
                if last and last['status']!='PASS' and not fatal:
                    next_attempt=last['attempt']+1
                    if next_attempt<=args.max_sample_attempts:submit((result['index'],next_attempt))
                    else:fatal.append({'index':result['index'],'error':'bounded16 attempts exhausted'})
                elif not fatal:submit()
                print(json.dumps({'completed':len(entries),'fatal':len(fatal),'last_id':last['id'] if last else None,'seconds':round(time.monotonic()-started,2)}),flush=True)
    ledger=collect_ledger(root);session_record={'status':'FAIL_PARTIAL_OUTPUT_PRESERVED' if fatal else 'ALL_JOBS_RETURNED',
        'fatal':fatal,'completed':len(entries),'outputs_preserved':True,'seconds':time.monotonic()-started}
    durable_json(root/'sessions'/f'{session}_result.json',session_record)
    if fatal or len(entries)!=100:
        durable_json(root/f'partial_manifest_{session}.json',{'status':'FAIL_PARTIAL_OUTPUT_PRESERVED','samples':list(entries.values()),'fatal':fatal});return 1
    for entry in entries.values():verify_entry(root,entry)
    require({e['id'] for e in entries.values()}=={f'positive_{i:06d}' for i in range(100)},'Final100 identities mismatch')
    require(len({e['RGB_pixel_sha256'] for e in entries.values()})==100,'Final duplicate RGB')
    final_source_check=verify_bundle(source)
    with (root/'attempt_ledger.jsonl').open('x') as f:
        for r in ledger:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    manifest={'schema':'eafd.cfgd100_terminal_dataset.v1','status':'PASS_CFGD100_FINAL_D_COMPLETION_AND_SCORE_REPLAY',
        'samples':[entries[i] for i in range(100)],'counts':{'positive':100,'negative':0},'positive_C_count':100,
        'unique_RGB':100,'policy':POLICY,'run_binding_ref':relative_pin(root/'run_binding.json',root),
        'attempt_ledger_ref':relative_pin(root/'attempt_ledger.jsonl',root),'attempts':len(ledger),
        'final_source_verification':final_source_check,'independent_audit_required':True,
        'production_22000_started':False,'semantic_visual_quality_certified':False}
    durable_json(root/'manifest.json',manifest)
    durable_json(root/'completion.json',{'status':manifest['status'],'counts':manifest['counts'],
        'manifest_ref':relative_pin(root/'manifest.json',root),'attempt_ledger_ref':manifest['attempt_ledger_ref'],
        'production_22000_started':False,'semantic_visual_quality_certified':False})
    print(json.dumps({'status':manifest['status'],'output':str(root),'attempts':len(ledger)}),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
