"""Read-only saved main005/profile002 replay of the two changed stages.

Run only in a fresh explicitly authorized QA output. Saved baseline/terminal
geometry, source bundles and production outputs are never changed. Two passes
measure first/warm CUDA behavior and compare every appearance proof/statistic,
seam normal proof, and final018 decoded RGB with the immutable profile result.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
from PIL import Image


def require(ok, message):
    if not ok: raise ValueError(message)


def pin(path):
    p=Path(path);a=p.stat();raw=p.read_bytes();b=p.stat()
    require((a.st_size,a.st_mtime_ns,a.st_ino)==(b.st_size,b.st_mtime_ns,b.st_ino),'Concurrent input change')
    return {'path':str(p),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}


def read(path): return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def bit_equal(a,b): return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def run(args):
    args.output.mkdir(exist_ok=False)
    sys.path.insert(0,str(args.code))
    import production_pipeline as pipeline
    import gpu_gaussian020 as gaussian
    import gpu_distance020 as distance
    import gpu_sparse022 as candidate
    from eafd_synthesis import seam_normal
    profile=read(args.reference/'result.json')
    require(profile['status']=='PASS' and profile['sample_index']==5 and profile['sample_attempt']==1,
            'Unexpected saved profile authority')
    sample_root=args.reference/'attempts/positive_000005/attempt_0001'
    saved=sample_root/'candidate/samples/positive_000005'
    baseline=sample_root/'transient/baseline011/samples/positive_000005'
    seam=sample_root/'transient/seam012/samples/positive_000005'
    terminal=sample_root/'transient/terminal013/samples/positive_000005'
    roi_path=sample_root/'transient/baseline011/ROI.png'
    inputs=[args.reference/'result.json',roi_path]
    inputs += [saved/n for n in ('metadata.json','image.png','masks_rgba.png')]
    inputs += [baseline/n for n in ('metadata.json','image.png','masks_rgba.png','gap_completion.npz')]
    inputs += [seam/n for n in ('metadata.json','image.png','repair.npz')]
    inputs += [terminal/n for n in ('metadata.json','image.png','masks_rgba.png','terminal_D_completion.npz','before_terminal_D.png')]
    inputs += [terminal/'parent012'/n for n in ('metadata.json','gap_completion.npz')]
    before={str(p):pin(p) for p in inputs}
    expected=read(saved/'metadata.json');base_meta=read(baseline/'metadata.json');seam_meta=read(seam/'metadata.json')
    term_meta=read(terminal/'metadata.json');old=read(terminal/'parent012/metadata.json')
    # The result's final sample reference is the completed readback authority.
    ref=profile['prepared_candidate']['metadata_ref']
    require(all(before[str(saved/'metadata.json')][k]==ref[k] for k in ('bytes','sha256')),'Final metadata differs from profile receipt')
    final_rgb=pipeline.read_rgb(saved/'image.png')
    roi=np.array(Image.open(roi_path).convert('L'))>0
    b_rgb=pipeline.read_rgb(baseline/'image.png');b_masks=pipeline.read_masks(baseline/'masks_rgba.png')
    masks=pipeline.read_masks(terminal/'masks_rgba.png');rgb=pipeline.read_rgb(terminal/'image.png')
    source_rgb=pipeline.read_rgb(terminal/'before_terminal_D.png')
    old_seam_rgb=pipeline.read_rgb(seam/'image.png')
    with np.load(baseline/'gap_completion.npz',allow_pickle=False) as z:b_valid=z['pre_fill_valid'].copy()
    with np.load(terminal/'parent012/gap_completion.npz',allow_pickle=False) as z:valid=z['pre_fill_valid'].copy()
    with np.load(terminal/'terminal_D_completion.npz',allow_pickle=False) as z:payload={k:z[k].copy() for k in z.files}
    with np.load(seam/'repair.npz',allow_pickle=False) as z:sp={k:z[k].copy() for k in z.files}
    normal=sp['authorized_normal'];repair=sp['repair_mask'];normal_positions=normal[repair]
    mask_refs={k:pipeline.array_ref(v) for k,v in masks.items()}
    source_state={'baseline_RGB':pipeline.array_ref(b_rgb),'terminal_RGB':pipeline.array_ref(rgb),
                  'source_RGB':pipeline.array_ref(source_rgb),'baseline_valid':pipeline.array_ref(b_valid),
                  'valid':pipeline.array_ref(valid)}
    gaussian.install();distance.install()
    solvers=[]
    def prepare(a):
        solve=candidate.cg_solver(a);solvers.append(solve);return solve
    pipeline.TEXTURE.cg_solver=prepare;seam_normal.cg_solver=prepare
    rows=[]
    for phase in ('cold','warm'):
        row={'phase':phase};total=time.monotonic();solvers.clear()
        started=time.monotonic()
        normal_rgb,actual_normal,ns=seam_normal.repair_sample(b_rgb,b_masks,b_valid,roi,base_meta['gap_completion']['patches'])
        row['seam_normal_seconds']=time.monotonic()-started
        source_flat=ns.pop('_source_flat_indices');alpha=ns.pop('_alpha');proposal=ns.pop('_proposal_normal_rgb')
        require(bit_equal(actual_normal,normal),'Normal repair support differs')
        require(bit_equal(source_flat,sp['source_flat_indices'][normal_positions]),'Normal source indices differ')
        require(bit_equal(alpha,sp['alpha'][normal_positions]),'Normal alpha differs')
        require(bit_equal(proposal,sp['proposal_rgb'][normal_positions]),'Normal float proposal differs')
        require(ns==seam_meta['seam_repair']['normal'],'Normal metadata/statistics differ')
        require(bit_equal(normal_rgb[normal],old_seam_rgb[normal]),'Normal final RGB differs')
        require(bit_equal(normal_rgb[~normal],b_rgb[~normal]),'Normal changed protected pixels')
        started=time.monotonic()
        rgb015,s015=pipeline.render_015(rgb,masks,roi,source_rgb,payload,valid,
            old['gap_completion']['patches'],args.bundle,base_meta,term_meta['seed'])
        row['appearance015_seconds']=time.monotonic()-started
        require(s015==expected['appearance']['015'],'015 RGB/proof/statistics differ')
        started=time.monotonic()
        final,s018=pipeline.render_018(rgb015,masks,roi,args.bundle,term_meta)
        row['appearance018_seconds']=time.monotonic()-started
        require(s018==expected['appearance']['018'],'018 RGB/proof/statistics differ')
        require(bit_equal(final,final_rgb),'Final RGB differs from immutable saved result')
        require(mask_refs=={k:pipeline.array_ref(v) for k,v in masks.items()},'Masks changed')
        require(source_state=={'baseline_RGB':pipeline.array_ref(b_rgb),'terminal_RGB':pipeline.array_ref(rgb),
            'source_RGB':pipeline.array_ref(source_rgb),'baseline_valid':pipeline.array_ref(b_valid),
            'valid':pipeline.array_ref(valid)},'Input arrays changed')
        row.update(status='PASS_ALL_RGB_PROOFS_METADATA_EXACT',seconds=time.monotonic()-total,
            final_RGB=pipeline.array_ref(final),
            solvers=[{'rows':s.matrix.shape[0],'nnz':int(s.matrix.nnz),'oom_fallbacks':s.oom_fallbacks,
                      'operator':s.operator.evidence() if s.operator is not None else None} for s in solvers])
        require(all(s['operator'] is not None and s['oom_fallbacks']==0 for s in row['solvers']),
                'Actual GPU solve was not exercised')
        Image.fromarray(final).save(args.output/(phase+'_final.png'))
        write(args.output/(phase+'.json'),row);rows.append(row)
    after={str(p):pin(p) for p in inputs};require(before==after,'Frozen input raw pins changed')
    result={'status':'PASS_ACTUAL_SAVED_SOURCE_RGB_PROOF_METADATA_PARITY','passes':rows,'input_refs':before,
            'frozen_input_changes':[],'scores_and_geometry_authority_unchanged':True,
            'scope':'saved sample5 baseline seam_normal plus full015 then018; no geometry regeneration',
            'production_integration':False,'limitations':['One saved actual sample is not an all-source proof.',
            'Cold/warm times include other appearance operations and concurrent production contention.',
            'No new sample admission, scoring, or production outputs were performed.']}
    write(args.output/'result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('code','reference','bundle','output'):p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    try:run(args)
    except Exception as error:
        if args.output.exists():write(args.output/'failure.json',{'status':'FAIL','type':type(error).__name__,'message':str(error)})
        raise
