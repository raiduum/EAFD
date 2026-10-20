"""Repair appearance of the exact selected014 images without changing labels."""
from pathlib import Path
import argparse, concurrent.futures, copy, hashlib, html, json, multiprocessing, os, shutil, time, traceback
import numpy as np
from PIL import Image
from appearance_normal import repair_normal
from appearance_normal_texture import repair_normal_texture
from appearance_context import repair_context
from appearance_D import repair_D
from appearance_D_normal_bridge import repair_D_normal_bridge
from eafd_synthesis.engine import overlay_image
from eafd_synthesis.d_boundary_fill import dense_outer_rim_metrics, radial_rim_metrics

MANIFEST_SHA='6f1c6cdd58bb214546449718365f32bc87e6927fb9e2fc0ceda32aed2ad4d4ad'
def pin(p):
    b=Path(p).read_bytes();return {'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def checked(root,r):
    p=(root/r['path']).resolve();assert root.resolve() in p.parents
    got=pin(p);assert all(got[k]==r[k] for k in ['sha256','bytes']),str(p)
    return p
def resources():
    try:
        line=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        p=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
        return {'cgroup':str(p),**{n:(p/n).read_text().strip() for n in ['cpu.max','memory.max','memory.swap.max','memory.peak','memory.events']}}
    except Exception as e:return {'error':str(e)}
def one(job):
    parent,out,entry=job;parent=Path(parent);out=Path(out);start=time.monotonic()
    bundle=parent.parents[2]/'Synthesis_Data'
    mp=checked(parent,entry['metadata_ref']);meta=json.loads(mp.read_text());stage=parent/entry['stage_roots']['terminal013']
    names=['image.png','masks_rgba.png','ROI.png','before_terminal_D.png','terminal_D_completion.npz','parent012/gap_completion.npz','parent012/metadata.json']
    src={n:checked(stage,meta['artifact_refs'][n]) for n in names}
    baseline_path=checked(parent/entry['stage_roots']['baseline011'],entry['stage_entries']['baseline011']['metadata_ref'])
    baseline=json.loads(baseline_path.read_text());pins=[pin(mp),pin(baseline_path)]+[pin(p) for p in src.values()]
    rgb=np.array(Image.open(src['image.png']).convert('RGB'));rgba=np.array(Image.open(src['masks_rgba.png']).convert('RGBA'))
    roi=np.array(Image.open(src['ROI.png']).convert('L'))>0;masks={f:rgba[...,i]>0 for i,f in enumerate('CFGD')}
    assert rgb.shape==(2048,2048,3) and all(m.any() for m in masks.values())
    source_rgb=np.array(Image.open(src['before_terminal_D.png']).convert('RGB'))
    with np.load(src['terminal_D_completion.npz'],allow_pickle=False) as z:payload={k:z[k].copy() for k in z.files}
    with np.load(src['parent012/gap_completion.npz'],allow_pickle=False) as z:valid=z['pre_fill_valid'].copy()
    old=json.loads(src['parent012/metadata.json'].read_text())
    textured,tpf,ts=repair_normal_texture(rgb,masks,roi,valid,old['gap_completion']['patches'])
    normal,npf,ns=repair_normal(textured,masks,roi,valid,old['gap_completion']['patches'])
    context,cpf,cs=repair_context(normal,masks,roi,bundle,baseline)
    repaired_D,dpf,ds=repair_D(context,source_rgb,masks,roi,payload,seed=int(meta['seed'])+15000,
                       input_bundle_root=bundle,baseline_metadata=baseline)
    final,bpf,bs=repair_D_normal_bridge(repaired_D,masks,roi,valid,payload['refresh_mask']&masks['D'],width=12)
    union=np.logical_or.reduce(list(masks.values()));cfg=masks['C']|masks['F']|masks['G']
    authorized_d=payload['refresh_mask']&masks['D']&~cfg
    assert np.array_equal(textured[union],rgb[union])
    assert np.array_equal(normal[union],rgb[union])
    assert np.array_equal(context[union],rgb[union])
    assert np.array_equal(final[cfg],rgb[cfg])
    assert np.array_equal(final[masks['D']&~authorized_d],rgb[masks['D']&~authorized_d])
    assert np.array_equal(final[~roi],rgb[~roi]) and not final[~roi].any()
    # Original damage is protected. Seam joining is limited to the pre-existing
    # synthetic D extension, followed by a nonpositive owner-level exposure
    # correction. Individual pixel changes are reported rather than hidden.
    lumadiff=(final.astype(np.int64)-rgb.astype(np.int64))@np.array([2126,7152,722],np.int64)
    assert int(lumadiff[masks['D']].sum())<=0,'D mean luminance increased'
    dense=dense_outer_rim_metrics(masks['D'],roi,filled_d=masks['D']);radial,_=radial_rim_metrics(masks['D'],roi)
    assert dense['dense_zero_gap'] and radial['strict_zero_rim']
    changed=np.any(final!=rgb,axis=-1);indices=np.flatnonzero(changed).astype(np.int32)
    delta=(final.reshape(-1,3)[indices].astype(np.int16)-rgb.reshape(-1,3)[indices].astype(np.int16))
    target=out/'samples'/meta['id'];target.mkdir(parents=True,exist_ok=False)
    shutil.copy2(src['image.png'],target/'before.png');shutil.copy2(src['masks_rgba.png'],target/'masks_rgba.png');shutil.copy2(mp,target/'parent_metadata.json')
    Image.fromarray(final).save(target/'image.png');Image.fromarray(overlay_image(final,masks)).save(target/'overlay.jpg',quality=93)
    Image.fromarray(changed.astype(np.uint8)*255).save(target/'changed.png')
    thumb=Image.fromarray(final);thumb.thumbnail((320,320));thumb.save(target/'thumb.jpg',quality=90)
    arrays={'changed_flat_indices':indices,'RGB_delta':delta}
    arrays.update({'normal_texture_'+k:np.asarray(v) for k,v in tpf.items()});arrays.update({'normal_'+k:np.asarray(v) for k,v in npf.items()});arrays.update({'context_'+k:np.asarray(v) for k,v in cpf.items()});arrays.update({'D_'+k:np.asarray(v) for k,v in dpf.items()})
    arrays.update({'D_normal_bridge_'+k:np.asarray(v) for k,v in bpf.items()})
    np.savez_compressed(target/'repair_proof.npz',**arrays)
    for r in pins:assert pin(r['path'])==r,'Parent changed during repair'
    new={k:copy.deepcopy(meta[k]) for k in ['id','image_class','seed','source','C_requested','scores','final_score_evidence','score_update_proof','geometry','mask_channel_order','mask_encoding','input_manifest_sha256']}
    for k in ['source_reference_base','score_is_calibrated_probability','physical_ground_truth_claimed','unmarked_pixels_are_exhaustive_physical_negative_GT','split']:
        if k in meta:new[k]=copy.deepcopy(meta[k])
    new.update(schema='eafd.appearance_refinement015.v1',parent_metadata_ref=pin(mp),parent_refs=pins,
        repair={'normal_texture':ts,'normal':ns,'context':cs,'D':ds,'D_normal_bridge':bs,'stage_order':['normal_texture','normal','context','D','D_normal_bridge'],'changed_pixels':int(changed.sum()),'changed_normal_pixels':int((changed&~union).sum()),'changed_D_pixels':int((changed&masks['D']).sum()),
            'damage_luma_increase_pixels':int((lumadiff[union]>0).sum()),'damage_luma_max_delta':float(lumadiff[union].max()/10000),
            'D_mean_luma_delta':float(lumadiff[masks['D']].mean()/10000),'brightness_policy':'original_CFG_and_nonrefresh_D_unchanged; synthetic_D_extension_gradient_join_then_owner_gain_at_most_one_and_owner_mean_not_increased; coordinate_brightened_pixels_are_reported',
            'protected_CFG_RGB_byte_identical':True,'D_outside_authorized_refresh_RGB_byte_identical':True,'all_masks_and_scores_unchanged':True,'D_dense_zero_gap':True,'D_digital_zero_gap':True},
        validation={'status':'PASS_SAVED_LABELS_SCORES_PROTECTED_DAMAGE_AND_D_CLOSURE','independent_audit_required':True,'visual_quality_certified':False})
    new['artifact_refs']={p.name:pin(p) for p in target.iterdir() if p.is_file()};write(target/'metadata.json',new)
    row={'id':meta['id'],'metadata_ref':pin(target/'metadata.json'),'scores':meta['scores'],'changed_pixels':int(changed.sum()),'seconds':time.monotonic()-start,'normal_texture':ts,'normal':ns,'context':cs,'D':ds,'D_normal_bridge':bs}
    write(out/'completed'/f"{meta['id']}.json",row)
    print(json.dumps({k:row[k] for k in ['id','changed_pixels','seconds']}),flush=True)
    return row
def review(out,rows):
    cards=[]
    for r in rows:
        sid=r['id'];p=out/'samples'/sid
        page='<!doctype html><meta charset="utf-8"><title>'+sid+'</title><style>body{background:#131b23;color:#eee;font:17px sans-serif;margin:24px}a{color:#8dcdff}.pair{display:flex;gap:12px}.pair a{width:49%}.pair img{width:100%;object-fit:contain}img{max-width:100%}</style>'
        page+='<a href="../../index.html">100장 목록</a><h1>'+sid+'</h1><p>왼쪽: 보정 전 · 오른쪽: 보정 후. 원본 크기는 이미지를 클릭해 확인할 수 있습니다.</p><div class="pair"><a href="before.png"><img src="before.png"></a><a href="image.png"><img src="image.png"></a></div><h2>CFGD 통합 마스크</h2><img src="overlay.jpg"><p><a href="metadata.json">점수·출처·보정 기록</a> · <a href="masks_rgba.png">CFGD 원시 마스크</a> · <a href="changed.png">변경 위치</a></p><pre>'+html.escape(json.dumps(r['scores'],ensure_ascii=False,indent=2))+'</pre>'
        (p/'index.html').write_text(page)
        cards.append('<a href="samples/'+sid+'/index.html"><img src="samples/'+sid+'/thumb.jpg"><br>'+sid+'</a>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CFGD 외관 보정</title><style>body{background:#131b23;color:#eee;font:17px sans-serif;margin:24px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:18px}a{color:#9ed8ff}img{width:100%;max-width:320px}</style><h1>CFGD 합성 외관 보정 '+str(len(rows))+'장</h1><p>각 이미지에서 전후 비교, 통합 마스크, 점수와 출처를 확인합니다.</p><div class="grid">'+''.join(cards)+'</div>')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--ids');ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    assert pin(a.input/'manifest.json')['sha256']==MANIFEST_SHA
    m=json.loads((a.input/'manifest.json').read_text());rows=m['samples']
    if a.ids:
        ids=set(a.ids.split(','));rows=[r for r in rows if r['id'] in ids];assert len(rows)==len(ids)
    a.output.mkdir(exist_ok=False);(a.output/'completed').mkdir();shutil.copy2(a.input/'ROI.png',a.output/'ROI.png')
    write(a.output/'start.json',{'source_manifest_ref':pin(a.input/'manifest.json'),'source_bundle_root':str(a.input.parent.parent.parent/'Synthesis_Data'),'source_bundle_manifest_ref':pin(a.input.parent.parent.parent/'Synthesis_Data/manifest.json'),'expected_samples':len(rows),'selected_ids':[r['id'] for r in rows],'requested_workers':a.workers,'arguments':{'input':str(a.input),'output':str(a.output),'ids':a.ids},'resource_initial':resources(),'code_refs':[pin(p) for p in sorted(Path(__file__).parent.glob('*.py'))]})
    start=time.monotonic();status={}
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=list(pool.map(one,[(str(a.input),str(a.output),r) for r in rows]))
        results.sort(key=lambda r:r['id']);review(a.output,results)
        write(a.output/'manifest.json',{'schema':'eafd.appearance015.manifest.v1','status':'PASS_REQUESTED_REPAIRS_PENDING_INDEPENDENT_VISUAL_REVIEW','samples':results,'source_manifest_ref':pin(a.input/'manifest.json'),'counts':{'positive':len(results),'negative':0},'masks_scores_unchanged':True})
        status={'status':'PASS_COMPLETED_REQUESTED_APPEARANCE_REPAIR','actual_returncode':0,'samples':len(results)}
    except Exception:
        status={'status':'FAIL_APPEARANCE_REPAIR','actual_returncode':1,'traceback':traceback.format_exc()};raise
    finally:write(a.output/'actual_return.json',{**status,'seconds':time.monotonic()-start,'resource_final':resources()})
if __name__=='__main__':main()
