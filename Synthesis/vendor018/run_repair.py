"""Render018 from pinned015 RGB while retaining016 label/score authority."""
from pathlib import Path
import argparse, concurrent.futures, copy, hashlib, html, json, multiprocessing
import shutil, time, traceback
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from appearance_surface import harmonize
from surface_reference import prepare_surface

PARENT_SHA = '705686cbac66b54b7b981bb7641f48adb1276abaab7a948ae7deca3651de30cf'
PARENT_BYTES = 88017
RENDER_BASE_SHA = '355ea74b7ea23eee6610411411c684afddc11c3bb0de20821ec6d0d419ff66ff'
RENDER_BASE_BYTES = 62031800
FIELDS = ['id','image_class','seed','source','C_requested','scores','final_score_evidence','score_update_proof','geometry','mask_channel_order','mask_encoding','input_manifest_sha256','source_reference_base','score_is_calibrated_probability','physical_ground_truth_claimed','unmarked_pixels_are_exhaustive_physical_negative_GT','split']

def pin(p):
    p=Path(p); b=p.read_bytes()
    return {'path':str(p.resolve()),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}

def write(p,d):
    with Path(p).open('x') as f:
        json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')

def match(p,r):
    a=pin(p)
    assert all(a[k]==r[k] for k in ['sha256','bytes']), str(p)
    return a

def resources():
    try:
        s=next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        p=Path('/sys/fs/cgroup')/s.lstrip('/')
        return {'cgroup':str(p),**{n:(p/n).read_text().strip() for n in ['cpu.max','memory.max','memory.swap.max','memory.peak','memory.events']}}
    except Exception as e:
        return {'unavailable':str(e)}

def image(p,mode):
    with Image.open(p) as im: return np.array(im.convert(mode))

def background(bundle,meta):
    refs=meta['source']['background']; pins=[]
    for n in ['original_ref','ROI_ref','metadata_ref']:
        r=refs[n]; p=bundle/r['path']
        assert bundle.resolve() in p.resolve().parents
        pins.append(match(p,r))
    rgb=image(bundle/refs['original_ref']['path'],'RGB')
    roi=image(bundle/refs['ROI_ref']['path'],'L')>0
    out,_,info=prepare_surface(rgb,roi,{},size=2048,seed=int(meta['seed']))
    valid=info.pop('_valid_surface')
    return out,valid,info,pins

def overlay(rgb,masks):
    palette={'C':(235,55,65),'F':(250,179,35),'G':(30,190,105),'D':(40,150,235)}
    count=sum((m.astype(np.uint8) for m in masks.values()),np.zeros(rgb.shape[:2],np.uint8))
    tint=np.zeros_like(rgb,dtype=np.float32)
    for f in 'CFGD': tint[masks[f]]+=np.asarray(palette[f])
    a=count>0; o=rgb.astype(np.float32)
    o[a]=.55*o[a]+.45*tint[a]/count[a,None]
    return np.clip(o,0,255).astype(np.uint8)

def one(job):
    parent,render_base,out,bundle,row,base_row=job
    parent=Path(parent); render_base=Path(render_base); out=Path(out); bundle=Path(bundle)
    t=time.monotonic(); sid=row['id']
    assert sid.startswith('positive_') and sid[9:].isdigit() and base_row['id']==sid
    src=parent/'samples'/sid; base=render_base/'samples'/sid
    mp=src/'metadata.json'; bp=base/'metadata.json'
    parent_pins=[match(mp,row['metadata_ref']),pin(parent/'ROI.png')]
    base_pins=[match(bp,base_row['metadata_ref']),pin(render_base/'ROI.png')]
    meta=json.loads(mp.read_text()); base_meta=json.loads(bp.read_text())
    assert meta['id']==base_meta['id']==sid
    for key in FIELDS:
        assert (key in meta)==(key in base_meta), '015/016 field presence: '+key
        if key in meta: assert meta[key]==base_meta[key], '015/016 field mismatch: '+key
    for name in ['image.png','masks_rgba.png']:
        parent_pins.append(match(src/name,meta['artifact_refs'][name]))
        base_pins.append(match(base/name,base_meta['artifact_refs'][name]))
    assert pin(src/'masks_rgba.png')['sha256']==pin(base/'masks_rgba.png')['sha256']
    assert pin(parent/'ROI.png')['sha256']==pin(render_base/'ROI.png')['sha256']
    before=image(src/'image.png','RGB'); rgb=image(base/'image.png','RGB')
    rgba=image(src/'masks_rgba.png','RGBA'); roi=image(parent/'ROI.png','L')>0
    assert before.shape==rgb.shape==(2048,2048,3) and rgba.shape==(2048,2048,4)
    assert set(np.unique(rgba)) <= {0,255}
    masks={f:rgba[...,i]>0 for i,f in enumerate('CFGD')}
    assert all(m.any() and not m[~roi].any() for m in masks.values())
    assert not before[~roi].any() and not rgb[~roi].any()
    bg,bgv,bgt,bgpins=background(bundle,meta)
    final,proof,stats=harmonize(rgb,masks,roi,bg,bgv)
    assert final.dtype==np.uint8 and final.shape==rgb.shape
    rim_distance=ndi.distance_transform_edt(np.pad(roi,1,constant_values=False))[1:-1,1:-1]
    rim=masks['D'] & (rim_distance<=12)
    assert np.array_equal(final[rim],rgb[rim]) and np.array_equal(before[rim],rgb[rim])
    assert np.array_equal(final[~roi],before[~roi])
    changed=np.any(final!=before,axis=2)
    changed_base=np.any(final!=rgb,axis=2)
    target=out/'samples'/sid; target.mkdir(parents=True,exist_ok=False)
    for source,name in [(src/'image.png','before.png'),(base/'image.png','render_base.png'),(src/'masks_rgba.png','masks_rgba.png'),(mp,'parent_metadata.json'),(bp,'render_base_metadata.json')]:
        shutil.copy2(source,target/name)
    Image.fromarray(final).save(target/'image.png')
    Image.fromarray(overlay(final,masks)).save(target/'overlay.jpg',quality=93)
    Image.fromarray(changed.astype(np.uint8)*255).save(target/'changed.png')
    thumb=Image.fromarray(final); thumb.thumbnail((320,320)); thumb.save(target/'thumb.jpg',quality=90)
    np.savez_compressed(target/'repair_proof.npz',**proof)
    for r in parent_pins+base_pins+bgpins: assert pin(r['path'])==r, 'Source changed'
    new={k:copy.deepcopy(meta[k]) for k in FIELDS if k in meta}
    new.update(
        schema='eafd.surface_carrier018.sample.v1',
        parent_metadata_ref=pin(mp), parent_refs=parent_pins,
        render_base_metadata_ref=pin(bp), render_base_refs=base_pins,
        background_reference={'source':'raw selected Background original ROI reprojected with original prepare_surface geometry; provisional pixels excluded from reference support','transform':bgt,'raw_refs':bgpins},
        repair=stats,
        protection={'outer_D_rim_RGB_byte_identical':True,'outer_D_rim_width_pixels':12,'all_masks_scores_ROI_geometry_unchanged':True,'D_inner_luminance_adjustment_authorized':True},
        validation={'status':'PASS_LOCAL_CONSTRAINTS_PENDING_INDEPENDENT_AUDIT_AND_VISUAL_REVIEW','physical_GT_or_semantic_quality_guarantee':False},
    )
    new['artifact_refs']={p.name:pin(p) for p in target.iterdir() if p.is_file()}
    write(target/'metadata.json',new)
    result={'id':sid,'metadata_ref':pin(target/'metadata.json'),'scores':meta['scores'],'changed_pixels':int(changed.sum()),'changed_pixels_vs_render_base':int(changed_base.sum()),'changed_D_pixels':int((changed&masks['D']).sum()),'outer_D_rim_pixels':int(rim.sum()),'outer_D_rim_changed_pixels':int((changed&rim).sum()),'seconds':time.monotonic()-t}
    write(out/'completed'/f'{sid}.json',result)
    print(json.dumps(result),flush=True)
    return result

def review(out,rows):
    cards=[]
    for r in rows:
        sid=r['id']; p=out/'samples'/sid
        page='<!doctype html><meta charset="utf-8"><title>'+sid+'</title><style>body{background:#131b23;color:#eee;font:17px sans-serif;margin:24px}a{color:#8dcdff}.pair{display:flex;gap:12px}.pair a{width:49%}.pair img{width:100%}img{max-width:100%}</style>'
        page+='<a href="../../index.html">전체 목록</a><h1>'+sid+'</h1><p>왼쪽: 이전016 · 오른쪽: 표면 연결 보정018. D 안쪽은 배경 명도에 연결하고 바깥 테두리는 보존합니다. 마스크·점수는 동일합니다.</p><div class="pair"><a href="before.png"><img src="before.png"></a><a href="image.png"><img src="image.png"></a></div><p><a href="render_base.png">실제 보정 입력015</a></p><h2>CFGD 통합 마스크</h2><img src="overlay.jpg"><p><a href="metadata.json">점수·출처·보정 기록</a> · <a href="masks_rgba.png">원시 마스크</a> · <a href="changed.png">016 대비 변경 위치</a></p><pre>'+html.escape(json.dumps(r['scores'],ensure_ascii=False,indent=2))+'</pre>'
        with (p/'index.html').open('x') as f: f.write(page)
        cards.append('<a href="samples/'+sid+'/index.html"><img src="samples/'+sid+'/thumb.jpg"><br>'+sid+'</a>')
    page='<!doctype html><meta charset="utf-8"><title>표면 연결 보정018</title><style>body{background:#131b23;color:#eee;font:17px sans-serif;margin:24px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:18px}a{color:#9ed8ff}img{width:100%;max-width:320px}</style><h1>표면 연결 보정 '+str(len(rows))+'장</h1><p>C·F·G 동반 표면 명도 연결 · D 안쪽에서 바깥쪽으로 명도 연결 · 마스크·점수 동일</p><div class="grid">'+''.join(cards)+'</div>'
    with (out/'index.html').open('x') as f: f.write(page)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--render-base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--ids'); p.add_argument('--workers',type=int,default=8)
    a=p.parse_args(); assert 1<=a.workers<=16
    ref=match(a.input/'manifest.json',{'sha256':PARENT_SHA,'bytes':PARENT_BYTES})
    base_ref=match(a.render_base/'manifest.json',{'sha256':RENDER_BASE_SHA,'bytes':RENDER_BASE_BYTES})
    rows=json.loads((a.input/'manifest.json').read_text())['samples']
    base_rows=json.loads((a.render_base/'manifest.json').read_text())['samples']
    by_id={r['id']:r for r in base_rows}
    assert len(by_id)==len(base_rows)==100 and len({r['id'] for r in rows})==len(rows)==100
    assert {r['id'] for r in rows}==set(by_id)
    if a.ids:
        ids=a.ids.split(','); assert len(ids)==len(set(ids))
        rows=[r for r in rows if r['id'] in set(ids)]; assert len(rows)==len(ids)
    assert pin(a.input/'ROI.png')['sha256']==pin(a.render_base/'ROI.png')['sha256']
    a.output.mkdir(exist_ok=False); (a.output/'completed').mkdir()
    shutil.copy2(a.input/'ROI.png',a.output/'ROI.png')
    write(a.output/'start.json',{'parent_manifest_ref':ref,'render_base_manifest_ref':base_ref,'source_bundle_manifest_ref':pin(a.bundle/'manifest.json'),'input':str(a.input),'render_base':str(a.render_base),'bundle':str(a.bundle),'expected_samples':len(rows),'selected_ids':[r['id'] for r in rows],'workers':a.workers,'resource_initial':resources(),'code_refs':[pin(p) for p in sorted(Path(__file__).parent.glob('*.py'))]})
    begin=time.monotonic(); status={}
    try:
        jobs=[(str(a.input),str(a.render_base),str(a.output),str(a.bundle),r,by_id[r['id']]) for r in rows]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=list(pool.map(one,jobs))
        results.sort(key=lambda r:r['id']); review(a.output,results)
        assert pin(a.input/'manifest.json')==ref and pin(a.render_base/'manifest.json')==base_ref
        write(a.output/'manifest.json',{'schema':'eafd.appearance018.manifest.v1','status':'PASS_REQUESTED_REPAIRS_PENDING_INDEPENDENT_AUDIT','samples':results,'counts':{'positive':len(results),'negative':0},'parent_manifest_ref':ref,'render_base_manifest_ref':base_ref})
        status={'status':'PASS_COMPLETED_REQUESTED_SURFACE_CARRIER_REPAIR','actual_returncode':0,'samples':len(results)}
    except Exception:
        status={'status':'FAIL_SURFACE_CARRIER_REPAIR','actual_returncode':1,'traceback':traceback.format_exc()}; raise
    finally:
        write(a.output/'actual_return.json',{**status,'seconds':time.monotonic()-begin,'resource_final':resources()})

if __name__=='__main__': main()
