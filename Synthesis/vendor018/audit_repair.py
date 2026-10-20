"""Independent018 arithmetic/source audit with016 comparison and015 render authority.

No renderer import is used. Background projection is the pinned static helper.
Exact numerical compliance does not certify semantic damage or visual quality.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, math, multiprocessing, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from surface_reference import prepare_surface

PARENT_SHA='705686cbac66b54b7b981bb7641f48adb1276abaab7a948ae7deca3651de30cf'
PARENT_BYTES=88017
BASE_SHA='355ea74b7ea23eee6610411411c684afddc11c3bb0de20821ec6d0d419ff66ff'
BASE_BYTES=62031800
BUNDLE_SHA='59f8c7b91c9b39b65fb92e3cb7a0519bef0cadef24d847a7a284a7cd0dc765ac'
FACTORS='CFGD'
Y=np.array([.2126,.7152,.0722],np.float32)
FIELDS=['id','image_class','seed','source','C_requested','scores','final_score_evidence','score_update_proof','geometry','mask_channel_order','mask_encoding','input_manifest_sha256','source_reference_base','score_is_calibrated_probability','physical_ground_truth_claimed','unmarked_pixels_are_exhaustive_physical_negative_GT','split']
POLICY={
 'render_base':'015 RGB before016 texture replacement; comparison parent is016',
 'normal_anchor':'015 ROI pixels more than48 Euclidean pixels from any CFGD mask; normalizedGaussian32; weight>0.001; nearest trusted lowfield then normalizedGaussian32 over ROI',
 'background_fallback':'raw selected Background normalizedGaussian32 only when no trusted clean pixels exist',
 'CFG_source_baseline':'normalizedGaussian24 over CFG excludingD, unweighted',
 'CFG_adjustment':'background-source RGB baseline; Y-neutral chroma plus luma delta; positive luma delta times0.85 in F or G, otherwise1',
 'CFG_collar':'outsideCFGD within48 ofCFG: background minus ROI normalizedGaussian24 times1-smoothstep(distance/48)',
 'ROI_EDT':'Euclidean distance to exterior after adding one zero pixel frame, then crop to original shape',
 'D_attached':'8-connected D components intersecting paddedROI EDT<=1.01',
 'D_source_baseline':'ROI normalizedGaussian16 luminance',
 'D_transition':'1-smoothstep(t/0.85); t=EDT to largest8connected ROI-nonD / max(that EDT+ROI EDT,1); zero outside attachedD or ROI EDT<=12',
 'D_collar':'outsideCFGD within96 ofattachedD and no farther fromD thanCFG; local background-minus-ROI normalizedGaussian24 luminance times1-smoothstep(distance/96); equal RGB offset',
 'offset_smoothing':'normalizedGaussian6 over ROI; reset outside support and D outer12px; D RGB offset projected to equal-channel luminance',
 'gaussian':'float32, constant0, truncate4, denominator>0.000001',
 'smoothstep':'clip x0to1 then x*x*(3-2*x), float32',
 'quantization':'common maximal RGB offset gain0to1 preventing clipping, then rint uint8',
 'texture_resampling_or_replacement':False,'masks_scores_ROI_geometry':'unchanged',
 'brightness_meaning':'surface baseline adaptation with source-coordinate texture retained; no absolute dark-core RGB invariance claim'}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path=Path(path);raw=path.read_bytes()
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def match(path, ref):
    actual=pin(path)
    require(all(actual[k]==ref[k] for k in ('sha256','bytes')),f'Raw pin mismatch: {path}')
    return actual


def within(root, path):
    root=Path(root).resolve();path=Path(path).resolve()
    require(root in path.parents, f'Path escapes expected root: {path}')
    return path


def source_ref(root, ref):
    path=Path(ref['path'])
    require(not path.is_absolute(), 'Bundle reference must be portable relative path')
    path=within(root,Path(root)/path);match(path,ref)
    return path


def equal(actual,expected,name):
    require(np.array_equal(actual,expected),name+' differs')


def array(value,dtype,shape,name):
    require(isinstance(value,np.ndarray) and value.dtype==np.dtype(dtype) and value.shape==shape,
            name+' has invalid dtype/shape')
    if np.issubdtype(value.dtype,np.floating):
        require(np.isfinite(value).all(),name+' is not finite')
    return value


def image(path,mode):
    with Image.open(path) as im:
        require(im.mode==mode, f'Unexpected image mode {im.mode}, expected {mode}: {path}')
        return np.asarray(im).copy()


def rgb_source(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


def binary_image(path):
    with Image.open(path) as im:
        require(im.mode in ('1','L'),'ROI must use binary1 or grayscaleL mode')
        a=np.asarray(im.convert('L')).copy()
    require(set(np.unique(a))<={0,255},'ROI is not binary0/255')
    return a>0


def circle(shape):
    require(shape==(2048,2048),'Expected2048 square frame')
    y,x=np.ogrid[:2048,:2048]
    return (y-1023.5)**2+(x-1023.5)**2<=1024**2


def background_reference(bundle,meta):
    refs=meta['source']['background'];paths={k:source_ref(bundle,refs[k]) for k in ('original_ref','ROI_ref','metadata_ref')}
    pins=[pin(paths[k]) for k in ('original_ref','ROI_ref','metadata_ref')]
    accepted=read(paths['metadata_ref'])
    require(accepted['collection']=='Background' and accepted['id']==refs['id']
            and refs['key']=='Background/'+refs['id'] and meta['source']['background_id']==refs['id'],
            'Background identity differs from accepted source')
    for k in ('original_ref','ROI_ref'):
        require(accepted[k]==refs[k],'Background raw reference differs from accepted metadata')
    rgb=rgb_source(paths['original_ref']);roi=binary_image(paths['ROI_ref'])
    require(rgb.shape[:2]==roi.shape and list(roi.shape)==accepted['native_shape_hw']
            and int(roi.sum())==accepted['ROI_pixels'],'Native Background dimensions/ROI count differ')
    prepared,labels,provenance=prepare_surface(rgb,roi,{},size=2048,seed=int(meta['seed']))
    valid=provenance.pop('_valid_surface')
    require(not labels and valid.dtype==bool and valid.shape==(2048,2048),'Background reference reconstruction invalid')
    require(not (valid&~circle(valid.shape)).any(),'Background valid pixels outside circle')
    require(provenance['brightness_gain']==1 and provenance['angle_degrees_counterclockwise']==0,
            'Background reference has unexpected brightness/rotation')
    return prepared,valid,provenance,pins


def numeric_tree(actual,expected,name):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),name+' keys differ')
        for key,value in expected.items():numeric_tree(actual[key],value,name+'.'+key)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),name+' list differs')
        for i,value in enumerate(expected):numeric_tree(actual[i],value,name+'.'+str(i))
    elif isinstance(expected,float):
        require(isinstance(actual,(int,float)) and not isinstance(actual,bool)
                and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10),name+' value differs')
    else:require(type(actual)==type(expected) and actual==expected,name+' differs')


def luminance(rgb):
    return np.sum(rgb*Y,axis=-1,dtype=np.float32)


def smoothstep(value):
    x=np.clip(value,0,1).astype(np.float32)
    return x*x*(3-2*x)


def normalized_field(values,weights,sigma):
    w=weights.astype(np.float32)
    denominator=ndi.gaussian_filter(w,sigma,mode='constant',truncate=4)
    good=denominator>1e-6;result=np.zeros_like(values,dtype=np.float32)
    for c in range(values.shape[-1]):
        numerator=ndi.gaussian_filter(values[...,c]*w,sigma,mode='constant',truncate=4)
        result[...,c][good]=numerator[good]/denominator[good]
    return result,denominator


def audit_surface(base,masks,roi,background,background_valid,proof,stats):
    """Independently reconstruct each field, geometry weight, offset and RGB."""
    shape=roi.shape;array(base,np.uint8,(*shape,3),'Render015 RGB')
    array(background,np.uint8,base.shape,'Background RGB');array(roi,bool,shape,'ROI')
    array(background_valid,bool,shape,'Background valid')
    require(roi.any() and not (background_valid&~roi).any(),'InvalidROI/Backgroundvalid')
    require(set(masks)==set(FACTORS),'CFGD keys differ')
    for f in FACTORS:
        array(masks[f],bool,shape,f+' mask');require(not (masks[f]&~roi).any(),f+' outsideROI')
    require(stats['schema']=='eafd.surface_carrier018.v1' and stats['policy']==POLICY,'Surface policy differs')
    require(set(proof)=={'support','clean_anchor','D_attached','D_outer_rim','D_transition_weight','offset','gamut_gain','output_delta'},
            'Surface proof keys differ')
    for key in ('support','clean_anchor','D_attached','D_outer_rim'):array(proof[key],bool,shape,key)
    array(proof['D_transition_weight'],np.float32,shape,'D transition')
    array(proof['offset'],np.float32,base.shape,'RGB offset');array(proof['gamut_gain'],np.float32,shape,'Gamutgain')
    array(proof['output_delta'],np.int16,base.shape,'RGB delta')
    source=base.astype(np.float32);D=masks['D'];fg=masks['F']|masks['G']
    cfg=(masks['C']|fg)&~D;union=cfg|D
    clean=roi&(ndi.distance_transform_edt(~union)>48)
    clean_field,clean_weight=normalized_field(source,clean,32)
    trusted=clean&(clean_weight>1e-3);equal(proof['clean_anchor'],trusted,'Authenticated clean rendering anchors')
    if trusted.any():
        indices=ndi.distance_transform_edt(~trusted,return_distances=False,return_indices=True)
        destination,bgden=normalized_field(clean_field[indices[0],indices[1]],roi,32)
    else:destination,bgden=normalized_field(background.astype(np.float32),background_valid,32)
    cfg_field,cfgden=normalized_field(source,cfg,24)
    D_field,dden=normalized_field(source,roi,16)
    roi_field,normalden=normalized_field(source,roi,24)
    cfg_distance=ndi.distance_transform_edt(~cfg) if cfg.any() else np.full(shape,np.inf)
    cfg_core=cfg&(cfgden>1e-6)&(bgden>1e-6)
    normal_collar=roi&~union&(cfg_distance<48)&(normalden>1e-6)&(bgden>1e-6)
    difference=destination-cfg_field;raw_Y=luminance(difference)
    permitted_Y=np.where((raw_Y>0)&fg,raw_Y*.85,raw_Y)
    chroma=difference-raw_Y[...,None]
    work=np.zeros_like(source);work[cfg_core]=(chroma+permitted_Y[...,None])[cfg_core]
    collar_weight=(1-smoothstep(cfg_distance/48)).astype(np.float32)
    work[normal_collar]=((destination-roi_field)*collar_weight[...,None])[normal_collar]
    interior_ids,interior_count=ndi.label(roi&~D,np.ones((3,3),np.uint8))
    require(interior_count>0,'No interior ROI-nonD for transition')
    sizes=np.bincount(interior_ids.ravel());sizes[0]=0
    seed=interior_ids==int(np.argmax(sizes))
    inward=ndi.distance_transform_edt(~seed).astype(np.float32)
    outward=ndi.distance_transform_edt(np.pad(roi,1,constant_values=False))[1:-1,1:-1].astype(np.float32)
    depth_fraction=inward/np.maximum(inward+outward,1)
    labels,_=ndi.label(D,np.ones((3,3),np.uint8))
    touching=np.unique(labels[D&(outward<=1.01)]);touching=touching[touching!=0]
    attached=D&np.isin(labels,touching);rim=D&(outward<=12)
    weight=1-smoothstep(depth_fraction/.85);weight[~attached|rim]=0
    equal(proof['D_attached'],attached,'8connected D boundary attachment')
    equal(proof['D_outer_rim'],rim,'Exact declared ROI EDT12px D guard')
    equal(proof['D_transition_weight'],weight,'Independent inward-to-outward D weight')
    D_core=attached&(dden>1e-6)&(bgden>1e-6)&~rim
    D_offset=(luminance(destination)-luminance(D_field))*weight
    work[D_core]=D_offset[D_core,None]
    support=cfg_core|D_core|normal_collar;work[~support]=0
    distance=ndi.distance_transform_edt(~attached)
    extend=roi&~union&(distance<96)&(distance<=cfg_distance) if attached.any() else np.zeros(shape,bool)
    decay=1-smoothstep(distance/96)
    normal_difference=luminance(destination)-luminance(roi_field)
    work[extend]=(normal_difference*decay)[extend,None]
    support|=extend
    offset,_=normalized_field(work,roi,6);offset[~support|rim]=0
    offset[D]=luminance(offset[D])[:,None]
    equal(proof['support'],support,'Exact independent factor/collar support')
    equal(proof['offset'],offset,'Independent final smooth offset')
    gain=np.ones(shape,np.float32)
    for c in range(3):
        d=offset[...,c];bound=np.ones(shape,np.float32);p=d>0;n=d<0
        bound[p]=(255-source[...,c][p])/d[p];bound[n]=-source[...,c][n]/d[n]
        gain=np.minimum(gain,bound)
    gain=np.clip(gain,0,1);equal(proof['gamut_gain'],gain,'Common maximal offset gamut gain')
    proposed=source+offset*gain[...,None]
    require(proposed.min()>=-1e-4 and proposed.max()<=255+1e-4,'Common gain failed prequantization gamut')
    out=np.rint(np.clip(proposed,0,255)).astype(np.uint8)
    equal(proof['output_delta'],out.astype(np.int16)-base.astype(np.int16),'Exact saved base015 RGB delta')
    equal(out[~support],base[~support],'Outside rendering support RGB')
    equal(out[rim],base[rim],'D outer rim RGB')
    equal(out[D&~attached],base[D&~attached],'Detached D RGB')
    equal(out[~roi],base[~roi],'OutsideROI RGB')
    changed=np.any(out!=base,axis=-1);dy=luminance(out.astype(np.float32)-source)
    bins=[]
    for i in range(5):
        select=D&(depth_fraction>=i/5)&(depth_fraction<(i+1)/5)
        bins.append({'t_range':[i/5,(i+1)/5],'pixels':int(select.sum()),
            'mean_luma_change':float(dy[select].mean()) if select.any() else None})
    unavailable=((cfg&~(cfgden>1e-6))|(D&~(dden>1e-6))|((cfg|D)&(bgden<=1e-6)))
    expected={'changed_pixels':int(changed.sum()),'D_changed_pixels':int((changed&D).sum()),
        'D_rim_pixels':int(rim.sum()),'D_rim_changed_pixels':int((changed&rim).sum()),
        'unsupported_factor_pixels':int(unavailable.sum()),'clean_anchor_pixels':int(trusted.sum()),
        'raw_background_fallback_used':not trusted.any(),'D_detached_pixels':int((D&~attached).sum()),
        'D_detached_changed_pixels':int((changed&D&~attached).sum()),
        'gamut_attenuated_pixels':int((support&(gain<1)).sum()),
        'new_channel255_pixels':int(((out==255)&(base<255)).any(-1).sum()),'D_inner_to_outer_bins':bins,
        'RGB_before_sha256':sha(base),'RGB_after_sha256':sha(out),'ROI_sha256':sha(roi),
        'masks_sha256':{f:sha(masks[f]) for f in FACTORS},
        'factor_luma_delta':{f:{'mean':float(dy[masks[f]].mean()) if masks[f].any() else None,
            'positive_pixels':int((dy[masks[f]]>0).sum())} for f in FACTORS},'semantic_damage_core_certified':False}
    for key,value in expected.items():numeric_tree(stats[key],value,'Surface stats.'+key)
    return out,{'status':'PASS','support_pixels':int(support.sum()),'clean_anchor_pixels':int(trusted.sum()),
        'raw_background_fallback_used':not trusted.any(),'unsupported_factor_pixels':int(unavailable.sum()),
        'D_rim_pixels':int(rim.sum()),'D_rim_changed_pixels':0,'D_detached_changed_pixels':0,
        'D_inner_to_outer_bins':bins,'factor_luma_delta_vs_render_base':expected['factor_luma_delta'],
        'independent_fields_offsets_weights_gamut_and_RGB_replayed':True,
        'texture_coordinate_invariance_scope':'Additive same-pixel RGB field, no output image resampling/replacement',
        'exact_dark_core_or_gradient_preservation_claimed':False,
        'new_channel255_pixels':expected['new_channel255_pixels'],
        'gradient_diagnostics_vs_render_base':gradient_diagnostics(base,out,masks)}


def gradient_diagnostics(before,after,masks):
    weights=np.array([.2126,.7152,.0722],np.float64)
    a=np.sum(before.astype(np.float64)*weights,axis=-1);b=np.sum(after.astype(np.float64)*weights,axis=-1)
    result={}
    for factor,mask in masks.items():
        old=[];new=[]
        for axis in (0,1):
            valid=(mask[1:]&mask[:-1]) if axis==0 else (mask[:,1:]&mask[:,:-1])
            old.append(np.diff(a,axis=axis)[valid]);new.append(np.diff(b,axis=axis)[valid])
        x,y=np.concatenate(old),np.concatenate(new);strong=x< -2.
        result[factor]={'neighbor_pairs':int(x.size),'strong_negative_threshold_gray':-2.,
            'strong_negative_edges_before':int(strong.sum()),
            'strong_negative_sign_preserved_edges':int((strong&(y<0)).sum()),
            'strong_negative_sign_preserved_fraction':float(np.mean(y[strong]<0)) if strong.any() else None,
            'gradient_change_RMS':float(np.sqrt(np.mean((y-x)**2))) if x.size else None,
            'scope':'Down/right4neighbor pairs inside same factor; final018 versus render015 Rec709Y',
            'semantic_acceptance_threshold_applied':False}
    return result


def audit_one(job):
    parent,render_base,output,bundle,parent_row,base_row,row=job
    parent,render_base,output,bundle=map(Path,(parent,render_base,output,bundle))
    sid=row['id'];started=time.monotonic()
    try:
        require(sid.startswith('positive_') and sid[9:].isdigit() and parent_row['id']==base_row['id']==sid,'Invalid sample identity')
        src=within(parent,parent/'samples'/sid);base=within(render_base,render_base/'samples'/sid);dst=within(output,output/'samples'/sid)
        mp,bp,npth=src/'metadata.json',base/'metadata.json',dst/'metadata.json'
        pp=[match(mp,parent_row['metadata_ref']),pin(parent/'ROI.png')]
        rp=[match(bp,base_row['metadata_ref']),pin(render_base/'ROI.png')]
        newpin=match(npth,row['metadata_ref']);old,render,new=read(mp),read(bp),read(npth)
        require(old['id']==render['id']==new['id']==sid and new['schema']=='eafd.surface_carrier018.sample.v1','Metadata identity/schema differs')
        require(old['image_class']==1 and old['C_requested'] is True,'Expected accepted CFGD positive')
        for key in FIELDS:
            require((key in old)==(key in render)==(key in new),'Dual-parent field presence differs: '+key)
            if key in old:require(old[key]==render[key]==new[key],'Preserved dual-parent field differs: '+key)
        for name in ('image.png','masks_rgba.png'):
            pp.append(match(src/name,old['artifact_refs'][name]));rp.append(match(base/name,render['artifact_refs'][name]))
        require(new['parent_metadata_ref']==pin(mp) and new['render_base_metadata_ref']==pin(bp),'Dual metadata authority mismatch')
        require(new['parent_refs']==pp and new['render_base_refs']==rp,'Dual source pins mismatch')
        for dest,source in [('before.png',src/'image.png'),('render_base.png',base/'image.png'),
                            ('parent_metadata.json',mp),('render_base_metadata.json',bp),('masks_rgba.png',src/'masks_rgba.png')]:
            require(pin(dst/dest)['sha256']==pin(source)['sha256'],'Preserved raw file differs: '+dest)
        require(pin(src/'masks_rgba.png')['sha256']==pin(base/'masks_rgba.png')['sha256'],'015/016 maskrawbytes differ')
        roi_pins=[pin(r/'ROI.png') for r in (parent,render_base,output)]
        require(len({r['sha256'] for r in roi_pins})==1,'015/016/018 ROI rawbytes differ')
        before=image(src/'image.png','RGB');original=image(base/'image.png','RGB');final=image(dst/'image.png','RGB')
        require(before.shape==original.shape==final.shape==(2048,2048,3),'RGB dimensions differ')
        rgba=image(src/'masks_rgba.png','RGBA');require(rgba.shape==(2048,2048,4) and set(np.unique(rgba))<={0,255},'InvalidCFGD mask')
        masks={f:rgba[...,i]>0 for i,f in enumerate(FACTORS)};roi=binary_image(parent/'ROI.png')
        equal(roi,circle(roi.shape),'Exact2048 circular ROI')
        require(all(m.any() and not (m&~roi).any() for m in masks.values()),'Missing factor or support outsideROI')
        require(not before[~roi].any() and not original[~roi].any() and not final[~roi].any(),'OutsideROI nonblack')
        D=masks['D'];equal(before[D],original[D],'Accepted016 D versus015 fullD identity')
        outer=ndi.distance_transform_edt(np.pad(roi,1,constant_values=False))[1:-1,1:-1];rim=D&(outer<=12)
        equal(final[rim],before[rim],'Final outerD guard versus comparison016')
        equal(final[rim],original[rim],'Final outerD guard versus render015')
        bg,bgv,bgt,bgpins=background_reference(bundle,old)
        require(new['background_reference']['transform']==bgt and new['background_reference']['raw_refs']==bgpins,'Background reference reconstruction differs')
        artifacts=new['artifact_refs'];required={'before.png','render_base.png','parent_metadata.json','render_base_metadata.json',
            'masks_rgba.png','image.png','overlay.jpg','changed.png','thumb.jpg','repair_proof.npz'}
        require(set(artifacts)==required,'018 artifact set differs')
        for name,ref in artifacts.items():
            require(Path(ref['path']).name==name,'Artifact name differs');match(within(dst,dst/name),ref)
        with np.load(dst/'repair_proof.npz',allow_pickle=False) as z:proof={k:z[k].copy() for k in z.files}
        replay,check=audit_surface(original,masks,roi,bg,bgv,proof,new['repair'])
        equal(final,replay,'Independent complete018 RGB replay from015')
        changed=np.any(final!=before,axis=-1);changed_base=np.any(final!=original,axis=-1)
        equal(image(dst/'changed.png','L')>0,changed,'Comparison016 changed preview')
        actual={'changed_pixels':int(changed.sum()),'changed_pixels_vs_render_base':int(changed_base.sum()),
            'changed_D_pixels':int((changed&D).sum()),'outer_D_rim_pixels':int(rim.sum()),'outer_D_rim_changed_pixels':int((changed&rim).sum())}
        require(row['scores']==old['scores'] and all(row[k]==v for k,v in actual.items()),'Manifest sample measurements/scores differ')
        require(read(output/'completed'/f'{sid}.json')==row,'Completed receipt differs from manifest')
        require(new['protection']=={'outer_D_rim_RGB_byte_identical':True,'outer_D_rim_width_pixels':12,
            'all_masks_scores_ROI_geometry_unchanged':True,'D_inner_luminance_adjustment_authorized':True},'018 protection declaration differs')
        require(new['validation']=={'status':'PASS_LOCAL_CONSTRAINTS_PENDING_INDEPENDENT_AUDIT_AND_VISUAL_REVIEW',
            'physical_GT_or_semantic_quality_guarantee':False},'Unsupported validation claim')
        for ref in pp+rp+bgpins:require(pin(ref['path'])==ref,'Protected source changed during audit')
        require(pin(npth)==newpin,'Output metadata changed during audit')
        for name,ref in artifacts.items():match(dst/name,ref)
        return {'id':sid,'status':'PASS','parent_metadata_ref':pin(mp),'render_base_metadata_ref':pin(bp),
            'metadata_ref':pin(npth),'image_ref':pin(dst/'image.png'),'RGB_pixel_sha256':sha(final),
            'before_frame':'016','render_input_frame':'015','mask_ROI_scores_sources_geometry_preserved':True,
            'background_raw_refs':bgpins,'surface':check,**actual,'seconds':time.monotonic()-started}
    except Exception as exc:
        return {'id':sid,'status':'FAIL','error_type':type(exc).__name__,'error':str(exc),
            'traceback':traceback.format_exc(),'seconds':time.monotonic()-started}


def audit_dataset(parent,render_base,output,bundle,workers=4):
    parent,render_base,output,bundle=(Path(p).resolve() for p in (parent,render_base,output,bundle))
    require(1<=workers<=16,'Workers must be1..16')
    for source in (parent,render_base,bundle):
        require(source!=output and source not in output.parents and output not in source.parents,'Output overlaps inputroot')
    require(parent!=render_base,'Comparison and rendering authorities must be separate')
    bound=[parent/'manifest.json',render_base/'manifest.json',output/'manifest.json',output/'start.json',output/'actual_return.json',bundle/'manifest.json']
    initial=[pin(p) for p in bound]
    require(initial[0]['sha256']==PARENT_SHA and initial[0]['bytes']==PARENT_BYTES,'Unapproved016 comparison manifest')
    require(initial[1]['sha256']==BASE_SHA and initial[1]['bytes']==BASE_BYTES,'Unapproved015 render manifest')
    require(initial[5]['sha256']==BUNDLE_SHA,'Unapproved raw source bundle')
    old,base,new,start,ret=(read(p) for p in bound[:5])
    require(new['schema']=='eafd.appearance018.manifest.v1' and new['status']=='PASS_REQUESTED_REPAIRS_PENDING_INDEPENDENT_AUDIT','018 generation incomplete')
    require(ret['status']=='PASS_COMPLETED_REQUESTED_SURFACE_CARRIER_REPAIR' and ret['actual_returncode']==0,'018 process failed')
    for record in (start,new):
        match(parent/'manifest.json',record['parent_manifest_ref']);match(render_base/'manifest.json',record['render_base_manifest_ref'])
    match(bundle/'manifest.json',start['source_bundle_manifest_ref'])
    require(Path(start['input']).resolve()==parent and Path(start['render_base']).resolve()==render_base
            and Path(start['bundle']).resolve()==bundle,'CLI/start authority differs')
    parent_rows={r['id']:r for r in old['samples']};base_rows={r['id']:r for r in base['samples']}
    require(len(parent_rows)==len(base_rows)==len(old['samples'])==len(base['samples'])==100 and set(parent_rows)==set(base_rows),
            'Dual parent100 membership differs')
    rows=new['samples'];ids=[r['id'] for r in rows];selected=start['selected_ids']
    require(len(ids)==len(set(ids))==len(selected)==len(set(selected))==start['expected_samples']==ret['samples']>0,
            'Requested sample counts differ')
    require(set(ids)==set(selected) and set(ids)<=set(parent_rows),'Requested sample IDs differ')
    require(new['counts']=={'positive':len(ids),'negative':0},'Wrong class counts')
    code=Path(__file__).resolve().parent;names=[Path(r['path']).name for r in start['code_refs']]
    require(len(names)==len(set(names)) and {'run_repair.py','appearance_surface.py','surface_reference.py','audit_repair.py'}<=set(names),'Incomplete code pins')
    for ref in start['code_refs']:match(code/Path(ref['path']).name,ref)
    jobs=[(str(parent),str(render_base),str(output),str(bundle),parent_rows[r['id']],base_rows[r['id']],r) for r in rows]
    if workers==1:checks=[audit_one(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:checks=list(pool.map(audit_one,jobs))
    hashes=set()
    for result in checks:
        if result['status']=='PASS':
            if result['RGB_pixel_sha256'] in hashes:result.update(status='FAIL',error='Duplicate output RGB')
            hashes.add(result['RGB_pixel_sha256'])
    for path,ref in zip(bound,initial):require(pin(path)==ref,'Bound authority changed during audit')
    passed=[r for r in checks if r['status']=='PASS'];unsupported=sum(r['surface']['unsupported_factor_pixels'] for r in passed)
    return {'schema':'eafd.independent_appearance018_audit.v1','status':'PASS' if len(passed)==len(ids) else 'FAIL',
        'requested_samples':len(ids),'checked_samples':len(checks),'passed_samples':len(passed),'failed_samples':len(ids)-len(passed),
        'scope':'all100' if len(ids)==100 else 'bounded_selected_pilot','unique_repaired_RGB':len(hashes),
        'outer_D_rim_changed_pixels':sum(r['outer_D_rim_changed_pixels'] for r in passed),
        'unsupported_factor_pixels':unsupported,'all_requested_factor_baselines_supported':len(passed)==len(ids) and unsupported==0,
        'all_masks_ROI_scores_geometry_sources_unchanged':len(passed)==len(ids),
        'input_refs':initial,'auditor_ref':pin(__file__),'workers':workers,'rows':checks,
        'limits':['Comparison before.png is016; actual render_base.png and additive arithmetic input are015.',
            'Interior D and CFG brightness changes are authorized; neither an overall nonbrightening limit nor exact dark-core contrast is claimed.',
            'The zero-padded ROI EDT12px D rim is exact; fixed mask geometry inherits the accepted final D closure.',
            'Common gamut attenuation can reach RGB255 and change contrast. New endpoint counts and strong-negative-gradient diagnostics are reported, not semantic PASS criteria.',
            'Numerical/source PASS is separate from visual naturalness and physical/semantic damage correctness.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('input','render-base','output','bundle'):p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--workers',type=int,default=4,choices=range(1,17));args=p.parse_args()
    target=args.output/'independent_QA.json';require(not target.exists(),'Audit receipt must be new exclusive file')
    began=time.monotonic()
    try:report=audit_dataset(args.input,args.render_base,args.output,args.bundle,args.workers)
    except Exception as exc:report={'schema':'eafd.independent_appearance018_audit.v1','status':'FAIL',
        'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'auditor_ref':pin(__file__)}
    report['seconds']=time.monotonic()-began
    with target.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':report['status'],'report':str(target),'seconds':report['seconds']}))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())


