"""Mask-guided carrier illumination correction, retaining source texture coordinates.

Rendering weights are heuristics, never new semantic labels. The D outer rim
stays exact; its inward carrier transition can approach the background tone.
"""
import hashlib
import numpy as np
from scipy import ndimage as ndi

Y=np.array([.2126,.7152,.0722],np.float32)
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
 'texture_resampling_or_replacement':False,
 'masks_scores_ROI_geometry':'unchanged',
 'brightness_meaning':'surface baseline adaptation with source-coordinate texture retained; no absolute dark-core RGB invariance claim'
}
def luma(a):return np.sum(a*Y,axis=-1,dtype=np.float32)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def smooth(a):
 a=np.clip(a,0,1).astype(np.float32);return a*a*(3-2*a)
def low(a,w,sigma=24):
 den=ndi.gaussian_filter(w.astype(np.float32),sigma,mode='constant',truncate=4)
 out=np.zeros_like(a,dtype=np.float32)
 if a.ndim==3:
  for c in range(3):np.divide(ndi.gaussian_filter(a[...,c]*w,sigma,mode='constant',truncate=4),den,out=out[...,c],where=den>1e-6)
 else:np.divide(ndi.gaussian_filter(a*w,sigma,mode='constant',truncate=4),den,out=out,where=den>1e-6)
 return out,den
def harmonize(rgb,masks,roi,bg,bgv):
 assert rgb.dtype==np.uint8 and bg.dtype==np.uint8 and rgb.shape==bg.shape
 assert roi.dtype==bool and bgv.dtype==bool and rgb.shape[:2]==roi.shape==bgv.shape
 assert not (bgv&~roi).any() and roi.any()
 assert all(masks[f].dtype==bool and masks[f].shape==roi.shape and not (masks[f]&~roi).any() for f in 'CFGD')
 src=rgb.astype(np.float32);sy=luma(src)
 union=np.logical_or.reduce([masks[f] for f in "CFGD"])
 clean=roi&(ndi.distance_transform_edt(~union)>48)
 normal_low,normal_den=low(src,clean.astype(np.float32),32)
 trusted=clean&(normal_den>1e-3)
 if trusted.any():
  nn=ndi.distance_transform_edt(~trusted,return_distances=False,return_indices=True)
  bglow,bgden=low(normal_low[nn[0],nn[1]],roi.astype(np.float32),32)
 else:
  bglow,bgden=low(bg.astype(np.float32),bgv.astype(np.float32),32)
 cfg=(masks['C']|masks['F']|masks['G'])&~masks['D'];D=masks['D']
 cfg_low,cfgden=low(src,cfg.astype(np.float32))
 d_low,dden=low(src,roi.astype(np.float32),16)
 norm_low,normden=low(src,roi.astype(np.float32))
 dist=ndi.distance_transform_edt(~cfg) if cfg.any() else np.full(roi.shape,np.inf)
 collar=roi&~D&~cfg&(dist<48)
 support_cfg=cfg&(cfgden>1e-6)&(bgden>1e-6)
 offset=np.zeros_like(src)
 delta=bglow-cfg_low
 dy=luma(delta)
 fg=masks["F"]|masks["G"]
 dy=np.where((dy>0)&fg,dy*.85,dy)
 # Move only the surface baseline. Source texture positions are retained.
 chroma=delta-luma(delta)[...,None]
 offset[support_cfg]=(chroma+dy[...,None])[support_cfg]
 a=(1-smooth(dist/48)).astype(np.float32)
 col=collar&(normden>1e-6)&(bgden>1e-6)
 offset[col]=((bglow-norm_low)*a[...,None])[col]
 # Interior non-D seed excludes exterior black. This distance therefore
 # follows the inward material interface, not the circle's outside edge.
 interior_labels,_=ndi.label(roi&~D,np.ones((3,3),np.uint8))
 counts=np.bincount(interior_labels.ravel());counts[0]=0
 assert counts.max()>0,'A normal interior is required for the D transition'
 inner_seed=interior_labels==counts.argmax()
 inner=ndi.distance_transform_edt(~inner_seed).astype(np.float32)
 outer=ndi.distance_transform_edt(np.pad(roi,1,constant_values=False))[1:-1,1:-1].astype(np.float32)
 t=inner/np.maximum(inner+outer,1)
 transition=1-smooth(t/.85)
 # The outer twelve pixels stay exact. Detached D components stay exact too.
 rim=D&(outer<=12)
 dlabels,_=ndi.label(D,np.ones((3,3),np.uint8))
 attached_labels=np.unique(dlabels[D&(outer<=1.01)])
 attached_labels=attached_labels[attached_labels>0]
 attached=np.isin(dlabels,attached_labels)&D
 transition[~attached]=0
 transition[rim]=0
 support_d=attached&(dden>1e-6)&(bgden>1e-6)&~rim
 d_delta=(luma(bglow)-luma(d_low))*transition
 offset[support_d]=d_delta[support_d,None]
 support=support_cfg|support_d|col
 offset[~support]=0
 ddist=ndi.distance_transform_edt(~attached)
 extension=roi&~(cfg|D)&(ddist<96)&(ddist<=dist) if attached.any() else np.zeros_like(roi)
 decay=1-smooth(ddist/96)
 normal_D_delta=luma(bglow)-luma(norm_low)
 offset[extension]=(normal_D_delta*decay)[extension,None]
 support=support|extension
 offset,_=low(offset,roi.astype(np.float32),6)
 offset[~support]=0
 offset[rim]=0
 offset[D]=luma(offset[D])[:,None]
 # Common gain prevents channel clipping without changing chromatic direction.
 gain=np.ones(roi.shape,np.float32)
 for c in range(3):
  v=offset[...,c];bound=np.ones(roi.shape,np.float32)
  np.divide(255-src[...,c],v,out=bound,where=v>0)
  np.divide(-src[...,c],v,out=bound,where=v<0)
  gain=np.minimum(gain,bound)
 gain=np.clip(gain,0,1)
 out=np.rint(np.clip(src+offset*gain[...,None],0,255)).astype(np.uint8)
 assert np.array_equal(out[~support],rgb[~support]) and np.array_equal(out[rim],rgb[rim])
 proof={'support':support,'clean_anchor':trusted,'D_attached':attached,'D_outer_rim':rim,'D_transition_weight':transition.astype(np.float32),
        'offset':offset,'gamut_gain':gain,
        'output_delta':out.astype(np.int16)-rgb.astype(np.int16)}
 changed=np.any(out!=rgb,axis=2);luma_delta=luma(out.astype(np.float32)-src)
 stats={'schema':'eafd.surface_carrier018.v1','policy':POLICY,
        'changed_pixels':int(changed.sum()),'D_changed_pixels':int((changed&D).sum()),'D_rim_pixels':int(rim.sum()),'D_rim_changed_pixels':int((changed&rim).sum()),
        'unsupported_factor_pixels':int(((cfg|D)&~((cfg&(cfgden>1e-6))|(D&(dden>1e-6)))|(cfg|D)&(bgden<=1e-6)).sum()),
        'clean_anchor_pixels':int(trusted.sum()),'raw_background_fallback_used':not trusted.any(),
        'D_detached_pixels':int((D&~attached).sum()),'D_detached_changed_pixels':int((changed&D&~attached).sum()),
        'gamut_attenuated_pixels':int((support&(gain<1)).sum()),'new_channel255_pixels':int(((out==255)&(rgb<255)).any(-1).sum()),
        'D_inner_to_outer_bins':[{'t_range':[i/5,(i+1)/5],'pixels':int((D&(t>=i/5)&(t<(i+1)/5)).sum()),'mean_luma_change':float(luma_delta[D&(t>=i/5)&(t<(i+1)/5)].mean()) if (D&(t>=i/5)&(t<(i+1)/5)).any() else None} for i in range(5)],
        'RGB_before_sha256':sha(rgb),'RGB_after_sha256':sha(out),'ROI_sha256':sha(roi),'masks_sha256':{f:sha(masks[f]) for f in 'CFGD'},
        'factor_luma_delta':{f:{'mean':float(luma_delta[masks[f]].mean()) if masks[f].any() else None,'positive_pixels':int((luma_delta[masks[f]]>0).sum())} for f in 'CFGD'},
        'semantic_damage_core_certified':False,'limitations':['Low-frequency surface separation is a rendering heuristic, not a revised damage annotation.','D brightness trend describes a smooth correction envelope; natural texture is not forced into monotonic pixel brightness.','Mask/score identity does not prove all weak damage details remain perceptually unchanged.']}
 return out,proof,stats
