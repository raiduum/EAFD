"""Narrow post-D gradient bridge inside a12px NORMAL band around refreshed D."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

POLICY={
 'version':'post_D_normal_band_bridge.v2',
 'target':'all_NORMAL_within_width_of_authorized_refreshed_pure_D',
 'width_pixels':12.,
 'D_seed':'authorized_refresh_mask_and_D_and_not_C_F_G',
 'operator_neighbors':'ROI_NORMAL_or_pure_D_only_C_F_G_excluded',
 'normal_guidance':'current_input_normal_RGB_i_minus_current_input_normal_RGB_j',
 'D_boundary_guidance':'opposite_adjacent_normal_RGB_minus_current_normal_RGB_else_zero',
 'fixed_boundary':'current_final_D_RGB_and_outside_target_normal_RGB',
 'outside_ROI':'no_flux_excluded_edges',
 'screen':'0_if_target4CC_has_fixed_eligible_neighbor_else0.001_to_input_RGB',
 'solver':'float64_CG_rtol1e-6_atol1e-6_maxiter1500_x0_input_RGB',
 'final_RGB':'uint8(clip(rint(float32_proposal),0,255))',
 'all_factor_RGB':'byte_immutable','original_valid_RGB':'may_change_only_inside_authorized12px_NORMAL_band',
}

def _require(ok,message):
 if not ok:raise ValueError(message)
def _hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def repair_D_normal_bridge(rgb,masks,roi,valid,synthetic_D_mask,width=12.):
 _require(rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3,'RGB must be uint8 HxWx3')
 shape=rgb.shape[:2];h,w=shape
 _require(all(a.dtype==bool and a.shape==shape for a in [roi,valid,synthetic_D_mask]),'ROI/valid/refresh mask must be bool HxW')
 _require(all(f in masks and masks[f].dtype==bool and masks[f].shape==shape for f in 'CFGD'),'CFGD must be bool HxW')
 _require(float(width)==12.,'Approved post-D bridge width is12px')
 union=np.logical_or.reduce([masks[f] for f in 'CFGD']);cfg=masks['C']|masks['F']|masks['G'];normal=roi&~union;pureD=roi&masks['D']&~cfg
 _require(not (valid&~roi).any() and not (union&~roi).any(),'Valid/factors outside ROI')
 seed=synthetic_D_mask&pureD
 distance=ndi.distance_transform_edt(~seed) if seed.any() else np.full(shape,np.inf)
 target=normal&(distance<=width)
 out=rgb.copy();ys,xs=np.nonzero(target);n=len(ys);values=rgb[target].astype(np.float64)
 proposal=np.empty((n,3),np.float32);screen=np.empty(n,np.float32);channels=[];d_edges=0;zero_D_guidance=0;normal_edges=0;gh=hashlib.sha256();unanchored=0
 if n:
  ids=np.full(shape,-1,np.int32);ids[target]=np.arange(n);rows=[];cols=[];data=[];degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64);has_fixed=np.zeros(n,bool)
  eligible_domain=normal|pureD
  for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
   ny,nx=ys+dy,xs+dx;inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w);ii=np.flatnonzero(inside);ny,nx=ny[ii],nx[ii];eligible=eligible_domain[ny,nx];ii,ny,nx=ii[eligible],ny[eligible],nx[eligible]
   degree[ii]+=1;neighbor=ids[ny,nx];unknown=neighbor>=0;has_fixed[ii[~unknown]]=1
   rows.append(ii[unknown]);cols.append(neighbor[unknown]);data.append(np.full(int(unknown.sum()),-1.));rhs[ii[~unknown]]+=rgb[ny[~unknown],nx[~unknown]]
   isD=pureD[ny,nx];guide=np.zeros((len(ii),3),np.float64);normaledge=~isD
   guide[normaledge]=values[ii[normaledge]]-rgb[ny[normaledge],nx[normaledge]].astype(np.float64);normal_edges+=int(normaledge.sum())
   didx=np.flatnonzero(isD);d_edges+=len(didx)
   by,bx=ys[ii[didx]]-dy,xs[ii[didx]]-dx;ok=(by>=0)&(by<h)&(bx>=0)&(bx<w);safe=np.flatnonzero(ok);ok[safe]&=normal[by[safe],bx[safe]]
   use=didx[ok];guide[use]=rgb[by[ok],bx[ok]].astype(np.float64)-values[ii[use]];zero_D_guidance+=int((~ok).sum())
   rhs[ii]+=guide;gh.update(guide.astype('<f8').tobytes())
  comps,total=ndi.label(target,ndi.generate_binary_structure(2,1));labels=comps[target];anchored=np.zeros(total+1,bool);anchored[labels[has_fixed]]=1;unanchored=int((~anchored[1:]).sum())
  screen=np.where(anchored[labels],0.,.001).astype(np.float32);rhs+=screen.astype(np.float64)[:,None]*values
  rows.append(np.arange(n));cols.append(np.arange(n));data.append(degree+screen.astype(np.float64));A=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
  for channel in range(3):
   iteration=[0]
   def callback(_):iteration[0]+=1
   sol,info=cg(A,rhs[:,channel],x0=values[:,channel],rtol=1e-6,atol=1e-6,maxiter=1500,callback=callback)
   _require(info==0 and np.isfinite(sol).all(),'Post-D normal bridge CG did not converge')
   proposal[:,channel]=sol.astype(np.float32);channels.append({'channel':channel,'iterations':iteration[0],'relative_residual_float64':float(np.linalg.norm(A@sol-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.)),'relative_residual_saved_float32':float(np.linalg.norm(A@proposal[:,channel].astype(np.float64)-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.))})
  out[target]=np.clip(np.rint(proposal),0,255).astype(np.uint8)
 _require(np.array_equal(out[~target],rgb[~target]),'Post-D bridge changed protected RGB')
 proof={'repair_mask':target,'D_seed_mask':seed,'proposal_rgb':proposal,'solver_screen_weights':screen,'applied_delta_rgb':out[target].astype(np.int16)-rgb[target].astype(np.int16)}
 stats={'schema':'eafd.post_D_normal_band_bridge.v2','status':'PASS_NORMAL_ONLY_POST_D_BRIDGE' if n else 'NO_ELIGIBLE_NORMAL_D_GAP','policy':dict(POLICY),'repair_pixels':n,'target_original_gap_pixels':int((target&~valid).sum()),'target_original_valid_pixels':int((target&valid).sum()),'D_seed_pixels':int(seed.sum()),'changed_pixels':int(np.any(out!=rgb,axis=2).sum()),'gamut_clipped_pixels':int(np.any((proposal<0)|(proposal>255),axis=1).sum()),'D_boundary_edges':d_edges,'normal_gradient_edges':normal_edges,'D_boundary_zero_guidance_edges':zero_D_guidance,'solver':{'channels':channels,'unanchored_components':unanchored,'guidance_sha256':gh.hexdigest()},'input_RGB_sha256':_hash(rgb),'output_RGB_sha256':_hash(out),'pre_fill_valid_sha256':_hash(valid),'factor_RGB_before_sha256':_hash(rgb[union]),'factor_RGB_after_sha256':_hash(out[union]),'mask_sha256':{f:_hash(masks[f]) for f in 'CFGD'},'factor_RGB_unchanged':True,'valid_normal_RGB_may_change_within_band':True,'all_masks_unchanged':True,'scores_recomputed':False,'proof_order':'rowmajor_flatnonzero_repair_mask','limitations':['All NORMAL pixels within12px of refreshed pureD may change, including previously valid normal context.','Final D tone supplies fixed boundary only; D RGB and labels are immutable.','Narrow normal tone bridging can retain true texture differences and does not certify visual naturalness.']}
 return out,proof,stats
