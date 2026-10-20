"""Replace repeated NORMAL gap texture using immutable nearby clean large patches.

Only the original completion gap's currently unlabelled pixels may change.
The source frame is input014 output pixels, not native-original RGB.
"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from scipy.sparse.linalg import cg
from gpu_sparse022 import cg_solver

POLICY = {
 'version':'normal_gap_large_local_quilt.v1',
 'target':'ROI_and_not_prefill_valid_and_not_final_C_F_G_D',
 'source':'immutable_input014_valid_normal_pixels',
 'source_valid_interior_clearance_px':24.,
 'source_factor_clearance_px':64.,
 'candidate_edges':[129,97,65,33],
 'edge_selection':'largest_edge_with_any_fully_eligible_source_square',
 'target_order':'remaining_gap_minimum_distance_to_original_valid_then_row_major',
 'target_grid':False,
 'source_locality':'eligible_center_distance_at_most_nearest_plus32px',
 'locality_allowance_px':32.,
 'candidate_limit':512,
 'candidate_order':'squared_distance_then_y_then_x',
 'overlap_sample_limit':128,
 'full_overlap_finalists':8,
 'source_reuse_penalty_RGB_MSE_per_mean_use':1024.,
 'source_reuse':'cumulative_prior_patch_source_square_use_count_average',
 'selection':'minimum_overlap_RGB_MSE_plus_reuse_penalty',
 'seam':'4neighbor_integer_capacity_graph_cut_gap_only',
 'unknown_RGB_cost':0,
 'RGB_blend':'normal_gap_source_gradient_Poisson_joining','resize':False,'recursive_source_copy':False,
 'gradient':'symmetric_available_source_neighbor_derivatives_average_only_in_clean_source_pool',
 'solver_domain':'original_normal_gap_4connected_components_with_normal_ROI_neighbors_only',
 'solver_boundary':'immutable_current014_normal_pixels_outside_gap',
 'solver_screen':'0_if_component_has_fixed_normal_neighbor_else0.001_to_exact_copied_source_RGB',
 'solver':'float64_CG_rtol1e-6_atol1e-6_maxiter3000_initial_exact_source_RGB',
 'output_rule':'uint8(clip(rint(float32_CG_proposal),0,255))',
 'source_coordinate_frame':'immutable_input014_output_pixels',
 'proof_target_order':'row_major_flatnonzero_repair_mask',
}

def _require(ok,message):
 if not ok: raise ValueError(message)

def _hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def _runs(mask):
 out=[]
 for y in np.flatnonzero(mask.any(1)):
  xs=np.flatnonzero(mask[y]); br=np.flatnonzero(np.diff(xs)>1)
  for a,b in zip(np.r_[0,br+1],np.r_[br,len(xs)-1]):out.append([int(y),int(xs[a]),int(xs[b]+1)])
 return out

def _cut(old,donor,target,covered,known):
 h,w=target.shape;n=h*w;node=np.arange(n).reshape(h,w);s=n;t=n+1
 e=np.sqrt(np.mean((old.astype(np.float32)-donor.astype(np.float32))**2,axis=2));e[~known]=0
 ah=node[:,:-1].ravel();bh=node[:,1:].ravel();av=node[:-1,:].ravel();bv=node[1:,:].ravel()
 a=np.r_[ah,av];b=np.r_[bh,bv];weights=np.r_[np.rint(e[:,:-1]+e[:,1:]+1).ravel(),np.rint(e[:-1,:]+e[1:,:]+1).ravel()].astype(np.int64)
 border=np.zeros((h,w),bool);border[[0,-1],:]=1;border[:,[0,-1]]=1
 forceold=~target|(border&covered);forcenew=target&~covered
 hard=int(weights.sum()*2+1);oldnodes=node[forceold];newnodes=node[forcenew]
 rows=np.r_[a,b,np.full(oldnodes.size,s),newnodes];cols=np.r_[b,a,oldnodes,np.full(newnodes.size,t)]
 caps=np.r_[weights,weights,np.full(oldnodes.size,hard),np.full(newnodes.size,hard)]
 graph=coo_matrix((caps,(rows,cols)),shape=(n+2,n+2),dtype=np.int64).tocsr();flow=maximum_flow(graph,s,t,method='dinic')
 residual=graph-flow.flow;residual.data=(residual.data>0).astype(np.int8);residual.eliminate_zeros()
 reachable=breadth_first_order(residual,s,directed=True,return_predecessors=False);oldside=np.zeros(n+2,bool);oldside[reachable]=1
 take=~oldside[:n].reshape(h,w)&target
 _require(take[forcenew].all() and not take[~target].any(),'Graph cut violated target constraints')
 return take,int(flow.flow_value)

def _square_means(array,ys,xs,half):
 _require(array.ndim==2 and ys.ndim==xs.ndim==1 and ys.shape==xs.shape,'Square-mean coordinates must be matching 1D arrays')
 _require(np.issubdtype(ys.dtype,np.integer) and np.issubdtype(xs.dtype,np.integer),'Square-mean coordinates must be integers')
 _require(isinstance(half,(int,np.integer)) and half>=0,'Square-mean half edge must be a nonnegative integer')
 if not len(ys):return np.empty(0,np.float64)
 y0,x0,y1,x1=ys-half,xs-half,ys+half+1,xs+half+1
 _require((y0>=0).all() and (x0>=0).all() and (y1<=array.shape[0]).all() and (x1<=array.shape[1]).all(),'Square-mean source square outside usage raster')
 # usage changes after every patch, so its old integral image cannot be reused.
 # Integer sums below2**53 are exact in float64: removing the common prefix
 # outside all queried squares leaves exactly the same numerator and result.
 # Keep the original summation frame for float/large-integer callers where a
 # cropped prefix could change floating-point cancellation or rounding.
 integer_exact=False
 if np.issubdtype(array.dtype,np.integer):
  limits=np.iinfo(array.dtype)
  integer_exact=max(abs(int(limits.min)),abs(int(limits.max)))*array.size<=2**53
 if integer_exact:
  top,left,bottom,right=int(y0.min()),int(x0.min()),int(y1.max()),int(x1.max())
  array=array[top:bottom,left:right]
  y0,y1,x0,x1=y0-top,y1-top,x0-left,x1-left
 sat=np.pad(array,((1,0),(1,0))).cumsum(0,dtype=np.float64).cumsum(1,dtype=np.float64)
 return (sat[y1,x1]-sat[y0,x1]-sat[y1,x0]+sat[y0,x0])/float((2*half+1)**2)

def _gradient_join(rgb,target,normal_roi,source_pool,source_flat):
 ys,xs=np.nonzero(target);n=len(ys);h,w=target.shape
 if not n:return np.empty((0,3),np.float32),np.empty(0,np.float32),{'channels':[],'unavailable_source_derivative_edges':0,'unanchored_components':0}
 ids=np.full(target.shape,-1,np.int32);ids[target]=np.arange(n);sy,sx=np.unravel_index(source_flat,target.shape)
 source_values=rgb[sy,sx].astype(np.float64);degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64);rows=[];cols=[];data=[];fixed=np.zeros(n,bool)
 unavailable=0;gh=hashlib.sha256()
 for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
  ny,nx=ys+dy,xs+dx;inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w);ii=np.flatnonzero(inside);ny,nx=ny[ii],nx[ii]
  eligible=normal_roi[ny,nx];ii,ny,nx=ii[eligible],ny[eligible],nx[eligible]
  degree[ii]+=1;neighbor=ids[ny,nx];unknown=neighbor>=0;fixed[ii[~unknown]]=1
  rows.append(ii[unknown]);cols.append(neighbor[unknown]);data.append(np.full(int(unknown.sum()),-1.));rhs[ii[~unknown]]+=rgb[ny[~unknown],nx[~unknown]]
  guide=np.zeros((len(ii),3),np.float64);counts=np.zeros(len(ii),np.float64)
  ay,ax=sy[ii]+dy,sx[ii]+dx;ok=(ay>=0)&(ay<h)&(ax>=0)&(ax<w);safe=np.flatnonzero(ok);ok[safe]&=source_pool[ay[safe],ax[safe]]
  guide[ok]+=source_values[ii[ok]]-rgb[ay[ok],ax[ok]];counts[ok]+=1
  jj=np.flatnonzero(unknown);nid=neighbor[jj];by,bx=sy[nid]-dy,sx[nid]-dx;ok=(by>=0)&(by<h)&(bx>=0)&(bx<w);safe=np.flatnonzero(ok);ok[safe]&=source_pool[by[safe],bx[safe]]
  use=jj[ok];guide[use]+=rgb[by[ok],bx[ok]].astype(np.float64)-source_values[nid[ok]];counts[use]+=1
  unavailable+=int((counts==0).sum());guide/=np.maximum(counts[:,None],1.);rhs[ii]+=guide;gh.update(guide.astype('<f8').tobytes())
 components,total=ndi.label(target,ndi.generate_binary_structure(2,1));labels=components[target];anchored=np.zeros(total+1,bool);anchored[labels[fixed]]=1
 screen=np.where(anchored[labels],0.,.001).astype(np.float32)
 rhs+=screen.astype(np.float64)[:,None]*source_values;rows.append(np.arange(n));cols.append(np.arange(n));data.append(degree+screen.astype(np.float64))
 matrix=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr();proposal=np.empty((n,3),np.float32);channels=[]
 solve=cg_solver(matrix)
 for channel in range(3):
  iteration=[0]
  def callback(_):iteration[0]+=1
  value,info=solve(rhs[:,channel],x0=source_values[:,channel],rtol=1e-6,atol=1e-6,maxiter=3000,callback=callback,_reset_callback=lambda:iteration.__setitem__(0,0))
  _require(info==0 and np.isfinite(value).all(),'Normal texture gradient solve did not converge')
  proposal[:,channel]=value.astype(np.float32)
  channels.append({'channel':channel,'iterations':iteration[0],'relative_residual_float64':float(np.linalg.norm(matrix@value-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.)),'relative_residual_saved_float32':float(np.linalg.norm(matrix@proposal[:,channel].astype(np.float64)-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.))})
 return proposal,screen,{'channels':channels,'unavailable_source_derivative_edges':unavailable,'source_gradient_sha256':gh.hexdigest(),'unanchored_components':int((~anchored[1:]).sum()),'target_components_4connected':total}


def repair_normal_texture(rgb,masks,roi,valid,patches=None):
 """Quilt normal texture, then join its clean-source gradients inside only the gap.

 `patches` is accepted for pipeline compatibility but not used as image evidence;
 actual prefill validity is authoritative. No source contains labelled damage.
 """
 _require(isinstance(rgb,np.ndarray) and rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3,'RGB must be uint8 HxWx3')
 shape=rgb.shape[:2];h,w=shape
 _require(roi.dtype==bool and valid.dtype==bool and roi.shape==shape and valid.shape==shape,'ROI/valid must be bool HxW')
 _require(not (valid&~roi).any(),'Valid extends beyond ROI')
 _require(all(f in masks and masks[f].dtype==bool and masks[f].shape==shape for f in 'CFGD'),'CFGD must be bool HxW')
 union=np.logical_or.reduce([masks[f] for f in 'CFGD']);_require(not (union&~roi).any(),'Masks outside ROI')
 target=roi&~valid&~union;out=rgb.copy();count=int(target.sum())
 factor_distance=ndi.distance_transform_edt(~union) if union.any() else np.full(shape,np.inf)
 valid_distance=ndi.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
 sourcepool=roi&valid&(factor_distance>=64.)&(valid_distance>=24.)
 source_map=np.full(shape,-1,np.int32);owners=np.full(shape,-1,np.int32);records=[];edge=0;center_count=0
 if count:
  centers=None
  for edge in POLICY['candidate_edges']:
   possible=ndi.minimum_filter(sourcepool.astype(np.uint8),size=edge,mode='constant',cval=0)>0
   if possible.any():centers=possible;break
  _require(centers is not None,'No fully clean normal source square of129/97/65/33 pixels')
  center_count=int(centers.sum());half=edge//2
  centerdistance=ndi.distance_transform_edt(~centers)
  depth=ndi.distance_transform_edt(~valid)
  targetflat=np.flatnonzero(target);ordered=targetflat[np.lexsort((targetflat,depth.ravel()[targetflat]))]
  covered=~target;usage=np.zeros(shape,np.uint16);cursor=0
  while cursor<len(ordered):
   while cursor<len(ordered) and covered.ravel()[ordered[cursor]]:cursor+=1
   if cursor==len(ordered):break
   cy,cx=np.unravel_index(ordered[cursor],shape)
   y0,x0=cy-half,cx-half;y1,x1=cy+half+1,cx+half+1
   ya,xa,yb,xb=max(y0,0),max(x0,0),min(y1,h),min(x1,w)
   radius=float(centerdistance[cy,cx])+32.;r=int(np.ceil(radius))
   ay,ax,by,bx=max(cy-r,0),max(cx-r,0),min(cy+r+1,h),min(cx+r+1,w)
   sy,sx=np.nonzero(centers[ay:by,ax:bx]);sy+=ay;sx+=ax;d2=(sy-cy)**2+(sx-cx)**2
   keep=d2<=radius*radius+1e-9;sy,sx,d2=sy[keep],sx[keep],d2[keep]
   ix=np.lexsort((sx,sy,d2))[:POLICY['candidate_limit']];sy,sx,d2=sy[ix],sx[ix],d2[ix]
   _require(len(ix)>0,'No local eligible source')
   localtarget=target[ya:yb,xa:xb];localcovered=covered[ya:yb,xa:xb]
   known=localcovered&roi[ya:yb,xa:xb]&~union[ya:yb,xa:xb]
   ky,kx=np.nonzero(known);reuse=_square_means(usage,sy,sx,half);penalty=1024.*reuse
   if len(ky):
    sample=np.linspace(0,len(ky)-1,min(128,len(ky)),dtype=np.int64);dy,dx=ky[sample]+ya-cy,kx[sample]+xa-cx
    observed=out[ky[sample]+ya,kx[sample]+xa].astype(np.float32)
    trial=rgb[sy[:,None]+dy,sx[:,None]+dx].astype(np.float32)
    score=np.mean((trial-observed[None])**2,axis=(1,2))+penalty
    shortlist=np.argsort(score,kind='stable')[:8];dy,dx=ky+ya-cy,kx+xa-cx
    trial=rgb[sy[shortlist,None]+dy,sx[shortlist,None]+dx].astype(np.float32)
    observed=out[ky+ya,kx+xa].astype(np.float32)
    mse=np.mean((trial-observed[None])**2,axis=(1,2));chosen=int(shortlist[np.argmin(mse+penalty[shortlist])]);best_mse=float(mse[np.argmin(mse+penalty[shortlist])])
   else:chosen=int(np.argmin(penalty));best_mse=0.
   scy,scx=int(sy[chosen]),int(sx[chosen]);donor=rgb[scy+ya-cy:scy+yb-cy,scx+xa-cx:scx+xb-cx]
   take,energy=_cut(out[ya:yb,xa:xb],donor,localtarget,localcovered,known)
   ty,tx=np.nonzero(take);ty+=ya;tx+=xa;sourcey,sourcex=ty+scy-cy,tx+scx-cx
   _require(sourcepool[sourcey,sourcex].all(),'Source escaped clean pool')
   out[ty,tx]=rgb[sourcey,sourcex];source_map[ty,tx]=sourcey*w+sourcex;owners[ty,tx]=len(records);covered[ty,tx]=1
   usage[scy-half:scy+half+1,scx-half:scx+half+1]+=1
   records.append({'patch_id':len(records),'edge':edge,'target_bbox_xyxy':[int(x0),int(y0),int(x1),int(y1)],'source_bbox_xyxy':[scx-half,scy-half,scx+half+1,scy+half+1],'nearest_eligible_center_distance':float(centerdistance[cy,cx]),'chosen_center_distance':float(np.sqrt(d2[chosen])),'local_candidates':int(keep.sum()),'evaluated_candidates':len(ix),'known_overlap_pixels':len(ky),'selected_overlap_MSE':best_mse,'source_mean_prior_uses':float(reuse[chosen]),'graph_cut_energy':energy,'initial_assigned_pixels':len(ty)})
  _require(covered[target].all(),'Normal texture left unassigned gap')
 for rec in records:
  active=owners==rec['patch_id'];rec['final_surviving_pixels']=int(active.sum());rec['target_runs_y_x0_x1']=_runs(active)
 src=source_map[target]
 _require(np.array_equal(out[~target],rgb[~target]),'Normal texture changed protected RGB')
 _require(np.array_equal(out[target],rgb.reshape(-1,3)[src]),'Normal texture exact copy failed')
 proposal,screen,solver=_gradient_join(rgb,target,roi&~union,sourcepool,src)
 out[target]=np.clip(np.rint(proposal),0,255).astype(np.uint8)
 _require(np.array_equal(out[~target],rgb[~target]),'Gradient join changed protected RGB')
 proof={'repair_mask':target.copy(),'source_pool':sourcepool,'source_flat_indices':src,'patch_ids':owners[target],'proposal_rgb':proposal,'solver_screen_weights':screen,'applied_delta_rgb':out[target].astype(np.int16)-rgb[target].astype(np.int16)}
 stats={'schema':'eafd.normal_gap_texture_repair.v1','status':'PASS_NORMAL_GAP_TEXTURE_GRADIENT_JOIN' if count else 'NO_NORMAL_GAP','policy':dict(POLICY),'solver':solver,'proposal_gamut_clipped_pixels':int(np.any((proposal<0)|(proposal>255),axis=1).sum()),'patch_edge':edge,'source_centers':center_count,'patches':records,'patch_count':len(records),'repair_pixels':count,'source_pool_pixels':int(sourcepool.sum()),'unique_source_pixels':int(np.unique(src).size),'changed_pixels':int(np.any(out!=rgb,axis=2).sum()),'immutable_input_RGB_sha256':_hash(rgb),'output_RGB_sha256':_hash(out),'pre_fill_valid_sha256':_hash(valid),'source_pool_sha256':_hash(sourcepool),'factor_RGB_before_sha256':_hash(rgb[union]),'factor_RGB_after_sha256':_hash(out[union]),'mask_sha256':{f:_hash(masks[f]) for f in 'CFGD'},'all_masks_unchanged':True,'all_factor_RGB_preserved':True,'outside_original_gap_unchanged':True,'limits':['Source frame is immutable input014 composed output, not raw native RGB.','Conservative valid-interior24/factor-clearance64 excludes nearby donor context; no independent physical normality claim.','Source shortlist/reuse penalty/cuts are heuristic, not global optimum or naturalness certification.','Local copying can retain some source repetition.','Final normal RGB is gradient-joined from exact source-copy geometry; exact source RGB equality is not claimed after the solve.']}
 return out,proof,stats
