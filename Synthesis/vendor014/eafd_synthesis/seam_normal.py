"""Local seam-domain normal texture repair; immutable source RGB and labels."""
import hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
from gpu_sparse022 import cg_solver
from .gap_fill import _cut_new, _runs, _patch_policy, NearestSurfaceFillError

def boundary(values,roi):
    edge=np.zeros_like(roi)
    v=(values[1:]!=values[:-1])&roi[1:]&roi[:-1];edge[1:]|=v;edge[:-1]|=v
    v=(values[:,1:]!=values[:,:-1])&roi[:,1:]&roi[:,:-1];edge[:,1:]|=v;edge[:,:-1]|=v
    return edge

def _nearest_candidate_order(candidate_y, candidate_x, d2, limit=1024):
    """Exact distance/y/x prefix; retain every tie at the partition boundary."""
    if len(d2) <= limit:
        return np.lexsort((candidate_x, candidate_y, d2))[:limit]
    threshold = np.partition(d2, limit - 1)[limit - 1]
    selected = np.flatnonzero(d2 <= threshold)
    order = np.lexsort((candidate_x[selected], candidate_y[selected], d2[selected]))[:limit]
    return selected[order]

def _normal_quilt(rgb,masks,valid,roi,source_valid):
    original=rgb.copy();out=rgb.copy();final={k:masks[k].copy() for k in 'CFGD'}
    gap=roi&~valid;h,w=roi.shape;centers=None
    for edge in (33,17):
        candidate=ndi.minimum_filter(source_valid.astype(np.uint8),size=edge,mode='constant',cval=0)>0
        if candidate.any():centers=candidate;break
    if centers is None:raise NearestSurfaceFillError('no immutable fully valid33/17 source patch')
    half=edge//2;stride=half+1;overlap=edge-stride
    dist=ndi.distance_transform_edt(~centers)
    valid_dist=ndi.distance_transform_edt(~valid)
    covered=valid.copy();source_map=np.full((h,w),-1,np.int32);owner=np.full((h,w),-1,np.int32)
    options=[]
    for cy in range(0,h,stride):
        for cx in range(0,w,stride):
            y0,x0=cy-half,cx-half;y1,x1=cy+half+1,cx+half+1
            ya,xa,yb,xb=max(y0,0),max(x0,0),min(y1,h),min(x1,w)
            if gap[ya:yb,xa:xb].any():options.append((float(valid_dist[cy,cx]),cy,cx))
    options.sort();records=[]
    for _,cy,cx in options:
        y0,x0=cy-half,cx-half;y1,x1=cy+half+1,cx+half+1
        ya,xa,yb,xb=max(y0,0),max(x0,0),min(y1,h),min(x1,w)
        local_gap=gap[ya:yb,xa:xb];localcovered=covered[ya:yb,xa:xb]
        if not (local_gap&~localcovered).any():continue
        dmin=float(dist[cy,cx]);radius=dmin+16.;r=int(np.ceil(radius))
        ay,ax,by,bx=max(cy-r,0),max(cx-r,0),min(cy+r+1,h),min(cx+r+1,w)
        candidate_y,candidate_x=np.nonzero(centers[ay:by,ax:bx]);candidate_y+=ay;candidate_x+=ax
        d2=(candidate_y-cy)**2+(candidate_x-cx)**2
        keep=d2<=radius*radius+1e-9
        candidate_y,candidate_x,d2=candidate_y[keep],candidate_x[keep],d2[keep]
        # Partition only meaningfully larger pools; near 1024 candidates the
        # extra selection costs more than sorting the small original pool.
        order=(_nearest_candidate_order(candidate_y,candidate_x,d2) if len(d2)>=2048
               else np.lexsort((candidate_x,candidate_y,d2))[:1024])
        candidate_y,candidate_x,d2=candidate_y[order],candidate_x[order],d2[order]
        assert len(order)>0
        known_y,known_x=np.nonzero(localcovered&roi[ya:yb,xa:xb])
        samplecount=min(64,len(known_y));fullcost=None
        if samplecount:
            pick=np.linspace(0,len(known_y)-1,samplecount,dtype=int)
            ky,kx=known_y[pick],known_x[pick]
            dy,dx=ky+ya-cy,kx+xa-cx
            samples=original[candidate_y[:,None]+dy,candidate_x[:,None]+dx].astype(np.float32)
            observed=out[ky+ya,kx+xa].astype(np.float32)
            score=np.mean((samples-observed[None])**2,axis=(1,2))
            short=np.argsort(score,kind='stable')[:8]
            dy,dx=known_y+ya-cy,known_x+xa-cx
            samples=original[candidate_y[short,None]+dy,candidate_x[short,None]+dx].astype(np.float32)
            observed=out[known_y+ya,known_x+xa].astype(np.float32)
            fullcost=np.mean((samples-observed[None])**2,axis=(1,2))
            chosen=int(short[int(np.argmin(fullcost))])
        else:chosen=0
        scy,scx=int(candidate_y[chosen]),int(candidate_x[chosen])
        sy0,sx0=scy+ya-cy,scx+xa-cx
        donor=original[sy0:sy0+yb-ya,sx0:sx0+xb-xa]
        take,energy=_cut_new(out[ya:yb,xa:xb],donor,local_gap,localcovered)
        ty,tx=np.nonzero(take);ty+=ya;tx+=xa
        sy,sx=ty+scy-cy,tx+scx-cx
        assert valid[sy,sx].all()
        out[ty,tx]=original[sy,sx]
        for k in 'CFGD':final[k][ty,tx]=masks[k][sy,sx]
        source_map[ty,tx]=sy*w+sx;owner[ty,tx]=len(records);covered[ty,tx]=True
        records.append({'patch_id':len(records),'target_bbox_xyxy':[x0,y0,x1,y1],
                        'source_bbox_xyxy':[scx-half,scy-half,scx+half+1,scy+half+1],
                        'minimum_eligible_center_distance':dmin,'selected_center_distance':float(np.sqrt(d2[chosen])),
                        'candidate_count_local':int(keep.sum()),'candidate_count_evaluated':len(order),
                        'overlap_known_pixels':len(known_y),'selected_full_overlap_RGB_MSE':float(fullcost.min()) if fullcost is not None else None,
                        'graph_cut_energy_integer':energy,'initial_pixels_assigned':len(ty)})
    assert covered[roi].all() and (source_map[gap]>=0).all()
    assert np.array_equal(out[valid],original[valid])
    for k in 'CFGD':assert np.array_equal(final[k][valid],masks[k][valid])
    for record in records:
        # A patch can only own pixels within its clipped target square. Avoid
        # scanning the entire output for every small patch's final provenance.
        x0,y0,x1,y1=record['target_bbox_xyxy']
        xa,ya,xb,yb=max(x0,0),max(y0,0),min(x1,w),min(y1,h)
        mask=owner[ya:yb,xa:xb]==record['patch_id']
        record['final_surviving_pixels']=int(mask.sum())
        record['target_runs_y_x0_x1']=[[y+ya,x0+xa,x1+xa] for y,x0,x1 in _runs(mask)]
    target=np.flatnonzero(gap);src=source_map.ravel()[target]
    assert valid.ravel()[src].all()
    assert np.array_equal(out.reshape(-1,3)[target],original.reshape(-1,3)[src])
    for k in 'CFGD':assert np.array_equal(final[k].ravel()[target],masks[k].ravel()[src])
    policy = _patch_policy()
    return out,final,src,owner[gap],{'policy':policy,'patches':records,'patch_edge_pixels':edge,'patch_overlap_pixels':overlap,'patch_stride_pixels':stride,
                                  'eligible_source_patch_centers':int(centers.sum()),'gap_pixels':int(gap.sum()),
                                  'copied_factor_pixels':{k:int(final[k][gap].sum()) for k in 'CFGD'}}

def guided_poisson(rgb, repair, roi, source_pool, source_flat):
    """Seam-local Poisson solve with immutable clean-source texture gradients."""
    ys,xs=np.nonzero(repair);n=len(ys);h,w=roi.shape
    ids=np.full(roi.shape,-1,np.int32);ids[ys,xs]=np.arange(n)
    sy,sx=np.unravel_index(source_flat,roi.shape)
    source_values=rgb[sy,sx].astype(np.float64)
    rows=[];cols=[];data=[];degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64)
    guidance_hash=hashlib.sha256(); unavailable=0
    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
        ny,nx=ys+dy,xs+dx
        inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w)
        ii=np.flatnonzero(inside);ny,nx=ny[ii],nx[ii]
        inroi=roi[ny,nx];ii,ny,nx=ii[inroi],ny[inroi],nx[inroi]
        degree[ii]+=1;otherid=ids[ny,nx];unknown=otherid>=0
        rows.append(ii[unknown]);cols.append(otherid[unknown]);data.append(np.full(int(unknown.sum()),-1.))
        rhs[ii[~unknown]]+=rgb[ny[~unknown],nx[~unknown]]
        guide=np.zeros((len(ii),3),np.float64);count=np.zeros(len(ii),np.float64)
        # First estimate: derivative wholly inside the immutable source patch's
        # normal neighborhood in the same output direction as the target edge.
        ay,ax=sy[ii]+dy,sx[ii]+dx
        ok=(ay>=0)&(ay<h)&(ax>=0)&(ax<w)
        safe=np.flatnonzero(ok);ok[safe]&=source_pool[ay[safe],ax[safe]]
        guide[ok]+=source_values[ii[ok]]-rgb[ay[ok],ax[ok]];count[ok]+=1
        # At a copy-piece join, use the symmetric derivative from the other
        # source as well, not the two unrelated patches' absolute RGB jump.
        jj=np.flatnonzero(unknown);nid=otherid[jj]
        by,bx=sy[nid]-dy,sx[nid]-dx
        good=(by>=0)&(by<h)&(bx>=0)&(bx<w)
        safe=np.flatnonzero(good);good[safe]&=source_pool[by[safe],bx[safe]]
        use=jj[good];nid=nid[good]
        guide[use]+=rgb[by[good],bx[good]].astype(np.float64)-source_values[nid];count[use]+=1
        unavailable+=int((count==0).sum());guide/=np.maximum(count[:,None],1.)
        rhs[ii]+=guide;guidance_hash.update(guide.astype('<f8').tobytes())
    rows.append(np.arange(n));cols.append(np.arange(n));data.append(degree)
    matrix=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    solve=cg_solver(matrix)
    result=rgb.astype(np.float32).copy();stats=[]
    for ch in range(3):
        iterations=[0]
        def cb(x):iterations[0]+=1
        sol,info=solve(rhs[:,ch],x0=source_values[:,ch],rtol=1e-6,atol=1e-6,maxiter=800,callback=cb,_reset_callback=lambda:iterations.__setitem__(0,0))
        if info!=0:raise RuntimeError('guided Poisson convergence failure')
        result[ys,xs,ch]=sol
        stats.append({'channel':ch,'iterations':iterations[0],'relative_residual':float(np.linalg.norm(matrix@sol-rhs[:,ch])/max(np.linalg.norm(rhs[:,ch]),1.))})
    return result,{'method':'local_Poisson_with_same_normal_source_texture_derivatives_and_fixed_original_boundary',
                   'CG':stats,'source_gradient_sha256':guidance_hash.hexdigest(),
                   'unavailable_source_derivative_edges_zero_guidance':unavailable,
                   'outsideROI_neighbors_excluded':True}

def repair_sample(rgb,masks,valid,roi,patches):
    factor=np.logical_or.reduce([masks[k] for k in 'CFGD']);normal=roi&~factor
    owners=np.full(roi.shape,-1,np.int32)
    for p in patches:
        for y,x0,x1 in p['target_runs_y_x0_x1']:owners[y,x0:x1]=p['patch_id']
    interface=boundary(valid,roi)
    piece=boundary(owners,roi)&~ndi.binary_dilation(interface,iterations=1)
    original_gap=roi&~valid
    piece &= ndi.binary_dilation(original_gap,iterations=1)
    interfaceband=(ndi.distance_transform_edt(~interface)<=8)&roi if interface.any() else np.zeros_like(roi)
    pieceband=(ndi.distance_transform_edt(~piece)<=3)&roi if piece.any() else np.zeros_like(roi)
    requested=interfaceband|pieceband
    repair=requested&normal
    if not repair.any():
        return rgb.copy(),repair,{'repaired_pixels':0,'requested_pixels':int(requested.sum()),
            'repaired_normal_pixels':0,'changed_normal_pixels':0,
            'blocked_factor_core_pixels':int((requested&factor).sum()),
            '_source_flat_indices':np.empty(0,np.int32),'_alpha':np.empty(0,np.float32),
            '_proposal_normal_rgb':np.empty((0,3),np.float32)}
    normal_source = normal & ~ndi.binary_dilation(repair, iterations=2)
    repair_valid = roi & ~repair
    copied, copied_masks, source_flat, owners, detail = _normal_quilt(rgb, masks, repair_valid, roi, normal_source)
    assert normal_source.ravel()[source_flat].all()
    assert all(np.array_equal(copied_masks[k], masks[k]) for k in 'CFGD')
    distance=ndi.distance_transform_edt(repair)
    alpha=np.minimum(distance/2.,1.).astype(np.float32)
    proposal,poisson_stats=guided_poisson(rgb,repair,roi,normal_source,source_flat)
    out=rgb.copy()
    mixed=rgb.astype(np.float32)*(1-alpha[...,None])+proposal*alpha[...,None]
    out[repair]=np.rint(np.clip(mixed[repair],0,255)).astype(np.uint8)
    assert np.array_equal(out[factor],rgb[factor]) and np.array_equal(out[~repair],rgb[~repair])
    stats={'requested_pixels':int(requested.sum()),'repaired_normal_pixels':int(repair.sum()),
           'changed_normal_pixels':int(np.any(out!=rgb,axis=-1).sum()),'blocked_factor_core_pixels':int((requested&factor).sum()),
           'original_valid_normal_repaired_pixels':int((repair&valid).sum()),
           'new_gap_normal_repaired_pixels':int((repair&~valid).sum()),
           'interface_halfwidth_px':8,'copy_piece_halfwidth_px':3,'blend_taper_pixels':2,
           'core_RGB_and_labels_unchanged':True,'normal_only':True,
           'source_pool':'immutable_input_normal_bitset0_outside_repair_plus2px_ring',
           'normal_quilt':detail,'guided_poisson':poisson_stats,
           'RGB_policy':'same-input pure-normal quilt texture derivatives, local Poisson seam joining, then2pixel feather inside normal repair band only',
           'RGB_exact_copy_before_feather':True,'RGB_exact_copy_claim_after_feather':False,'scores_recomputed':False,
           '_source_flat_indices':source_flat,'_alpha':alpha[repair],'_proposal_normal_rgb':proposal[repair],
           'limits':['Factor-labelled seams are protected and may remain.',
                     'This repairs normal artificial joins, not all physical boundary structures.',
                     'Texture and feathering are confined to the recorded normal repair band.']}
    return out,repair,stats
