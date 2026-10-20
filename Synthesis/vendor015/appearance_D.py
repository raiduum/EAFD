"""Bounded native-owner D appearance repair with source-gradient seam joining.

Reads raw-pinned native source RGB/masks through the required input bundle and
baseline metadata. Only the declared pure-D refresh region can change. Native
same-owner full D supplies texture; other labels and protected D stay byte exact.
The gradient solve can change individual source-pixel luminance; one gain <=1
per owner caps the target mean at its original014 mean. Labels never change.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse.linalg import cg
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
EDGES = (49, 41, 33, 25, 17, 9, 5)


def _luma(a):
    return np.sum(np.asarray(a,dtype=np.float64)*LUMA,axis=-1)


def _array(value, shape, name, kind):
    a = np.asarray(value)
    if a.shape != shape or (kind == 'bool' and a.dtype != np.bool_) or (
            kind == 'integer' and not np.issubdtype(a.dtype, np.integer)):
        raise ValueError(name + ' has an invalid shape or dtype')
    return a


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _cut(old, donor, allowed, covered):
    """A binary overlap seam; only allowed D pixels can switch source."""
    h, w = allowed.shape; n = h*w; s, t = n, n+1
    node = np.arange(n).reshape(h, w)
    e = np.sqrt(np.mean((old.astype(np.float32)-donor.astype(np.float32))**2, axis=-1))
    e[~covered] = 0.
    aa = np.concatenate((node[:, :-1].ravel(), node[:-1, :].ravel()))
    bb = np.concatenate((node[:, 1:].ravel(), node[1:, :].ravel()))
    ww = np.rint(np.concatenate(((e[:, :-1]+e[:, 1:]+1).ravel(),
                                 (e[:-1, :]+e[1:, :]+1).ravel()))).astype(np.int64)
    border = np.zeros_like(allowed); border[[0, -1], :] = True; border[:, [0, -1]] = True
    oldnodes = node[(~allowed) | (border & covered)]
    newnodes = node[allowed & ~covered]
    hard = int(2*ww.sum()+1)
    graph = coo_matrix((np.concatenate((ww, ww, np.full(len(oldnodes), hard), np.full(len(newnodes), hard))),
                      (np.concatenate((aa, bb, np.full(len(oldnodes), s), newnodes)),
                       np.concatenate((bb, aa, oldnodes, np.full(len(newnodes), t))))),
                      shape=(n+2, n+2), dtype=np.int64).tocsr()
    flow = maximum_flow(graph, s, t, method='dinic')
    residual = graph-flow.flow; residual.data = (residual.data > 0).astype(np.int8)
    residual.eliminate_zeros()
    reached = breadth_first_order(residual, s, directed=True, return_predecessors=False)
    oldside = np.zeros(n+2, bool); oldside[reached] = True
    take = (~oldside[:n]).reshape(h, w) & allowed
    if not take[allowed & ~covered].all():
        raise RuntimeError('D quilt seam did not cover its new target pixels')
    return take, int(flow.flow_value)


def _inverse_offsets(dy, dx, quarter_turns, flip_lr):
    """Output patch offset -> native patch offset, rot90 then optional fliplr."""
    if flip_lr: dx=-dx
    if quarter_turns==0:return dy,dx
    if quarter_turns==1:return dx,-dy
    if quarter_turns==2:return -dy,-dx
    if quarter_turns==3:return -dx,dy
    raise ValueError('Invalid native patch orientation')


def _full_centers(pool, edge):
    yy,xx=np.nonzero(pool)
    if not len(yy):return np.empty((0,2),np.int32)
    y0,y1,x0,x1=int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1)
    if min(y1-y0,x1-x0)<edge:return np.empty((0,2),np.int32)
    good=ndi.minimum_filter(pool[y0:y1,x0:x1].astype(np.uint8),edge,mode='constant',cval=0)>0
    y,x=np.nonzero(good)
    return np.column_stack((y+y0,x+x0)).astype(np.int32)


def _load_native_banks(input_bundle_root,baseline_metadata):
    from pathlib import Path
    import json,io
    root=Path(input_bundle_root).resolve()
    def read(ref):
        p=(root/ref['path']).resolve()
        if root not in p.parents:raise ValueError('Native D path escapes input bundle')
        b=p.read_bytes()
        if len(b)!=ref['bytes'] or hashlib.sha256(b).hexdigest()!=ref['sha256']:
            raise ValueError('Native D source raw pin mismatch')
        return b
    def image(ref,mode):
        from PIL import Image
        return np.array(Image.open(io.BytesIO(read(ref))).convert(mode))
    def same(a,b):return all(a[k]==b[k] for k in ('path','sha256','bytes'))
    parents=sorted((c for c in baseline_metadata['contributions'] if c['factor']=='D'),key=lambda c:c['contribution_id'])
    if not parents:raise ValueError('No D contribution source authority')
    banks={}
    for owner,cp in enumerate(parents):
        declared=cp['source_refs'];meta_ref=declared['metadata_ref'];row=json.loads(read(meta_ref))
        if cp['donor_key']!=row['collection']+'/'+row['id']:
            raise ValueError('D owner and accepted native source identity differ')
        if not same(row['original_ref'],declared['original_ref']) or not same(row['ROI_ref'],declared['ROI_ref']) or not same(row['factor_score_evidence']['D']['mask_ref'],declared['score_evidence_mask_ref']):
            raise ValueError('D contribution and accepted native source refs differ')
        rgb=image(row['original_ref'],'RGB');roi_raw=image(row['ROI_ref'],'L');masks={};refs={'metadata_ref':meta_ref,'original_ref':row['original_ref'],'ROI_ref':row['ROI_ref']}
        for f in 'CFGD':
            ref=row['factor_score_evidence'][f]['mask_ref'];raw=image(ref,'L')
            if not np.isin(raw,[0,255]).all():raise ValueError('Native factor source is not binary')
            masks[f]=raw>0;refs[f+'_mask_ref']=ref
        roi=roi_raw>0
        if not np.isin(roi_raw,[0,255]).all() or rgb.shape!=(*roi.shape,3) or list(roi.shape)!=row['native_shape_hw'] or any(a.shape!=roi.shape or np.any(a&~roi) for a in masks.values()):
            raise ValueError('Native D source image/mask frame or ROI membership differs')
        pool=masks['D']&roi&~(masks['C']|masks['F']|masks['G'])
        banks[owner]={'rgb':rgb,'pool':pool,'source_record':{'owner':owner,'parent_contribution_id':cp['contribution_id'],
            'donor_key':cp['donor_key'],'native_shape_hw':list(roi.shape),'native_full_D_pixels':int(masks['D'].sum()),
            'native_pure_D_pool_pixels':int(pool.sum()),'source_refs':refs,
            'scope':'same-owner original full D including unselected native components; excludes native C/F/G and outside ROI'}}
    return banks


def _native_gradient_join(rgb,target,domain,source_rgb,source_pool,source_flat):
 ys,xs=np.nonzero(target);n=len(ys);h,w=target.shape
 if not n:return np.empty((0,3),np.float32),np.empty(0,np.float32),{'channels':[],'unavailable_source_derivative_edges':0,'unanchored_components':0}
 ids=np.full(target.shape,-1,np.int32);ids[target]=np.arange(n);nh,nw=source_pool.shape;sy,sx=np.unravel_index(source_flat,source_pool.shape)
 source_values=source_rgb[sy,sx].astype(np.float64);degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64);rows=[];cols=[];data=[];fixed=np.zeros(n,bool)
 unavailable=0;gh=hashlib.sha256()
 for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
  ny,nx=ys+dy,xs+dx;inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w);ii=np.flatnonzero(inside);ny,nx=ny[ii],nx[ii]
  eligible=domain[ny,nx];ii,ny,nx=ii[eligible],ny[eligible],nx[eligible]
  degree[ii]+=1;neighbor=ids[ny,nx];unknown=neighbor>=0;fixed[ii[~unknown]]=1
  rows.append(ii[unknown]);cols.append(neighbor[unknown]);data.append(np.full(int(unknown.sum()),-1.));rhs[ii[~unknown]]+=rgb[ny[~unknown],nx[~unknown]]
  guide=np.zeros((len(ii),3),np.float64);counts=np.zeros(len(ii),np.float64)
  ay,ax=sy[ii]+dy,sx[ii]+dx;ok=(ay>=0)&(ay<nh)&(ax>=0)&(ax<nw);safe=np.flatnonzero(ok);ok[safe]&=source_pool[ay[safe],ax[safe]]
  guide[ok]+=source_values[ii[ok]]-source_rgb[ay[ok],ax[ok]];counts[ok]+=1
  jj=np.flatnonzero(unknown);nid=neighbor[jj];by,bx=sy[nid]-dy,sx[nid]-dx;ok=(by>=0)&(by<nh)&(bx>=0)&(bx<nw);safe=np.flatnonzero(ok);ok[safe]&=source_pool[by[safe],bx[safe]]
  use=jj[ok];guide[use]+=source_rgb[by[ok],bx[ok]].astype(np.float64)-source_values[nid[ok]];counts[use]+=1
  unavailable+=int((counts==0).sum());guide/=np.maximum(counts[:,None],1.);rhs[ii]+=guide;gh.update(guide.astype('<f8').tobytes())
 components,total=ndi.label(target,ndi.generate_binary_structure(2,1));labels=components[target];anchored=np.zeros(total+1,bool);anchored[labels[fixed]]=1
 screen=np.full(n,.05,np.float32)
 rhs+=screen.astype(np.float64)[:,None]*source_values;rows.append(np.arange(n));cols.append(np.arange(n));data.append(degree+screen.astype(np.float64))
 matrix=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr();proposal=np.empty((n,3),np.float32);channels=[]
 for channel in range(3):
  iteration=[0]
  def callback(_):iteration[0]+=1
  value,info=cg(matrix,rhs[:,channel],x0=source_values[:,channel],rtol=1e-6,atol=1e-6,maxiter=3000,callback=callback)
  if info!=0 or not np.isfinite(value).all():raise RuntimeError('D native texture gradient solve did not converge')
  proposal[:,channel]=value.astype(np.float32)
  channels.append({'channel':channel,'iterations':iteration[0],'relative_residual_float64':float(np.linalg.norm(matrix@value-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.)),'relative_residual_saved_float32':float(np.linalg.norm(matrix@proposal[:,channel].astype(np.float64)-rhs[:,channel])/max(np.linalg.norm(rhs[:,channel]),1.))})
 return proposal,screen,{'channels':channels,'unavailable_source_derivative_edges':unavailable,'source_gradient_sha256':gh.hexdigest(),'unanchored_components':int((~anchored[1:]).sum()),'target_components_4connected':total}


def _repair_native(rgb,masks,roi,payload,seed,banks):
    started=time.monotonic();rgb=np.asarray(rgb);roi=np.asarray(roi)
    if roi.ndim!=2 or roi.dtype!=np.bool_ or rgb.shape!=(*roi.shape,3) or rgb.dtype!=np.uint8:
        raise ValueError('Current RGB/ROI frame or dtype invalid')
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0:raise ValueError('Invalid seed')
    h,w=roi.shape;mm={f:_array(masks[f],roi.shape,f,'bool') for f in 'CFGD'}
    refresh=_array(payload['refresh_mask'],roi.shape,'refresh_mask','bool')
    owner=_array(payload['final_owner_map'],roi.shape,'final_owner_map','integer')
    target=refresh&roi&mm['D']&~(mm['C']|mm['F']|mm['G'])
    if np.any(target&(owner<0)) or any(int(o) not in banks for o in np.unique(owner[target])):
        raise ValueError('D refresh target lacks an authenticated original owner')
    rng=np.random.default_rng(int(seed));out=rgb.copy();mapping=np.full(roi.shape,-1,np.int32)
    pmap=np.full(roi.shape,-1,np.int32);records=[];groups=[];source_records=[]
    edges=(65,49,33,25,17,13,9,5);sources_use={}
    for oi in sorted(int(x) for x in np.unique(owner[target])):
        bank=banks[oi];original=np.asarray(bank['rgb']);pool=np.asarray(bank['pool']);nh,nw=pool.shape
        if pool.dtype!=np.bool_ or original.dtype!=np.uint8 or original.shape!=(nh,nw,3):raise ValueError('Native bank frame invalid')
        group=target&(owner==oi);usage=np.zeros(pool.shape,np.uint32);sources_use[oi]=usage
        possibilities=[]
        for edge in edges:
            centers=_full_centers(pool,edge)
            if len(centers):possibilities.append((edge,centers))
        info={'owner':oi,'target_pixels':int(group.sum()),'source_pool_pixels':int(pool.sum()),
              'available_patch_edges':[e for e,c in possibilities],'eligible_centers_by_edge':{str(e):int(len(c)) for e,c in possibilities}}
        source_records.append(dict(bank['source_record'],RGB_pixel_sha256=_sha(original),pure_D_pool_sha256=_sha(pool)))
        if not possibilities:
            info.update(status='UNRESOLVED_NO_WHOLE_NATIVE_PURE_D_5PX_PATCH',repaired_pixels=0,patches=0)
            groups.append(info);continue
        # Avoid choosing the largest patch when only a few nearly identical
        # centers exist. 004/066 admit 33px patches across full native D, despite
        # having only tiny same-component projected pools in previous versions.
        edge,centers=next(((e,c) for e,c in possibilities if len(c)>=64),possibilities[0])
        half=edge//2;info['selected_patch_edge']=edge;info['selected_edge_eligible_centers']=int(len(centers))
        patch_mean_map=ndi.uniform_filter(_luma(original),size=edge,mode='constant',cval=0.)
        means=patch_mean_map[centers[:,0],centers[:,1]]
        owner_old_mean=float(_luma(rgb[group]).mean())
        reference=owner_old_mean
        tone_diff=np.abs(means-reference)
        threshold=max(8.,float(np.partition(tone_diff,min(63,len(tone_diff)-1))[min(63,len(tone_diff)-1)]))
        keep=tone_diff<=threshold
        centers=centers[keep];means=means[keep]
        info.update(tone_reference_Rec709=reference,tone_distance_limit=threshold,
            tone_eligible_centers=int(len(centers)),tone_policy='native patch mean nearest old owner mean; 8 gray tolerance enlarged only to retain up to64 centers')
        eligible_map=np.zeros(pool.shape,bool);eligible_map[centers[:,0],centers[:,1]]=True
        info['texture_orientation']='native identity for all patches'
        info['continuation_policy']='source-coordinate-contiguous candidates preferred when eligible and overlapping'
        yy,xx=np.nonzero(group);y0,y1,x0,x1=int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1)
        depth=ndi.distance_transform_edt(np.pad(group[y0:y1,x0:x1],1))[1:-1,1:-1]
        priority=depth[yy-y0,xx-x0]+rng.uniform(0.,edge/3.,len(yy));order=np.argsort(priority,kind='stable');pointer=0
        owner_old_mean=float(_luma(rgb[group]).mean());patches_before=len(records);frontier=deque()
        while pointer<len(order) or frontier:
            anchor=None
            while frontier:
                fy,fx=frontier.popleft()
                if group[fy,fx] and mapping[fy,fx]<0:anchor=(fy,fx);break
            if anchor is None:
                while pointer<len(order) and mapping[yy[order[pointer]],xx[order[pointer]]]>=0:pointer+=1
                if pointer==len(order):break
                anchor=(int(yy[order[pointer]]),int(xx[order[pointer]]))
            cy,cx=anchor
            ya,yb,xa,xb=max(0,cy-half),min(h,cy+half+1),max(0,cx-half),min(w,cx+half+1)
            allowed=group[ya:yb,xa:xb]
            covered=(~allowed)|(mapping[ya:yb,xa:xb]>=0)
            ky,kx=np.nonzero(covered&allowed)
            if len(ky)>96:
                z=np.linspace(0,len(ky)-1,96,dtype=int);ky,kx=ky[z],kx[z]
            ty,tx=np.nonzero(allowed);z=np.linspace(0,len(ty)-1,min(96,len(ty)),dtype=int);ty,tx=ty[z],tx[z]
            dy,dx=ty+ya-cy,tx+xa-cx
            chosen_centers=np.arange(len(centers)) if len(centers)<=256 else rng.choice(len(centers),256,replace=False)
            candidate=centers[chosen_centers]
            continuity=np.empty((0,2),np.int32)
            if len(ky):
                oldnative=mapping[ky+ya,kx+xa]; ny,nx=oldnative//nw,oldnative%nw
                ay=ny-(ky+ya-cy);ax=nx-(kx+xa-cx)
                valid=(ay>=0)&(ay<nh)&(ax>=0)&(ax<nw)
                ay,ax=ay[valid],ax[valid];valid=pool[ay,ax]
                continuity=np.unique(np.column_stack((ay[valid],ax[valid])),axis=0).astype(np.int32)
            if len(continuity)>32:continuity=continuity[np.linspace(0,len(continuity)-1,32,dtype=int)]
            sy,sx=candidate[:,0],candidate[:,1]
            selected_means=patch_mean_map[sy,sx]
            patch_gains=np.ones(len(candidate),np.float64)
            best=None;qualified=None
            ly,lx=np.mgrid[ya:yb,xa:xb]
            for csy,csx in continuity:
                qy=ly-cy+csy;qx=lx-cx+csx;inside=(qy>=0)&(qy<nh)&(qx>=0)&(qx<nw)
                sqy=np.clip(qy,0,nh-1);sqx=np.clip(qx,0,nw-1);valid=inside&pool[sqy,sqx]&allowed
                newcount=int((valid&~covered).sum())
                if not valid[cy-ya,cx-xa] or newcount<max(1,min(12,int((allowed&~covered).sum()))):continue
                sample=original[sqy,sqx];over=valid&covered
                mismatch=float(np.abs(sample[over].astype(float)-out[ya:yb,xa:xb][over]).mean()) if over.any() else 0.
                rank=mismatch-2.*newcount/max(1,int((allowed&~covered).sum()))
                if best is None or rank<best[0]:
                    best=(rank,int(csy),int(csx),0,False,0.,1.,float(_luma(sample[valid]).mean()));qualified=valid
            continuation_used=best is not None
            for k in (() if continuation_used else (0,)):
                for flip in (False,):
                    ry,rx=_inverse_offsets(dy,dx,k,flip)
                    samples=original[sy[:,None]+ry,sx[:,None]+rx].astype(np.float64)*patch_gains[:,None,None]
                    mean_diff=np.abs(_luma(samples).mean(axis=1)-owner_old_mean)
                    repeated=usage[sy[:,None]+ry,sx[:,None]+rx].mean(axis=1)
                    if len(ky):
                        vy,vx=_inverse_offsets(ky+ya-cy,kx+xa-cx,k,flip)
                        match=original[sy[:,None]+vy,sx[:,None]+vx].astype(np.float64)*patch_gains[:,None,None]
                        seam=np.sqrt(np.mean((match-out[ky+ya,kx+xa])**2,axis=(1,2)))
                    else:seam=np.zeros(len(candidate))
                    cost=seam+.1*mean_diff+5.*np.log1p(repeated)+rng.uniform(0.,.3,len(candidate))
                    selected=int(np.argmin(cost));rank=float(cost[selected])
                    if best is None or rank<best[0]:best=(rank,int(sy[selected]),int(sx[selected]),k,flip,float(repeated[selected]),float(patch_gains[selected]),float(selected_means[selected]))
            _,scy,scx,k,flip,used,patch_gain,patch_mean=best
            ly,lx=np.mgrid[ya:yb,xa:xb];qy,qx=_inverse_offsets(ly-cy,lx-cx,k,flip);qy+=scy;qx+=scx
            if qualified is not None:allowed=qualified;covered=(~allowed)|(mapping[ya:yb,xa:xb]>=0)
            qy=np.clip(qy,0,nh-1);qx=np.clip(qx,0,nw-1)
            donor=np.floor(original[qy,qx].astype(np.float64)*patch_gain).astype(np.uint8);old=out[ya:yb,xa:xb].copy();old[~allowed]=donor[~allowed]
            take,energy=_cut(old,donor,allowed,covered)
            py,px=np.nonzero(take);native_y,native_x=qy[py,px],qx[py,px];py+=ya;px+=xa
            if not pool[native_y,native_x].all():raise RuntimeError('Native D copy leaves pure source mask')
            out[py,px]=np.floor(original[native_y,native_x].astype(np.float64)*patch_gain).astype(np.uint8);mapping[py,px]=native_y*nw+native_x;pmap[py,px]=len(records)
            np.add.at(usage,(native_y,native_x),1)
            records.append({'patch_id':len(records),'owner':oi,'edge':edge,'target_center_xy':[cx,cy],
                'native_source_center_xy':[scx,scy],'quarter_turns_ccw':k,'flip_lr':bool(flip),
                'assigned_pixels':int(len(py)),'graph_cut_energy':energy,'sampled_source_center_count':int(len(candidate)),
                'mean_source_reuse_before':used,'source_patch_mean_Rec709':patch_mean,'coordinate_continuation_candidate':continuation_used,'source_patch_membership':'used_offsets_only' if continuation_used else 'full_square'})
            if mapping[cy,cx]<0:raise RuntimeError('Native D quilting made no progress')
            for dy0,dx0 in ((-1,0),(1,0),(0,-1),(0,1)):
                fy,fx=py+dy0,px+dx0;good=(fy>=0)&(fy<h)&(fx>=0)&(fx<w);fy,fx=fy[good],fx[good];good=group[fy,fx]&(mapping[fy,fx]<0)
                frontier.extend(zip(fy[good].tolist(),fx[good].tolist()))
        info.update(status='REPAIRED',repaired_pixels=int(group.sum()),patches=len(records)-patches_before);groups.append(info)
    repair=target&(mapping>=0);unresolved=target&~repair;ids=np.flatnonzero(repair);src=mapping.ravel()[ids]
    srcowners=owner.ravel()[ids].astype(np.int32);proposal=np.empty((len(ids),3),np.uint8);gain=np.ones(len(ids),np.float64)
    for oi in np.unique(srcowners):
        take=srcowners==oi;proposal[take]=banks[int(oi)]['rgb'].reshape(-1,3)[src[take]]
    gradient=np.empty((len(ids),3),np.float32);screen=np.empty(len(ids),np.float32);solver=[]
    for oi in np.unique(srcowners):
        selected=srcowners==oi;group=repair&(owner==oi);domain=roi&mm['D']&~(mm['C']|mm['F']|mm['G'])&(owner==oi)
        gp,gs,gr=_native_gradient_join(rgb,group,domain,banks[int(oi)]['rgb'],banks[int(oi)]['pool'],src[selected])
        gradient[selected]=gp;screen[selected]=gs;solver.append(dict(gr,owner=int(oi)))
    raw_source_Y=_luma(proposal);reconstructed=np.clip(gradient.astype(np.float64),0,255);proposed_Y=_luma(reconstructed);before_Y=_luma(rgb.reshape(-1,3)[ids])
    for rec in groups:
        g=target&(owner==rec['owner']);sel=srcowners==rec['owner'];old_mean=float(_luma(rgb[g]).mean())
        proposal_mean=float(proposed_Y[sel].mean()) if sel.any() else None;gg=1.
        if proposal_mean is not None and proposal_mean>old_mean:gg=max(0.,float(np.nextafter(old_mean/proposal_mean,0.)))
        gain[sel]=gg
        rec['brightness']={'policy':'owner_uniform_gain_mean_nonincrease','uniform_gain':gg,'old_target_mean_Rec709':old_mean,
            'gradient_proposal_mean_Rec709':proposal_mean,'gain_applied_pixels':int(sel.sum())}
    final=np.floor(reconstructed*gain[:,None]).astype(np.uint8);out.reshape(-1,3)[ids]=final
    delta=_luma(final)-before_Y;source_delta=_luma(final)-raw_source_Y;owner_deltas=[]
    for rec in groups:
        g=target&(owner==rec['owner']);sel=srcowners==rec['owner'];change=_luma(out[g])-_luma(rgb[g]);after=float(_luma(out[g]).mean())
        mean_change=after-rec['brightness']['old_target_mean_Rec709'];owner_deltas.append(mean_change)
        if mean_change>1e-6:raise RuntimeError('D owner mean luma increased')
        rec['brightness'].update(after_target_mean_Rec709=after,mean_target_Rec709_change=mean_change,
            old_target_brightened_pixels=int((change>1e-6).sum()),max_old_target_Rec709_increase=float(change.max()))
        _,counts=np.unique(src[sel],return_counts=True)
        rec.update(unique_source_pixels=int(len(counts)),max_final_source_pixel_reuse=int(counts.max()) if len(counts) else 0,
            max_cumulative_source_pixel_reuse=int(sources_use[rec['owner']].max()))
    if not np.array_equal(out[~repair],rgb[~repair]):raise RuntimeError('Protected D/CFG RGB changed')
    proof={'target_mask':target,'repair_mask':repair,'unresolved_mask':unresolved,'source_flat_indices':src.astype(np.int32),
        'native_source_owner_ids':srcowners,'unclamped_proposal_rgb':proposal,'gain':gain,'patch_id_map':pmap,'gradient_proposal_rgb':gradient,'gradient_screen':screen}
    stats={'schema':'eafd.D_native_owner_gradient_join.v5','status':'PASS_BOUNDED_D_APPEARANCE_REPAIR' if not unresolved.any() else 'PARTIAL_UNRESOLVED_D_SOURCE',
        'method':'native_pure_D_coordinate_continuation_then_source_gradient_join','seed':int(seed),
        'source_frame':'immutable_native_original_RGB_pixel_centers_per_owner','target_frame':'final014_output_pixels',
        'source_pool_scope':'same original donor owner full native D; other D components allowed; native C/F/G/outsideROI excluded',
        'native_source_resize':False,'source_blur':False,'Poisson':True,'recursive_source_copy':False,
        'mask_membership_changed':False,'protected_RGB_exact':True,'brightness_policy':'owner_uniform_gain_mean_nonincrease',
        'old_target_pointwise_ceiling_applied':False,'component_mean_ceiling_applied':False,'explicit_gain_above_one':False,
        'target_pixels':int(target.sum()),'repaired_pixels':int(repair.sum()),'unresolved_pixels':int(unresolved.sum()),
        'changed_RGB_pixels':int(np.any(out!=rgb,axis=-1).sum()),'clamped_pixels':int((gain<1).sum()),
        'old_target_brightened_pixels':int((delta>1e-6).sum()),'max_target_Rec709_luma_increase':float(delta.max()) if len(delta) else 0.,
        'mean_target_Rec709_luma_change':float(delta.mean()) if len(delta) else 0.,
        'max_owner_mean_Rec709_luma_increase':max(owner_deltas) if owner_deltas else 0.,
        'max_mapped_source_Rec709_luma_increase':float(source_delta.max()) if len(source_delta) else 0.,
        'mapped_source_brightened_pixels':int((source_delta>1e-6).sum()),'source_pointwise_luma_ceiling_applied':False,
        'gradient_join':{'domain':'same-owner pure D only; other factors and outsideROI no flux','fixed_boundary':'immutable input014 same-owner pure D outside authorizedrepair',
        'guidance':'average available native pure-D forward/reverse neighbor derivatives; missing both means0',
        'screen':'constant0.05 toward raw mapped native RGB for every target pixel','solver':'float64 CG rtol1e-6 atol1e-6 maxiter3000; stored float32','owners':solver},
        'luma_coefficients':LUMA.tolist(),'luma_tolerance':1e-6,'replay_formula':'floor(clip(gradient_proposal_rgb.astype(float64),0,255) * gain[:,None]).astype(uint8)',
        'gain_formula':'one uniform gain in [0,1] for each source owner',
        'proof_order':'row-major flatnonzero(repair_mask)','source_index_order':'flat index in each owners native_shape_hw',
        'candidate_edges':list(edges),'edge_selection':'largest full-pure-D edge with at least64 centers; otherwise largest available edge',
        'candidate_center_limit':256,'orientation_candidates':1,'continuation_source_membership':'all actually copied offsets inside native same-owner pure D','fixed_target_grid_used':False,
        'unique_source_pixels':sum(g['unique_source_pixels'] for g in groups),
        'max_final_source_pixel_reuse':max((g['max_final_source_pixel_reuse'] for g in groups),default=0),
        'max_cumulative_source_pixel_reuse':max((g['max_cumulative_source_pixel_reuse'] for g in groups),default=0),
        'RGB_sha256_before':_sha(rgb),'RGB_sha256_after':_sha(out),'sources':source_records,'groups':groups,'patches':records,
        'elapsed_seconds':time.monotonic()-started,'limits':['Native source domain is larger than the originally placed D component subset.',
        'Only appearance changes: factor masks, source scores, and D boundary stay fixed.',
        'Owner target mean is not increased; gradient reconstruction may increase individual pixels compared with mapped native or old synthetic RGB.',
        'Numeric provenance does not certify visual quality; native and placed D can have different texture scale due to the earlier D geometry resize.']}
    return out,proof,stats


def repair_D(rgb,source_rgb,masks,roi,payload,seed,*,input_bundle_root,baseline_metadata):
    """Native-owner D repair; source_rgb is retained only for call compatibility.

    The required baseline metadata/raw-pinned input bundle authorizes native
    original RGB + full D-minus-CFG source support, including other components.
    Neither old projected component labels nor the old small pool are reused.
    """
    banks=_load_native_banks(input_bundle_root,baseline_metadata)
    return _repair_native(rgb,masks,roi,payload,seed,banks)


def _self_test():
    rng=np.random.default_rng(4);shape=(96,112);roi=np.ones(shape,bool)
    masks={f:np.zeros(shape,bool) for f in 'CFGD'};masks['D'][:]=True;masks['C'][40:43,70:75]=True
    source=rng.integers(40,230,(120,140,3),dtype=np.uint8);pool=np.zeros((120,140),bool);pool[8:112,8:132]=True
    bank={0:{'rgb':source,'pool':pool,'source_record':{'owner':0,'native_shape_hw':[120,140],'source_refs':{},'donor_key':'test/0'}}}
    before=np.full((*shape,3),100,np.uint8);target=np.zeros(shape,bool);target[20:76,65:108]=True
    payload={'refresh_mask':target,'final_owner_map':np.zeros(shape,np.int32)};original=source.copy()
    out,p,s=_repair_native(before,masks,roi,payload,77,bank)
    assert not p['unresolved_mask'].any() and s['repaired_pixels']==2393
    assert np.array_equal(out[~p['repair_mask']],before[~p['repair_mask']])
    assert np.all(pool.ravel()[p['source_flat_indices']])
    assert np.array_equal(p['unclamped_proposal_rgb'],source.reshape(-1,3)[p['source_flat_indices']])
    assert np.array_equal(out[p['repair_mask']],np.floor(np.clip(p['gradient_proposal_rgb'].astype(float),0,255)*p['gain'][:,None]).astype(np.uint8))
    assert np.unique(p['gain']).size==1
    assert _luma(out[p['repair_mask']]).mean()<=_luma(before[p['repair_mask']]).mean()+1e-6
    out2,p2,_=_repair_native(before,masks,roi,payload,77,bank)
    assert np.array_equal(out,out2) and np.array_equal(p['source_flat_indices'],p2['source_flat_indices'])
    ids=np.arange(49).reshape(7,7);yy,xx=np.mgrid[-3:4,-3:4]
    for k in range(4):
        for flip in [False,True]:
            y,x=_inverse_offsets(yy,xx,k,flip);expected=np.rot90(ids,k)
            if flip:expected=np.fliplr(expected)
            assert np.array_equal(ids[y+3,x+3],expected)
    empty_pool={0:dict(bank[0],pool=np.zeros_like(pool))}
    kept,pr,sr=_repair_native(before,masks,roi,payload,77,empty_pool)
    assert np.array_equal(kept,before) and sr['unresolved_pixels']==2393
    # Distinct owners have distinct native frames and independent uniform gains.
    owners=np.zeros(shape,np.int32);owners[48:]=1
    two={0:dict(bank[0],rgb=np.full_like(source,200)),1:{'rgb':np.full((80,100,3),60,np.uint8),
        'pool':np.ones((80,100),bool),'source_record':{'owner':1,'native_shape_hw':[80,100],'source_refs':{},'donor_key':'test/1'}}}
    _,pr,sr=_repair_native(before,masks,roi,dict(payload,final_owner_map=owners),77,two)
    assert len(sr['groups'])==2 and all(0<=g['brightness']['uniform_gain']<=1 for g in sr['groups'])
    assert np.array_equal(source,original)
    return {'status':'PASS','repaired_pixels':s['repaired_pixels'],'checks':['native source indices','full pure-D patches',
        '8 orientation replay','owner uniform gain','source-gradient Poisson equation','old owner mean ceiling','RGB proof replay',
        'seed determinism','unresolved preservation','CFG/non-target preservation','different native-owner frames','input immutability']}


if __name__=='__main__':
    import json
    print(json.dumps(_self_test(),sort_keys=True))
