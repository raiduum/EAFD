"""D artificial seam repair from immutable same-parent, same-label source texture."""
import hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
from .gap_fill import _cut_new

def boundary(v, roi):
    out = np.zeros_like(roi)
    q = (v[1:] != v[:-1]) & roi[1:] & roi[:-1]
    out[1:] |= q; out[:-1] |= q
    q = (v[:, 1:] != v[:, :-1]) & roi[:, 1:] & roi[:, :-1]
    out[:, 1:] |= q; out[:, :-1] |= q
    return out

def distance_band(seed, width, roi):
    return (ndi.distance_transform_edt(~seed) <= width) & roi if seed.any() else np.zeros_like(roi)

def ownership_and_targets(meta, sample, masks, valid, gap_indices, roi):
    owner = np.full(roi.shape, -1, np.int16)
    base_owner = np.full(roi.shape, -1, np.int16)
    extension_records = []
    if meta['image_class']:
        with np.load(sample / 'contributions.npz', allow_pickle=False) as z:
            parts = {k: z[k] for k in z.files}
        parents = sorted((c for c in meta['contributions'] if c['factor'] == 'D'), key=lambda c:c['contribution_id'])
        owner_rows = []
        for i, parent in enumerate(parents):
            b = parts['contribution_' + parent['contribution_id']]
            assert not (b & (owner >= 0)).any()
            owner[b] = i; base_owner[b] = i
            owner_rows.append({'owner': i, 'parent_contribution_id': parent['contribution_id'], 'donor_key': parent['donor_key']})
        with np.load(sample / 'd_extensions.npz', allow_pickle=False) as z:
            for e in meta['synthetic_extensions']:
                mask = z['extension_' + e['extension_id']]
                idx = z['source_flat_indices_' + e['extension_id']]
                assert not (mask & (owner >= 0)).any()
                owner[mask] = base_owner.ravel()[idx]
                extension_records.append((mask, idx.copy()))
    else:
        with np.load(sample / 'gap_completion.npz', allow_pickle=False) as z:
            owner[z['pre_fill_mask_D']] = 0
            base_owner[z['pre_fill_mask_D']] = 0
        owner_rows = [{'owner': 0, 'parent_contribution_id': 'negative_original_D', 'donor_key': meta['source']['negative']['key']}]
    targets = np.flatnonzero(roi & ~valid)
    owner.ravel()[targets] = owner.ravel()[gap_indices]
    assert np.array_equal(owner >= 0, masks['D'])

    interface = boundary(valid, roi)
    piece_owner = np.full(roi.shape, -1, np.int32)
    for p in meta['gap_completion']['patches']:
        for y, x0, x1 in p['target_runs_y_x0_x1']:
            piece_owner[y, x0:x1] = p['patch_id']
    piece = boundary(piece_owner, roi) & ~ndi.binary_dilation(interface, iterations=1)
    piece &= ndi.binary_dilation(roi & ~valid, iterations=1)
    # The base-D to synthetic-D seam is known from saved membership, never
    # inferred from brightness. Natural D-to-normal borders are not selected.
    base = base_owner >= 0
    ext = (owner >= 0) & valid & ~base
    base_ext_interface = np.zeros_like(roi)
    for dy, dx in ((0, 1), (1, 0)):
        a = np.s_[0:roi.shape[0]-dy, 0:roi.shape[1]-dx]
        b = np.s_[dy:roi.shape[0], dx:roi.shape[1]]
        q = ((base[a] & ext[b]) | (ext[a] & base[b])) & (owner[a] == owner[b])
        base_ext_interface[a] |= q; base_ext_interface[b] |= q
    raw_band = distance_band(interface | base_ext_interface, 8, roi) | distance_band(piece, 3, roi)
    seam = raw_band & masks['D']
    # Follow any old-rim seam pixels which were duplicated into synthetic
    # extensions and later quilted gaps; do not use an image brightness cutoff.
    contaminated = seam & base
    for mask, idx in extension_records:
        contaminated[mask] |= contaminated.ravel()[idx]
    contaminated.ravel()[targets] |= contaminated.ravel()[gap_indices]
    requested = (seam | contaminated) & masks['D']
    return owner, base_owner, requested, owner_rows, {
        'valid_interface_halfwidth_px': 8, 'base_D_extension_interface_halfwidth_px': 8,
        'quilt_piece_halfwidth_px': 3, 'target_selection_uses_brightness': False,
        'requested_D_pixels': int(requested.sum()),
        'copied_seam_source_descendant_pixels': int((contaminated & ~seam).sum())}

def repair_group(original, output, group, target, source, owner_id, bitset):
    h, w = group.shape
    source = source & ~ndi.binary_dilation(target, iterations=2)
    centers = None
    for edge in (13, 9, 5):
        q = ndi.minimum_filter(source.astype(np.uint8), size=edge, mode='constant', cval=0) > 0
        if q.any():
            centers = q; break
    if centers is None:
        return None, {'owner':owner_id, 'bitset':bitset, 'status':'UNRESOLVED_NO_WHOLE_SAME_OWNER_D_PATCH', 'requested_pixels':int(target.sum())}
    half = edge // 2; stride = half + 1
    dmin_map = ndi.distance_transform_edt(~centers)
    distance_to_known = ndi.distance_transform_edt(target)
    covered = ~target.copy()
    source_map = np.full((h, w), -1, np.int32)
    ys, xs = np.nonzero(target)
    # Bound grid to the target bbox; no full-image candidate rendering.
    jobs = []
    for cy in range((max(0,int(ys.min())-half)//stride)*stride, min(h,int(ys.max())+half+1), stride):
        for cx in range((max(0,int(xs.min())-half)//stride)*stride, min(w,int(xs.max())+half+1), stride):
            ya, xa, yb, xb = max(0,cy-half), max(0,cx-half), min(h,cy+half+1), min(w,cx+half+1)
            if target[ya:yb,xa:xb].any():
                jobs.append((float(distance_to_known[cy,cx]),cy,cx))
    records = []
    for _, cy, cx in sorted(jobs):
        ya, xa, yb, xb = max(0,cy-half), max(0,cx-half), min(h,cy+half+1), min(w,cx+half+1)
        repair = target[ya:yb,xa:xb]
        if not (repair & ~covered[ya:yb,xa:xb]).any():
            continue
        minimum = float(dmin_map[cy,cx]); radius = minimum + 16.
        ay, ax = max(0,int(cy-radius)-1), max(0,int(cx-radius)-1)
        by, bx = min(h,int(cy+radius)+2), min(w,int(cx+radius)+2)
        yy, xx = np.nonzero(centers[ay:by,ax:bx]); yy += ay; xx += ax
        squared = (yy-cy)**2 + (xx-cx)**2
        keep = squared <= radius*radius+1e-9
        yy, xx, squared = yy[keep], xx[keep], squared[keep]
        order = np.lexsort((xx,yy,squared))[:512]
        yy, xx, squared = yy[order], xx[order], squared[order]
        local_group = group[ya:yb,xa:xb]
        known = covered[ya:yb,xa:xb] & local_group
        ky, kx = np.nonzero(known)
        if len(ky):
            if len(ky)>64:
                choice=np.linspace(0,len(ky)-1,64,dtype=int);ky,kx=ky[choice],kx[choice]
            dy, dx = ky+ya-cy, kx+xa-cx
            current = output[ky+ya,kx+xa].astype(np.float32)
            candidate = original[yy[:,None]+dy,xx[:,None]+dx].astype(np.float32)
            cost = np.mean((candidate-current)**2,axis=(1,2))
            selected = int(np.argmin(cost))
        else:
            selected = 0
        scy, scx = int(yy[selected]), int(xx[selected])
        donor = original[scy+ya-cy:scy+yb-cy,scx+xa-cx:scx+xb-cx]
        old = output[ya:yb,xa:xb].copy()
        # Other classes and owners are fixed but do not attract a D patch
        # toward brighter normal texture in the seam objective.
        old[~local_group] = donor[~local_group]
        take, energy = _cut_new(old, donor, repair, covered[ya:yb,xa:xb])
        ty, tx = np.nonzero(take & repair); ty += ya; tx += xa
        sy, sx = ty+scy-cy, tx+scx-cx
        assert source[sy,sx].all() and group[sy,sx].all()
        output[ty,tx] = original[sy,sx]
        source_map[ty,tx] = sy*w+sx; covered[ty,tx] = True
        records.append({'target_center_xy':[cx,cy], 'source_center_xy':[scx,scy], 'edge':edge,
                        'minimum_eligible_center_distance':minimum, 'selected_center_distance':float(np.sqrt(squared[selected])),
                        'assigned_pixels':len(ty),'graph_cut_energy':energy})
    assert covered[target].all() and (source_map[target]>=0).all()
    return source_map, {'owner':owner_id,'bitset':bitset,'status':'REPAIRED_EXACT_D_TEXTURE_COPY',
                        'requested_pixels':int(target.sum()),'patch_edge':edge,'stride':stride,
                        'source_eligible_centers':int(centers.sum()),'patches':records,
                        'source_pool':'immutable_original_base_D_same_owner_same_factor_bitset_outside_requested_seam_plus2px'}

def solve(rgb,repair,group,source_pool,source_flat,screen=.05):
    ys,xs=np.nonzero(repair);n=len(ys);h,w=repair.shape
    ids=np.full(repair.shape,-1,np.int32);ids[ys,xs]=np.arange(n)
    sy,sx=np.unravel_index(source_flat,repair.shape)
    sv=rgb[sy,sx].astype(np.float64)
    rows=[];cols=[];data=[];degree=np.full(n,screen,np.float64);rhs=sv*screen
    gh=hashlib.sha256();missing=0;blocked=0
    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
        ny,nx=ys+dy,xs+dx
        inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w)
        ii=np.flatnonzero(inside);ny,nx=ny[ii],nx[ii]
        keep=group[ny,nx];blocked+=int((~keep).sum());ii,ny,nx=ii[keep],ny[keep],nx[keep]
        degree[ii]+=1;other=ids[ny,nx];unknown=other>=0
        rows.append(ii[unknown]);cols.append(other[unknown]);data.append(np.full(int(unknown.sum()),-1.))
        rhs[ii[~unknown]]+=rgb[ny[~unknown],nx[~unknown]]
        guide=np.zeros((len(ii),3),np.float64);count=np.zeros(len(ii),np.float64)
        ay,ax=sy[ii]+dy,sx[ii]+dx
        ok=(ay>=0)&(ay<h)&(ax>=0)&(ax<w)
        safe=np.flatnonzero(ok);ok[safe]&=source_pool[ay[safe],ax[safe]]
        guide[ok]+=sv[ii[ok]]-rgb[ay[ok],ax[ok]];count[ok]+=1
        jj=np.flatnonzero(unknown);nid=other[jj];by,bx=sy[nid]-dy,sx[nid]-dx
        good=(by>=0)&(by<h)&(bx>=0)&(bx<w)
        safe=np.flatnonzero(good);good[safe]&=source_pool[by[safe],bx[safe]]
        use=jj[good];nid=nid[good]
        guide[use]+=rgb[by[good],bx[good]].astype(np.float64)-sv[nid];count[use]+=1
        missing+=int((count==0).sum());guide/=np.maximum(count[:,None],1.)
        rhs[ii]+=guide;gh.update(guide.astype('<f8').tobytes())
    rows.append(np.arange(n));cols.append(np.arange(n));data.append(degree)
    A=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    result=np.empty((n,3),np.float32);stats=[]
    for ch in range(3):
        it=[0]
        def cb(x):it[0]+=1
        x,info=cg(A,rhs[:,ch],x0=sv[:,ch],rtol=1e-6,atol=1e-6,maxiter=800,callback=cb)
        assert info==0 and np.isfinite(x).all()
        result[:,ch]=x
        residual=A@x-rhs[:,ch]
        stats.append(dict(channel=ch,iterations=it[0],relative_residual=float(np.sqrt(np.sum(residual**2))/max(np.sqrt(np.sum(rhs[:,ch]**2)),1.))))
    return result,dict(method='same_owner_same_bitset_source_gradients_screened_Poisson',screen_lambda=screen,
        source_gradient_sha256=gh.hexdigest(),zero_guidance_edges=missing,blocked_cross_label_or_owner_edges=blocked,CG=stats,
        screen_anchor='immutable_source_RGB_not_brightness_adjusted',normal_boundary_gradient_used=False)
