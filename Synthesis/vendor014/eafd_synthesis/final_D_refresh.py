"""Frozen013 terminal D texture functions; bounded publisher owns I/O."""
import numpy as np
from scipy import ndimage as ndi
from .gap_fill import _cut_new
from .seam_damage import solve

def copy_rim_group(original, output, group, target, source, owner_id, bitset):
    h, w = group.shape
    # Native ROI24/output circle24 guards already exclude the requested rim.
    source = source & ~target
    centers = None
    for edge in (33, 17, 13, 9, 5):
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
                        'source_displacement_px':{'min':min(r['selected_center_distance'] for r in records),
                         'max':max(r['selected_center_distance'] for r in records),
                         'mean':float(np.mean([r['selected_center_distance'] for r in records]))},
                        'source_pool':'immutable_original_base_D_same_owner_same_factor_bitset_nativeROI24_circle24_geometric_guard'}


def refresh_rim(source_rgb, target_rgb, masks, roi, owner, base_owner, source_pure_d_mask,
                extension_mask=None, synthetic_D_mask=None, rim_width=16., inner_fade=4., source_circle_clearance=24.):
    """Refresh only pure-D outer16px plus addedD; immutable012 sources."""
    forbidden=masks['C']|masks['F']|masks['G']
    depth=ndi.distance_transform_edt(np.pad(roi,1))[1:-1,1:-1]
    extension=np.zeros_like(roi) if extension_mask is None else np.asarray(extension_mask,bool)
    synthetic=np.zeros_like(roi) if synthetic_D_mask is None else np.asarray(synthetic_D_mask,bool)
    requested=(masks['D']&(depth<=rim_width))|extension|synthetic
    target=requested&~forbidden&roi
    source=source_pure_d_mask&(base_owner>=0)&masks['D']&~forbidden&(depth>=source_circle_clearance)
    out=target_rgb.copy();mapping=np.full(roi.shape,-1,np.int32);records=[]
    assigned_component=np.zeros(roi.shape,np.int32);base_component=np.zeros(roi.shape,np.int32)
    unresolved=np.zeros_like(roi);proposals=np.zeros_like(source_rgb,dtype=np.float32)
    component_counter=0
    for parent in sorted(np.unique(owner[target]).tolist()):
        if parent<0: raise ValueError('Target D lacks owner')
        base_parts,n=ndi.label(base_owner==parent,np.ones((3,3)))
        _,near=ndi.distance_transform_edt(base_owner!=parent,return_indices=True)
        nearest_component=base_parts[tuple(near)]
        base_component[base_parts>0]=base_parts[base_parts>0]+component_counter
        eligible5=ndi.minimum_filter((source&(base_owner==parent)).astype(np.uint8),size=5,mode='constant',cval=0)>0
        if not eligible5.any():raise ValueError('No whole safe5px patch for original D owner')
        _,nearest_safe=ndi.distance_transform_edt(~eligible5,return_indices=True)
        nearest_safe_component=base_parts[tuple(nearest_safe)]
        for component in np.unique(nearest_component[target&(owner==parent)]):
            original_target=target&(owner==parent)&(nearest_component==component)
            same_component_safe=bool((eligible5&(base_parts==component)).any())
            fallback_components=[int(component)] if same_component_safe else sorted(np.unique(nearest_safe_component[original_target]).tolist())
            for source_component in fallback_components:
                t=original_target if same_component_safe else original_target&(nearest_safe_component==source_component)
                group=(owner==parent)&masks['D']&~forbidden&((nearest_component==component)|(base_parts==source_component))
                s=source&(base_owner==parent)&(base_parts==source_component)
                assigned_component[t]=int(source_component)+component_counter
                part,record=copy_rim_group(source_rgb,out,group,t,s,parent,8)
                record['target_original_base_component_id']=int(component)+component_counter
                record['source_base_component_id']=int(source_component)+component_counter
                record['nearest_component_fallback']=not same_component_safe
                record['base_component_pixels']=int((base_parts==source_component).sum())
                if part is None:
                    unresolved|=t;records.append(record);continue
                mapping[t]=part[t]
                proposal,joining=solve(source_rgb,t,group,s,part[t],screen=.05)
                proposals[t]=proposal;record['source_guided_join']=joining
                record['status']='COPIED_D_TEXTURE_THEN_SOURCE_GUIDED_JOIN'
                records.append(record)
        component_counter+=n
    target &= ~unresolved
    idx=np.flatnonzero(target);src=mapping.ravel()[idx]
    if len(idx):
        assert (src>=0).all() and source.ravel()[src].all()
        assert np.array_equal(owner.ravel()[idx],base_owner.ravel()[src])
    # Fade only at the inward radial connection; exterior remains alpha1.
    alpha=np.minimum(np.maximum((rim_width+1.-depth[target])/inner_fade,0.),1.).astype(np.float32)
    alpha[(extension|synthetic)[target]]=1.
    copied=proposals[target]
    original=target_rgb.reshape(-1,3)[idx].astype(np.float32)
    out.reshape(-1,3)[idx]=np.rint(np.clip(original*(1.-alpha[:,None])+copied*alpha[:,None],0,255)).astype(np.uint8)
    assert np.array_equal(out[~target],target_rgb[~target]) and not out[~roi].any()
    assert np.array_equal(out[forbidden],target_rgb[forbidden])
    stats={'method':'geometric_synthetic_D_and_outer_rim_same_parent_local_interior_texture_guided_join',
        'source_coordinate_frame':'immutable_actual012_output_pixels',
        'target_before_frame':'post_final_D_geometry_completion_output_pixels',
        'rim_width_px':rim_width,'source_circle_clearance_px':source_circle_clearance,
        'inner_connection_fade_px':inner_fade,'outer_edge_alpha':1.,'target_selection_uses_brightness':False,
        'source_selection_uses_brightness':False,'requested_pixels':int(requested.sum()),
        'refresh_pixels':int(target.sum()),'protected_CFG_overlap_pixels':int((requested&forbidden).sum()),
        'source_pool_pixels':int(source.sum()),'full_proposal_pixels':int((alpha==1).sum()),'final_RGB_exact_source_copy':False,
        'inner_fade_pixels':int((alpha<1).sum()),'patch_candidate_edges':[33,17,13,9,5],
        'candidate_locality':'source-center distance <= nearest eligible center distance +16px; nearest512 candidates',
        'blend_formula':'uint8(rint(clip(beforeRGB*(1-alpha)+source_guided_proposalRGB*alpha,0,255)))',
        'mask_membership_changed':False,'no_brightness_gain_or_offset':True,
        'synthetic_D_target_pixels':int((synthetic&requested).sum()),
        'unresolved_pixels':int(unresolved.sum()),'source_component_assignment':'nearest original baseD 8connected component within same owner; if no fully-safe5px patch, nearest eligible5px center component within same owner',
        'fallback_pixels':sum(r['requested_pixels'] for r in records if r.get('nearest_component_fallback')),
        'fallback_records':sum(bool(r.get('nearest_component_fallback')) for r in records),
        'source_guided_join':True,'normal_boundary_gradient_used':False,
        'records':records,'_source_flat_indices':src.astype(np.int32),'_alpha':alpha,
        '_source_pool':source,'_proposal_rgb':copied,'_assigned_component':assigned_component,
        '_base_component':base_component,'_unresolved_mask':unresolved}
    return out,target,stats

