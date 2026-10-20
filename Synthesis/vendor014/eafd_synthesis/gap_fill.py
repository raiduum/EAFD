"""Nearest local fully-valid image-region quilting with exact RGB/label lineage.

Only synthetic gap assignments may be replaced. Original valid pixels and all
source patches are immutable; provisional gap RGB is never seam evidence.
"""
from __future__ import annotations

import hashlib
from typing import Mapping
import numpy as np
import scipy
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


class NearestSurfaceFillError(ValueError):
    """Input cannot support an immutable valid source-patch completion."""


def _boolean(value, shape, name):
    value = np.asarray(value)
    if value.dtype != np.bool_ or value.shape != shape:
        raise NearestSurfaceFillError(f"{name} must be bool with shape {shape}")
    return value


def _mask_sha(mask):
    return hashlib.sha256(mask.astype(np.uint8).tobytes(order="C")).hexdigest()


def _patch_policy():
    policy={'version':'nearest_local_valid_patch_quilt_v1','candidate_edges':[33,17],'edge_selection':'first_edge_with_any_fully_valid_source_square',
            'overlap_rule':'half_edge_floor','stride_rule':'half_edge_floor_plus_one',
            'target_center_grid_origin_xy':[0,0],'target_order':'ascending_center_distance_to_original_valid_then_y_then_x',
            'source_policy':'immutable_prefill_fully_valid_square','locality':'source_target_center_distance <= minimum_eligible_distance +16',
            'locality_allowance_pixels':16,'max_spatially_nearest_candidates':1024,'overlap_sample_pixels':64,'full_overlap_finalists':8,
            'source_candidate_tie':'distance_then_y_then_x','seam':'integer_capacity_4neighbor_graph_cut',
            'capacity_formula':'round(known_RGB_RMSE_i+known_RGB_RMSE_j+1)',
            'unknown_old_RGB_error':0,'hard_capacity':'2*sum_undirected_neighbor_capacities+1',
            'hard_old':'prefillvalid_or_outsideROI_or_alreadycovered_patch_border',
            'hard_new':'uncovered_originalgap','RGB_blending':False,'rescaling':False,'recursive_source_copy':False,'source_index_frame':'immutable_pre_fill_output_pixel_centers',
            'limits':['Heuristic source shortlist plus one binary seam cut, not joint globally optimal texture synthesis.',
                      'Only final gap pixels can be overwritten; immutable valid sources and original labels are preserved.']}
    return policy


def _cut_new(old, donor, gap, covered):
    """Binary graph cut; hard existing-original/outer-overlap vs uncovered gap."""
    h,w=gap.shape;n=h*w;s=n;t=n+1
    node=np.arange(n).reshape(h,w)
    error=np.sqrt(np.mean((old.astype(np.float32)-donor.astype(np.float32))**2,axis=-1))
    error[~covered] = 0.  # Missing RGB is provisional, never an observed seam cost.
    weights_h=np.rint(error[:,:-1]+error[:,1:]+1).astype(np.int64)
    weights_v=np.rint(error[:-1,:]+error[1:,:]+1).astype(np.int64)
    aa=np.concatenate([node[:,:-1].ravel(),node[:-1,:].ravel()])
    bb=np.concatenate([node[:,1:].ravel(),node[1:,:].ravel()])
    ww=np.concatenate([weights_h.ravel(),weights_v.ravel()])
    border=np.zeros((h,w),bool);border[[0,-1],:]=True;border[:,[0,-1]]=True
    force_old=(~gap)|(border&covered)
    force_new=gap&~covered
    hard=int(2*ww.sum()+1)
    oldnodes=node[force_old];newnodes=node[force_new]
    rows=np.concatenate([aa,bb,np.full(oldnodes.size,s),newnodes])
    cols=np.concatenate([bb,aa,oldnodes,np.full(newnodes.size,t)])
    data=np.concatenate([ww,ww,np.full(oldnodes.size,hard),np.full(newnodes.size,hard)])
    graph=coo_matrix((data,(rows,cols)),shape=(n+2,n+2),dtype=np.int64).tocsr()
    flow=maximum_flow(graph,s,t,method='dinic')
    residual=graph-flow.flow
    residual.data=(residual.data>0).astype(np.int8);residual.eliminate_zeros()
    reachable=breadth_first_order(residual,s,directed=True,return_predecessors=False)
    oldside=np.zeros(n+2,bool);oldside[reachable]=True
    take_new=(~oldside[:n]).reshape(h,w)&gap
    assert take_new[force_new].all() and not take_new[~gap].any()
    return take_new,int(flow.flow_value)


def _runs(mask):
    rows=[]
    for y in np.flatnonzero(mask.any(1)):
        xs=np.flatnonzero(mask[y]);breaks=np.flatnonzero(np.diff(xs)>1)
        starts=np.r_[0,breaks+1];ends=np.r_[breaks,xs.size-1]
        rows.extend([[int(y),int(xs[a]),int(xs[b]+1)] for a,b in zip(starts,ends)])
    return rows


def _quilt_copy(rgb,masks,valid,roi):
    original=rgb.copy();out=rgb.copy();final={k:masks[k].copy() for k in 'CFGD'}
    gap=roi&~valid;h,w=roi.shape;centers=None
    for edge in (33,17):
        candidate=ndi.minimum_filter(valid.astype(np.uint8),size=edge,mode='constant',cval=0)>0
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
        order=np.lexsort((candidate_x,candidate_y,d2))[:1024]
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
        # A patch can own pixels only inside its original target rectangle.
        # Later cuts can remove owners, never move them outside that rectangle.
        # Scan at most edge**2 pixels per record rather than the whole canvas;
        # translate local row runs back to the original absolute coordinates.
        x0,y0,x1,y1=record['target_bbox_xyxy']
        xa,ya,xb,yb=max(x0,0),max(y0,0),min(x1,w),min(y1,h)
        mask=owner[ya:yb,xa:xb]==record['patch_id']
        record['final_surviving_pixels']=int(mask.sum())
        record['target_runs_y_x0_x1']=[[y+ya,a+xa,b+xa] for y,a,b in _runs(mask)]
    target=np.flatnonzero(gap);src=source_map.ravel()[target]
    assert valid.ravel()[src].all()
    assert np.array_equal(out.reshape(-1,3)[target],original.reshape(-1,3)[src])
    for k in 'CFGD':assert np.array_equal(final[k].ravel()[target],masks[k].ravel()[src])
    policy = _patch_policy()
    return out,final,src,owner[gap],{'policy':policy,'patches':records,'patch_edge_pixels':edge,'patch_overlap_pixels':overlap,'patch_stride_pixels':stride,
                                  'eligible_source_patch_centers':int(centers.sum()),'gap_pixels':int(gap.sum()),
                                  'copied_factor_pixels':{k:int(final[k][gap].sum()) for k in 'CFGD'}}


def fill_nearest_surface(rgb: np.ndarray, masks: Mapping[str, np.ndarray],
                         valid: np.ndarray, roi: np.ndarray
                         ) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Complete only missing ROI with nearest-local patches and graph-cut seams.

    Fully valid 33x33 source squares are preferred; 17x17 is used only if none
    exist. No pixel rescaling or RGB blend occurs. Each final copied RGB and all
    four labels retain one immutable source index, in row-major gap order.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise NearestSurfaceFillError("rgb must be uint8 HxWx3")
    shape = rgb.shape[:2]
    if not all(shape) or shape[0] * shape[1] > np.iinfo(np.int32).max:
        raise NearestSurfaceFillError("canvas dimensions unsupported by int32 source indices")
    valid = _boolean(valid, shape, "valid")
    roi = _boolean(roi, shape, "roi")
    if not roi.any() or not valid.any():
        raise NearestSurfaceFillError("ROI and pre-fill valid source must be nonempty")
    if np.any(valid & ~roi):
        raise NearestSurfaceFillError("valid source contains pixels outside ROI")
    if set(masks) != set("CFGD"):
        raise NearestSurfaceFillError("masks must contain exactly C, F, G, D")
    source_masks = {k: _boolean(masks[k], shape, k) for k in "CFGD"}
    for k, mask in source_masks.items():
        if np.any(mask & ~valid):
            raise NearestSurfaceFillError(f"{k} contains labels outside actual pre-fill valid surface")
    if np.any(rgb[~roi]):
        raise NearestSurfaceFillError("outside-ROI RGB must already be zero")

    pre_fill_valid = valid.copy()
    targets = np.flatnonzero(roi & ~pre_fill_valid)
    if targets.size:
        out_rgb, out_masks, src_flat, owner_ids, detail = _quilt_copy(rgb, source_masks, pre_fill_valid, roi)
        selected_edge = detail['patch_edge_pixels']
        overlap, stride = detail['patch_overlap_pixels'], detail['patch_stride_pixels']
        patches = detail['patches']
        eligible_count = detail['eligible_source_patch_centers']
        ty, tx = np.unravel_index(targets, shape)
        sy, sx = np.unravel_index(src_flat, shape)
        distance = np.hypot(ty - sy, tx - sx)
        max_distance, mean_distance = float(distance.max()), float(distance.mean())
    else:
        out_rgb = rgb.copy()
        out_masks = {k: v.copy() for k, v in source_masks.items()}
        src_flat = np.empty(0, np.int32)
        selected_edge, overlap, stride = 33, 16, 17
        patches, eligible_count = [], 0
        max_distance = mean_distance = 0.
    provenance = {
        "schema": "eafd.nearest_valid_surface_completion.v3",
        "coordinate_frame": "pre_fill_output_pixel_centers",
        "method": "nearest_local_quilt_exact_copy",
        "tie_policy": "nearest_EDT_distance_then_candidate_squared_distance_y_x_stable_MSE_and_SciPy_graph_cut",
        "scipy_version": scipy.__version__, "shape_hw": list(shape),
        "patch_policy": _patch_policy(), "patch_edge_pixels": selected_edge,
        "patch_overlap_pixels": overlap, "patch_stride_pixels": stride,
        "patch_fallback_used": selected_edge != 33,
        "eligible_source_patch_centers": eligible_count,
        "patch_count": len(patches), "patches": patches,
        "target_order": "row_major_flatnonzero_ROI_and_not_pre_fill_valid",
        "source_index_dtype": "int32",
        "roi_pixels": int(roi.sum()), "pre_fill_valid_pixels": int(pre_fill_valid.sum()),
        "target_pixels": int(targets.size), "filled_pixels": int(targets.size),
        "source_unique_pixels": int(np.unique(src_flat).size),
        "max_distance_pixels": max_distance, "mean_distance_pixels": mean_distance,
        "factor_pixels_before": {k: int(v.sum()) for k, v in source_masks.items()},
        "factor_pixels_after": {k: int(v.sum()) for k, v in out_masks.items()},
        "copied_factor_pixels": {k: int(source_masks[k].ravel()[src_flat].sum()) for k in "CFGD"},
        "pre_fill_valid_RGB_sha256": hashlib.sha256(rgb[pre_fill_valid].tobytes(order="C")).hexdigest(),
        "pre_fill_masks_sha256": {k: _mask_sha(v) for k, v in source_masks.items()},
        "pre_fill_valid_sha256": _mask_sha(pre_fill_valid),
        "source_flat_indices_sha256": hashlib.sha256(src_flat.astype("<i4").tobytes()).hexdigest(),
        "RGB_and_all_factor_labels_share_source_index": True,
        "source_is_immutable_pre_fill_valid": True, "recursive_copy_performed": False,
        "original_valid_RGB_and_masks_preserved": True, "outside_ROI_unchanged": True,
        "random_source_selection": False, "new_membership_uses_source_labels_including_zero": True,
        "provisional_gap_RGB_used_for_seam_cost": False,
        "limits": ["Nearest local copied patches and cut seams may retain repetition and short transitions; numerical proof is not visual approval.",
                   "Sources reference transformed/composed output pixels, not raw native-image byte coordinates.",
                   "Source candidate shortlist and seam selection are heuristic; no globally optimal or physically realistic surface claim is made."],
        "_pre_fill_valid": pre_fill_valid, "_source_flat_indices": src_flat,
    }
    return out_rgb, out_masks, provenance
