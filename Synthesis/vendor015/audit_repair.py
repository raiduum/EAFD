"""Independent saved015 appearance audit; never generate or alter image data.

The immutable014 parent supplies labels, scores and all original source proofs.
Normal/native texture fields, context reprojection, gradient systems and D owner
gains are recomputed. Gradient joins may brighten individual old or mapped-source
pixels; those changes are reported. D owner means and gains remain bounded.
Protected CFG/nonrefresh D RGB, masks, scores and final D boundary stay immutable.
Numerical compliance is separate from visual acceptance of the repair.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

PARENT_SHA = '6f1c6cdd58bb214546449718365f32bc87e6927fb9e2fc0ceda32aed2ad4d4ad'
LUMA_INT = np.array([2126, 7152, 722], np.int64)
LUMA = np.array([.2126, .7152, .0722], np.float64)
FACTORS = 'CFGD'
BUNDLE_SHA = '59f8c7b91c9b39b65fb92e3cb7a0519bef0cadef24d847a7a284a7cd0dc765ac'
PRESERVED = ['id', 'image_class', 'seed', 'source', 'C_requested', 'scores',
    'final_score_evidence', 'score_update_proof', 'geometry', 'mask_channel_order',
    'mask_encoding', 'input_manifest_sha256']
NORMAL_POLICY = {
    'version': 'eafd.normal_appearance_join.v1',
    'normal_definition': 'ROI_and_not_any_C_F_G_D',
    'factor_geometry_seeds': ['F', 'G', 'D'], 'factor_component_connectivity': 8,
    'minimum_FGD_union_component_pixels': 64, 'normal_band_radius_pixels': 48.,
    'band_taper': 'raised_cosine_one_at_seed_zero_at_radius',
    'source_tone_estimator': 'channelwise_8x8_median_of_nearest_NORMAL_extended_RGB',
    'median_window_pixels': 8,
    'target_tone_estimator': 'normalized_Gaussian_of_source_tone_with_NORMAL_weights_only',
    'target_sigma_pixels': 16., 'target_Gaussian_truncate': 3.,
    'correction_channel_limit': 24.,
    'RGB_rule': 'rint(original_RGB_plus_bounded_tapered_tone_correction)',
    'new_RGB_endpoint_policy': 'do_not_create_new_zero_or_255_channel_endpoints',
    'factor_RGB_used_in_tone_estimation': False, 'C_boundary_used_as_seed': False,
    'new_texture_copy_or_blur_of_output_RGB': False}


CONTEXT_POLICY = {'version': 'eafd.native_clean_context_reprojection.v1',
 'source_scope': 'full_native_original_beyond_saved24px_crop',
 'native_clean_definition': 'native_ROI_and_not_any_full_C_F_G_D_score_evidence_mask',
 'target_definition': 'output_ROI_and_not_any_final_C_F_G_D',
 'patch_scope': 'patch_id_primary_and_all_selected_companion_contributions',
 'selected_component_connectivity': 8,
 'context_width_output_pixels': 48.0,
 'distance_definition': 'Euclidean_EDT_to_reconstructed_selected_patch_core_output_pixels',
 'sampling': 'inverse_existing_native_to_output_affine_then_floor(native_xy_plus0.5)',
 'source_selection': 'only_the_geometrically_nearest_reprojected_native_pixel_no_clean_neighbor_fallback',
 'source_RGB_adjustment': 'none',
 'alpha': '0.5*(1+cos(pi*distance/48))_for_0<distance<48',
 'overlap_weight': 'source_alpha_squared_divided_by_(distance_plus1)_squared',
 'overlap_proposal': 'normalized_weighted_native_RGB',
 'overlap_opacity': 'maximum_available_source_alpha',
 'RGB_rule': 'rint(before*(1-alpha)+proposal*alpha)_float32',
 'unsupported_source': 'keep_existing_RGB',
 'factor_RGB_policy': 'all_final_C_F_G_D_bytes_immutable'}

CONTEXT_POLICY_V2 = {'version': 'eafd.native_clean_context_reprojection.v2',
 'source_scope': 'full_native_original_beyond_saved24px_crop',
 'native_clean_definition': 'native_ROI_and_not_any_full_C_F_G_D_score_evidence_mask',
 'target_definition': 'output_ROI_and_not_any_final_C_F_G_D',
 'patch_scope': 'patch_id_primary_and_all_selected_companion_contributions',
 'selected_component_connectivity': 8,
 'context_width_output_pixels': 48.0,
 'distance_definition': 'Euclidean_EDT_to_reconstructed_patch_core_intersect_final_FGD',
 'sampling': 'inverse_existing_native_to_output_affine_then_floor(native_xy_plus0.5)',
 'source_selection': 'only_the_geometrically_nearest_reprojected_native_pixel_no_clean_neighbor_fallback',
 'source_RGB_adjustment': 'native_normal_texture_residual_plus_rendered_FGD_edge_tone',
 'native_normal_tone_sigma_pixels': 4.0,
 'rendered_core_tone_sigma_pixels': 6.0,
 'tone_Gaussian_truncate': 3.0,
 'tone_weights': 'source_native_clean_for_source_tone_and_patch_FGD_core_excluding_C_for_edge_tone',
 'tone_sampling': 'source_tone_at_NN_native_source_and_rendered_tone_at_nearest_eligible_core_pixel',
 'texture_residual': 'raw_native_RGB_minus_normalized_source_normal_tone',
 'residual_gamut': 'single_per_pixel_gain_in_0_to1_only_as_required_to_fit_core_edge_tone_plus_residual',
 'C_only_branches_create_context': False,
 'alpha': '0.5*(1+cos(pi*distance/48))_for_0<distance<48',
 'overlap_weight': 'source_alpha_squared_divided_by_(distance_plus1)_squared',
 'overlap_proposal': 'normalized_weighted_edge_tone_plus_gamut_safe_native_texture_residual',
 'overlap_opacity': 'maximum_available_source_alpha',
 'RGB_rule': 'rint(before*(1-alpha)+proposal*alpha)_float32',
 'unsupported_source': 'keep_existing_RGB',
 'factor_RGB_policy': 'all_final_C_F_G_D_bytes_immutable'}

NORMAL_TEXTURE_POLICY = {'version': 'normal_gap_large_local_quilt.v1',
 'target': 'ROI_and_not_prefill_valid_and_not_final_C_F_G_D',
 'source': 'immutable_input014_valid_normal_pixels',
 'source_valid_interior_clearance_px': 24.0,
 'source_factor_clearance_px': 64.0,
 'candidate_edges': [129, 97, 65, 33],
 'edge_selection': 'largest_edge_with_any_fully_eligible_source_square',
 'target_order': 'remaining_gap_minimum_distance_to_original_valid_then_row_major',
 'target_grid': False,
 'source_locality': 'eligible_center_distance_at_most_nearest_plus32px',
 'locality_allowance_px': 32.0,
 'candidate_limit': 512,
 'candidate_order': 'squared_distance_then_y_then_x',
 'overlap_sample_limit': 128,
 'full_overlap_finalists': 8,
 'source_reuse_penalty_RGB_MSE_per_mean_use': 1024.0,
 'source_reuse': 'cumulative_prior_patch_source_square_use_count_average',
 'selection': 'minimum_overlap_RGB_MSE_plus_reuse_penalty',
 'seam': '4neighbor_integer_capacity_graph_cut_gap_only',
 'unknown_RGB_cost': 0,
 'RGB_blend': False,
 'resize': False,
 'recursive_source_copy': False,
 'source_coordinate_frame': 'immutable_input014_output_pixels',
 'proof_target_order': 'row_major_flatnonzero_repair_mask'}

NORMAL_TEXTURE_GRADIENT_POLICY = {'version': 'normal_gap_large_local_quilt.v1',
 'target': 'ROI_and_not_prefill_valid_and_not_final_C_F_G_D',
 'source': 'immutable_input014_valid_normal_pixels',
 'source_valid_interior_clearance_px': 24.0,
 'source_factor_clearance_px': 64.0,
 'candidate_edges': [129, 97, 65, 33],
 'edge_selection': 'largest_edge_with_any_fully_eligible_source_square',
 'target_order': 'remaining_gap_minimum_distance_to_original_valid_then_row_major',
 'target_grid': False,
 'source_locality': 'eligible_center_distance_at_most_nearest_plus32px',
 'locality_allowance_px': 32.0,
 'candidate_limit': 512,
 'candidate_order': 'squared_distance_then_y_then_x',
 'overlap_sample_limit': 128,
 'full_overlap_finalists': 8,
 'source_reuse_penalty_RGB_MSE_per_mean_use': 1024.0,
 'source_reuse': 'cumulative_prior_patch_source_square_use_count_average',
 'selection': 'minimum_overlap_RGB_MSE_plus_reuse_penalty',
 'seam': '4neighbor_integer_capacity_graph_cut_gap_only',
 'unknown_RGB_cost': 0,
 'RGB_blend': 'normal_gap_source_gradient_Poisson_joining',
 'resize': False,
 'recursive_source_copy': False,
 'gradient': 'symmetric_available_source_neighbor_derivatives_average_only_in_clean_source_pool',
 'solver_domain': 'original_normal_gap_4connected_components_with_normal_ROI_neighbors_only',
 'solver_boundary': 'immutable_current014_normal_pixels_outside_gap',
 'solver_screen': '0_if_component_has_fixed_normal_neighbor_else0.001_to_exact_copied_source_RGB',
 'solver': 'float64_CG_rtol1e-6_atol1e-6_maxiter3000_initial_exact_source_RGB',
 'output_rule': 'uint8(clip(rint(float32_CG_proposal),0,255))',
 'source_coordinate_frame': 'immutable_input014_output_pixels',
 'proof_target_order': 'row_major_flatnonzero_repair_mask'}

D_NORMAL_BRIDGE_POLICY = {'version': 'post_D_normal_band_bridge.v2',
 'target': 'all_NORMAL_within_width_of_authorized_refreshed_pure_D',
 'width_pixels': 12.0,
 'D_seed': 'authorized_refresh_mask_and_D_and_not_C_F_G',
 'operator_neighbors': 'ROI_NORMAL_or_pure_D_only_C_F_G_excluded',
 'normal_guidance': 'current_input_normal_RGB_i_minus_current_input_normal_RGB_j',
 'D_boundary_guidance': 'opposite_adjacent_normal_RGB_minus_current_normal_RGB_else_zero',
 'fixed_boundary': 'current_final_D_RGB_and_outside_target_normal_RGB',
 'outside_ROI': 'no_flux_excluded_edges',
 'screen': '0_if_target4CC_has_fixed_eligible_neighbor_else0.001_to_input_RGB',
 'solver': 'float64_CG_rtol1e-6_atol1e-6_maxiter1500_x0_input_RGB',
 'final_RGB': 'uint8(clip(rint(float32_proposal),0,255))',
 'all_factor_RGB': 'byte_immutable',
 'original_valid_RGB': 'may_change_only_inside_authorized12px_NORMAL_band'}

def require(value, message):
    if not value:
        raise ValueError(message)


def pin(path):
    path = Path(path); raw = path.read_bytes()
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def checked(root, ref):
    root = Path(root).resolve(); rel = Path(ref['path'])
    require('..' not in rel.parts, 'Parent-relative traversal is forbidden')
    path = (root / rel).resolve()
    require(root in path.parents, 'Bound file escapes its permitted root')
    got = pin(path)
    require(all(got[k] == ref[k] for k in ('sha256', 'bytes')), 'Raw pin mismatch: ' + str(path))
    return path


def image(path, mode):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def boolean(value, shape, name):
    require(isinstance(value, np.ndarray) and value.dtype == np.bool_ and value.shape == shape,
            name + ' must be bool in the native output frame')
    return value


def array(value, dtype, shape, name):
    require(isinstance(value, np.ndarray) and value.dtype == np.dtype(dtype) and value.shape == shape,
            name + ' has an invalid dtype or shape')
    if np.issubdtype(value.dtype, np.floating):
        require(np.isfinite(value).all(), name + ' contains nonfinite values')
    return value


def equal(a, b, name):
    require(np.array_equal(a, b), name + ' differs')


def close(a, b, name):
    require(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12), name + ' differs')


def boundary(v, roi):
    result = np.zeros_like(roi)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        differing = (v[a] != v[b]) & roi[a] & roi[b]
        result[a] |= differing; result[b] |= differing
    return result


def audit_normal_gradient(before,target,normal_roi,pool,src,proof,stats,source_rgb=None,constant_screen=None):
    """Independently apply the declared 4-neighbor operator to saved float32 RGB."""
    y,x=np.nonzero(target);n=len(y);h,w=target.shape
    proposal=array(proof['proposal_rgb'],np.float32,(n,3),'Normal gradient proposal')
    screen=array(proof['solver_screen_weights'],np.float32,(n,),'Normal gradient screen weights')
    if not n:
        require(stats=={'channels':[],'unavailable_source_derivative_edges':0,'unanchored_components':0},'Empty normal gradient solver record differs')
        return {'status':'PASS','relative_residual_saved_float32':[],'target_components':0}
    index=np.full(target.shape,-1,np.int32);index[target]=np.arange(n)
    source_rgb=before if source_rgb is None else source_rgb
    nh,nw=pool.shape
    require(source_rgb.shape==pool.shape+(3,), 'Gradient source frame mismatch')
    sy,sx=np.unravel_index(src,pool.shape);values=source_rgb.reshape(-1,3)[src].astype(np.float64)
    degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64);neighborsum=np.zeros((n,3),np.float64)
    fixed=np.zeros(n,bool);unavailable=0;guidance_hash=hashlib.sha256()
    for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
        qy,qx=y+dy,x+dx;inside=(qy>=0)&(qy<h)&(qx>=0)&(qx<w)
        ids=np.flatnonzero(inside);qy,qx=qy[ids],qx[ids]
        allow=normal_roi[qy,qx];ids,qy,qx=ids[allow],qy[allow],qx[allow]
        degree[ids]+=1;neighbor=index[qy,qx];unknown=neighbor>=0
        fixed[ids[~unknown]]=True;rhs[ids[~unknown]]+=before[qy[~unknown],qx[~unknown]]
        neighborsum[ids[unknown]]+=proposal[neighbor[unknown]].astype(np.float64)
        guide=np.zeros((len(ids),3),np.float64);counts=np.zeros(len(ids),np.float64)
        py,px=sy[ids]+dy,sx[ids]+dx;good=(py>=0)&(py<nh)&(px>=0)&(px<nw)
        safe=np.flatnonzero(good);good[safe]&=pool[py[safe],px[safe]]
        guide[good]+=values[ids[good]]-source_rgb[py[good],px[good]];counts[good]+=1
        z=np.flatnonzero(unknown);nid=neighbor[z];py,px=sy[nid]-dy,sx[nid]-dx
        good=(py>=0)&(py<nh)&(px>=0)&(px<nw);safe=np.flatnonzero(good);good[safe]&=pool[py[safe],px[safe]]
        use=z[good];guide[use]+=source_rgb[py[good],px[good]].astype(np.float64)-values[nid[good]];counts[use]+=1
        unavailable+=int((counts==0).sum());guide/=np.maximum(counts[:,None],1.)
        rhs[ids]+=guide;guidance_hash.update(guide.astype('<f8').tobytes())
    labels,total=ndi.label(target,ndi.generate_binary_structure(2,1));cc=labels[target]
    anchored=np.zeros(total+1,bool);anchored[cc[fixed]]=True
    expected_screen=(np.where(anchored[cc],0.,.001) if constant_screen is None else np.full(n,constant_screen)).astype(np.float32)
    equal(screen,expected_screen,'Normal gradient independent anchored-component screen')
    rhs+=screen.astype(np.float64)[:,None]*values
    residual=proposal.astype(np.float64)*(degree+screen.astype(np.float64))[:,None]-neighborsum-rhs
    relative=[float(np.linalg.norm(residual[:,ch])/max(np.linalg.norm(rhs[:,ch]),1.)) for ch in range(3)]
    require(all(np.isfinite(v) and v<=2e-5 for v in relative),'Normal saved gradient proposal violates independent residual tolerance2e-5')
    require(stats['source_gradient_sha256']==guidance_hash.hexdigest()
            and stats['unavailable_source_derivative_edges']==unavailable
            and stats['unanchored_components']==int((~anchored[1:]).sum())
            and stats['target_components_4connected']==total,'Normal gradient boundary/source counts or hash differ')
    require(len(stats['channels'])==3,'Normal gradient channels missing')
    for ch,row in enumerate(stats['channels']):
        require(row['channel']==ch and type(row['iterations']) is int and 0<=row['iterations']<=3000,'Normal gradient solver iteration record invalid')
        close(row['relative_residual_saved_float32'],relative[ch],'Normal independent saved residual')
        require(np.isfinite(row['relative_residual_float64']) and row['relative_residual_float64']<=1.0001e-6,
                'Normal reported float64 solve did not meet declared convergence')
    return {'status':'PASS','relative_residual_saved_float32':relative,'residual_tolerance':2e-5,
            'target_components':total,'unanchored_components':int((~anchored[1:]).sum()),
            'source_gradient_sha256':guidance_hash.hexdigest(),
            'scope':'Independent operator/residual for saved float32 proposal; no independent rerun of CG iterations.'}


def audit_normal_texture(before,masks,roi,valid,proof,stats):
    gradient=stats['policy'].get('RGB_blend')=='normal_gap_source_gradient_Poisson_joining'
    require(stats['schema']=='eafd.normal_gap_texture_repair.v1'
            and stats['policy']==(NORMAL_TEXTURE_GRADIENT_POLICY if gradient else NORMAL_TEXTURE_POLICY),
            'Normal texture policy mismatch')
    boolean(valid,roi.shape,'Prefill valid'); require(not (valid&~roi).any(),'Prefill valid escapesROI')
    union=np.logical_or.reduce([masks[f] for f in FACTORS]);target=roi&~valid&~union
    factor_distance=ndi.distance_transform_edt(~union) if union.any() else np.full(roi.shape,np.inf)
    valid_distance=ndi.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    pool=roi&valid&(factor_distance>=64.)&(valid_distance>=24.)
    equal(boolean(proof['repair_mask'],roi.shape,'Normal texture repair'),target,'Normal texture exact gap target')
    equal(boolean(proof['source_pool'],roi.shape,'Normal texture source pool'),pool,'Normal texture clearance source pool')
    n=int(target.sum());idx=np.flatnonzero(target)
    src=array(proof['source_flat_indices'],np.int32,(n,),'Normal texture source indices')
    patchids=array(proof['patch_ids'],np.int32,(n,),'Normal texture patch owners')
    require(((src>=0)&(src<roi.size)).all() and pool.ravel()[src].all(),'Normal texture mapped source outside valid NORMAL pool')
    records=stats['patches'];require([r['patch_id'] for r in records]==list(range(len(records))),'Normal texture patch IDs invalid')
    require(not n or ((patchids>=0)&(patchids<len(records))).all(),'Normal texture pixel lacks declared patch')
    edge=0;centers=np.empty((0,2),np.int64)
    if n:
        h,w=roi.shape;sat=np.pad(pool.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
        for e in [129,97,65,33]:
            if min(h,w)<e:continue
            counts=sat[e:,e:]-sat[:-e,e:]-sat[e:,:-e]+sat[:-e,:-e]
            centers=np.column_stack(np.nonzero(counts==e*e))+e//2
            if len(centers):edge=e;break
        require(edge>0,'Normal texture has no fully qualified source square')
        tree=cKDTree(centers)
    require(stats['patch_edge']==edge and stats['source_centers']==len(centers),'Normal texture largest available patch differs')
    fullsrc=np.full(roi.size,-1,np.int32);fullsrc[idx]=src
    fullids=np.full(roi.size,-1,np.int32);fullids[idx]=patchids
    seen=np.zeros_like(roi);use=np.zeros(roi.shape,np.int64)
    for r in records:
        e=r['edge'];require(e==edge,'Normal texture record patch size differs')
        tb=r['target_bbox_xyxy'];sb=r['source_bbox_xyxy']
        require(len(tb)==len(sb)==4 and all(type(x) is int for x in tb+sb),'Normal texture bbox is not integer')
        x0,y0,x1,y1=tb;sx0,sy0,sx1,sy1=sb;half=edge//2
        require(x1-x0==y1-y0==sx1-sx0==sy1-sy0==edge,'Normal texture patch resized')
        cx,cy=x0+half,y0+half;sx,sy=sx0+half,sy0+half
        require(0<=cx<roi.shape[1] and 0<=cy<roi.shape[0] and 0<=sx0<sx1<=roi.shape[1]
                and 0<=sy0<sy1<=roi.shape[0],'Normal texture patch bounds differ')
        require(pool[sy0:sy1,sx0:sx1].all(),'Normal texture full source square contains excluded pixels')
        nearest=float(tree.query([cy,cx],k=1)[0]);radius=nearest+32.
        close(r['nearest_eligible_center_distance'],nearest,'Normal texture nearest source distance')
        selected_distance=math.hypot(sx-cx,sy-cy);close(r['chosen_center_distance'],selected_distance,'Normal texture chosen distance')
        candidates=centers[np.asarray(tree.query_ball_point([cy,cx],radius+1e-7),np.int64)]
        d2=(candidates[:,0]-cy)**2+(candidates[:,1]-cx)**2;keep=d2<=radius*radius+1e-9
        candidates=candidates[keep];d2=d2[keep];rank=np.lexsort((candidates[:,1],candidates[:,0],d2))[:512]
        shortlisted=candidates[rank]
        require(((shortlisted[:,0]==sy)&(shortlisted[:,1]==sx)).any(),'Normal texture source outside deterministic local shortlist')
        require(r['local_candidates']==len(candidates) and r['evaluated_candidates']==len(rank),'Normal texture source candidate counts differ')
        close(r['source_mean_prior_uses'],float(use[sy0:sy1,sx0:sx1].mean()),'Normal texture source reuse mean')
        use[sy0:sy1,sx0:sx1]+=1
        piece=np.zeros_like(roi);previous=None
        for run in r['target_runs_y_x0_x1']:
            require(isinstance(run,list) and len(run)==3 and all(type(x) is int for x in run),'Invalid normal texture final run')
            y,a,b=run
            require(0<=y<roi.shape[0] and 0<=a<b<=roi.shape[1] and y0<=y<y1 and x0<=a<b<=x1,'Normal texture run outside canvas/patch')
            require(previous is None or (y,a)>(previous[0],previous[1]),'Normal texture runs not in canonical order')
            require(previous is None or y!=previous[0] or a>previous[2],'Normal texture row runs overlap or are not maximal')
            require(target[y,a:b].all() and not seen[y,a:b].any(),'Normal texture run overlaps or leaves target')
            piece[y,a:b]=True;seen[y,a:b]=True;previous=run
        equal(piece.ravel(),fullids==r['patch_id'],'Normal texture final patch run/ID equality')
        y,x=np.nonzero(piece);expected=(y+sy0-y0)*roi.shape[1]+x+sx0-x0
        equal(fullsrc[np.flatnonzero(piece)],expected,'Normal texture unscaled source translation')
        require(r['final_surviving_pixels']==len(x) and len(x)<=r['initial_assigned_pixels']<=edge*edge
                and r['initial_assigned_pixels']>0,'Normal texture assignment counts differ')
    equal(seen,target,'Normal texture final gap coverage partition')
    out=before.copy();out[target]=before.reshape(-1,3)[src]
    gradient_check=None
    if gradient:
        gradient_check=audit_normal_gradient(before,target,roi&~union,pool,src,proof,stats['solver'])
        proposal=proof['proposal_rgb'];out[target]=np.clip(np.rint(proposal),0,255).astype(np.uint8)
        equal(array(proof['applied_delta_rgb'],np.int16,(n,3),'Normal gradient delta'),
            out[target].astype(np.int16)-before[target].astype(np.int16),'Normal gradient RGB replay delta')
        require(stats['proposal_gamut_clipped_pixels']==int(np.any((proposal<0)|(proposal>255),axis=1).sum()),'Normal gradient gamut count differs')
    expected={'status':('PASS_NORMAL_GAP_TEXTURE_GRADIENT_JOIN' if gradient else 'PASS_EXACT_NORMAL_GAP_QUILT') if n else 'NO_NORMAL_GAP','patch_count':len(records),
        'repair_pixels':n,'source_pool_pixels':int(pool.sum()),'unique_source_pixels':int(np.unique(src).size),
        'changed_pixels':int(np.any(out!=before,axis=-1).sum()),'immutable_input_RGB_sha256':sha(before),
        'output_RGB_sha256':sha(out),'pre_fill_valid_sha256':sha(valid),'source_pool_sha256':sha(pool),
        'factor_RGB_before_sha256':sha(before[union]),'factor_RGB_after_sha256':sha(out[union]),
        'mask_sha256':{f:sha(masks[f]) for f in FACTORS},'all_masks_unchanged':True,
        'all_factor_RGB_preserved':True,'outside_original_gap_unchanged':True}
    require(all(stats[k]==v for k,v in expected.items()),'Normal texture source/protection/hash claims differ')
    return out,{'status':'PASS','repair_pixels':n,'changed_pixels':expected['changed_pixels'],
        'source_pool_pixels':int(pool.sum()),'patches':len(records),'source_coordinate_frame':'immutable_input014_output_pixels',
        'full_source_squares_clearances_candidate_locality_and_exact_source_map':'PASS',
        'gradient_join':gradient_check,'final_RGB_is_exact_source_copy':not gradient,
        'limits':['No raw-native Background RGB claim; source is composed immutable014 valid NORMAL.',
                  'Final source/coverage is verified; heuristic mincut or seam quality is not certified.']}


def audit_normal(before, masks, roi, valid, patches, proof, stats):
    require(stats['schema'] == 'eafd.normal_appearance_repair.v1' and stats['policy'] == NORMAL_POLICY,
            'Normal repair policy differs from the explicit bounded015 policy')
    factor = np.logical_or.reduce(list(masks.values())); normal = roi & ~factor
    require(not (valid & ~roi).any(), 'Saved prefill validity escapes ROI')
    gap = roi & ~valid; owners = np.full(roi.shape, -1, np.int32); seen = set()
    for patch in patches:
        ident = patch['patch_id']; require(type(ident) is int and ident >= 0 and ident not in seen, 'Invalid patch ID')
        seen.add(ident); copied = 0
        for run in patch['target_runs_y_x0_x1']:
            require(len(run) == 3 and all(type(x) is int for x in run), 'Invalid original patch row run')
            y, x0, x1 = run
            require(0 <= y < roi.shape[0] and 0 <= x0 < x1 <= roi.shape[1], 'Patch run leaves canvas')
            require(gap[y, x0:x1].all() and (owners[y, x0:x1] == -1).all(), 'Patch run overlaps or leaves original gap')
            owners[y, x0:x1] = ident; copied += x1-x0
        require(copied == patch['final_surviving_pixels'], 'Patch surviving count differs')
    equal(owners >= 0, gap, 'Original gap partition')
    fgd = masks['F'] | masks['G'] | masks['D']
    labels, count = ndi.label(fgd, np.ones((3, 3), np.uint8))
    areas = np.bincount(labels.ravel()); keep = areas >= 64; keep[0] = False
    interface = boundary(valid, roi); pieces = boundary(owners, roi) & gap
    factor_edges = boundary(keep[labels], roi); seed = interface | pieces | factor_edges
    equal(boolean(proof['geometry_seed_mask'], roi.shape, 'Normal seed'), seed, 'Normal seed geometry')
    distance = ndi.distance_transform_edt(~seed) if seed.any() else np.full(roi.shape, np.inf)
    repair = normal & (distance < 48.)
    equal(boolean(proof['repair_mask'], roi.shape, 'Normal repair'), repair, 'Normal authorized repair support')
    n = int(repair.sum())
    st = array(proof['source_tone_rgb'], np.float32, (n, 3), 'Normal source tone')
    tt = array(proof['target_tone_rgb'], np.float32, (n, 3), 'Normal target tone')
    taper = array(proof['taper'], np.float32, (n,), 'Normal taper')
    correction = array(proof['correction_rgb'], np.float32, (n, 3), 'Normal correction')
    delta = array(proof['applied_delta_rgb'], np.int16, (n, 3), 'Normal applied delta')
    expected = before.copy()
    headroom_count = 0
    if n:
        # Recompute both fields without importing or calling the producer.
        nearest = ndi.distance_transform_edt(~normal, return_distances=False, return_indices=True)
        extended = before[nearest[0], nearest[1]]; del nearest
        weights = normal.astype(np.float32)
        denominator = ndi.gaussian_filter(weights, 16., mode='constant', cval=0., truncate=3.)
        for ch in range(3):
            low = ndi.median_filter(extended[..., ch], size=8, mode='nearest').astype(np.float32)
            numerator = ndi.gaussian_filter(low * weights, 16., mode='constant', cval=0., truncate=3.)
            equal(st[:, ch], low[repair], 'Normal source median field')
            equal(tt[:, ch], numerator[repair] / np.maximum(denominator[repair], np.float32(1e-12)), 'Normal weighted tone field')
        expected_taper = (.5*(1.+np.cos(np.pi*distance[repair]/48.))).astype(np.float32)
        equal(taper, expected_taper, 'Normal distance taper')
        raw = np.clip(tt-st, -np.float32(24.), np.float32(24.))*taper[:, None]
        old = before[repair].astype(np.float32)
        low_room = np.where(old > 0., 1.-old, -old)
        high_room = np.where(old < 255., 254.-old, 255.-old)
        limited = np.maximum(np.minimum(raw, high_room), low_room).astype(np.float32)
        headroom_count = int(np.any(limited != raw, axis=1).sum())
        equal(correction, limited, 'Normal correction and endpoint headroom')
        expected[repair] = np.rint(old+limited).astype(np.uint8)
    equal(delta, expected[repair].astype(np.int16)-before[repair].astype(np.int16), 'Normal delta')
    require(np.max(np.abs(delta), initial=0) <= 24, 'Normal channel change exceeds24')
    equal(expected[factor], before[factor], 'Normal pass changed CFGD RGB')
    require(stats['requested_normal_pixels'] == n and stats['changed_normal_pixels'] == int(np.any(delta != 0, axis=1).sum()), 'Normal counts differ')
    require(stats['headroom_limited_pixels'] == headroom_count, 'Normal headroom count differs')
    require(stats['factor_RGB_before_sha256'] == sha(before[factor]) == stats['factor_RGB_after_sha256'], 'Normal factor RGB hash differs')
    require(stats['mask_sha256'] == {f: sha(masks[f]) for f in FACTORS}, 'Normal mask hash differs')
    require(stats['immutable_input_RGB_sha256'] == sha(before) and stats['normal_source_RGB_before_sha256'] == sha(before[normal]),
            'Normal immutable input/source RGB hash differs')
    require(stats['all_factor_RGB_bytes_preserved'] is True and stats['normal_only'] is True
            and stats['scores_recomputed'] is False and stats['damage_brightness_adjusted'] is False, 'Normal protection claim differs')
    if n:
        require(stats['correction_rgb_sha256'] == sha(correction) and stats['repair_mask_sha256'] == sha(repair), 'Normal proof hashes differ')
    return expected, {'status': 'PASS', 'repair_pixels': n, 'changed_pixels': int(np.any(delta != 0, axis=1).sum()),
                      'tone_fields_independently_recomputed': True, 'CFGD_RGB_unchanged': True}


def audit_context(before, masks, roi, bundle, baseline, proof, stats):
    """Verify native sources, selected cores, inverse NN and normalized blending."""
    from eafd_synthesis.confidence_inputs import transform_native_component
    v2 = stats['schema'] == 'eafd.native_clean_context_repair.v2'
    require(stats['schema'] in ['eafd.native_clean_context_repair.v1','eafd.native_clean_context_repair.v2']
            and stats['policy'] == (CONTEXT_POLICY_V2 if v2 else CONTEXT_POLICY), 'Context policy differs')
    canonical = json.dumps(baseline, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    require(stats['baseline_metadata_canonical_sha256'] == hashlib.sha256(canonical.encode()).hexdigest(),
            'Context baseline metadata differs')
    bundle = Path(bundle).resolve(); rawpins = {}
    def source(ref):
        rel = Path(ref['path'])
        require(not rel.is_absolute() and '\\' not in str(rel), 'Native ref must be bundle relative')
        current = bundle
        for part in rel.parts:
            current /= part
            require(not current.is_symlink(), 'Native source symlink is forbidden')
        path = checked(bundle, ref); rawpins[str(path)] = pin(path)
        return path
    factor = np.logical_or.reduce([masks[f] for f in FACTORS]); normal = roi & ~factor
    groups = {}
    for cp in baseline['contributions']:
        require(isinstance(cp['patch_id'], str) and cp['patch_id'], 'Invalid native-context patch ID')
        groups.setdefault(cp['patch_id'], []).append(cp)
    order = sorted(groups)
    require(stats['patch_order'] == order and len(stats['patches']) == len(order), 'Context patch order/count differs')
    counts = np.zeros(roi.size, np.int16)
    num = np.zeros((roi.size, 3), np.float64); den = np.zeros(roi.size, np.float64)
    opacity = np.zeros(roi.size, np.float32); requested_union = np.zeros(roi.shape, bool)
    mapping = {k:[] for k in ['target_flat_indices', 'source_native_flat_indices', 'patch_indices',
        'distance_to_patch_core', 'projection_error_px', 'source_alpha', 'source_rgb']}
    weight_parts = []
    extra_rgb = ['native_normal_low_rgb','texture_residual_rgb','core_edge_rgb','adapted_source_rgb']
    if v2:
        mapping.update({k:[] for k in extra_rgb+['core_anchor_flat_indices','residual_gamut_gain']})
    def tone_at(rgb, support, ys, xs, sigma):
        out = np.empty((len(ys),3),np.float32)
        if not len(ys): return out
        weight = support.astype(np.float32)
        denominator = ndi.gaussian_filter(weight,sigma,mode='constant',cval=0.,truncate=3.)
        require((denominator[ys,xs]>1e-12).all(),'Context tone anchor unsupported')
        for ch in range(3):
            numerator = ndi.gaussian_filter(rgb[...,ch].astype(np.float32)*weight,sigma,mode='constant',cval=0.,truncate=3.)
            out[:,ch] = numerator[ys,xs]/denominator[ys,xs]
        return np.clip(out,0.,255.).astype(np.float32)
    for i, patch_id in enumerate(order):
        cps = groups[patch_id]; refs = cps[0]['source_refs']; placement = cps[0]['placement']
        sm = read(source(refs['metadata_ref']))
        require(sm['source_key'] == cps[0]['donor_key'], 'Context native donor identity differs')
        require(sm['original_ref'] == refs['original_ref'] and sm['ROI_ref'] == refs['ROI_ref'], 'Context source refs differ')
        native = image(source(sm['original_ref']), 'RGB'); nr = image(source(sm['ROI_ref']), 'L') > 0
        require(native.shape == nr.shape+(3,) and list(nr.shape) == sm['native_shape_hw'], 'Context native shape differs')
        fmrefs = {f:sm['factor_score_evidence'][f]['mask_ref'] for f in FACTORS}
        fm = {f:image(source(fmrefs[f]), 'L') > 0 for f in FACTORS}
        require(all(m.shape == nr.shape and not (m & ~nr).any() for m in fm.values()), 'Native context mask support differs')
        clean = nr & ~np.logical_or.reduce([fm[f] for f in FACTORS])
        core = np.zeros_like(roi); selections = []; seen = set()
        for cp in cps:
            f = cp['factor']; require(f in FACTORS and f not in seen, 'Duplicate context contribution factor'); seen.add(f)
            require(cp['donor_key'] == cps[0]['donor_key'] and cp['placement'] == placement, 'Context companion placement/donor mismatch')
            require(all(cp['source_refs'][k] == refs[k] for k in ['metadata_ref','original_ref','ROI_ref'])
                    and cp['source_refs']['score_evidence_mask_ref'] == fmrefs[f], 'Context factor source binding differs')
            labels, count = ndi.label(fm[f], np.ones((3,3), bool)); ids = cp['selected_factor_component_ids']
            require(isinstance(ids, list) and ids and ids == sorted(set(ids))
                    and all(type(j) is int and 1 <= j <= count for j in ids), 'Invalid selected native component IDs')
            selected = np.isin(labels, ids)
            require(cp['source_factor_component_count'] == count and cp['source_full_mask_pixels'] == int(fm[f].sum())
                    and cp['source_selected_pixels'] == int(selected.sum())
                    and placement['selected_factor_component_ids'][f] == ids, 'Native selected mask counts differ')
            moved = transform_native_component(selected, placement, roi.shape)
            require(moved.any() and int(moved.sum()) == cp['visible_pixels']
                    and not (moved & ~(roi & masks[f])).any(), 'Native context core replay differs')
            core |= moved
            selections.append({'contribution_id':cp['contribution_id'], 'factor':f, 'selected_component_ids':ids,
                'native_pixels':int(selected.sum()), 'transformed_pixels':int(moved.sum()), 'transformed_mask_sha256':sha(moved)})
        transform = placement['transform']; A = np.asarray(transform['source_native_to_output_affine'], np.float64)
        require(A.shape == (3,3) and np.isfinite(A).all() and np.allclose(A[2],[0,0,1],rtol=0,atol=1e-12), 'Context affine invalid')
        cropA = np.asarray(transform['source_crop_to_output_affine'], np.float64)
        x0,y0,x1,y1 = transform['original_bbox_xyxy']; offset = np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
        require(cropA.shape == (3,3) and np.allclose(A,cropA@offset,rtol=0,atol=1e-9), 'Context crop/native affine differs')
        linear = A[:2,:2]; gram = linear.T@linear
        require(abs(np.linalg.det(linear)) > 1e-12 and np.diag(gram).min()>0
                and abs(gram[0,1]) <= 1e-10*max(1.,float(np.diag(gram).max())), 'Context affine is singular/sheared')
        inverse = np.linalg.inv(A)
        corners = np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
        rounding = float(np.linalg.norm(corners@linear.T,axis=1).max())
        context_core = core & (masks['F']|masks['G']|masks['D']) if v2 else core
        tone_core = context_core & ~masks['C']
        distance = ndi.distance_transform_edt(~context_core) if context_core.any() else np.full(roi.shape,np.inf)
        requested = normal & (distance>0) & (distance<48.)
        if v2: requested &= bool(tone_core.any())
        requested_union |= requested
        ti = np.flatnonzero(requested).astype(np.int32); ty,tx = np.unravel_index(ti,roi.shape)
        sx = np.floor(inverse[0,0]*tx+inverse[0,1]*ty+inverse[0,2]+.5).astype(np.int64)
        sy = np.floor(inverse[1,0]*tx+inverse[1,1]*ty+inverse[1,2]+.5).astype(np.int64)
        h,w = nr.shape; inside = (sx>=0)&(sx<w)&(sy>=0)&(sy<h)
        in_roi = np.zeros(len(ti), bool); supported = np.zeros(len(ti), bool)
        in_roi[inside] = nr[sy[inside],sx[inside]]; supported[inside] = clean[sy[inside],sx[inside]]
        si = np.flatnonzero(supported); targets = ti[si]; xs,ys = sx[si],sy[si]
        values = native[ys,xs]; adapted = values
        if v2:
            native_low = tone_at(native,clean,ys,xs,4.)
            residual = values.astype(np.float32)-native_low
            if len(targets):
                anchors = ndi.distance_transform_edt(~tone_core,return_distances=False,return_indices=True)
                ay = anchors[0].ravel()[targets]; ax = anchors[1].ravel()[targets]; del anchors
            else: ay,ax = np.empty(0,np.int32),np.empty(0,np.int32)
            edge_tone = tone_at(before,tone_core,ay,ax,6.)
            residual_gain = np.ones(len(targets),np.float32)
            for ch in range(3):
                r = residual[:,ch]; positive = r>0; negative = r<0
                residual_gain[positive] = np.minimum(residual_gain[positive],(255.-edge_tone[positive,ch])/r[positive])
                residual_gain[negative] = np.minimum(residual_gain[negative],-edge_tone[negative,ch]/r[negative])
            residual_gain = np.clip(residual_gain,0.,1.).astype(np.float32)
            adapted = (edge_tone+residual*residual_gain[:,None]).astype(np.float32)
        d = distance.ravel()[targets].astype(np.float32)
        alpha = (.5*(1.+np.cos(np.pi*d/48.))).astype(np.float32)
        error = np.hypot(A[0,0]*xs+A[0,1]*ys+A[0,2]-tx[si], A[1,0]*xs+A[1,1]*ys+A[1,2]-ty[si])
        require((error <= rounding+1e-7).all(), 'Native NN reprojection exceeds pixel rounding bound')
        weights = alpha.astype(np.float64)**2/(d.astype(np.float64)+1.)**2
        num[targets] += weights[:,None]*adapted; den[targets] += weights
        opacity[targets] = np.maximum(opacity[targets],alpha); counts[targets] += 1
        parts = {'target_flat_indices':targets, 'source_native_flat_indices':(ys*w+xs).astype(np.int32),
            'patch_indices':np.full(len(si),i,np.int16), 'distance_to_patch_core':d,
            'projection_error_px':error.astype(np.float32), 'source_alpha':alpha, 'source_rgb':values}
        if v2:
            parts.update(native_normal_low_rgb=native_low,texture_residual_rgb=residual,
                core_anchor_flat_indices=(ay*roi.shape[1]+ax).astype(np.int32),
                core_edge_rgb=edge_tone,residual_gamut_gain=residual_gain,adapted_source_rgb=adapted)
        for k,v in parts.items(): mapping[k].append(v)
        weight_parts.append(weights)
        expected_patch = {'patch_index':i, 'patch_id':patch_id, 'donor_key':cps[0]['donor_key'],
            'source_refs':{'metadata_ref':refs['metadata_ref'],'original_ref':sm['original_ref'],'ROI_ref':sm['ROI_ref'],'factor_mask_refs':fmrefs},
            'native_shape_hw':list(nr.shape),'source_native_to_output_affine':A.tolist(),
            'placement_transform':transform,'placement_scale':placement['scale'],'placement_scale_xy':placement['scale_xy'],
            'nearest_pixel_maximum_output_rounding_distance_px':rounding,'selected_contributions':selections,
            'core_pixels':int(core.sum()),'core_sha256':sha(core),'native_clean_pixels':int(clean.sum()),
            'requested_normal_context_pixels':len(ti),'supported_normal_context_pixels':len(si),
            'unsupported_native_image_bounds_pixels':int((~inside).sum()),'unsupported_native_ROI_pixels':int((inside&~in_roi).sum()),
            'excluded_native_factor_pixels':int((in_roi&~supported).sum()),
            'supported_full_native_pixels_beyond_saved_crop':int(((xs<x0)|(xs>=x1)|(ys<y0)|(ys>=y1)).sum()),
            'maximum_actual_projection_error_px':float(error.max(initial=0.)), 'native_source_RGB_adjusted':False}
        if v2:
            expected_patch.update(context_core_pixels=int(context_core.sum()),context_core_sha256=sha(context_core),
                tone_core_pixels=int(tone_core.sum()),tone_core_sha256=sha(tone_core),native_source_RGB_adjusted=True,
                native_texture_residual_gain_min=float(residual_gain.min(initial=1.)),
                native_texture_gamut_limited_pixels=int((residual_gain<1.).sum()))
        require(stats['patches'][i] == expected_patch, 'Context per-patch provenance or measurements differ')
    for k, parts in mapping.items():
        expected = np.concatenate(parts,axis=0) if parts else np.empty((0,3) if k=='source_rgb' or k in extra_rgb else (0,),
            dtype={'patch_indices':np.int16,'source_rgb':np.uint8,'target_flat_indices':np.int32,'source_native_flat_indices':np.int32,'core_anchor_flat_indices':np.int32}.get(k,np.float32))
        equal(array(proof[k],expected.dtype,expected.shape,'Context '+k),expected,'Context independent '+k)
    repair = (den>0).reshape(roi.shape); n = int(repair.sum()); targets = np.flatnonzero(repair)
    equal(boolean(proof['repair_mask'],roi.shape,'Context repair'),repair,'Context supported-normal union')
    weights = np.concatenate(weight_parts) if weight_parts else np.empty(0)
    norms = (weights/den[proof['target_flat_indices']]).astype(np.float32)
    equal(array(proof['normalized_weights'],np.float32,norms.shape,'Context normalized weights'),norms,'Context overlap normalization')
    proposal = (num[targets]/den[targets,None]).astype(np.float32); alpha = opacity[targets]
    equal(array(proof['proposal_rgb'],np.float32,(n,3),'Context proposal'),proposal,'Context source RGB blend')
    equal(array(proof['alpha'],np.float32,(n,),'Context alpha'),alpha,'Context maximum opacity')
    mixed = before[repair].astype(np.float32)*(np.float32(1.)-alpha[:,None])+proposal*alpha[:,None]
    require(np.isfinite(mixed).all() and not (mixed < -1e-5).any() and not (mixed>255.00001).any(),'Context blend outside RGB gamut')
    out = before.copy(); out[repair] = np.rint(mixed).astype(np.uint8)
    delta = out[repair].astype(np.int16)-before[repair].astype(np.int16)
    equal(array(proof['applied_delta_rgb'],np.int16,(n,3),'Context delta'),delta,'Context final RGB delta')
    equal(out[factor],before[factor],'Context protected CFGD RGB')
    expected_stats = {'status':'PASS_NATIVE_CONTEXT_REPROJECTION_CORE_IMMUTABLE' if n else 'NO_SUPPORTED_CONTEXT',
        'immutable_input_RGB_sha256':sha(before),'output_RGB_sha256':sha(out),
        'factor_RGB_before_sha256':sha(before[factor]),'factor_RGB_after_sha256':sha(out[factor]),
        'mask_sha256':{f:sha(masks[f]) for f in FACTORS},'requested_normal_context_union_pixels':int(requested_union.sum()),
        'supported_normal_context_union_pixels':n,'unsupported_normal_context_union_pixels':int((requested_union&~repair).sum()),
        'changed_normal_pixels':int(np.any(delta!=0,axis=1).sum()),'multiple_supported_patch_pixels':int((counts>1).sum()),
        'maximum_supported_patches_at_pixel':int(counts.max(initial=0)),
        'maximum_absolute_RGB_channel_change':int(np.abs(delta).max(initial=0)),
        'all_factor_RGB_bytes_preserved':True,'all_masks_unchanged':True,'scores_recomputed':False}
    require(all(stats[k] == v for k,v in expected_stats.items()), 'Context declared counts/hashes/protection differ')
    for ref in rawpins.values(): require(pin(ref['path'])==ref, 'Native source changed during context audit')
    return out, {'status':'PASS','repair_pixels':n,'changed_pixels':expected_stats['changed_normal_pixels'],
        'native_source_raw_pins_checked':len(rawpins),'patches':len(order),'mapping_samples':len(proof['target_flat_indices']),
        'full_native_affine_selected_core_and_source_RGB_independently_replayed':True,
        'CFGD_RGB_unchanged':True,'context_schema':stats['schema'],
        'edge_tone_native_residual_gamut_independently_recomputed':v2}


def square_centers(pool, edge):
    """Independent summed-area partial-exemplar eligibility; copied offsets still require source membership."""
    h, w = pool.shape; half = edge//2
    if min(h, w) < edge:
        return np.empty((0, 2), np.int32)
    cumulative = np.pad(pool.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    counts = cumulative[edge:, edge:] - cumulative[:-edge, edge:] - cumulative[edge:, :-edge] + cumulative[:-edge, :-edge]
    minimum = max(9, math.ceil(.15*edge*edge))
    y, x = np.nonzero((counts >= minimum) & pool[half:h-half, half:w-half])
    return np.column_stack((y+half, x+half)).astype(np.int32)


def audit_D_v2(normal, source_rgb, final, masks, roi, payload, proof, stats, seed):
    require(stats['schema'] == 'eafd.D_irregular_same_component_quilt.v2' and stats['seed'] == seed,
            'D method/seed differs')
    require(stats['source_frame'] == 'immutable_before_terminal_D_output_pixels'
            and stats['target_frame'] == 'final014_output_pixels', 'D coordinate frame differs')
    for key in ('source_resize', 'source_blur', 'Poisson', 'recursive_source_copy', 'mask_membership_changed'):
        require(stats[key] is False, 'D method falsely declares ' + key)
    cfg = masks['C'] | masks['F'] | masks['G']
    target = boolean(payload['refresh_mask'], roi.shape, 'Parent refresh') & masks['D'] & ~cfg & roi
    repair = boolean(proof['repair_mask'], roi.shape, 'D repair')
    unresolved = boolean(proof['unresolved_mask'], roi.shape, 'D unresolved')
    equal(boolean(proof['target_mask'], roi.shape, 'D target'), target, 'D authorization')
    require(not (repair & unresolved).any() and np.array_equal(repair | unresolved, target), 'D repaired/unresolved partition differs')
    pool = boolean(payload['refresh_source_pool'], roi.shape, 'D source pool')
    owner = payload['final_owner_map']; base_owner = payload['original_base_owner_map']
    assigned = payload['refresh_assigned_component_ids']; component = payload['original_base_component_ids']
    for name, a in [('owner', owner), ('base_owner', base_owner), ('assigned', assigned), ('component', component)]:
        require(a.shape == roi.shape and np.issubdtype(a.dtype, np.integer), 'Parent D ' + name + ' invalid')
    require(not (target & (owner < 0)).any(), 'D target has no owner')
    n = int(repair.sum()); idx = np.flatnonzero(repair)
    src = array(proof['source_flat_indices'], np.int32, (n,), 'D source indices')
    require(not (src < 0).any() and not (src >= roi.size).any(), 'D source coordinate leaves frame')
    proposal = array(proof['unclamped_proposal_rgb'], np.uint8, (n, 3), 'D source RGB')
    gain = array(proof['gain'], np.float64, (n,), 'D luma gain')
    pmap = array(proof['patch_id_map'], np.int32, roi.shape, 'D patch map')
    equal(pmap >= 0, repair, 'D final patch partition')
    allowed_source = pool & roi & masks['D'] & ~cfg
    require(allowed_source.ravel()[src].all(), 'D sample comes from outside immutable pure-D pool')
    equal(owner.ravel()[idx], base_owner.ravel()[src], 'D source parent owner')
    equal(assigned.ravel()[idx], component.ravel()[src], 'D source component')
    equal(proposal, source_rgb.reshape(-1, 3)[src], 'D immutable source RGB copy')
    expected_gain = np.ones(n, np.float64)
    old_y = np.sum(normal.reshape(-1, 3)[idx].astype(np.float64) * LUMA, axis=-1)
    source_y = np.sum(proposal.astype(np.float64) * LUMA, axis=-1)
    brightness = {}
    for oi, ci in sorted(set(zip(owner[target].tolist(), assigned[target].tolist()))):
        group = target & (owner == oi) & (assigned == ci)
        selected = (owner.ravel()[idx] == oi) & (assigned.ravel()[idx] == ci)
        old_mean = float(np.sum(normal[group].astype(np.float64)*LUMA, axis=-1).mean())
        proposal_mean = float(source_y[selected].mean()) if selected.any() else None
        g = 1.
        if proposal_mean is not None and proposal_mean > old_mean:
            g = max(0., float(np.nextafter(old_mean/proposal_mean, 0.)))
        expected_gain[selected] = g
        after = np.sum(final[group].astype(np.float64)*LUMA, axis=-1)
        prior = np.sum(normal[group].astype(np.float64)*LUMA, axis=-1)
        mean_change = float(after.mean())-old_mean
        require(mean_change <= 1e-6, 'D owner/component mean luminance increased')
        brightness[(int(oi), int(ci))] = {'policy':'owner_component_uniform_gain_mean_nonincrease',
            'uniform_gain':g, 'old_target_mean_Rec709':old_mean,
            'source_proposal_mean_Rec709':proposal_mean, 'gain_applied_pixels':int(selected.sum()),
            'after_target_mean_Rec709':float(after.mean()), 'mean_target_Rec709_change':mean_change,
            'old_target_brightened_pixels':int(((after-prior)>1e-6).sum()),
            'max_old_target_Rec709_increase':float((after-prior).max())}
    equal(gain, expected_gain, 'D exact uniform owner/component Rec709 gain')
    require(((gain >= 0) & (gain <= 1)).all(), 'D source RGB gain must not exceed one')
    reconstructed = normal.copy()
    reconstructed[repair] = np.floor(proposal.astype(np.float64)*gain[:, None]).astype(np.uint8)
    equal(reconstructed, final, 'D full-frame source/gain replay')
    equal(final[unresolved], normal[unresolved], 'D unresolved RGB preservation')
    final_y = np.sum(final[repair].astype(np.float64)*LUMA, axis=-1)
    source_delta = final_y-source_y; target_delta = final_y-old_y
    require(not n or source_delta.max() <= 1e-6, 'D mapped source pixel became brighter')
    metrics = {'old_target_brightened_pixels':int((target_delta>1e-6).sum()),
        'max_target_Rec709_luma_increase':float(target_delta.max()) if n else 0.,
        'mean_target_Rec709_luma_change':float(target_delta.mean()) if n else 0.,
        'max_group_mean_Rec709_luma_increase':max((r['mean_target_Rec709_change'] for r in brightness.values()), default=0.),
        'max_mapped_source_Rec709_luma_increase':float(source_delta.max()) if n else 0.}
    for key, value in metrics.items():
        close(stats[key], value, 'D '+key)
    require(stats['method'] == 'adaptive_irregular_exemplar_quilt_graph_cut_then_group_mean_nonincrease_gain'
            and stats['brightness_policy'] == 'owner_component_uniform_gain_mean_nonincrease'
            and stats['old_target_pointwise_ceiling_applied'] is False
            and stats['explicit_gain_above_one'] is False, 'D uniform-gain policy differs')
    records = stats['patches']; require([r['patch_id'] for r in records] == list(range(len(records))), 'D patch IDs invalid')
    require(not n or int(pmap.max()) < len(records), 'D patch index is not declared')
    edges = [49, 41, 33, 25, 17, 9, 5]
    require(stats['source_patch_support'] == 'same-owner/component center plus >=max(9,ceil(.15*edge^2)) valid pixels; each copied offset separately qualified',
            'D partial source support policy differs')
    require(stats['patch_edges'] == edges and stats['candidate_locality_allowance_px'] == 32.
            and stats['candidate_limit'] == 512, 'D bounded source candidate policy differs')
    groups = {}; cache = {}
    for pair in sorted(set(zip(owner[target].tolist(), assigned[target].tolist()))):
        oi, ci = (int(x) for x in pair)
        gp = target & (owner == oi) & (assigned == ci)
        sp = allowed_source & (base_owner == oi) & (component == ci)
        available = []
        for edge in edges:
            centers = square_centers(sp, edge) if ci > 0 else np.empty((0, 2), np.int32)
            if len(centers):
                available.append(edge); cache[(oi, ci, edge)] = (sp, centers, cKDTree(centers))
        expected_status = 'REPAIRED' if available else 'UNRESOLVED_NO_SAME_OWNER_COMPONENT_PARTIAL_SOURCE'
        if available:
            require(repair[gp].all(), 'Eligible D group left unresolved')
        else:
            require(unresolved[gp].all(), 'D group with no eligible partial source patch was modified')
        groups[(oi, ci)] = {'status': expected_status, 'target_pixels': int(gp.sum()),
            'source_pool_pixels': int(sp.sum()), 'available_patch_edges': available,
            'repaired_pixels': int((gp & repair).sum())}
    require(len(stats['groups']) == len(groups), 'D group count differs')
    seen = set()
    for r in stats['groups']:
        key = (r['owner'], r['component']); require(key in groups and key not in seen, 'D group identity mismatch'); seen.add(key)
        require(all(r[k] == v for k, v in groups[key].items()), 'D group eligibility/count claim differs')
        require(r['brightness'] == brightness[key], 'D group gain/mean claim differs')
    flat_source = np.full(roi.size, -1, np.int32); flat_source[idx] = src
    for r in records:
        key = (r['owner'], r['component'], r['edge']); require(key in cache, 'D patch has no eligible partial source square')
        sp, centers, tree = cache[key]; half = r['edge']//2
        cx, cy = r['target_center_xy']; sx, sy = r['source_center_xy']
        require(all(type(x) is int for x in (cx, cy, sx, sy)), 'D patch centers must be integer pixels')
        require(0 <= cx < roi.shape[1] and 0 <= cy < roi.shape[0]
                and half <= sx < roi.shape[1]-half and half <= sy < roi.shape[0]-half, 'D patch center out of frame')
        require(sp[sy,sx] and int(sp[sy-half:sy+half+1,sx-half:sx+half+1].sum()) >= max(9,math.ceil(.15*r['edge']**2)),
                'D source center/partial square does not meet declared eligibility')
        dmin = float(tree.query([cy, cx], k=1)[0]); dist = math.hypot(sx-cx, sy-cy)
        close(r['minimum_eligible_center_distance'], dmin, 'D nearest eligible center distance')
        close(r['source_center_distance'], dist, 'D selected center distance')
        require(dist <= dmin+32.+1e-9, 'D selected source leaves declared local neighborhood')
        kth = float(np.max(tree.query([cy, cx], k=min(512, len(centers)))[0]))
        require(dist <= kth+1e-9, 'D source not among at most512 nearest candidates except equal-distance tie')
        part = pmap == r['patch_id']; y, x = np.nonzero(part)
        require((owner[part] == r['owner']).all() and (assigned[part] == r['component']).all(), 'D patch target group differs')
        require(not len(x) or (np.abs(x-cx).max() <= half and np.abs(y-cy).max() <= half), 'D patch target exceeds native square')
        expected_src = (y+sy-cy)*roi.shape[1] + x+sx-cx
        equal(flat_source[np.flatnonzero(part)], expected_src, 'D unscaled patch translation')
    require(stats['target_pixels'] == int(target.sum()) and stats['repaired_pixels'] == n
            and stats['unresolved_pixels'] == int(unresolved.sum()) and stats['clamped_pixels'] == int((gain < 1).sum()), 'D counts differ')
    require(stats['RGB_sha256_before'] == sha(normal) and stats['RGB_sha256_after'] == sha(final)
            and stats['immutable_source_RGB_sha256'] == sha(source_rgb), 'D RGB frame hashes differ')
    status = 'PASS_BOUNDED_D_APPEARANCE_REPAIR' if not unresolved.any() else 'PARTIAL_UNRESOLVED_D_SOURCE'
    require(stats['status'] == status, 'D completeness status differs')
    return {'status': 'PASS', 'target_pixels': int(target.sum()), 'repaired_pixels': n,
            'unresolved_pixels': int(unresolved.sum()), 'clamped_pixels': int((gain < 1).sum()),
            **metrics, 'uniform_gain_by_owner_component_verified':True,
            'patches': len(records), 'partial_patch_actual_pixel_source_owner_component_and_translation': 'PASS',
            'limits': ['Candidate/mincut objective optimality is not certified; provenance, eligibility and pixel replay are checked.']}


def audit_D(normal, source_rgb, final, masks, roi, payload, proof, stats, seed,
            *, input_bundle_root=None, baseline_metadata=None):
    if stats['schema'] == 'eafd.D_irregular_same_component_quilt.v2':
        return audit_D_v2(normal,source_rgb,final,masks,roi,payload,proof,stats,seed)
    gradient_mode=stats['schema']=='eafd.D_native_owner_gradient_join.v5'
    continuous=gradient_mode or stats['method']=='native_pure_D_coordinate_continuation_band_quilt'
    require(stats['schema'] in ['eafd.D_native_owner_coherent_quilt.v3','eafd.D_native_owner_gradient_join.v5'] and stats['seed']==seed,
            'Unknown D native repair schema/seed')
    require(stats['source_frame']=='immutable_native_original_RGB_pixel_centers_per_owner'
            and stats['target_frame']=='final014_output_pixels', 'Native D coordinate frame differs')
    require(input_bundle_root is not None and baseline_metadata is not None, 'Native D requires authenticated source bundle/baseline')
    root = Path(input_bundle_root).resolve(); pins = {}; banks = {}
    def source(ref):
        rel = Path(ref['path']); require(not rel.is_absolute() and '..' not in rel.parts,'Native D reference must be bundle relative')
        current = root
        for part in rel.parts:
            current /= part; require(not current.is_symlink(),'Native D source symlink forbidden')
        path=checked(root,ref); pins[str(path)]=pin(path); return path
    parents=sorted((cp for cp in baseline_metadata['contributions'] if cp['factor']=='D'),key=lambda cp:cp['contribution_id'])
    require(parents and len({c['contribution_id'] for c in parents})==len(parents),'Native D owner contributions missing/duplicated')
    for oi,cp in enumerate(parents):
        refs=cp['source_refs']; sm=read(source(refs['metadata_ref']))
        require(cp['donor_key']==sm['collection']+'/'+sm['id'],'Native D donor identity differs')
        require(sm['original_ref']==refs['original_ref'] and sm['ROI_ref']==refs['ROI_ref']
                and sm['factor_score_evidence']['D']['mask_ref']==refs['score_evidence_mask_ref'],'Native D owner refs differ')
        native=image(source(sm['original_ref']),'RGB'); nrraw=image(source(sm['ROI_ref']),'L'); nr=nrraw>0
        require(np.isin(nrraw,[0,255]).all() and native.shape==nr.shape+(3,)
                and list(nr.shape)==sm['native_shape_hw'],'Native D ROI/RGB frame invalid')
        fm={}; allrefs={'metadata_ref':refs['metadata_ref'],'original_ref':sm['original_ref'],'ROI_ref':sm['ROI_ref']}
        for f in FACTORS:
            ref=sm['factor_score_evidence'][f]['mask_ref']; raw=image(source(ref),'L')
            require(raw.shape==nr.shape and np.isin(raw,[0,255]).all(),'Native D factor frame/encoding differs')
            fm[f]=raw>0; require(not (fm[f]&~nr).any(),'Native D factor leaves nativeROI'); allrefs[f+'_mask_ref']=ref
        pool=nr&fm['D']&~(fm['C']|fm['F']|fm['G'])
        rec={'owner':oi,'parent_contribution_id':cp['contribution_id'],'donor_key':cp['donor_key'],
            'native_shape_hw':list(nr.shape),'native_full_D_pixels':int(fm['D'].sum()),
            'native_pure_D_pool_pixels':int(pool.sum()),'source_refs':allrefs,
            'scope':'same-owner original full D including unselected native components; excludes native C/F/G and outside ROI',
            'RGB_pixel_sha256':sha(native),'pure_D_pool_sha256':sha(pool)}
        banks[oi]=(native,pool,rec)
    cfg=masks['C']|masks['F']|masks['G']; owner=payload['final_owner_map']
    require(owner.shape==roi.shape and np.issubdtype(owner.dtype,np.integer),'D owner frame invalid')
    target=boolean(payload['refresh_mask'],roi.shape,'Parent D refresh')&roi&masks['D']&~cfg
    repair=boolean(proof['repair_mask'],roi.shape,'Native D repair'); unresolved=boolean(proof['unresolved_mask'],roi.shape,'Native D unresolved')
    equal(boolean(proof['target_mask'],roi.shape,'Native D target'),target,'Native D authorized target')
    require(not (repair&unresolved).any() and np.array_equal(repair|unresolved,target),'Native D target partition differs')
    owners=sorted(int(v) for v in np.unique(owner[target])); require(all(v in banks for v in owners),'Unbound native D target owner')
    require(stats['sources']==[banks[v][2] for v in owners],'Native D source provenance/counts/hash differs')
    n=int(repair.sum()); idx=np.flatnonzero(repair)
    src=array(proof['source_flat_indices'],np.int32,(n,),'Native D source indices')
    srcowners=array(proof['native_source_owner_ids'],np.int32,(n,),'Native D source owner IDs')
    equal(srcowners,owner.ravel()[idx],'Native D source/target owner preservation')
    proposal=array(proof['unclamped_proposal_rgb'],np.uint8,(n,3),'Native D RGB proposal')
    gain=array(proof['gain'],np.float64,(n,),'Native D gains')
    pmap=array(proof['patch_id_map'],np.int32,roi.shape,'Native D patch map'); equal(pmap>=0,repair,'Native D final patch partition')
    for oi in owners:
        selected=srcowners==oi; native,pool,_=banks[oi]; values=src[selected]
        require(((values>=0)&(values<pool.size)).all() and pool.ravel()[values].all(),'Native D mapped source outside pure-D pool')
        equal(proposal[selected],native.reshape(-1,3)[values],'Native D exact source RGB')
    raw_source_Y=np.sum(proposal.astype(np.float64)*LUMA,axis=-1)
    scored_proposal=proposal.astype(np.float64);gradient_checks=[]
    if gradient_mode:
        gradient=array(proof['gradient_proposal_rgb'],np.float32,(n,3),'Native D gradient proposal')
        screen=array(proof['gradient_screen'],np.float32,(n,),'Native D gradient screen')
        claimed=stats['gradient_join']
        require(claimed['domain']=='same-owner pure D only; other factors and outsideROI no flux'
            and claimed['fixed_boundary']=='immutable input014 same-owner pure D outside authorizedrepair'
            and claimed['guidance']=='average available native pure-D forward/reverse neighbor derivatives; missing both means0'
            and claimed['screen']=='constant0.05 toward raw mapped native RGB for every target pixel'
            and claimed['solver']=='float64 CG rtol1e-6 atol1e-6 maxiter3000; stored float32','Native D gradient policy differs')
        solvedowners=sorted(int(v) for v in np.unique(srcowners))
        require([r['owner'] for r in claimed['owners']]==solvedowners,'Native D solver owners differ')
        for oi,r in zip(solvedowners,claimed['owners']):
            selected=srcowners==oi;native,pool,_=banks[oi];domain=roi&masks['D']&~cfg&(owner==oi)
            check=audit_normal_gradient(normal,repair&(owner==oi),domain,pool,src[selected],
                {'proposal_rgb':gradient[selected],'solver_screen_weights':screen[selected]},r,source_rgb=native,constant_screen=.05)
            gradient_checks.append(dict(check,owner=oi))
        scored_proposal=np.clip(gradient.astype(np.float64),0,255)
    expected_gain=np.ones(n,np.float64); proposed_Y=np.sum(scored_proposal*LUMA,axis=-1)
    records=stats['patches']; require([r['patch_id'] for r in records]==list(range(len(records))),'Native D patch IDs invalid')
    require(not n or int(pmap.max())<len(records),'Native D undeclared patch')
    require([r['owner'] for r in stats['groups']]==owners,'Native D group identities differ')
    edges=[65,49,33,25,17,13,9,5]; choices={}; means=[]; brightness=[];tone_centers={};tone_mean_maps={}
    for oi,r in zip(owners,stats['groups']):
        native,pool,_=banks[oi]; g=target&(owner==oi); selected=srcowners==oi
        available={}
        h,w=pool.shape
        integral=np.pad(pool.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
        for edge in edges:
            if min(h,w)<edge: continue
            counts=integral[edge:,edge:]-integral[:-edge,edge:]-integral[edge:,:-edge]+integral[:-edge,:-edge]
            centers=np.column_stack(np.nonzero(counts==edge*edge))+edge//2
            if len(centers): available[edge]=centers
        expected={'owner':oi,'target_pixels':int(g.sum()),'source_pool_pixels':int(pool.sum()),
            'available_patch_edges':list(available),'eligible_centers_by_edge':{str(e):len(c) for e,c in available.items()},
            'status':'REPAIRED' if available else 'UNRESOLVED_NO_WHOLE_NATIVE_PURE_D_5PX_PATCH',
            'repaired_pixels':int(g.sum()) if available else 0,
            'patches':sum(p['owner']==oi for p in records)}
        if available:
            edge=next((e for e,c in available.items() if len(c)>=64),next(iter(available)))
            expected.update(selected_patch_edge=edge,selected_edge_eligible_centers=len(available[edge]))
            choices[oi]=(edge,len(available[edge]))
            if continuous:
                meanmap=ndi.uniform_filter(np.sum(native.astype(np.float64)*LUMA,axis=-1),size=edge,mode='constant',cval=0.)
                allcenters=available[edge]; patchmeans=meanmap[allcenters[:,0],allcenters[:,1]]
                reference=float(np.sum(normal[g].astype(np.float64)*LUMA,axis=-1).mean())
                differences=np.abs(patchmeans-reference);rank=min(63,len(differences)-1)
                limit=max(8.,float(np.partition(differences,rank)[rank]));eligible=allcenters[differences<=limit]
                expected.update(tone_reference_Rec709=reference,tone_distance_limit=limit,tone_eligible_centers=len(eligible),
                    tone_policy='native patch mean nearest old owner mean; 8 gray tolerance enlarged only to retain up to64 centers',
                    texture_orientation='native identity for all patches',
                    continuation_policy='source-coordinate-contiguous candidates preferred when eligible and overlapping')
                tone_centers[oi]=set(map(tuple,eligible.tolist()));tone_mean_maps[oi]=meanmap;choices[oi]=(edge,len(eligible))
            require(repair[g].all(),'Native D eligible owner left unresolved')
        else: require(unresolved[g].all(),'Native D unsupported owner changed')
        require(all(r[k]==v for k,v in expected.items()),'Native D source eligibility/selected patch counts differ')
        beforeY=np.sum(normal[g].astype(np.float64)*LUMA,axis=-1); afterY=np.sum(final[g].astype(np.float64)*LUMA,axis=-1)
        old_mean=float(beforeY.mean()); proposal_mean=float(proposed_Y[selected].mean()) if selected.any() else None
        gg=1. if proposal_mean is None or proposal_mean<=old_mean else max(0.,float(np.nextafter(old_mean/proposal_mean,0.)))
        expected_gain[selected]=gg; after_mean=float(afterY.mean()); meanchange=after_mean-old_mean; means.append(meanchange)
        require(meanchange<=1e-6,'Native D owner mean luminance increased')
        br={'policy':'owner_uniform_gain_mean_nonincrease','uniform_gain':gg,'old_target_mean_Rec709':old_mean,
            ('gradient_proposal_mean_Rec709' if gradient_mode else 'native_proposal_mean_Rec709'):proposal_mean,'gain_applied_pixels':int(selected.sum()),
            'after_target_mean_Rec709':after_mean,'mean_target_Rec709_change':meanchange,
            'old_target_brightened_pixels':int(((afterY-beforeY)>1e-6).sum()),'max_old_target_Rec709_increase':float((afterY-beforeY).max())}
        require(r['brightness']==br,'Native D owner gain/mean claim differs'); brightness.append(br)
        unique,reuse=np.unique(src[selected],return_counts=True)
        require(r['unique_source_pixels']==len(unique) and r['max_final_source_pixel_reuse']==int(reuse.max(initial=0)),
                'Native D final source reuse claim differs')
        require(r['max_cumulative_source_pixel_reuse']>=r['max_final_source_pixel_reuse'],'Native D cumulative reuse below final reuse')
    equal(gain,expected_gain,'Native D uniform owner gain formula'); require(((gain>=0)&(gain<=1)).all(),'Native D gain >1 or negative')
    reconstructed=normal.copy(); reconstructed[repair]=np.floor(scored_proposal*gain[:,None]).astype(np.uint8)
    equal(final,reconstructed,'Native D exact rotated source/gain replay')
    flatmap=np.full(roi.size,-1,np.int32);flatmap[idx]=src;prior_offsets={}
    for r in records:
        oi=r['owner']; require(oi in choices and r['edge']==choices[oi][0],'Native D patch owner/edge selection differs')
        edge=r['edge']; half=edge//2; native,pool,_=banks[oi]; nh,nw=pool.shape
        cx,cy=r['target_center_xy'];sx,sy=r['native_source_center_xy'];k=r['quarter_turns_ccw'];flip=r['flip_lr']
        require(all(type(v) is int for v in (cx,cy,sx,sy,k)) and 0<=k<4 and type(flip) is bool,'Native D patch integer/orientation invalid')
        require(0<=cx<roi.shape[1] and 0<=cy<roi.shape[0] and 0<=sx<nw and 0<=sy<nh,'Native D patch center bounds invalid')
        continuation=False
        if continuous:
            continuation=r['coordinate_continuation_candidate']
            require(type(continuation) is bool and k==0 and flip is False,'Native D continuity/orientation mismatch')
            require(r['source_patch_membership']==('used_offsets_only' if continuation else 'full_square'),'Native D source membership policy differs')
        if continuation:
            require(pool[sy,sx] and (sx-cx,sy-cy) in prior_offsets.get(oi,set()),'Native D continuation has no prior same-owner coordinate mapping')
        else:
            require(half<=sx<nw-half and half<=sy<nh-half and pool[sy-half:sy+half+1,sx-half:sx+half+1].all(),
                    'Native D full source square contains excluded/outside pixels')
            if continuous:
                require((sy,sx) in tone_centers[oi],'Native D seed center fails source-tone eligibility')
                close(r['source_patch_mean_Rec709'],tone_mean_maps[oi][sy,sx],'Native D seed patch mean')
        prior_offsets.setdefault(oi,set()).add((sx-cx,sy-cy))
        part=pmap==r['patch_id']; y,x=np.nonzero(part)
        require((owner[part]==oi).all() and (np.abs(y-cy)<=half).all() and (np.abs(x-cx)<=half).all(),'Native D patch target footprint invalid')
        if continuous:
            qy,qx=y+sy-cy,x+sx-cx
            require(((qy>=0)&(qy<nh)&(qx>=0)&(qx<nw)).all(),'Native D continuation copied offset outside original')
            expected_indices=qy*nw+qx
        else:
            yy,xx=np.mgrid[sy-half:sy+half+1,sx-half:sx+half+1];square=np.rot90(yy*nw+xx,k)
            if flip:square=np.fliplr(square)
            expected_indices=square[y-cy+half,x-cx+half]
        equal(flatmap[np.flatnonzero(part)],expected_indices,'Native D quarterturn/flip/no-resize pixel mapping')
        require(r['sampled_source_center_count']==min(256,choices[oi][1]) and r['assigned_pixels']>=len(x)
                and 0<r['assigned_pixels']<=edge*edge,'Native D candidate/assignment count invalid')
    finalY=np.sum(final[repair].astype(np.float64)*LUMA,axis=-1);beforeY=np.sum(normal[repair].astype(np.float64)*LUMA,axis=-1)
    delta=finalY-beforeY;source_delta=finalY-raw_source_Y
    if not gradient_mode:require(not n or source_delta.max()<=1e-6,'Mapped native D RGB became brighter')
    metrics={'old_target_brightened_pixels':int((delta>1e-6).sum()),'max_target_Rec709_luma_increase':float(delta.max()) if n else 0.,
        'mean_target_Rec709_luma_change':float(delta.mean()) if n else 0.,'max_owner_mean_Rec709_luma_increase':max(means,default=0.),
        'max_mapped_source_Rec709_luma_increase':float(source_delta.max()) if n else 0.}
    if gradient_mode:
        metrics['mapped_source_brightened_pixels']=int((source_delta>1e-6).sum())
        require(stats['source_pointwise_luma_ceiling_applied'] is False,'Native D wrongly claims a raw-source pointwise ceiling')
    for key,v in metrics.items():close(stats[key],v,'Native D '+key)
    require(stats['target_pixels']==int(target.sum()) and stats['repaired_pixels']==n and stats['unresolved_pixels']==int(unresolved.sum())
            and stats['clamped_pixels']==int((gain<1).sum()) and stats['changed_RGB_pixels']==int(np.any(final!=normal,axis=-1).sum()),'Native D counts differ')
    require(stats['candidate_edges']==edges and stats['edge_selection']=='largest full-pure-D edge with at least64 centers; otherwise largest available edge'
            and stats['candidate_center_limit']==256 and stats['orientation_candidates']==(1 if continuous else 8),'Native D source selection policy differs')
    require(stats['brightness_policy']=='owner_uniform_gain_mean_nonincrease' and stats['RGB_sha256_before']==sha(normal)
            and stats['RGB_sha256_after']==sha(final),'Native D gain/frame policy mismatch')
    require(stats['Poisson'] is gradient_mode,'Native D gradient operation declaration differs')
    for key in ['native_source_resize','source_blur','recursive_source_copy','mask_membership_changed',
                'old_target_pointwise_ceiling_applied','component_mean_ceiling_applied','explicit_gain_above_one','fixed_target_grid_used']:
        require(stats[key] is False,'Native D invalid claim: '+key)
    status='PASS_BOUNDED_D_APPEARANCE_REPAIR' if not unresolved.any() else 'PARTIAL_UNRESOLVED_D_SOURCE'
    require(stats['status']==status,'Native D status mismatch')
    for ref in pins.values():require(pin(ref['path'])==ref,'Native D source changed during independent audit')
    return {'status':'PASS','D_schema':stats['schema'],'target_pixels':int(target.sum()),'repaired_pixels':n,
        'unresolved_pixels':int(unresolved.sum()),'clamped_pixels':int((gain<1).sum()),'patches':len(records),**metrics,
        'native_source_raw_pins_checked':len(pins),'native_owner_full_pure_D_and_oriented_patch_replay':'PASS',
        'owner_uniform_gain_checked':True,'component_restriction_applied':False,
        'gradient_join':gradient_checks,'raw_source_pointwise_luma_ceiling_applied':not gradient_mode,
        'limits':['Native source components can differ within the authenticated owner; source score/confidence metadata remains unchanged.',
            'Stochastic candidate quality or mincut optimality is not certified; source eligibility and final pixel replay are checked.']}


def audit_D_normal_bridge(before,masks,roi,valid,refresh,proof,stats):
    require(stats['schema']=='eafd.post_D_normal_band_bridge.v2' and stats['policy']==D_NORMAL_BRIDGE_POLICY,
            'Post-D normal bridge policy differs')
    union=np.logical_or.reduce([masks[f] for f in FACTORS]);cfg=masks['C']|masks['F']|masks['G']
    normal=roi&~union;pureD=roi&masks['D']&~cfg
    seed=boolean(refresh,roi.shape,'Bridge authorized refresh')&pureD
    distance=ndi.distance_transform_edt(~seed) if seed.any() else np.full(roi.shape,np.inf)
    target=normal&(distance<=12.)
    equal(boolean(proof['D_seed_mask'],roi.shape,'Bridge D seed'),seed,'Post-D exact authorized D seed')
    equal(boolean(proof['repair_mask'],roi.shape,'Bridge target'),target,'Post-D all NORMAL12px support')
    y,x=np.nonzero(target);n=len(y);h,w=roi.shape
    proposal=array(proof['proposal_rgb'],np.float32,(n,3),'Post-D bridge proposal')
    screen=array(proof['solver_screen_weights'],np.float32,(n,),'Post-D bridge screen')
    delta=array(proof['applied_delta_rgb'],np.int16,(n,3),'Post-D bridge delta')
    degree=np.zeros(n,np.float64);rhs=np.zeros((n,3),np.float64);neighbor_sum=np.zeros((n,3),np.float64)
    fixed=np.zeros(n,bool);gh=hashlib.sha256();d_edges=0;zero_guidance=0;normal_edges=0;unanchored=0;relative=[]
    if n:
        ids=np.full(roi.shape,-1,np.int32);ids[target]=np.arange(n);values=before[target].astype(np.float64)
        domain=normal|pureD
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            qy,qx=y+dy,x+dx;inside=(qy>=0)&(qy<h)&(qx>=0)&(qx<w)
            ii=np.flatnonzero(inside);qy,qx=qy[ii],qx[ii];eligible=domain[qy,qx]
            ii,qy,qx=ii[eligible],qy[eligible],qx[eligible]
            degree[ii]+=1;neighbor=ids[qy,qx];unknown=neighbor>=0;fixed[ii[~unknown]]=True
            rhs[ii[~unknown]]+=before[qy[~unknown],qx[~unknown]]
            neighbor_sum[ii[unknown]]+=proposal[neighbor[unknown]].astype(np.float64)
            damage=pureD[qy,qx];guide=np.zeros((len(ii),3),np.float64);ordinary=~damage
            guide[ordinary]=values[ii[ordinary]]-before[qy[ordinary],qx[ordinary]].astype(np.float64)
            normal_edges+=int(ordinary.sum());dj=np.flatnonzero(damage);d_edges+=len(dj)
            opposite_y,opposite_x=y[ii[dj]]-dy,x[ii[dj]]-dx
            usable=(opposite_y>=0)&(opposite_y<h)&(opposite_x>=0)&(opposite_x<w)
            safe=np.flatnonzero(usable);usable[safe]&=normal[opposite_y[safe],opposite_x[safe]]
            use=dj[usable];guide[use]=before[opposite_y[usable],opposite_x[usable]].astype(np.float64)-values[ii[use]]
            zero_guidance+=int((~usable).sum());rhs[ii]+=guide;gh.update(guide.astype('<f8').tobytes())
        labels,total=ndi.label(target,ndi.generate_binary_structure(2,1));cc=labels[target]
        anchored=np.zeros(total+1,bool);anchored[cc[fixed]]=True;unanchored=int((~anchored[1:]).sum())
        expected_screen=np.where(anchored[cc],0.,.001).astype(np.float32)
        equal(screen,expected_screen,'Post-D bridge independent component screen')
        rhs+=screen.astype(np.float64)[:,None]*values
        residual=proposal.astype(np.float64)*(degree+screen.astype(np.float64))[:,None]-neighbor_sum-rhs
        relative=[float(np.linalg.norm(residual[:,ch])/max(np.linalg.norm(rhs[:,ch]),1.)) for ch in range(3)]
        require(all(np.isfinite(v) and v<=2e-5 for v in relative),'Post-D normal bridge independent residual exceeds2e-5')
    solver=stats['solver'];require(len(solver['channels'])==(3 if n else 0),'Post-D bridge solver channel count differs')
    for ch,row in enumerate(solver['channels']):
        require(row['channel']==ch and type(row['iterations']) is int and 0<=row['iterations']<=1500,'Post-D bridge solver iteration invalid')
        close(row['relative_residual_saved_float32'],relative[ch],'Post-D bridge saved residual')
        require(np.isfinite(row['relative_residual_float64']) and row['relative_residual_float64']<=1.0001e-6,
                'Post-D bridge reported float64 convergence failed')
    require(solver['unanchored_components']==unanchored and solver['guidance_sha256']==gh.hexdigest(),
            'Post-D bridge guidance/screen provenance differs')
    out=before.copy();out[target]=np.clip(np.rint(proposal),0,255).astype(np.uint8)
    equal(delta,out[target].astype(np.int16)-before[target].astype(np.int16),'Post-D bridge exact RGB delta')
    equal(out[union],before[union],'Post-D bridge all CFGD RGB protection')
    equal(out[~target],before[~target],'Post-D bridge outside authorized NORMAL band protection')
    expected={'status':'PASS_NORMAL_ONLY_POST_D_BRIDGE' if n else 'NO_ELIGIBLE_NORMAL_D_GAP',
        'repair_pixels':n,'target_original_gap_pixels':int((target&~valid).sum()),
        'target_original_valid_pixels':int((target&valid).sum()),
        'D_seed_pixels':int(seed.sum()),'changed_pixels':int(np.any(out!=before,axis=-1).sum()),
        'gamut_clipped_pixels':int(np.any((proposal<0)|(proposal>255),axis=1).sum()),
        'D_boundary_edges':d_edges,'normal_gradient_edges':normal_edges,'D_boundary_zero_guidance_edges':zero_guidance,
        'input_RGB_sha256':sha(before),'output_RGB_sha256':sha(out),'pre_fill_valid_sha256':sha(valid),
        'factor_RGB_before_sha256':sha(before[union]),'factor_RGB_after_sha256':sha(out[union]),
        'mask_sha256':{f:sha(masks[f]) for f in FACTORS},'factor_RGB_unchanged':True,'valid_normal_RGB_may_change_within_band':True,
        'all_masks_unchanged':True,'scores_recomputed':False,'proof_order':'rowmajor_flatnonzero_repair_mask'}
    require(all(stats[k]==v for k,v in expected.items()),'Post-D normal bridge measurements or protection claims differ')
    return out,{'status':'PASS','repair_pixels':n,'changed_pixels':expected['changed_pixels'],'D_seed_pixels':int(seed.sum()),
        'relative_residual_saved_float32':relative,'residual_tolerance':2e-5,'guidance_sha256':gh.hexdigest(),
        'all_CFGD_and_outside_authorized_NORMAL_band_RGB_unchanged':True,'width_pixels':12.,
        'target_original_gap_pixels':expected['target_original_gap_pixels'],
        'target_original_valid_pixels':expected['target_original_valid_pixels'],
        'scope':'Saved float32 proposal independently checked against NORMAL/D boundary operator; CG iterations not rerun.'}


def audit_one(job):
    parent, output, entry, row, bundle = job; parent, output = Path(parent), Path(output)
    started = time.monotonic(); sid = row['id']
    try:
        mp = checked(parent, entry['metadata_ref']); old = read(mp)
        stage = (parent/entry['stage_roots']['terminal013']).resolve()
        require(parent in stage.parents, 'Parent selected stage escapes014')
        names = ['image.png', 'masks_rgba.png', 'ROI.png', 'before_terminal_D.png',
                 'terminal_D_completion.npz', 'parent012/gap_completion.npz', 'parent012/metadata.json']
        source = {name: checked(stage, old['artifact_refs'][name]) for name in names}
        baseline_stage = (parent/entry['stage_roots']['baseline011']).resolve()
        require(parent in baseline_stage.parents, 'Baseline stage escapes014')
        baseline_path = checked(baseline_stage, entry['stage_entries']['baseline011']['metadata_ref'])
        baseline = read(baseline_path)
        parent_pins = [pin(mp),pin(baseline_path)]+[pin(source[n]) for n in names]
        newpath = checked(output, row['metadata_ref']); new = read(newpath); target = newpath.parent
        require(target == output/'samples'/sid, 'New sample namespace differs')
        require(new['schema'] == 'eafd.appearance_refinement015.v1', 'New schema differs')
        require(new['parent_metadata_ref'] == pin(mp) and new['parent_refs'] == parent_pins, 'New parent source bindings differ')
        require(all(new[k] == old[k] for k in PRESERVED), 'Mask/score/source metadata authority changed')
        require(row['scores'] == new['scores'] and row['normal'] == new['repair']['normal']
                and row['normal_texture'] == new['repair']['normal_texture'] and row['context'] == new['repair']['context'] and row['D'] == new['repair']['D']
                and row['D_normal_bridge']==new['repair']['D_normal_bridge'], 'Manifest row differs from sample metadata')
        artifacts = {name: checked(output, ref) for name, ref in new['artifact_refs'].items()}
        for name, p in artifacts.items(): require(p == target/name, 'New artifact bound to wrong sample')
        for name in ('before.png', 'masks_rgba.png', 'parent_metadata.json', 'image.png', 'repair_proof.npz', 'changed.png'):
            require(name in artifacts, 'Required new artifact missing: '+name)
        require(artifacts['before.png'].read_bytes() == source['image.png'].read_bytes(), 'Before RGB file is not exact parent copy')
        require(artifacts['masks_rgba.png'].read_bytes() == source['masks_rgba.png'].read_bytes(), 'Raw CFGD mask file changed')
        require(artifacts['parent_metadata.json'].read_bytes() == mp.read_bytes(), 'Raw parent metadata copy changed')
        require((output/'ROI.png').read_bytes() == source['ROI.png'].read_bytes(), 'Raw ROI changed')
        before = image(source['image.png'], 'RGB'); final = image(artifacts['image.png'], 'RGB')
        rgba = image(artifacts['masks_rgba.png'], 'RGBA'); roi = image(source['ROI.png'], 'L') > 0
        require(before.shape == final.shape == (2048, 2048, 3) and rgba.shape == (2048,2048,4), 'Output frame dimensions changed')
        require(set(np.unique(rgba)) <= {0,255} and new['mask_channel_order'] == list(FACTORS), 'Raw CFGD encoding changed')
        from eafd_synthesis.validation import _expected_circle, _D_radial_gap_mask, _D_dense_radial_gap_mask
        equal(roi, _expected_circle(), 'Fixed2048 ROI')
        masks = {f: rgba[..., i] > 0 for i, f in enumerate(FACTORS)}
        require(all(m.any() and not (m & ~roi).any() for m in masks.values()), 'CFGD absent or outsideROI')
        require(not before[~roi].any() and not final[~roi].any(), 'OutsideROI RGB must stay zero')
        cfg = masks['C'] | masks['F'] | masks['G']; union = cfg | masks['D']
        equal(final[cfg], before[cfg], 'Protected CFG RGB')
        with np.load(source['terminal_D_completion.npz'], allow_pickle=False) as z: payload = {k:z[k].copy() for k in z.files}
        with np.load(source['parent012/gap_completion.npz'], allow_pickle=False) as z: valid = z['pre_fill_valid'].copy()
        with np.load(artifacts['repair_proof.npz'], allow_pickle=False) as z: proof = {k:z[k].copy() for k in z.files}
        parent012 = read(source['parent012/metadata.json'])
        normalproof = {k[7:]:v for k,v in proof.items() if k.startswith('normal_') and not k.startswith('normal_texture_')}
        textureproof = {k[15:]:v for k,v in proof.items() if k.startswith('normal_texture_')}
        Dproof = {k[2:]:v for k,v in proof.items() if k.startswith('D_') and not k.startswith('D_normal_bridge_')}
        bridgeproof={k[16:]:v for k,v in proof.items() if k.startswith('D_normal_bridge_')}
        contextproof = {k[8:]:v for k,v in proof.items() if k.startswith('context_')}
        require(new['repair']['stage_order'] == ['normal_texture','normal','context','D','D_normal_bridge'], 'Appearance stage order differs')
        textured, texture_check = audit_normal_texture(before,masks,roi,valid,textureproof,new['repair']['normal_texture'])
        normal, normal_check = audit_normal(textured, masks, roi, valid, parent012['gap_completion']['patches'], normalproof, new['repair']['normal'])
        context, context_check = audit_context(normal, masks, roi, bundle, baseline, contextproof, new['repair']['context'])
        repaired_D=context.copy();Drepair=boolean(Dproof['repair_mask'],roi.shape,'D intermediate repair')
        nD=int(Drepair.sum());Dgain=array(Dproof['gain'],np.float64,(nD,),'D intermediate gain')
        Dproposal=array(Dproof['gradient_proposal_rgb'],np.float32,(nD,3),'D intermediate gradient proposal')
        repaired_D[Drepair]=np.floor(np.clip(Dproposal.astype(np.float64),0,255)*Dgain[:,None]).astype(np.uint8)
        D_check = audit_D(context, image(source['before_terminal_D.png'], 'RGB'), repaired_D, masks, roi,
                          payload, Dproof, new['repair']['D'], int(old['seed'])+15000,
                          input_bundle_root=bundle, baseline_metadata=baseline)
        bridge_output,bridge_check=audit_D_normal_bridge(repaired_D,masks,roi,valid,payload['refresh_mask']&masks['D'],
            bridgeproof,new['repair']['D_normal_bridge'])
        equal(final,bridge_output,'Final post-D normal bridge complete RGB replay')
        allowed_D = payload['refresh_mask'] & masks['D'] & ~cfg
        equal(final[masks['D'] & ~allowed_D], before[masks['D'] & ~allowed_D], 'D outside authorized refresh')
        lumadiff = (final.astype(np.int64)-before.astype(np.int64)) @ LUMA_INT
        require(int(lumadiff[masks['D']].sum()) <= 0, 'Whole D mean luminance increased')
        changed = np.any(final != before, axis=-1); indices = np.flatnonzero(changed).astype(np.int32)
        equal(array(proof['changed_flat_indices'], np.int32, indices.shape, 'Changed indices'), indices, 'Exact changed-index support')
        delta = array(proof['RGB_delta'], np.int16, (len(indices),3), 'Saved RGB delta')
        actual_delta = final.reshape(-1,3)[indices].astype(np.int16)-before.reshape(-1,3)[indices].astype(np.int16)
        equal(delta, actual_delta, 'Saved RGB delta')
        replay = before.reshape(-1,3).astype(np.int16); replay[indices] += delta
        require(((replay >= 0) & (replay <= 255)).all(), 'Delta replay overflowsuint8')
        equal(replay.astype(np.uint8).reshape(before.shape), final, 'Exact full-frame delta replay')
        equal(image(artifacts['changed.png'], 'L') > 0, changed, 'Changed preview')
        allowed = textureproof['repair_mask'] | normalproof['repair_mask'] | contextproof['repair_mask'] | Dproof['repair_mask'] | bridgeproof['repair_mask']
        require(not (changed & ~allowed).any(), 'RGB changed outside independently authorized supports')
        digital, ds = _D_radial_gap_mask(masks['D'])
        dense, dns = _D_dense_radial_gap_mask(masks['D'], reference_mask=masks['D'])
        require(not digital.any() and not dense.any() and ds['gap_pixels'] == dns['gap_pixels'] == 0, 'Final D outer boundary gap is nonzero')
        claims = new['repair']; actual = {'changed_pixels':int(changed.sum()),
            'changed_normal_pixels':int((changed & ~union).sum()), 'changed_D_pixels':int((changed & masks['D']).sum()),
            'damage_luma_increase_pixels':int((lumadiff[union]>0).sum()),
            'damage_luma_max_delta':float(lumadiff[union].max()/10000),
            'D_mean_luma_delta':float(lumadiff[masks['D']].mean()/10000)}
        require(all(claims[k] == v for k,v in actual.items()), 'Repair numeric claim differs')
        require(row['changed_pixels'] == actual['changed_pixels'], 'Manifest changed count differs')
        for key in ('protected_CFG_RGB_byte_identical', 'D_outside_authorized_refresh_RGB_byte_identical',
                    'all_masks_and_scores_unchanged', 'D_dense_zero_gap', 'D_digital_zero_gap'):
            require(claims[key] is True, 'Repair protection declaration missing: '+key)
        for p in parent_pins: require(pin(p['path']) == p, 'Parent source file changed during audit')
        checked(output, row['metadata_ref'])
        for ref in new['artifact_refs'].values(): checked(output, ref)
        return {'id':sid, 'status':'PASS', 'parent_metadata_ref':pin(mp), 'metadata_ref':pin(newpath),
            'image_ref':pin(artifacts['image.png']), 'RGB_pixel_sha256':sha(final), 'normal_texture':texture_check, 'normal':normal_check, 'context':context_check, 'D':D_check, 'D_normal_bridge':bridge_check,
            **actual, 'CFGD_mask_and_score_authority_preserved':True, 'D_dense_gap_pixels':0,
            'D_digital_gap_pixels':0, 'seconds':time.monotonic()-started}
    except Exception as exc:
        return {'id':sid, 'status':'FAIL', 'error_type':type(exc).__name__, 'error':str(exc),
                'traceback':traceback.format_exc(), 'seconds':time.monotonic()-started}


def audit_dataset(parent, output, workers=4):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    require(parent != output and parent not in output.parents and output not in parent.parents, 'Parent and repair output must be separate roots')
    require(1 <= workers <= 16, 'Audit workers must be1..16')
    bound = [parent/'manifest.json', output/'manifest.json', output/'start.json', output/'actual_return.json']
    initial = [pin(p) for p in bound]
    require(initial[0]['sha256'] == PARENT_SHA, 'Only the approved exact014 parent is allowed')
    old, new, start, ret = (read(p) for p in bound)
    require(old['status'] == 'PASS_CFGD100_FINAL_D_COMPLETION_AND_SCORE_REPLAY', 'Parent100 dataset not complete')
    require(new['schema'] == 'eafd.appearance015.manifest.v1' and new['status'] == 'PASS_REQUESTED_REPAIRS_PENDING_INDEPENDENT_VISUAL_REVIEW', 'New repair generation incomplete')
    require(ret['status'] == 'PASS_COMPLETED_REQUESTED_APPEARANCE_REPAIR' and ret['actual_returncode'] == 0, 'Actual repair process did not return successfully')
    for ref in (start['source_manifest_ref'], new['source_manifest_ref']):
        require(all(ref[k] == initial[0][k] for k in ('sha256','bytes')), 'Parent manifest raw binding differs')
    oldrows = {r['id']:r for r in old['samples']}; rows = new['samples']; ids = [r['id'] for r in rows]
    require(len(ids) == len(set(ids)) and all(i in oldrows for i in ids), 'Duplicate or nonparent requested sample')
    requested = start['selected_ids']
    require(isinstance(requested, list) and len(requested) == len(set(requested)) and set(requested) == set(ids), 'Requested selection differs from repaired output')
    require(len(ids) == start['expected_samples'] == ret['samples'] > 0
            and new['counts'] == {'positive':len(ids),'negative':0}, 'Requested repair counts differ')
    require(new['masks_scores_unchanged'] is True, 'Mask/score preservation not declared')
    loaded = Path(__file__).resolve().parent
    require({'run_repair.py','appearance_normal_texture.py','appearance_normal.py','appearance_context.py','appearance_D.py','appearance_D_normal_bridge.py'} <= {Path(r['path']).name for r in start['code_refs']},
            'Producer source code pins are incomplete')
    for ref in start['code_refs']:
        local = loaded/Path(ref['path']).name
        require(all(pin(local)[k] == ref[k] for k in ('sha256','bytes')), 'Loaded repair/audit code differs from pinned producer code')
    bundle = Path(start['source_bundle_root']).resolve()
    bundle_manifest = checked(bundle, start['source_bundle_manifest_ref'])
    bundle_pin = pin(bundle_manifest)
    require(bundle_manifest == bundle/'manifest.json' and bundle_pin['sha256'] == BUNDLE_SHA, 'Native source bundle authority differs')
    jobs = [(str(parent), str(output), oldrows[r['id']], r, str(bundle)) for r in rows]
    if workers == 1:
        checked_rows = [audit_one(j) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            checked_rows = list(pool.map(audit_one, jobs))
    hashes = set()
    for r in checked_rows:
        if r['status'] == 'PASS':
            if r['RGB_pixel_sha256'] in hashes:
                r.update(status='FAIL', error='Duplicate repaired decoded RGB output')
            hashes.add(r['RGB_pixel_sha256'])
    for p, ref in zip(bound, initial): require(pin(p) == ref, 'Bound dataset record changed during audit')
    require(pin(bundle_manifest) == bundle_pin, 'Native source bundle manifest changed during audit')
    passed = [r for r in checked_rows if r['status'] == 'PASS']
    unresolved = sum(r['D']['unresolved_pixels'] for r in passed)
    return {'schema':'eafd.independent_appearance015_audit.v1',
        'status':'PASS' if len(passed) == len(ids) else 'FAIL', 'requested_samples':len(ids),
        'checked_samples':len(checked_rows), 'passed_samples':len(passed), 'failed_samples':len(ids)-len(passed),
        'unique_repaired_RGB':len(hashes), 'damage_luma_increase_pixels':sum(r['damage_luma_increase_pixels'] for r in passed),
        'mapped_native_D_brightened_pixels':sum(r['D'].get('mapped_source_brightened_pixels',0) for r in passed),
        'maximum_native_D_owner_mean_luma_delta':max((r['D'].get('max_owner_mean_Rec709_luma_increase',r['D'].get('max_group_mean_Rec709_luma_increase',0)) for r in passed),default=0),
        'unresolved_D_pixels':unresolved, 'all_requested_D_targets_repaired':unresolved == 0,
        'input_refs':initial, 'source_bundle_manifest_ref':bundle_pin, 'auditor_ref':pin(__file__), 'workers':workers, 'rows':checked_rows,
        'limits':['Pixel/source/score compliance is not visual-quality approval.',
                  'Explicit unresolved D retains original RGB and is reported; it is not counted as repaired.',
                  'Original014 source/mask/score authority is inherited without new score fitting or model inference.',
                  'Old target and mapped-native pixels may brighten after gradient joining; their actual increases are reported. Owner mean bounds and gain at most one are checked.']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--workers', type=int, default=4, choices=range(1,17)); args = ap.parse_args()
    target = args.output/'independent_QA.json'; require(not target.exists(), 'Audit receipt must be a new exclusive file')
    started = time.monotonic()
    try:
        report = audit_dataset(args.input, args.output, args.workers)
    except Exception as exc:
        report = {'schema':'eafd.independent_appearance015_audit.v1', 'status':'FAIL',
                  'error_type':type(exc).__name__, 'error':str(exc), 'traceback':traceback.format_exc(), 'auditor_ref':pin(__file__)}
    report['seconds'] = time.monotonic()-started
    with target.open('x') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False); handle.write('\n')
    print(json.dumps({'status':report['status'], 'report':str(target.resolve()), 'seconds':report['seconds']}))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
