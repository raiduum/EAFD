"""Geometry-only donor edge exclusion for terminal D boundary texture."""
from pathlib import Path
import hashlib
import math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from eafd_synthesis.confidence_inputs import transform_native_component


def source_guard(input_root, metadata, base_owner, masks, output_clearance_px=24.):
    root=Path(input_root).resolve()
    result=np.zeros(base_owner.shape,bool); rows=[]
    parents=sorted((c for c in metadata['contributions'] if c['factor']=='D'),key=lambda c:c['contribution_id'])
    for owner,parent in enumerate(parents):
        # Placement metadata identifies the primary factor, which need not be D.
        # The contribution binds the actual D mask and the selected whole D components.
        placement=parent['placement'];refs=parent['source_refs']
        images={};pins=[]
        for key in ('ROI_ref','score_evidence_mask_ref'):
            r=refs[key];p=(root/r['path']).resolve()
            if root not in p.parents:raise ValueError('Donor path escapes input bundle')
            b=p.read_bytes()
            if len(b)!=r['bytes'] or hashlib.sha256(b).hexdigest()!=r['sha256']:
                raise ValueError('Donor raw pin mismatch')
            images[key]=np.array(Image.open(p).convert('L'))>0;pins.append(dict(r))
        native_roi=images['ROI_ref'];native_D=images['score_evidence_mask_ref']
        if native_D.shape != native_roi.shape or np.any(native_D & ~native_roi):
            raise ValueError('D source mask shape or ROI membership mismatch')
        labels,count=ndi.label(native_D,structure=np.ones((3,3),np.uint8))
        ids=parent['selected_factor_component_ids']
        if (not isinstance(ids,list) or not ids or
                any(isinstance(i,bool) or not isinstance(i,int) or not 1<=i<=count for i in ids) or
                len(ids)!=len(set(ids))):
            raise ValueError('Invalid selected whole D component IDs')
        selected=np.isin(labels,ids)
        if (parent['source_factor_component_count'] != count or
                parent['source_full_mask_pixels'] != int(native_D.sum()) or
                parent['source_selected_pixels'] != int(selected.sum()) or
                placement['selected_factor_component_ids']['D'] != ids):
            raise ValueError('Selected D component inventory differs from contribution')
        # Test selected support before clearance: exclusion of an edge pixel must
        # not hide a clipped selected component. Unselected components are ignored.
        x0,y0,x1,y1=placement['transform']['original_bbox_xyxy']
        if int(selected[y0:y1,x0:x1].sum()) != int(selected.sum()):
            raise ValueError('Source crop slices a selected source component')
        scale=float(placement['scale']);clearance=output_clearance_px/scale
        if not math.isfinite(clearance) or clearance<0:
            raise ValueError('Invalid D source clearance')
        # Zero padding explicitly includes image edges in distance-to-exterior.
        distance=ndi.distance_transform_edt(np.pad(native_roi,1))[1:-1,1:-1]
        safe_native=selected & native_roi & (distance>=clearance)
        safe=transform_native_component(safe_native,placement,base_owner.shape)
        safe &= (base_owner==owner) & masks['D'] & ~(masks['C']|masks['F']|masks['G'])
        result |= safe
        rows.append({'owner':owner,'parent_contribution_id':parent['contribution_id'],
                     'donor_key':parent['donor_key'],'native_ROI_clearance_pixels':clearance,
                     'requested_output_clearance_pixels':output_clearance_px,
                     'native_safe_D_pixels':int(safe_native.sum()),'output_safe_D_pixels':int(safe.sum()),
                     'source_raw_refs':pins,'selected_factor_component_ids':list(ids),
                     'source_factor_component_count':int(count),'source_full_D_pixels':int(native_D.sum()),
                     'selected_native_D_pixels':int(selected.sum()),
                     'selection_scope':'contribution_selected_whole_8_connected_D_components',
                     'criterion':'selected native D membership and geometric original ROI clearance; no brightness threshold'})
    return result,rows
