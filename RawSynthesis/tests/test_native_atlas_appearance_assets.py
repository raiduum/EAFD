from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eafd_raw_synthesis.assets import (
    ASSET_BANK_SCHEMA_VERSION,
    SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
    SURFACE_ATLAS_MANIFEST_POLICY,
    _specimen_low_frequency_reference,
    _whole_specimen_atlas_arrays,
    asset_bank_fingerprint,
    build_asset_bank,
    native_atlas_appearance_attestation,
)
from eafd_raw_synthesis.color import extract_relative_log_appearance, srgb_to_linear
from eafd_raw_synthesis.config import load_config
from eafd_raw_synthesis.errors import InputContractError
from eafd_raw_synthesis.indexer import index_raw_folder
from eafd_raw_synthesis.records import AssetRecord
from eafd_raw_synthesis.utils import sha256_file, stable_digest
from helpers import write_complete_sample


NATIVE_FIELDS = (
    "native_relative_log_luminance",
    "native_relative_log_chroma",
    "native_appearance_support",
)


class NativeAtlasAppearanceAssetTests(unittest.TestCase):
    @staticmethod
    def _source() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        y, x = np.indices((173, 211))
        specimen = ((x-105)/98)**2 + ((y-86)/78)**2 <= 1
        rgb = np.full((173, 211, 3), 165, dtype=np.uint8)
        rgb[:, :, 1] = 150 + (x % 11).astype(np.uint8)
        c = specimen & (x == 106) & (y > 24) & (y < 145)
        rgb[c] = [39, 43, 35]
        f = specimen & (x > 55) & (x < 150) & (y > 30) & (y < 135)
        g = f & (y > 70)
        d = g & (x < 85)
        return rgb, specimen, {"C": c, "F": f, "G": g, "D": d}

    @staticmethod
    def _encode(rgb, specimen, masks, normalized_size=32):
        return _whole_specimen_atlas_arrays(
            rgb, specimen, masks, normalized_size=normalized_size,
            feather_pixels=2.0, epsilon=1e-4, shadow_chroma_floor=0.02,
        )

    def test_native_fields_exact_relative_encoding_and_unchanged_C_geometry(self):
        rgb, specimen, masks = self._source()
        snapshots = (rgb.copy(), specimen.copy(), {k:v.copy() for k,v in masks.items()})
        arrays, (x0,y0,x1,y1) = self._encode(rgb, specimen, masks)
        source = srgb_to_linear(rgb[y0:y1,x0:x1])
        roi = specimen[y0:y1,x0:x1]
        support = np.logical_or.reduce(list(masks.values()))[y0:y1,x0:x1] & roi
        reference = _specimen_low_frequency_reference(source, roi)
        expected_l, expected_c = extract_relative_log_appearance(
            source, reference, support, epsilon=1e-4, shadow_chroma_floor=0.02,
        )
        np.testing.assert_array_equal(arrays[NATIVE_FIELDS[0]], expected_l.astype(np.float16))
        np.testing.assert_array_equal(arrays[NATIVE_FIELDS[1]], expected_c.astype(np.float16))
        np.testing.assert_array_equal(arrays[NATIVE_FIELDS[2]], support.astype(np.uint8))
        np.testing.assert_array_equal(arrays['native_c_geometry_mask'], masks['C'][y0:y1,x0:x1])
        self.assertGreater(arrays[NATIVE_FIELDS[0]].shape[0], 32)
        self.assertEqual(arrays['relative_log_luminance'].shape, (32,32))
        for key in NATIVE_FIELDS[:2]:
            self.assertEqual(arrays[key].dtype, np.float16)
            self.assertTrue(np.isfinite(arrays[key]).all())
            self.assertTrue(np.all(arrays[key][~support] == 0))
        np.testing.assert_array_equal(rgb, snapshots[0])
        np.testing.assert_array_equal(specimen, snapshots[1])
        for key in masks: np.testing.assert_array_equal(masks[key], snapshots[2][key])

    def test_native_appearance_independent_of_normalized_preview_size(self):
        rgb, specimen, masks = self._source()
        a, box_a = self._encode(rgb, specimen, masks, normalized_size=32)
        b, box_b = self._encode(rgb, specimen, masks, normalized_size=80)
        self.assertEqual(box_a, box_b)
        for key in (*NATIVE_FIELDS, 'native_c_geometry_mask'):
            np.testing.assert_array_equal(a[key],b[key])
        # The native one-pixel dark line has not been encoded from the blurred
        # low-resolution preview: it retains its original relative contrast.
        self.assertLess(float(a[NATIVE_FIELDS[0]].min()), float(a['relative_log_luminance'].min()) - 0.5)

    def test_photographic_background_cannot_change_native_appearance(self):
        rgb, specimen, masks = self._source()
        dark, bright = rgb.copy(), rgb.copy()
        dark[~specimen] = [0,0,0]
        bright[~specimen] = [255,0,255]
        a,_ = self._encode(dark,specimen,masks)
        b,_ = self._encode(bright,specimen,masks)
        for key in NATIVE_FIELDS: np.testing.assert_array_equal(a[key],b[key])

    def test_native_support_clips_semantic_exterior_without_changing_C_plane(self):
        rgb, specimen, masks = self._source()
        masks['F'][:] = True  # Defensively enforce ROI even for a bad caller.
        a,(x0,y0,x1,y1) = self._encode(rgb,specimen,masks)
        roi = specimen[y0:y1,x0:x1]
        np.testing.assert_array_equal(a[NATIVE_FIELDS[2]],roi.astype(np.uint8))
        for key in NATIVE_FIELDS[:2]: self.assertTrue(np.all(a[key][~roi]==0))
        np.testing.assert_array_equal(a['native_c_geometry_mask'],masks['C'][y0:y1,x0:x1])

    def test_attestation_hashes_canonical_fields_policy_shape_and_content(self):
        a,_ = self._encode(*self._source())
        l,c,s = (a[k] for k in NATIVE_FIELDS)
        got = native_atlas_appearance_attestation(l,c,s)
        lhash=hashlib.sha256(l.astype('<f2').tobytes(order='C')).hexdigest()
        chash=hashlib.sha256(c.astype('<f2').tobytes(order='C')).hexdigest()
        shash=hashlib.sha256(s.tobytes(order='C')).hexdigest()
        self.assertEqual(got['native_relative_log_luminance_sha256'],lhash)
        self.assertEqual(got['native_relative_log_chroma_sha256'],chash)
        self.assertEqual(got['native_appearance_support_sha256'],shash)
        expected=stable_digest({'policy_id':SURFACE_ATLAS_NATIVE_APPEARANCE_POLICY_ID,
            'shape_hw':list(s.shape),'support_pixel_count':int(s.sum()),
            'luminance_sha256':lhash,'chroma_sha256':chash,'support_sha256':shash})
        self.assertEqual(got['native_appearance_sha256'],expected)
        # Hashes cannot depend on memory layout or machine endianness.
        self.assertEqual(got,native_atlas_appearance_attestation(
            np.asfortranarray(l.astype('>f2')), np.asfortranarray(c.astype('>f2')), np.asfortranarray(s)))
        y,x=np.argwhere(s)[0]
        l2=l.copy(); l2[y,x] += np.float16(0.25)
        self.assertNotEqual(got['native_appearance_sha256'],
            native_atlas_appearance_attestation(l2,c,s)['native_appearance_sha256'])
        c2=c.copy(); c2[y,x,0] += np.float16(0.25)
        self.assertNotEqual(got['native_appearance_sha256'],
            native_atlas_appearance_attestation(l,c2,s)['native_appearance_sha256'])
        s2=s.copy(); s2[0,0]=1  # A newly supported zero appearance pixel.
        self.assertNotEqual(got['native_appearance_sha256'],
            native_atlas_appearance_attestation(l,c,s2)['native_appearance_sha256'])
        self.assertNotEqual(got['native_appearance_sha256'],
            native_atlas_appearance_attestation(l.T,c.transpose(1,0,2),s.T)['native_appearance_sha256'])

    def test_attestation_rejects_corrupt_shape_dtype_nonfinite_support_and_leak(self):
        a,_=self._encode(*self._source()); l,c,s=(a[k] for k in NATIVE_FIELDS)
        cases=[]
        cases.append((l,c[:,:,:2],s,'SHAPE_INVALID'))
        cases.append((l.astype(np.float32),c,s,'DTYPE_INVALID'))
        lbad=l.copy(); lbad[0,0]=np.nan; cases.append((lbad,c,s,'NONFINITE'))
        cbad=c.copy(); cbad[0,0,0]=np.inf; cases.append((l,cbad,s,'NONFINITE'))
        sbad=s.copy(); sbad[0,0]=2; cases.append((l,c,sbad,'SUPPORT_NOT_BINARY'))
        lbad=l.copy(); lbad[0,0]=1; cases.append((lbad,c,s,'OUTSIDE_SUPPORT'))
        cbad=c.copy(); cbad[0,0,0]=1; cases.append((l,cbad,s,'OUTSIDE_SUPPORT'))
        for ll,cc,ss,message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(InputContractError,message):
                    native_atlas_appearance_attestation(ll,cc,ss)

    @staticmethod
    def _build_bank(root):
        masks={k:np.zeros((96,96),dtype=bool) for k in 'CFGD'}
        masks['C'][10,35:61]=True
        masks['F'][12:84,12:84]=True
        masks['G'][20:76,20:76]=True
        masks['D'][28:68,28:68]=True
        write_complete_sample(root,'-20_1_1',factor_masks=masks)
        before={p:sha256_file(p) for p in root.rglob('*') if p.is_file()}
        config=load_config(); config['assets']['normalized_size']=64
        bank=build_asset_bank(index_raw_folder(root,config=config),output_root=root/'bank',config=config)
        return bank,before

    def test_v12_bank_aliases_share_one_attested_payload_factor_patch_stays_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bank,before=self._build_bank(root)
            self.assertEqual(ASSET_BANK_SCHEMA_VERSION,'eafd.factor_asset_bank.v12')
            self.assertEqual(bank['schema_version'],ASSET_BANK_SCHEMA_VERSION)
            self.assertEqual(bank['surface_atlas_geometry'],SURFACE_ATLAS_MANIFEST_POLICY)
            atlases=[r for r in bank['assets'] if r['asset_kind']=='surface_atlas']
            self.assertEqual({r['primary_factor'] for r in atlases},set('FGD'))
            self.assertEqual(len({r['path'] for r in atlases}),1)
            self.assertEqual(len({r['sha256'] for r in atlases}),1)
            with np.load(root/'bank'/atlases[0]['path']) as z:
                att=native_atlas_appearance_attestation(*(z[k] for k in NATIVE_FIELDS))
            for r in atlases:
                rec=AssetRecord.from_dict(r)
                self.assertEqual(rec.to_dict(),r)
                for key,val in att.items(): self.assertEqual(getattr(rec,key),val)
            patches=[r for r in bank['assets'] if r['asset_kind']=='factor_patch']
            self.assertTrue(patches)
            for r in patches:
                rec=AssetRecord.from_dict(r)
                self.assertEqual(rec.native_appearance_policy_id,'not_applicable')
                self.assertEqual(rec.native_appearance_shape_hw,(0,0))
                self.assertEqual(rec.native_appearance_support_pixel_count,0)
                self.assertEqual(rec.native_appearance_sha256,hashlib.sha256(b'').hexdigest())
                with np.load(root/'bank'/r['path']) as z:
                    self.assertTrue(set(NATIVE_FIELDS).isdisjoint(z.files))
            for p,digest in before.items(): self.assertEqual(sha256_file(p),digest)

    def test_native_metadata_required_and_bound_into_bank_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank,_=self._build_bank(Path(tmp))
            r=next(r for r in bank['assets'] if r['asset_kind']=='surface_atlas')
            for key in ['native_appearance_policy_id','native_appearance_shape_hw',
                'native_appearance_support_pixel_count','native_relative_log_luminance_sha256',
                'native_relative_log_chroma_sha256','native_appearance_support_sha256','native_appearance_sha256']:
                corrupted=copy.deepcopy(r);del corrupted[key]
                with self.assertRaisesRegex(KeyError,'ASSET_V12_NATIVE_APPEARANCE_ATTESTATION_MISSING'):
                    AssetRecord.from_dict(corrupted)
            original=asset_bank_fingerprint(bank)
            changed=copy.deepcopy(bank)
            changed['assets'][0]['native_appearance_sha256']='0'*64
            self.assertNotEqual(asset_bank_fingerprint(changed),original)
            changed=copy.deepcopy(bank)
            changed['surface_atlas_geometry']['native_appearance']['policy_id']='different'
            self.assertNotEqual(asset_bank_fingerprint(changed),original)


if __name__ == '__main__': unittest.main()
