"""Bounded adapter contracts, not another copy of the vendor algorithms."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import production_pipeline as p


class PipelineContracts(unittest.TestCase):
    def setUp(self):
        self.old = p._WORKER
        self.temp = tempfile.TemporaryDirectory(prefix='adapter019-unit-')
        self.root = Path(self.temp.name).resolve()
        (self.root/'samples').mkdir()
        p._WORKER={'root':self.root,'config':{'seed':101,'positive_count':20,'C_fraction':.5},
                   'catalog':{},'roi':np.ones((4,4),bool),
                   'bundle':type('B',(),{'manifest_ref':{'sha256':'a'*64}})()}
    def tearDown(self):
        p._WORKER=self.old
        self.temp.cleanup()
    def bound_candidate(self):
        attempt=self.root/'attempts/positive_000000/attempt_0001'
        attempt.mkdir(parents=True);(attempt/'transient').mkdir()
        (attempt/'transient/witness').write_text('own new working file')
        c={'id':'positive_000000','attempt':1,'seed':123,'scores':{'weighted_sum':.2},'attempt_root':str(attempt)}
        p.write_json(attempt/'attempt_binding.json',{'seed':123})
        p.write_json(attempt/'built_candidate.json',c)
        return c,attempt
    def test_forced_C_does_not_mutate_shared_config(self):
        before=copy.deepcopy(p._WORKER['config'])
        Image.fromarray(np.zeros((4,4),np.uint8)).save(self.root/'ROI.png')
        seen=[]
        def fail(*args,**kwargs):
            seen.append(copy.deepcopy(args[3]));raise RuntimeError('deliberate stop before expensive generation')
        with patch.object(p,'generate_positive',fail):
            with self.assertRaisesRegex(RuntimeError,'deliberate stop'):
                p.build_candidate(1,5,1,seed_override=19,force_C=False)
        self.assertEqual(seen[0]['C_fraction'],0.)
        self.assertEqual(p._WORKER['config'],before)
        self.assertTrue((self.root/'attempts/positive_000005/attempt_0001/build_failure.json').is_file())
    def test_explicit_negative_seed_binding_matches_actual_config(self):
        Image.fromarray(np.zeros((4,4),np.uint8)).save(self.root/'ROI.png')
        seen=[]
        def fail(bundle,index,config):
            seen.append(config['seed']+index*100003+991);raise RuntimeError('test stop')
        with patch.object(p,'generate_negative',fail):
            with self.assertRaisesRegex(RuntimeError,'test stop'):
                p.build_candidate(0,3,1,seed_override=1234567)
        b=json.loads((self.root/'attempts/negative_000003/attempt_0001/attempt_binding.json').read_text())
        self.assertEqual(seen,[1234567]);self.assertEqual(b['seed'],1234567)
        self.assertEqual(b['config']['seed']+3*100003+991,1234567)
    def test_cleanup_without_matching_authority_is_refused(self):
        c,a=self.bound_candidate()
        with self.assertRaisesRegex(ValueError,'No matching'):
            p.cleanup_transient(c)
        self.assertTrue((a/'transient/witness').is_file())
    def test_rejection_cleanup_only_removes_bound_transient(self):
        c,a=self.bound_candidate();other=self.root/'other';other.mkdir();(other/'witness').write_text('preserve')
        r=self.root/'rejections'/c['id'];r.mkdir(parents=True)
        p.write_json(r/'0001.json',{**c,'status':'REJECT_SCORE_POLICY'})
        p.cleanup_transient(c)
        self.assertFalse((a/'transient').exists());self.assertTrue((other/'witness').is_file())
        self.assertTrue((a/'built_candidate.json').is_file())
        self.assertTrue((a/'transient_cleanup.json').is_file())
    def test_mismatching_rejection_cannot_delete_transient(self):
        c,a=self.bound_candidate();r=self.root/'rejections'/c['id'];r.mkdir(parents=True)
        p.write_json(r/'0001.json',{**c,'seed':999,'status':'REJECT_SCORE_POLICY'})
        with self.assertRaisesRegex(ValueError,'binding differs'):p.cleanup_transient(c)
        self.assertTrue((a/'transient').is_dir())
    def test_publication_rejects_metadata_changed_since_render(self):
        c,a=self.bound_candidate();d=a/'candidate'/'samples'/c['id'];d.mkdir(parents=True);p.write_json(d/'metadata.json',{'a':1})
        c.update(candidate_dir=str(d),metadata_ref=p.pin(d/'metadata.json'))
        p.write_json(a/'rendered_candidate.json',c)
        (d/'metadata.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'metadata changed'):p.publish_candidate(c)
        self.assertTrue(d.is_dir());self.assertFalse((self.root/'samples'/c['id']).exists())
    def test_noC018_preserves_inputs_masks_outer_D_and_outside(self):
        n=80;yy,xx=np.indices((n,n));roi=(yy-39.5)**2+(xx-39.5)**2<=40**2
        rgb=np.zeros((n,n,3),np.uint8);rgb[roi]=160
        m={f:np.zeros((n,n),bool) for f in 'CFGD'}
        m['F'][28:42,28:42]=True;m['G'][46:51,35:45]=True
        m['D']=roi&(xx<12);rgb[m['D']]=70;rgb[m['F']]=100
        old=rgb.copy();oldm={f:a.copy() for f,a in m.items()};bg=np.zeros_like(rgb);bg[roi]=175
        with patch.object(p,'prepare_background',return_value=(bg,roi.copy(),{},[])):
            out,s=p.render_018(rgb,m,roi,'.',{})
        rim=m['D']&(p.ndi.distance_transform_edt(np.pad(roi,1))[1:-1,1:-1]<=12)
        self.assertTrue(np.array_equal(out[rim],old[rim]));self.assertFalse(out[~roi].any())
        self.assertTrue(np.array_equal(rgb,old));self.assertTrue(all(np.array_equal(m[f],oldm[f]) for f in m))
        self.assertFalse(m['C'].any())
    def test_frozen_vendor_paths_bound(self):
        import eafd_synthesis.engine as engine
        self.assertIn(p.V014,Path(engine.__file__).resolve().parents)
        self.assertEqual(Path(p.SURFACE.__file__).resolve(),p.V018/'appearance_surface.py')
        self.assertEqual(Path(p.TEXTURE.__file__).resolve(),p.V015/'appearance_normal_texture.py')


if __name__=='__main__':unittest.main()
