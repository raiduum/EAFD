"""Keep retry admission narrow for negative resolution-matching component loss."""
import unittest
from contextlib import nullcontext
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import run_production as driver


class ComponentRetryPolicy(unittest.TestCase):
    def test_each_factor_and_multiple_positive_components_retry_for_negative(self):
        for factor in 'CFGD':
            for ids in ('[3]', '[1, 3, 12]'):
                message=f'{factor} source components disappeared under nearest-neighbor resolution matching: {ids}'
                with self.subTest(factor=factor, ids=ids):
                    self.assertTrue(driver.retryable_candidate_error(ValueError(message), 0))
    def test_same_failure_remains_fatal_for_positive_or_wrong_exception_type(self):
        message='D source components disappeared under nearest-neighbor resolution matching: [3]'
        self.assertFalse(driver.retryable_candidate_error(ValueError(message), 1))
        self.assertFalse(driver.retryable_candidate_error(RuntimeError(message), 0))
    def test_nonexact_or_invalid_ids_remain_fatal(self):
        stem='D source components disappeared under nearest-neighbor resolution matching: '
        invalid=['[]','[0]','[-1]','[01]','[3.0]','[3,]','[3, 0]','[1,2]','[3]\n','[3] extra']
        for ids in invalid:
            with self.subTest(ids=ids):
                self.assertFalse(driver.retryable_candidate_error(ValueError(stem+ids),0))
        for text in ('prefix '+stem+'[3]',stem.replace('D source','X source')+'[3]',
                     'Raw source pin mismatch', 'Independent sample audit failed'):
            self.assertFalse(driver.retryable_candidate_error(ValueError(text),0))
    def test_existing_geometry_policy_still_applies_to_both_classes(self):
        failure=RuntimeError('existing geometry sentinel')
        with patch.object(driver,'retryable_geometry',return_value=True):
            self.assertTrue(driver.retryable_candidate_error(failure,0))
            self.assertTrue(driver.retryable_candidate_error(failure,1))
    def test_worker_rebuilds_with_new_seed_instead_of_admitting_missing_component(self):
        attempts=[]
        def build(cls,index,attempt,seed_override=None,force_C=None):
            attempts.append((attempt,seed_override))
            if attempt==1:
                raise ValueError('D source components disappeared under nearest-neighbor resolution matching: [3]')
            return {'id':'negative_000070'}
        pipeline=SimpleNamespace(build_candidate=build,
            cpu_audit_backend=nullcontext,
            render_candidate=lambda candidate,c_policy=None: {'sample_dir':'unused-by-mocked-auditor'},
            get_worker_bundle=lambda: SimpleNamespace(groups={'negative':[None]*145}))
        with tempfile.TemporaryDirectory() as folder:
            state={'pipeline':pipeline,'root':Path(folder),'bundle':'not-read',
                   'policy':{},'config':{'seed':20261013},'max_attempts':2}
            with patch.dict(driver.WORK,state,clear=True), \
                 patch.object(driver.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)), \
                 patch('audit_production.audit_saved_sample',return_value={'status':'PASS'}):
                result=driver.run_job((0,70,1))
            self.assertEqual(result['status'],'PASS')
            self.assertEqual([x[0] for x in attempts],[1,2])
            self.assertEqual(attempts[1][1]-attempts[0][1],145000001015)
            # The adapter's effective base seed drives the original selector;
            # retry changes the RNG while preserving that selector modulo145.
            source_indices=[(70 + seed - 70*100003 - 991) % 145 for _,seed in attempts]
            self.assertEqual(source_indices[0],source_indices[1])
            self.assertEqual(result['admission_details']['attempt'],2)
            self.assertEqual(result['admission_details']['prior_attempts'][0]['status'],'RETRY_GEOMETRY')
            self.assertTrue((Path(folder)/'failures/negative_000070/0001.json').is_file())


if __name__=='__main__':unittest.main()
