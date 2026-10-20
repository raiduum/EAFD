"""Fault-oriented checks of independent019 score, lineage and C policy gates."""
import copy
import unittest
import numpy as np
from audit_production import (WEIGHTS,MAXIMUM,optional_C_slot,check_C_policy,
    independent_scores,check_negative_scores,closure_from_native,raw_scores)


class ProductionAuditTests(unittest.TestCase):
    def policy(self,threshold=1):
        return {'threshold_raw':threshold,'seed':20261013,
                'comparator':'FGD_raw < threshold_raw','require_final_total_floor':True,
                'optional_C_method':'sha256-first8bytes-big-endian-mod3-zero'}

    def test_mandatory_C_and_total_floor_are_independent_requirements(self):
        p=self.policy(2);low={'C':.5,'F':.1,'G':0.,'D':0.}
        self.assertTrue(check_C_policy(low,100,0,p)['C_mandatory'])
        with self.assertRaisesRegex(ValueError,'membership'):
            check_C_policy(dict(low,C=0.),0,0,p)
        with self.assertRaisesRegex(ValueError,'final total'):
            check_C_policy(dict(low,C=.01),10,0,p)

    def test_equality_is_not_mandatory_and_optional_hash_is_reproducible(self):
        values={'C':0.,'F':.5,'G':0.,'D':0.};threshold=WEIGHTS['F']*.5
        p=self.policy(threshold)
        no=next(i for i in range(100) if not optional_C_slot(p['seed'],i))
        yes=next(i for i in range(100) if optional_C_slot(p['seed'],i))
        self.assertFalse(check_C_policy(values,0,no,p)['C_mandatory'])
        with self.assertRaisesRegex(ValueError,'membership'):check_C_policy(values,0,yes,p)
        check_C_policy(dict(values,C=.1),3,yes,p)
        with self.assertRaisesRegex(ValueError,'membership'):check_C_policy(dict(values,C=.1),3,no,p)

    def test_unconfirmed_or_misrepresented_C_policy_is_rejected(self):
        for threshold in (None,float('nan'),True,MAXIMUM+1):
            with self.subTest(threshold=threshold),self.assertRaises(ValueError):
                check_C_policy({'C':.5,'F':.5,'G':.5,'D':.5},2,0,self.policy(threshold))
        p=self.policy(0);p['optional_C_method']='random-unrecorded'
        with self.assertRaisesRegex(ValueError,'hash policy'):
            check_C_policy({'C':.5,'F':.5,'G':.5,'D':.5},2,0,p)

    def test_negative_nonzero_FGD_inheritance_is_not_silently_zeroed(self):
        values={'C':0.,'F':.2,'G':.04,'D':.1};total,norm=raw_scores(values)
        row={'primary_scores':{'factor_scores':values},'combined_score':{'weighted_sum':total,
             'weighted_sum_normalized_by_fixed_maximum':norm}}
        meta={'scores':dict(row['combined_score'],factor_scores=values.copy(),label_policy='negative_original_score_inheritance'),
              'scores_recomputed_from_final_masks':False}
        check_negative_scores(meta,row)
        bad=copy.deepcopy(meta);bad['scores']['factor_scores']['D']=0.
        with self.assertRaisesRegex(ValueError,'exact source'):check_negative_scores(bad,row)
        bad=copy.deepcopy(meta);bad['scores_recomputed_from_final_masks']=True
        with self.assertRaisesRegex(ValueError,'must not'):check_negative_scores(bad,row)

    def test_whole_component_overlap_closure_keeps_chain_but_not_remote_C(self):
        m={f:np.zeros((20,20),bool) for f in 'CFGD'}
        m['F'][2:4,2:4]=True;m['G'][3:7,3:5]=True
        m['C'][6:9,4:6]=True;m['C'][15:17,15:17]=True
        result=closure_from_native(m,'F')
        self.assertEqual(result,{'C':[1],'F':[1],'G':[1]})
        self.assertEqual(closure_from_native(m,'C')['C'],[1,2])

    def fixture(self):
        roi=np.ones((10,10),bool);m={f:np.zeros_like(roi) for f in 'CFGD'}
        m['C'][1,1:4]=True;m['C'][7,1:4]=True
        m['F'][1:3,6:8]=True;m['F'][6:8,6:8]=True
        m['G'][5,:5]=True;m['D'][:,9]=True
        c={1:{'confidence':1.,'source_refs':[{'fixture':1}]},2:{'confidence':.3,'source_refs':[{'fixture':2}]}}
        factors={}
        for f,confidence in [('F',1.),('G',.3),('D',.6)]:
            field=np.zeros(roi.shape,np.float64);field[m[f]]=confidence
            factors[f]={'values':field,'regions':[{'id':f,'mask':m[f].copy(),'confidence':confidence,'source_ref':{'fixture':f}}]}
        q={'area_ratio':1.,'skeleton_length_over_sqrt_roi':1.,
           'largest_connected_length_over_sqrt_roi':1.,'branch_clusters_per_roi':1.}
        contract={'C':{'reference_scales':{k:{'q95':v} for k,v in q.items()}}}
        return m,roi,c,factors,contract

    def test_score_geometry_count_confidence_and_fixed_denominator(self):
        args=self.fixture();scores,measure=independent_scores(*args)
        g=(.06+.6+.3+0)/4;expected_C=(g+g*(1-g)*.5)*.65
        self.assertAlmostEqual(scores['factor_scores']['C'],expected_C)
        self.assertAlmostEqual(scores['factor_scores']['F'],.08+.08*.92*.5)
        self.assertAlmostEqual(scores['factor_scores']['G'],.015)
        self.assertAlmostEqual(scores['factor_scores']['D'],.06)
        self.assertEqual(measure['C']['component_count'],2)
        self.assertAlmostEqual(scores['weighted_sum']/MAXIMUM,scores['weighted_sum_normalized_by_fixed_maximum'])

    def test_mask_and_confidence_mutations_cannot_self_consistently_fake_score(self):
        m,roi,c,fgd,contract=self.fixture()
        fgd['G']['values'][0,0]=.3
        with self.assertRaisesRegex(ValueError,'leaks'):independent_scores(m,roi,c,fgd,contract)
        m,roi,c,fgd,contract=self.fixture();fgd['D']['regions'][0]['mask'][0,9]=False
        with self.assertRaisesRegex(ValueError,'partition'):independent_scores(m,roi,c,fgd,contract)
        m,roi,c,fgd,contract=self.fixture();c.pop(2)
        with self.assertRaisesRegex(ValueError,'confidence IDs'):independent_scores(m,roi,c,fgd,contract)

    def test_C_free_positive_has_zero_without_invented_confidence(self):
        m,roi,c,fgd,contract=self.fixture();m['C'][:]=False
        scores,record=independent_scores(m,roi,{},fgd,contract)
        self.assertEqual(scores['factor_scores']['C'],0.)
        self.assertEqual(record['C']['component_count'],0)
        self.assertGreater(scores['factor_scores']['F'],0)
        with self.assertRaisesRegex(ValueError,'confidence IDs'):
            independent_scores(m,roi,c,fgd,contract)


if __name__=='__main__':unittest.main()
