import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from design_diagnostics import matrix_diagnostics, diagnose_existing_cell
from synthetic_check import definitions

class DesignDiagnosticsTests(unittest.TestCase):
    def test_redundant_and_zero_control_columns(self):
        x=np.array([1.,-1,1,-1]); y=np.array([1.,-1,-1,1])
        for c in [np.ones((4,1)), np.ones((4,2)), np.column_stack([np.ones(4),np.zeros(4)])]:
            r=matrix_diagnostics(x,y,c)
            self.assertEqual(r['control_rank'],1)
            self.assertTrue(r['predictor_identifiable'])
            self.assertTrue(r['slope_parity'])
            self.assertAlmostEqual(r['rank_aware_fwl_slope'],0)
            self.assertEqual(r['cluster_se_review_required'],c.shape[1]>1)
    def test_unidentified(self):
        r=matrix_diagnostics(np.ones(4),np.arange(4),np.ones((4,2)))
        self.assertFalse(r['predictor_identifiable'])
        self.assertIsNone(r['rank_aware_fwl_slope'])
        self.assertIsNone(r['slope_parity'])
    def test_full_rank_parity(self):
        rng=np.random.default_rng(1729)
        c=np.column_stack([np.ones(80),rng.normal(size=80)])
        r=matrix_diagnostics(rng.normal(size=80),rng.normal(size=80),c)
        self.assertTrue(r['slope_parity']); self.assertFalse(r['cluster_se_review_required'])
        self.assertAlmostEqual(r['legacy_qr_minus_joint'],0)
    def test_invalid_and_empty_inputs(self):
        for x,y,c in [([],[],np.ones((0,1))),([np.nan],[1],[[1]]),([1,2],[1],[[1],[1]])]:
            with self.assertRaises(ValueError): matrix_diagnostics(x,y,c)
    def audit(self, levels, mask=None):
        env,_=definitions(); d=pd.DataFrame({'target':levels})
        mask=np.ones(len(d),bool) if mask is None else mask
        c=env['design'](d)[mask]
        cell=SimpleNamespace(x=np.arange(mask.sum(),dtype=float), y=np.sin(np.arange(mask.sum())), Xc=c)
        return diagnose_existing_cell(cell,d,mask,env['NUM'],env['CAT'],env['design'])
    def test_90_10_binary_not_adjusted(self):
        r=self.audit(['a']*9+['b'])
        self.assertEqual(r['control_columns'],1)
        self.assertEqual(r['factors']['target']['emitted_levels'],[])
        self.assertEqual(r['factors']['target']['pooled_reference_levels'],["'a'","'b'"])
    def test_rare_categories_share_reference(self):
        f=self.audit(['a']*6+['b']*2+['c','d'])['factors']['target']
        self.assertEqual(f['emitted_levels'],["'b'"])
        self.assertEqual(f['pooled_reference_levels'],["'a'","'c'","'d'"])
    def test_filter_induced_rank_loss(self):
        r=self.audit(['a']*5+['b']*5,np.array([True]*5+[False]*5))
        self.assertEqual(r['control_columns'],2); self.assertEqual(r['control_rank'],1)
        self.assertEqual(r['factors']['target']['rows_after'],{"'a'":5})
        self.assertTrue(r['slope_parity'])
    def test_actual_cell_adapter_and_immutability(self):
        env,_=definitions()
        d=pd.DataFrame({'nfl_id':np.repeat(np.arange(10),2),'metric':np.arange(20,dtype=float),
                        'outcome':np.sin(np.arange(20)), 'target':['a']*12+['b']*4+['c']*4})
        d.loc[0,'metric']=np.nan
        before=d.copy(deep=True); cell=env['Cell'](d,np.arange(20),'outcome','metric')
        saved=cell.Xc.copy(); mask=np.isfinite(d.metric)&np.isfinite(d.outcome)
        r=diagnose_existing_cell(cell,d,mask,env['NUM'],env['CAT'],env['design'])
        self.assertTrue(r['design_reproduction_passed']); self.assertTrue(r['slope_parity'])
        np.testing.assert_array_equal(saved,cell.Xc); pd.testing.assert_frame_equal(before,d)
        with self.assertRaises(ValueError):
            diagnose_existing_cell(cell,d,np.ones(20,bool),env['NUM'],env['CAT'],env['design'])
    def test_design_mismatch_rejected(self):
        env,_=definitions(); d=pd.DataFrame({'target':['a']*10})
        cell=SimpleNamespace(x=np.arange(10),y=np.arange(10),Xc=np.zeros((10,1)))
        with self.assertRaises(ValueError):
            diagnose_existing_cell(cell,d,np.ones(10,bool),env['NUM'],env['CAT'],env['design'])
    def test_no_controls(self):
        r=matrix_diagnostics(np.arange(4),np.arange(4),np.empty((4,0)))
        self.assertTrue(r['slope_parity']); self.assertEqual(r['control_rank'],0)

if __name__ == '__main__': unittest.main()
