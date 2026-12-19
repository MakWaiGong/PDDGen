"""Synthetic references for native estimands; no private arrays needed."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'src'))
AVAILABLE=all(find_spec(x) for x in ('numpy','pandas','h5py'))
if AVAILABLE:
    import numpy as np
    from pddgen.benchmarks.drug_blind import row_pcc, within, cluster_ci
    from pddgen.data.drug_blind import fold_roles, members, _matrix_to_disk
    from replay_published import library_plan, retrieve
    from catalog_diagnostic import decisions


@unittest.skipUnless(AVAILABLE, 'public data extras absent')
class PublicBenchmarkTest(unittest.TestCase):
    def test_compounds_are_withheld_once_and_validation_rotates(self):
        compounds=np.array([8,8,4,5,1,2,9,3,6,4,7,7,2,8])
        group=fold_roles(compounds,131419)
        visits=[]
        for f in range(5):
            tr,va,te=members(group,f)
            self.assertFalse(set(compounds[te]) & set(compounds[tr]))
            self.assertFalse(set(compounds[te]) & set(compounds[va]))
            np.testing.assert_array_equal(va,members(group,(f+1)%5)[2])
            visits.extend(te)
        self.assertEqual(sorted(visits),list(range(len(group))))
        self.assertEqual(group[0],group[-1])

    def test_native_row_pcc_sign_constant_and_unequal_shapes(self):
        x=np.array([[1.,2.,3.],[4.,5.,6.],[7.,7.,7.]])
        y=np.array([[2.,4.,6.],[3.,2.,1.],[1.,2.,3.]])
        np.testing.assert_allclose(row_pcc(x,y),[1.,-1.,0.],atol=1e-7)
        with self.assertRaises(ValueError):
            row_pcc(x,y[:2])

    def test_within_collapses_repeated_drug_and_ignores_singleton_block(self):
        x=np.array([[0],[0],[0],[1]],dtype='f4')
        drug=np.array([101,101,102,201])
        truth=np.array([[1.,0.],[3.,0.],[0.,2.],[9.,2.]])
        keys,scores,n=within(x,drug,truth,{'exact':truth,'flat':truth*1e-7,'blind':np.ones_like(truth)})
        self.assertEqual((len(keys),n),(2,3))
        np.testing.assert_allclose(scores['exact'],1.)
        np.testing.assert_array_equal(scores['flat'],0.)
        np.testing.assert_array_equal(scores['blind'],0.)

    def test_cluster_bootstrap_resamples_entities(self):
        ids=np.array([0,0,0,1])
        self.assertEqual(cluster_ci([(ids,np.array([1.,1.,1.,-1.]))],draws=200),[-1.,1.])

    def test_reverse_library_drug_and_control_roles_disjoint(self):
        drugs=np.arange(100)
        controls=np.tile([[0.,2.],[1.,3.]],(50,1))
        plan,_=library_plan(drugs,np.zeros(100),controls,np.ones(100,dtype=bool))
        self.assertTrue(plan)
        query_ids={q for q,lib in plan}
        for q,lib in plan:
            self.assertFalse(query_ids.intersection(lib))
            self.assertTrue((controls[lib]==controls[lib[0]]).all())
            self.assertFalse(np.array_equal(controls[q],controls[lib[0]]))
        # Equal predictions never borrow measured response for sorting.
        pred=np.ones((7,2))
        observed=np.array([[1.,0.]]*6+[[0.,1.]])
        scores=retrieve([[0,[1,2,3,4,5,6]]],observed,pred)
        np.testing.assert_allclose(scores,1.)

    def test_catalog_fixed_oracle_budget(self):
        attempts=[]
        def oracle(i):
            attempts.append(i)
            return np.array([float(i),0.])
        plans=[]
        for mode in (True,False):
            attempts.clear()
            result=decisions(np.zeros(2),list(range(12)),123,np.zeros((12,3)),
                             {i:str(i) for i in range(12)},oracle,mode)
            self.assertEqual(result['attempts'],attempts)
            self.assertEqual(len(set(attempts)),9)
            self.assertEqual(result['selected'],sorted(attempts)[:3])
            plans.append(result)
        self.assertEqual(plans[0]['attempts'][:3],plans[1]['attempts'][:3])

    def test_native_matrix_wrong_shape_never_published(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'matrix.npy'
            with self.assertRaises(ValueError):
                _matrix_to_disk(np.zeros((2,3)),path)
            self.assertFalse(path.exists())
