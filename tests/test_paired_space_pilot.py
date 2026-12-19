"""Synthetic fixtures for the validation-only geometry diagnostics."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
EXTRAS=all(find_spec(x) for x in ('numpy','scipy','rdkit'))
if EXTRAS:
    import numpy as np
    import paired_space_pilot as p
    import check_paired_space as check


@unittest.skipUnless(EXTRAS,'needs evaluation extras')
class PairedGeometry(unittest.TestCase):
    def test_distance_can_be_negative_and_shared_control_cancels(self):
        a=np.array([[0.,2.],[1.,3.],[1.,1.]])
        b=-a
        actual=p.cross_distance(a,b)
        self.assertLess(actual[0,1],0)
        np.testing.assert_allclose(actual,p.cross_distance(a+7,b-4))
        np.testing.assert_allclose(actual,((a[:,None]-a[None])*(b[:,None]-b[None])).mean(-1))
        with self.assertRaises(ValueError):p.cross_distance(a,b[1:])

    def test_joint_kernel_matches_explicit_embedding(self):
        rng=np.random.default_rng(19)
        a,b=(check.unit(rng.normal(size=(10,n))) for n in (5,7))
        product=np.einsum('ij,ik->ijk',a,b).reshape(len(a),-1)
        for w in p.WEIGHTS.values():
            feature=np.hstack([np.sqrt(x)*z for x,z in zip(w,(a,b,product))])
            k=p.fusion(a@a.T,b@b.T,w)
            np.testing.assert_allclose(k,feature@feature.T,atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(k).min(),-1e-10)
        with self.assertRaises(ValueError):p.fusion(a@a.T,b@b.T,[-1.,2.,0.])
        with self.assertRaises(ValueError):p.functional(np.zeros((3,100)))

    def test_permutations_preserve_whole_parent_and_repeat_mask(self):
        train={'dev':{m:{'r1':None,'r2':None} for m in 'abc'},
               'other':{'a':{'r1':None},'b':{'r1':None},'c':{'r2':None}}}
        mapping,masks=check.permutations(train)
        self.assertEqual(masks,[1,2]);self.assertEqual(set(mapping['c']),{'c'})
        self.assertEqual(mapping['a'][0],'a');self.assertIn('b',mapping['a'])
        self.assertTrue(all(set(v)==set('abc') for v in zip(*mapping.values())))

    def test_validation_view_does_not_require_labels(self):
        stub={'context_id':'ctx','parent_id':'m','replicate':'rep1','scaffold_id':'s'}
        with patch.object(p.base,'chemistry',return_value=('s',set(),())):
            v=p.grouped([stub],False)
            self.assertIsNone(v['ctx']['m']['rep1'])
            with self.assertRaises(ValueError):p.grouped([stub,stub],False)
            with self.assertRaises(ValueError):p.grouped([dict(stub,scaffold_id='wrong')],False)

    def test_weighted_macro_does_not_treat_constant_ranks_as_zero(self):
        with self.assertRaises(ValueError):p.correlation([1,1,1],[1,2,3])
        self.assertAlmostEqual(p.correlation([1,2,2,3],[3,2,2,1]),-1.)


if __name__=='__main__':unittest.main()
