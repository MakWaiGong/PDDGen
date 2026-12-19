"""Small synthetic tests of frozen membership, nearest ties and coefficient replay."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
AVAILABLE = all(find_spec(x) for x in ('numpy', 'pandas', 'h5py', 'rdkit'))
if AVAILABLE:
    import numpy as np
    import hcc_fit_reference as ref


@unittest.skipUnless(AVAILABLE, 'needs scientific Python and RDKit')
class HccFitTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(['HUH7:X','HUH7:Y','OTHER:Z','HUH7:V','HUH7:W'])
        self.drugs = np.arange(5)
        self.cells = np.array([1, 1, 2, 1, 1])
        self.group = np.array([0, 1, 2, 3, 4])
        self.official = [dict(sample_id=s, drug_id=d, cell_id=c, split=r) for s,d,c,r in
                         zip(self.ids,self.drugs,self.cells,['test','valid','train','train','train'])]

    def rows(self):
        return ref.verify_rows(self.ids, self.drugs, self.cells, self.group, self.official)[0]

    def test_heldout_huh7_rows_have_no_effect_on_fit(self):
        rows = self.rows()
        self.assertEqual(rows.tolist(), [3,4])
        values = np.arange(20.).reshape(5,4)
        before = ref.fit_ridge(np.eye(2), values[rows])
        values[:3] = np.nan
        after = ref.fit_ridge(np.eye(2), values[self.rows()])
        for a,b in zip(before, after):
            np.testing.assert_array_equal(a,b)

    def test_row_reordering_and_drug_overlap_fail(self):
        self.official.reverse()
        self.assertRaises(ValueError, self.rows)
        self.official.reverse()
        self.drugs[0] = self.drugs[4]
        self.official[0]['drug_id'] = self.drugs[4]
        self.assertRaises(ValueError, self.rows)

    def test_wrong_split_and_shifted_ids_fail(self):
        self.official[4]['split'] = 'test'
        self.assertRaises(ValueError, self.rows)
        self.official[4]['split'] = 'train'
        self.official[0]['sample_id'] = 'different'
        self.assertRaises(ValueError, self.rows)

    def test_invalid_rows_omitted_and_parent_replicates_collapsed(self):
        with patch.object(ref, 'describe_smiles', side_effect=lambda s: None if s=='bad' else
                          dict(parent_id=s[0], fingerprint=[ord(s[0])])):
            names, _, assignment, y = ref.aggregate(['q1','bad','q2','p1'], np.array([[1.],[999.],[7.],[5.]]))
        self.assertEqual(names, ['q','p'])
        np.testing.assert_array_equal(assignment, [0,-1,0,1])
        np.testing.assert_array_equal(y, [[4.],[5.]])

    def test_tied_nearest_neighbors_and_fixed_ridge(self):
        y = np.array([[1.,2.],[3.,6.]])
        bias, a = ref.fit_ridge(np.eye(2), y)
        np.testing.assert_allclose(a, (y-y.mean(0))/2)
        pred, weights = ref.project(np.array([[1.,0.],[.5,.5]]), y, bias, a)
        np.testing.assert_allclose(weights, [[1.,0.],[.5,.5]])
        np.testing.assert_allclose(pred['morgan_nn'], [[1.,2.],[2.,4.]])
        np.testing.assert_allclose(pred['morgan_krr'], [[1.5,3.],[2.,4.]])

    def test_independent_matrix_replay_detects_changed_coefficient(self):
        bits, test = [[0,1],[1,2],[3,4]], [[1],[0,3]]
        y = np.arange(12.).reshape(3,4)
        bias, a = ref.fit_ridge(ref.kernel(bits,bits), y)
        cross = ref.kernel(test,bits)
        pred, _ = ref.project(cross, y, bias, a)
        err = ref.verify_kernel(bits,test,y,bias,a,cross,pred)
        self.assertLess(max(err.values()),1e-10)
        a[0,0] += 0.1
        self.assertRaises(ValueError, ref.verify_kernel, bits,test,y,bias,a,cross,pred)

    def test_invalid_cross_kernel_is_rejected(self):
        y = np.ones((2,3))
        for x in (np.array([[1.1,0.]]),np.array([[np.nan,0.]]),np.zeros((1,1))):
            self.assertRaises(ValueError, ref.project, x, y, y.mean(0), y)


if __name__ == '__main__':
    unittest.main()
