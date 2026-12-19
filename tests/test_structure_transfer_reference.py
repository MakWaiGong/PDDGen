"""Checks for the adaptation, without accessing any real test labels or credentials."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.benchmarks import structure_transfer_reference as transfer


class StructureTransferTest(unittest.TestCase):
    def setUp(self):
        # 0, 1 held out; 2 validation; 3, 4 training (3 has a duplicate per line).
        dr = np.array([0, 1, 2, 2, 3, 3, 4, 3, 4])
        lines = np.array([0, 9, 0, 1, 0, 0, 0, 1, 1])
        self.bg = np.array([[0., 1., 0.], [0., -1., 0.]], np.float32)
        ctx = np.array([0, 1, 0, 1, 0, 0, 0, 1, 1])
        y = self.bg[ctx] + np.array([0, 0, 2, -2, 1, 3, -1, -2, 1],np.float32)[:,None]*np.array([[1.,0.,-1.]],np.float32)
        y[:2] = np.nan  # Fit must never consult either test response.
        self.data = dict(group=np.array([0,0,1,1,2,2,3,2,3]), drug=dr, lines=lines,
                         context=ctx, treated=y, control=np.zeros_like(y))
        self.k = np.empty((5,5),np.float32)
        transfer.kernel_rows([[1], [], [1,2], [1,2], [2,3]],self.k)

    def test_kernel_fallback_and_spd_fit(self):
        np.testing.assert_allclose(self.k[0],[1,0,.5,.5,0])
        np.testing.assert_array_equal(self.k[1],0)
        tr, _, _ = transfer.split(self.data, 0)
        basis, mean = transfer.fit_targets(self.data, self.bg, tr)
        np.testing.assert_array_equal(basis,[3,4])
        np.testing.assert_allclose(mean[:,0],[2/3,0])
        coef = transfer.ridge(self.k, basis, mean, .3)
        expected = np.linalg.solve(self.k[np.ix_(basis,basis)]+.3*np.eye(2),mean)
        np.testing.assert_allclose(coef,expected,rtol=1e-5)

    def test_moments_match_ordinary_pearson(self):
        _, va, _ = transfer.split(self.data, 0)
        shared = np.arange(15).reshape(5,3)/5
        line = np.array([[1,0,1],[0,1,1]])
        m = transfer.validation_moments(self.data, self.bg, va, shared, line)
        for g,h in ((0,0),(2,1),(.25,1.5)):
            z = self.bg[self.data['context'][va]] + shared[self.data['drug'][va]]*g + line*h
            p = transfer.row_pcc(self.data['treated'][va].astype(float),z).mean()
            self.assertAlmostEqual(p, transfer.pcc_grid_value(m,g,h), places=10)

    def test_heldout_and_unresolved_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'model.npz'
            fit = transfer.fit_transfer(self.data,self.bg,self.k,0,p,lambdas=(.1,1.))
            self.assertGreater(fit['line_weight'],0.)
            self.assertGreater(fit['validation_pcc'],fit['validation_background_pcc'])
            blind = {k:v for k,v in self.data.items() if k not in ('treated','control')}
            pred = transfer.predict(blind,self.bg,self.k,0,p,fit)
            self.assertGreater(float(np.max(abs(pred[0]-self.bg[0]))), 1e-3)
            np.testing.assert_array_equal(pred[1],self.bg[1])
            self.data['treated'][:2] = 1e4
            q = Path(d)/'other.npz'
            other = transfer.fit_transfer(self.data,self.bg,self.k,0,q,lambdas=(.1,1.))
            np.testing.assert_array_equal(transfer.predict(blind,self.bg,self.k,0,q,other),pred)
            with self.assertRaisesRegex(ValueError,'changed coefficients'):
                transfer.predict(blind,self.bg,self.k,0,p,dict(fit,coefficients_sha256='x'))

    def test_wrong_split_and_changed_rows_rejected(self):
        self.data['drug'][0] = 3
        with self.assertRaisesRegex(ValueError,'overlap'):
            transfer.split(self.data,0)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'predictions.npz'
            np.savez(f,row=np.arange(2),ids=np.array(['b','a']),delta=self.bg)
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                transfer.validate_prediction(f,np.arange(2),np.array(['a','b']),3)

    def test_label_access_guard_and_direct_dual_reference(self):
        # Fail on an attempted test-label read, even if such values were subsequently masked.
        y = self.data['treated']
        class Guard:
            def __getitem__(self, rows):
                if np.any(np.asarray(rows) < 2):
                    raise AssertionError('read test labels before lock')
                return y[rows]
        inputs = dict(self.data, treated=Guard())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'model.npz'
            fit = transfer.fit_transfer(inputs,self.bg,self.k,0,p,lambdas=(.3,))
            pred = transfer.predict(inputs,self.bg,self.k,0,p,fit)
            # Direct construction does not use either the fitter or its serialized coefficients.
            cross = np.array([.5,0.])
            mat = np.array([[1.3,1/3],[1/3,1.3]])
            direction = np.array([1.,0.,-1.])
            pooled = cross @ np.linalg.solve(mat, [2/3,0.])
            line = cross @ np.linalg.solve(mat, [2.,-1.])
            want = self.bg[0] + direction*(fit['shared_weight']*pooled+fit['line_weight']*line)
            np.testing.assert_allclose(pred[0],want,rtol=2e-6,atol=1e-6)

    def test_chunked_score_keeps_control_blocks_intact(self):
        rng = np.random.default_rng(344)
        n = transfer.BLOCK + 9
        bg = rng.normal(size=(n,5)).astype('f4')
        ctx = np.tile(np.arange(n),3)
        drug = np.repeat([0,1,1],n)
        nrow = len(ctx)
        ids = np.arange(nrow).astype(str)
        te = np.arange(nrow)
        x = bg[ctx]
        y = rng.normal(size=x.shape).astype('f4')
        pred = rng.normal(size=x.shape).astype('f4')
        data = dict(context=ctx,ids=ids,drugs=drug,drug=drug,control=x,treated=y,
                    clean=np.ones(nrow,dtype=bool))
        units,score,covered = transfer.within(x,drug,y-x,{'model':pred})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'base.npz'
            np.savez(path,row=te,ids=ids,delta=x)
            out = transfer.metrics(data,bg,te,pred,path,transfer.file_hash(path))
        self.assertEqual(out['control_block_rows'],covered)
        self.assertEqual(out['control_block_units'],len(units))
        self.assertAlmostEqual(out['PCC_within'],float(score['model'].mean()),places=12)


if __name__ == '__main__':
    unittest.main()
