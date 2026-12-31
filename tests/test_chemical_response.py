"""Offline T1 chemical tests. No registry mutation, network or private input."""

import sys, unittest
from pathlib import Path
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT)]
import pddgen.contracts.chemical_response as contract
from pddgen.evaluation import chemical_response as ce
from pddgen.evaluation.validation import digest
from pddgen.evaluation.cli import load

SCIENTIFIC = all(find_spec(name) for name in ('numpy', 'scipy'))
if SCIENTIFIC:
    import numpy as np
    from fixtures.chemical_response import fixtures


class Contract(unittest.TestCase):
    def test_metric_policy_is_bound(self):
        folder = (
            ROOT / 'benchmarks/tasks/perturbation_prediction/protocols/chemical_generalization_v1'
        )
        p = load(folder / 'protocol.json')
        m = load(folder / 'metrics' / (contract.METRIC_VERSION + '.json'))
        self.assertEqual(digest(m), contract.METRIC_SHA256)
        self.assertEqual(p['metric_sha256'], contract.METRIC_SHA256)
        self.assertEqual(p['split_version'], contract.SPLIT_VERSION)
        self.assertEqual(set(m['metrics']), set(ce.METRICS))

    def test_splits(self):
        self.assertEqual(
            contract.split_column('sciplex3_comb', 3), ('split_ood_multi_task6', 'test')
        )
        self.assertEqual(
            contract.split_column('sciplex3_A549', 1), ('split_ood_multi_task1', 'ood')
        )
        with self.assertRaises(ValueError):
            contract.split_column('sciplex3_comb', 4)


@unittest.skipUnless(SCIENTIFIC, 'requires NumPy and SciPy >= 1.13')
class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qs, cs, ts, answers, _ = fixtures()
        cls.q = q = qs[0]
        cls.c = cs[q['control_sha256']]
        cls.t = ts[digest(q)]
        cls.x = answers['fixture_cells'][0]
        cls.a = answers['fixture_mean'][0]

    def value(self, p, **kw):
        return ce.score(self.q, self.c, self.t, p, **kw)

    def test_signed_negative(self):
        c = np.mean(self.c, 0)
        y = np.mean(self.t['observed'], 0)
        u = self.value(contract.answer(self.q, 'mean', 2 * c - y))
        self.assertAlmostEqual(u['metrics']['delta_pcc'], -1)

    def test_no_cell_scores_from_mean(self):
        m = self.value(self.a)['metrics']
        self.assertTrue(all(m[k] is None for k in ce.METRICS[2:]))
        self.assertIsNotNone(m['mse'])

    def test_mean_delta(self):
        d = self.value(
            contract.answer(self.q, 'delta', np.asarray(self.a['values']) - np.mean(self.c, 0))
        )
        a = self.value(self.a)
        for k in ('mse', 'delta_pcc'):
            self.assertAlmostEqual(a['metrics'][k], d['metrics'][k])

    def test_constant(self):
        r = self.value(contract.answer(self.q, 'delta', np.zeros(128)))
        self.assertIsNone(r['metrics']['delta_pcc'])
        self.assertIn('constant_delta', r['notes'])

    def test_identity(self):
        # Mathematical invariant only, not a candidate prediction.
        d = self.value(contract.answer(self.q, 'cells', self.t['observed']))['metrics']
        for k in ce.METRICS:
            self.assertAlmostEqual(d[k], 1 if k in ('delta_pcc', 'common_degs_rebuilt') else 0)

    def test_no_private_order(self):
        with self.assertRaises(ValueError):
            ce.score(self.q, self.c, {**self.t, 'ranked_genes': self.q['genes']}, self.x)

    def test_top100_only(self):
        for top in (20, 50, 5000, 100.0, True):
            with self.assertRaises(ValueError):
                self.value(self.x, top=top)

    def test_insufficient_private_support(self):
        u = ce.score(self.q, self.c, {**self.t, 'observed': self.t['observed'][:1]}, self.x)
        self.assertEqual(u['effective_genes'], 0)
        self.assertTrue(all(v is None for v in u['metrics'].values()))

    def test_unbalanced_support_limit(self):
        self.assertIsNone(ce.w1_paper(np.ones((129, 2)), np.ones((128, 2))))

    def test_observed_sample_invariant(self):
        a = ce._sample_indices((2200, 2300, 1))
        b = ce._sample_indices((2200, 2300, 2500))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a[:2], b[:2])))

    def test_no_partial_comparison(self):
        ok = self.value(self.a)
        miss = dict(ok, metrics={}, status='missing')
        sums = ce.summarize([ok, miss], 1)
        self.assertEqual(sums['evaluable']['mse'], 1)
        self.assertIsNone(sums['estimates']['mse'])

    def test_analytic_distances(self):
        x = np.array([[0.0, 0.0], [0.0, 0.0]])
        y = np.array([[3.0, 4.0]])
        self.assertAlmostEqual(ce.energy(x, y), 10)
        self.assertAlmostEqual(ce.w1_paper(x, y), 5)
        self.assertAlmostEqual(ce.symkl(x, x), 0)
        self.assertAlmostEqual(ce.symkl(x, y), ce.symkl(y, x))
        self.assertAlmostEqual(ce.energy(x, y), ce.energy(y, x))

    def test_random_order_and_cap(self):
        before = np.random.get_state()
        ix = ce._sample_indices((2099, 2088, 2000))
        after = np.random.get_state()
        self.assertTrue(np.array_equal(before[1], after[1]) and before[2] == after[2])
        ref = np.random.RandomState(42)
        for a, n in zip(ix, (2099, 2088, 2000)):
            self.assertTrue(
                np.array_equal(a, ref.choice(n, 2000, replace=False) if n > 2000 else np.arange(n))
            )

    def test_nonfinite_and_width(self):
        for v in ([[1, 2]], [[float('nan')] * 128], [[float('inf')] * 128], [], [['x'] * 128]):
            with self.subTest(v=str(v)[:10]), self.assertRaises(ValueError):
                self.value({**self.x, 'values': v})

    def test_plan_rejects_invalid_payload_before_scoring(self):
        for mode, invalid in [('mean', [1]), ('mean', [[1] * 128]), ('delta', [float('inf')] * 128),
                              ('cells', [1] * 128), ('cells', [[1] * 127]), ('cells', []),
                              ('cells', [[float('nan')] * 128])]:
            with self.subTest(mode=mode, length=len(invalid)), self.assertRaises(ValueError):
                ce.plan([self.q], [dict(self.a, representation=mode, values=invalid)])
        for answer in (self.x, self.a, dict(self.a, representation='delta')):
            self.assertEqual(ce.plan([self.q], [answer]), [(self.q, answer)])

    def test_stale_controls(self):
        with self.assertRaises(ValueError):
            ce.score(self.q, self.c[::-1], self.t, self.a)

    def test_stale_genes_or_split(self):
        for q in [
            dict(self.q, genes=self.q['genes'][::-1]),
            dict(self.q, genes=['same'] * 128),
            dict(self.q, split_id='wrong'),
            dict(self.q, observed='leak'),
        ]:
            with self.assertRaises(ValueError):
                ce.score(q, self.c, self.t, self.a)

    def test_unexpected_field(self):
        with self.assertRaises(ValueError):
            self.value(dict(self.a, ranked_genes=['leak']))

    def test_false_failure_with_scores(self):
        with self.assertRaises(ValueError):
            self.value(dict(self.x, status='failed', reason='invalid'))

    def test_missing_duplicate_and_foreign(self):
        f = lambda a: ce.batch(
            [self.q], {contract.matrix_id(self.c): self.c}, {digest(self.q): self.t}, a
        )
        actual = f([])
        self.assertEqual(actual['expected'], 1)
        self.assertEqual(actual['ok'], 0)
        self.assertEqual(actual['units'][0]['status'], 'missing')
        self.assertEqual(actual['units'][0]['metrics'], {})
        for a in [[self.a, self.a], [dict(self.a, query_id='foreign')]]:
            with self.assertRaises(ValueError):
                f(a)
