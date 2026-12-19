"""Check acquisition semantics, access boundaries, and optional real-run integrity."""
import copy
import unittest

import numpy as np

from scripts import catalog_reference as cat


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.lib = [20, 11, 3, 22, 4, 90, 2, 55, 6, 16, 81, 74]
        self.fp = {v: [i, 99, (i + 1) % 12] for i, v in enumerate(self.lib)}
        self.scaf = {v: i % 4 or None for i, v in enumerate(self.lib)}
        self.k = cat.kernel_matrix(self.lib, self.fp)
        self.q = np.zeros(3)
        self.seen = []

    def predict(self, i):
        self.seen.append(i)
        return np.full(3, i / 10.)

    def test_kernel_and_maxmin(self):
        self.assertAlmostEqual(self.k[0, 1], .5)
        self.assertAlmostEqual(self.k[0, 2], .2)
        self.assertTrue((np.diag(self.k) == 1).all())
        self.assertFalse(self.k.flags.writeable)
        # Index 3 is closer to the last visit, 11 is close to the first. 5 wins over tied 8.
        self.assertEqual(cat.acquisition('vs_maxmin', self.k, [0, 1, 2], [3, 11, 5, 8], [1., 2., 3.]), 2)

    def test_gp_uses_visited_observations_and_handles_constant_values(self):
        k = np.eye(5)
        k[0, 3] = k[3, 0] = k[1, 4] = k[4, 1] = .8
        def choose(values):
            return cat.acquisition('tanimoto_gp_ucb', k, [0, 1, 2], [3, 4], values)
        self.assertEqual(choose([0., 2., 1.]), 0)
        self.assertEqual(choose([2., 0., 1.]), 1)
        self.assertEqual(choose([1., 1., 1.]), 0)
        # In the absence of signal, prefer the arm with more uncertainty.
        k[1, 4] = k[4, 1] = 0.
        self.assertEqual(choose([1., 1., 1.]), 1)
        self.assertEqual(cat.acquisition('tanimoto_gp_ucb', np.ones((5, 5)), [0, 1, 2], [3, 4], [1., 1., 1.]), 0)

    def test_nine_calls_per_policy_and_identical_starts(self):
        arms = cat.predict_query(self.lib, 17, self.k, self.scaf, self.q, self.predict)
        cat.validate(arms, self.lib, 17, self.k, self.scaf)
        rand = np.random.default_rng(17).permutation(self.lib).tolist()
        self.assertEqual(self.seen, [i for name in cat.POLICIES for i in arms[name]['attempts']])
        self.assertEqual(len(self.seen), 3 * 9)
        self.assertEqual(arms['independent']['attempts'], rand[:9])
        for entry in arms.values():
            self.assertEqual(entry['attempts'][:3], rand[:3])
            self.assertEqual(len(set(entry['selected'])), 3)
        self.assertNotEqual(arms['vs_maxmin']['attempts'], arms['tanimoto_gp_ucb']['attempts'])

    def test_tampered_trajectories_and_invalid_lookups(self):
        arms = cat.predict_query(self.lib, 17, self.k, self.scaf, self.q, self.predict)
        for key, bad in [('attempts', lambda a: a[:3] + a[:6]), ('selected', lambda a: a[::-1]),
                         ('attempts', lambda a: a[:3] + a[:2:-1]), ('mse', lambda a: a[:-1])]:
            changed = copy.deepcopy(arms)
            arm = changed['vs_maxmin']
            arm[key] = bad(arm[key])
            with self.assertRaises(ValueError):
                cat.validate(changed, self.lib, 17, self.k, self.scaf)
        with self.assertRaises(ValueError):
            cat.policy('independent', self.lib, 1, self.k, self.scaf, lambda i: np.nan)
        with self.assertRaises(ValueError):
            cat.policy('vs_maxmin', self.lib[:8], 1, self.k[:8, :8], self.scaf, lambda i: 0.)

    def test_unvisited_predictions_and_candidate_measurements_do_not_change_selection(self):
        known = cat.predict_query(self.lib, 17, self.k, self.scaf, self.q, self.predict)
        for method in cat.POLICIES:
            allowed = set(known[method]['attempts'])
            def guarded(i):
                self.assertIn(i, allowed)
                return np.square(self.predict(i) - self.q).mean()
            self.assertEqual(cat.policy(method, self.lib, 17, self.k, self.scaf, guarded), known[method])
        ids = np.arange(100)
        class QueriesOnly:
            def __getitem__(self, ix):
                if ix.tolist() != [0]:
                    raise AssertionError('candidate truth read during search')
                return np.zeros((1, 3))
        query = cat.query_deltas([(0, self.lib)], ids, QueriesOnly(), np.zeros((100, 3)), ids)[0]
        self.assertEqual(known, cat.predict_query(self.lib, 17, self.k, self.scaf, query, self.predict))
        changed = np.ones((100, 3)); changed[0] = 0.
        query = cat.query_deltas([(0, self.lib)], ids, changed, np.zeros_like(changed), ids)[0]
        self.assertEqual(known, cat.predict_query(self.lib, 17, self.k, self.scaf, query, self.predict))


@unittest.skipUnless((cat.OUT / 'summary.json').is_file(), 'requires local catalog benchmark')
class RealCatalogTests(unittest.TestCase):
    def test_locked_rows_match_actual_visited_predictions_and_summary(self):
        root = cat.OUT
        summary, locks = cat.load(root / 'summary.json'), cat.load(root / 'locked.json')
        self.assertEqual(cat.design(), summary['plan'])
        self.assertEqual(cat.digest(locks), summary['locked_sha256'])
        arrays, _, _ = cat.closed_inputs()
        totals = 0
        for f in range(5):
            key = str(f)
            sealed = locks['folds'][key]
            rows, units = (cat.load(root / name / f'fold{f}.json') for name in ('decisions', 'scored'))
            self.assertEqual(cat.digest(rows), sealed['rows_sha256'])
            self.assertEqual(cat.digest(units), summary['units_sha256'][key])
            ix = cat.members(arrays['group'], f)[2]
            file = cat.RUN / f'fold{f}/full/predictions.npz'
            self.assertEqual(cat.file_hash(file), sealed['predictor_sha256'])
            with np.load(file, allow_pickle=False) as bundle:
                np.testing.assert_array_equal(bundle['row'], ix)
                prediction = bundle['delta']
            for row, unit in zip(rows, units, strict=True):
                self.assertEqual((unit['query'], unit['fold']), (row['q'], f))
                q = ix[row['q']]
                prompt = arrays['treated'][q] - arrays['control'][q]
                for arm in row['arms'].values():
                    mse = np.square(prediction[arm['attempts']] - prompt).mean(axis=1)
                    np.testing.assert_array_equal(arm['mse'], mse)
                self.assertEqual(unit['observed_per_arm'], 3)
            del prediction
            totals += len(rows)
            metrics = np.array([[u['metrics'][name] for name in cat.ARMS] for u in units])
            np.testing.assert_allclose(metrics.mean(axis=0), summary['folds'][f], rtol=0, atol=1e-12)
        self.assertEqual(totals, 4058)
        self.assertEqual(summary['per_arm']['observed_measurements'], totals * 3)
        self.assertEqual(summary['per_arm']['prediction_calls'], totals * 9)
        for name in cat.POLICIES:
            self.assertGreater(summary['counts_vs_islands'][name]['different_visit_set'], 0)


if __name__ == '__main__':
    unittest.main()
