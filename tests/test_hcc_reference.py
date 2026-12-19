"""Synthetic checks for the locked-case extension; no checkpoint or labels required."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
AVAILABLE = find_spec('numpy') is not None
if AVAILABLE:
    import numpy as np
    from hcc_reference import evaluate_screen, order_only, readouts, signed_ks


@unittest.skipUnless(AVAILABLE, 'needs numpy')
class HccReferenceTest(unittest.TestCase):
    def test_reversed_signs_and_unprompted_genes(self):
        x = np.array([[3., 2., 0., -2., -3.], [-3., -2., 0., 2., 3.]])
        target = [1., 1., -1., -1.]
        idx = [0, 1, 3, 4]
        a = readouts(x, idx, target)
        self.assertEqual(a['bidirectional_ks'], [1., -1.])
        x[:, 2] = 10.
        b = readouts(x, idx, target)
        for key in ('reverse_pearson', 'reverse_cosine', 'reverse_spearman'):
            self.assertEqual(a[key], b[key])
            self.assertGreater(a[key][0], 0.)
            self.assertAlmostEqual(a[key][0], -a[key][1])

    def test_enrichment_ties_are_not_broken_by_gene_id(self):
        self.assertEqual(signed_ks(np.ones(5), [1, 3]), 0.)
        x = np.array([2., 2., 0., -3., -3.])
        self.assertEqual(signed_ks(x, [0, 2]), signed_ks(x, [1, 2]))
        self.assertRaises(ValueError, signed_ks, x, [0, 0])

    def test_bad_or_constant_profiles_are_not_zero_filled(self):
        self.assertRaises(ValueError, readouts, np.ones((1, 3)), [0, 1], [-1., 1.])
        self.assertRaises(ValueError, readouts, np.array([[np.nan, 2., 1.]]), [1, 2], [-1., 1.])
        self.assertRaises(ValueError, readouts, np.ones((1, 3)), [1, 1], [-1., 1.])

    def test_unconditional_preserves_failures_and_discards_old_ranks(self):
        src = [dict(attempt_id=i, status=s, score_calls=int(s=='ok')) for i, s in
               enumerate(['invalid','ok','duplicate','decode_failed','ok','ok'], 1)]
        src[5]['rank'] = 1
        src[4]['rank'] = 2
        result = order_only(src, 2)
        self.assertEqual([x.get('rank') for x in result], [None,1,None,None,2,None])
        self.assertEqual(sum(x['score_calls'] for x in result), 0)
        self.assertEqual(src[-1]['rank'], 1)
        self.assertNotIn('rank', src[1])
        self.assertEqual(sum('rank' in x for x in order_only(src, 5)), 3)
        self.assertRaises(ValueError, order_only, src[::-1], 2)
        self.assertRaises(ValueError, order_only, [dict(attempt_id=1, status='score_failed')], 2)

    @staticmethod
    def case():
        names = [f'c{i:02d}' for i in range(62)]
        cfg = dict(top_k=5, threshold_log10=.5, min_coverage=.8, source='synthetic')
        public = dict(library=names, config=cfg, indices=[0,1])
        lib = [dict(parent_id=k, context_id='HuH-7', viability_stratum='other', selectivity=i%3)
               for i, k in enumerate(names)]
        private = dict(library=lib, training=[dict(parent_id=k) for k in names[:29]],
                       validation_parents=names[29:35])
        methods = {'mock':[dict(seed=None, scores=[-(i//2) for i in range(62)])]}
        return public, private, methods

    def test_dedup_then_top_five_and_truth_is_not_a_sort_key(self):
        public, private, methods = self.case()
        before, ranks = evaluate_screen(public, private, methods)
        for row in private['library']:
            row['selectivity'] = int(row['selectivity'] == 0)
        after, other = evaluate_screen(public, private, methods)
        self.assertNotEqual(before['complete']['mock'], after['complete']['mock'])
        for part, start in [('complete',0), ('unseen',35)]:
            order = ranks[part]['mock'][0]['rank_indices']
            self.assertEqual(order, list(range(start,62)))
            self.assertEqual(order, other[part]['mock'][0]['rank_indices'])
            self.assertEqual(ranks[part]['mock'][0]['hit_counts'][1], 5)

    def test_partial_and_permuted_libraries_refused(self):
        public, private, methods = self.case()
        private['library'].reverse()
        self.assertRaises(ValueError, evaluate_screen, public, private, methods)
        private['library'].reverse()
        methods['mock'][0]['scores'].pop()
        self.assertRaises(ValueError, evaluate_screen, public, private, methods)
        public, private, methods = self.case()
        private['validation_parents'].pop()
        self.assertRaises(ValueError, evaluate_screen, public, private, methods)


if __name__ == '__main__':
    unittest.main()
