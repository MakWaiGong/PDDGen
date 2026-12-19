"""Small known-answer checks and an optional independent rescore of saved predictions."""
from collections import defaultdict
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sci_alignment_reference as a


class TestInverseRidge(unittest.TestCase):
    def setUp(self):
        train = [dict(parent_id=name, scaffold_id=name, cell_id='A', baseline=[1., 2., 3.],
                      observed=obs, dose_nm=1000, time_h=24)
                 for name, obs in [('c1ccccc1', [2., 1., 3.]), ('C1CCCCC1', [0., 3., 3.])]]
        self.params, self.info = a.train_model(a.base.Atlas(train, 3))
        self.q = dict(query_id='arbitrary-id', target=[1., -1., 0.], baseline=[1., 2., 3.],
                      dose_nm=1000, time_h=24, library=['C1CCNCC1', 'c1ccoc1'])

    def test_dual_equals_primal_with_intercept_and_unequal_scales(self):
        x = np.array([[1., 10.], [3., 5.], [-2., 4.], [9., 0.]])
        y = np.array([[1., 0., 1.], [0., 1., 1.], [1., 1., 1.], [0., 1., 1.]])
        model = a.ridge(x, y)
        z = x - x.mean(0)
        scale = np.linalg.norm(z) / np.sqrt(len(z))
        z /= scale
        primal = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y-y.mean(0)))
        query = (np.array([2., 3.]) - x.mean(0)) / scale
        self.assertAlmostEqual(model['scale'], scale)
        np.testing.assert_allclose(query @ primal + y.mean(0),
                                   query @ model['z'].T @ model['dual'] + model['ymean'], atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            a.ridge(np.ones_like(x), y)

    def test_no_candidate_response_or_private_identifiers(self):
        for bad in [dict(self.q, observed=[1, 0, 0]), dict(self.q, parent_id='C1CCNCC1'),
                    dict(self.q, library=[dict(parent_id='c1ccoc1', response=[0, 0, 1])]),
                    dict(self.q, library=['C1CCNCC1']*2), dict(self.q, library=['Cc1ccccc1'])]:
            with self.assertRaises(ValueError):
                a.rank(self.params, self.info, bad)
        original, _ = a.rank(self.params, self.info, self.q)
        changed, _ = a.rank(self.params, self.info, dict(self.q, query_id='c1ccoc1', library=self.q['library'][::-1]))
        self.assertEqual(original, changed)

    def test_ranking_uses_expression_and_training_labels(self):
        original, _ = a.rank(self.params, self.info, self.q)
        reverse, _ = a.rank(self.params, self.info, dict(self.q, target=[-1., 1., 0.]))
        def first(mapping):
            return max(mapping, key=mapping.get)
        self.assertEqual(first(original['inverse_ridge']), 'c1ccoc1')
        self.assertEqual(first(original['shuffled_ridge']), 'C1CCNCC1')
        self.assertEqual(first(reverse['inverse_ridge']), 'C1CCNCC1')
        self.assertEqual(set(original['inverse_ridge']), set(self.q['library']))
        for invalid in (dict(self.q, time_h=12), dict(self.q, dose_nm=10), dict(self.q, target=[0., 0., 0.])):
            self.assertEqual(a.rank(self.params, self.info, invalid)[0], {})

    def test_balanced_shuffle_keeps_context_support(self):
        groups = {'A': (list('abcde'), None), 'B': (list('abc'), None)}
        mapping = a.permute(groups)
        self.assertTrue(all(x != y for x, y in mapping.items()))
        for names, _ in groups.values():
            self.assertEqual(set(names), {mapping[x] for x in names})
        with self.assertRaisesRegex(ValueError, 'singleton'):
            a.permute({'A': (['a'], None)})


def verify_real(out):
    """Score Top-5 by hand from immutable IDs; bootstrap paired scaffold means."""
    summary = a.load(out / 'summary.json')
    assert a.load(out / 'fit.json') == summary['fit']
    assert a.file_hash(out / 'model.npz') == summary['fit']['checkpoint_sha256']
    assert a.file_hash(out / 'locked.json') == summary['replay']['lock_sha256']
    spec = a.base.pinned(a.base.VIEWS / 'manifest.json')['tasks'][a.TASK]
    truth = a.base.checked(a.base.VIEWS / a.TASK / 'private/truth.json', spec['truth_sha256'])
    queries = {row['query_id']: row for row in truth['queries']}
    report = summary['tasks'][a.TASK]
    assert len(queries) == report['queries'] == 56 and report['groups'] == 14
    assert report['protocol']['unique_top_k'] == 5 and report['protocol']['seeds'] == [29]
    trace = a.load(out / 'predictions/trace.json')
    assert all(t['inferred_context'][0] == queries[t['query_id']]['cell_id'] for t in trace)
    methods = {'PDDGen': a.base.pinned(a.base.ORIGINAL/a.TASK/'full.json')}
    for name, m in report['methods'].items():
        methods[name] = a.base.checked(out/'predictions'/(name+'.json'), m['prediction_sha256'])
    # Query ID and library order must never affect any score. A reversed prompt
    # is only a sensitivity probe; do not score or select models on these runs.
    params, meta = a.restore(out)
    info = meta['training']
    assignment = info['assignments']
    assert set(assignment) == set(assignment.values()) and all(m != v for m, v in assignment.items())
    public = a.base.checked(a.base.VIEWS/a.TASK/'public.json', spec['public_sha256'])
    changed_target = changed_assignment = 0
    def selected(scores):
        return set(sorted(scores, key=lambda mol: (-scores[mol], mol))[:5])
    for q, real, null in zip(public['queries'], methods['inverse_ridge']['rows'],
                             methods['shuffled_ridge']['rows'], strict=True):
        assert real['query_id'] == q['query_id'] == null['query_id']
        scores, _ = a.rank(params, info, dict(q, query_id='unused-id', library=q['library'][::-1]))
        assert scores['inverse_ridge'] == real['scores'] and scores['shuffled_ridge'] == null['scores']
        probe, _ = a.rank(params, info, dict(q, target=[-v for v in q['target']]))
        changed_target += selected(probe['inverse_ridge']) != selected(real['scores'])
        changed_assignment += selected(null['scores']) != selected(real['scores'])
    print('Top-5 changed under target reversal / training-label permutation:', changed_target, changed_assignment)
    previous = a.base.pinned(a.base.ROOT / 'runs/sciplex_v2/evaluation' / a.TASK / 'ridge/summary.json')
    for name in [*a.METHODS, 'paired_labels']:
        folder = out/'evaluation'/a.TASK/name
        for file, sha in a.load(folder/'sha256.json').items():
            assert a.file_hash(folder/file) == sha
        assert a.load(folder / 'summary.json')['framework_sha256'] == previous['framework_sha256']
    scores = {}
    for name, run in methods.items():
        groups = defaultdict(list)
        assert len(run['rows']) == 56 and {r['query_id'] for r in run['rows']} == set(queries)
        for row in run['rows']:
            assert row['seed'] == 29 and row['status'] == 'ok'
            q = queries[row['query_id']]
            labels = {x['parent_id']: x['response'] for x in q['library']}
            assert set(row['scores']) == set(labels)
            top = sorted(labels, key=lambda m: (-row['scores'][m], m))[:5]
            target = np.asarray(q['target'])
            measured = np.array([labels[x] for x in top])
            cosine = measured @ target / (np.linalg.norm(measured, axis=1)*np.linalg.norm(target))
            groups[q['scaffold_id']].append(cosine.mean())
        scores[name] = np.array([np.mean(groups[k]) for k in sorted(groups, key=repr)])
        ref = report['pddgen'] if name=='PDDGen' else report['methods'][name]['metrics'][report['primary']]
        assert len(groups) == ref['eligible_groups'] == 14 and ref['eligible_queries'] == 56
        assert abs(scores[name].mean() - ref['estimate']) < 1e-12
        print(name, 'Cos@5', scores[name].mean())
    for left, right, ref in [('PDDGen', m, report['methods'][m]['pddgen_minus_reference']) for m in a.METHODS] + [
            ('inverse_ridge', 'shuffled_ridge', report['aligned_minus_shuffled'])]:
        diff = scores[left] - scores[right]
        rng = random.Random(0)
        means = sorted(np.mean(rng.choices(diff, k=14)) for _ in range(1000))
        assert abs(ref['estimate'] - diff.mean()) < 1e-12
        np.testing.assert_allclose(ref['interval'], [means[24], means[974]], rtol=0, atol=1e-12)
        print(left, 'minus', right, diff.mean(), 'paired CI', ref['interval'])
    print('summary SHA256', a.file_hash(out / 'summary.json'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--verify-real']:
        if not __debug__:
            raise RuntimeError('enable Python assertions')
        verify_real(Path(sys.argv[2]))
    else:
        unittest.main()
