"""Boundary and known-answer tests; --verify-real RUN separately audits saved outputs."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sci_reference as sci
from pddgen.evaluation.validation import bindings


def sample(mol, delta, line='a', base=(1., 1., 1.)):
    return dict(parent_id=mol, scaffold_id=sci.chemistry(mol)[0], cell_id=line,
                dose_nm=1000, time_h=24, baseline=list(base),
                observed=[a + b for a, b in zip(base, delta)])


def fixture(task):
    query = dict(query_id='q', baseline=[1., 1., 1.], dose_nm=1000, time_h=24)
    p = dict(task=task, status='development', protocol_version='fixture', split_id='split',
             split_kind='unseen_scaffold', group_by='scaffold_id', seeds=[29], minimum_coverage=.8)
    private = dict(query_id='q', context_id='unseen', parent_id='c1ccncc1', scaffold_id='c1ccncc1',
                   replicate_group='rep1')
    if task == sci.PRED:
        p.update(representation='paired_expression')
        query.update(smiles='c1ccncc1')
        private.update(baseline=query['baseline'], observed=[3., 0., 1.])
    else:
        p.update(retrieval_mode='discovery', score_direction='higher', unique_top_k=1)
        query.update(library=['c1ccoc1', 'C1CCNCC1'], target=[2., -1., 0.])
        private.update(target=query['target'], library=[dict(context_id='unseen', parent_id=m,
                       replicate_group='rep2', endpoint_source='fixture', evidence_type='independent_measurement',
                       response=[2., -1., 0.] if i == 0 else [-2., 1., 0.])
                       for i, m in enumerate(query['library'])])
    truth = dict(task=task, split_id='split', source='unit-test fixture', panel=['g1', 'g2', 'g3'],
                 training=[dict(parent_id='c1ccccc1', scaffold_id='c1ccccc1', replicate_group='train')], queries=[private])
    b = bindings(p, truth)
    meta = dict(train_sha256=sci.digest('mock train'), panel_sha256=b['panel_sha256'],
                config_sha256=sci.digest('config'), environment={}, code_sha256=sci.digest('implementation'))
    public = dict(protocol=p, bindings=b, queries=[query], fit_sha256=meta['train_sha256'],
                  model_panel_sha256=meta['panel_sha256'], config_sha256=meta['config_sha256'])
    return public, meta, truth


class TestSciReference(unittest.TestCase):
    def setUp(self):
        self.train = [sample('c1ccccc1', [3., -1., 0.]), sample('c1ccccc1', [1., -1., 0.]),
                      sample('C1CCCCC1', [-2., 1., 0.]),
                      sample('c1ccccc1', [-5., 10., 0.], 'b', (10., 10., 10.))]
        self.atlas = sci.Atlas(self.train, 3)

    def test_context_replicates_and_unseen_compound(self):
        q = fixture(sci.PRED)[0]['queries'][0]
        values, trace = self.atlas.predict_one(sci.PRED, q, 29)
        self.assertEqual(trace['inferred_context'], ['a', 1000, 24])
        self.assertEqual(values['structure_1nn'], [3., 0., 1.])
        self.assertEqual(values['context_mean'], q['baseline'])  # not weighted by replicate count
        self.assertNotIn('structure_5nn', values)  # no silent 5 -> 2 fallback
        other, _ = self.atlas.predict_one(sci.PRED, dict(q, smiles='C1CCNCC1'), 29)
        self.assertEqual(other['structure_1nn'], [-1., 2., 1.])
        self.assertEqual(other['context_mean'], values['context_mean'])
        other, _ = self.atlas.predict_one(sci.PRED, dict(q, baseline=[10., 10., 10.]), 29)
        self.assertEqual(other['structure_1nn'], [5., 20., 10.])
        for missing in (dict(q, dose_nm=10), dict(q, time_h=36)):
            self.assertEqual(self.atlas.predict_one(sci.PRED, missing, 29)[0], {})

    def test_5nn_average(self):
        q = fixture(sci.PRED)[0]['queries'][0]
        train = self.train + [sample(mol, [5., 0., 0.]) for mol in ('C1CC1', 'C1CCCC1', 'C1CCOC1')]
        values, trace = sci.Atlas(train, 3).predict_one(sci.PRED, q, 29)
        self.assertEqual(len(trace['nearest']), 5)
        self.assertEqual(values['structure_5nn'], [4., 1., 1.])

    def test_reject_private_keys_overlap_or_repeated_candidates(self):
        q = fixture(sci.RETR)[0]['queries'][0]
        for contaminated in (dict(q, response=[1, 2, 3]), dict(q, parent_id='c1ccncc1'),
                             dict(q, library=[{'parent_id': 'c1ccoc1', 'response': [1, 0, 0]}]),
                             dict(q, library=['c1ccoc1']*2), dict(q, library=['Cc1ccccc1'])):
            with self.assertRaises(ValueError):
                self.atlas.predict_one(sci.RETR, contaminated, 29, 1)
        pp = fixture(sci.PRED)[0]['queries'][0]
        for contaminated in (dict(pp, target=[1, 0, 0]), dict(pp, observed=[1, 0, 0]),
                             dict(pp, smiles='c1ccccc1')):
            with self.assertRaises(ValueError):
                self.atlas.predict_one(sci.PRED, contaminated, 29)

    def test_public_bindings_and_duplicate_queries(self):
        public, meta, _ = fixture(sci.RETR)
        for key in ('fit_sha256', 'model_panel_sha256', 'config_sha256'):
            with self.assertRaisesRegex(ValueError, 'unbound'):
                sci.submit(self.atlas, dict(public, **{key: sci.digest('wrong')}), sci.RETR, meta)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            sci.submit(self.atlas, dict(public, queries=public['queries']*2), sci.RETR, meta)

    def test_candidate_role_disjointness(self):
        _, _, truth = fixture(sci.RETR)
        self.assertEqual(sci.audit_library(truth)['distinct_candidates'], 2)
        for changed in ({'parent_id': 'Cc1ccccc1'}, {'parent_id': 'c1ccncc1'}, {'replicate_group': 'rep1'}):
            bad = deepcopy(truth)
            bad['queries'][0]['library'][0].update(changed)
            with self.assertRaisesRegex(ValueError, 'candidate role overlap'):
                sci.audit_library(bad)

    def test_target_reversal_and_irrelevant_metadata(self):
        q = fixture(sci.RETR)[0]['queries'][0]
        scores, trace = self.atlas.predict_one(sci.RETR, q, 29, 1)
        self.assertEqual(trace['anchor'], 'c1ccccc1')
        changed, trace2 = self.atlas.predict_one(sci.RETR, dict(q, target=[-2., 1., 0.]), 29, 1)
        self.assertEqual(trace2['anchor'], 'C1CCCCC1')
        irrelevant = [dict(row, catalog='irrelevant', treatment_ids_sha256='unused') for row in self.train]
        reordered, _ = sci.Atlas(irrelevant, 3).predict_one(sci.RETR, dict(q, library=q['library'][::-1]), 29, 1)
        self.assertEqual(scores, reordered)
        for name in ('expression_bridge', 'structure_cosine'):
            self.assertEqual(set(scores[name]), set(q['library']))
            self.assertEqual(max(scores[name], key=scores[name].get), 'c1ccoc1')
            self.assertEqual(max(changed[name], key=changed[name].get), 'C1CCNCC1')
        self.assertEqual(self.atlas.predict_one(sci.RETR, dict(q, target=[0., 0., 0.]), 29, 1)[0], {})

    def test_matched_random_is_a_seeded_stratum_permutation(self):
        order = list('abcdefghijklmn')
        strata = {c: i % 3 for i, c in enumerate(order)}
        shuffled = sci.matched_random(order, strata, 29, 'q')
        self.assertEqual(shuffled, sci.matched_random(order, strata, 29, 'q'))
        self.assertNotEqual(shuffled, sci.matched_random(order, strata, 30, 'q'))
        self.assertEqual(sorted(shuffled), order)
        self.assertEqual([strata[c] for c in order], [strata[c] for c in shuffled])

    def test_independent_score_and_denominators(self):
        for task, method, metric in [(sci.PRED, 'structure_1nn', 'delta_pcc'),
                                     (sci.RETR, 'expression_bridge', 'measured_cosine_at_k')]:
            public, meta, truth = fixture(task)
            bundles, _ = sci.submit(self.atlas, public, task, meta)
            report, _ = sci.evaluate(public['protocol'], truth, bundles[method])
            stats = report['results']['model']['strata'][0]['metrics'][metric]
            self.assertAlmostEqual(stats['estimate'], 1.)
            self.assertEqual(stats['eligible_queries'], stats['total_queries'])
            self.assertEqual(stats['total_queries'], 1)
            if task == sci.PRED:
                other, _ = sci.evaluate(public['protocol'], truth, bundles['structure_5nn'])
                missing = other['results']['model']['strata'][0]['metrics'][metric]
                self.assertIsNone(missing['estimate'])
                self.assertEqual(missing['eligible_queries'], 0)
            else:
                altered = deepcopy(truth)
                altered['queries'][0]['library'][0]['response'] = [-2., 1., 0.]
                with self.assertRaisesRegex(ValueError, 'split_ids_sha256'):
                    sci.evaluate(public['protocol'], altered, bundles[method])
                public['bindings'] = bindings(public['protocol'], altered)
                fresh, _ = sci.submit(self.atlas, public, task, meta)
                self.assertEqual(bundles[method]['rows'], fresh[method]['rows'])
                other, _ = sci.evaluate(public['protocol'], altered, fresh[method])
                self.assertAlmostEqual(other['results']['model']['strata'][0]['metrics'][metric]['estimate'], -1.)


def verify_real(out):
    """Independent NumPy rescoring of the submitted arrays, not evaluation-engine calls."""
    summary = sci.load(out / 'summary.json')
    lock = sci.checked(out / 'locked.json', summary['lock_sha256'])
    assert sci.checked(out / 'fit.json', lock['fit_sha256']) == summary['fit']
    assert summary['fit']['code_sha256'] == sci.code_hash()
    assert summary['fit']['train_sha256'] == sci.file_hash(sci.FIT / 'train.json')
    for path, checksum in lock['files'].items():
        assert sci.file_hash(out / path) == checksum
    checks = dict(summary_sha256=sci.file_hash(out / 'summary.json'), tasks={})
    manifest = sci.pinned(sci.VIEWS / 'manifest.json')
    for task, methods in sci.METHODS.items():
        entry = summary['tasks'][task]
        assert entry['truth_sha256'] == manifest['tasks'][task]['truth_sha256']
        data = sci.checked(sci.VIEWS / task / 'private/truth.json', entry['truth_sha256'])
        queries = {q['query_id']: q for q in data['queries']}
        assert len(queries) == entry['queries'] and entry['protocol']['seeds'] == [29]
        metric, k = entry['primary'], entry['protocol'].get('unique_top_k')
        old = sci.pinned(sci.ROOT / 'runs/sciplex_v2/evaluation' / task / 'ridge/summary.json')
        assert old['results']['model']['strata'][0]['metrics'][metric] == entry['pddgen']
        audit = checks['tasks'][task] = dict(queries=len(queries), groups=entry['groups'], estimates={})
        traces = sci.load(out / 'predictions' / task / 'trace.json')
        assert len(traces) == len(queries) and set(queries) == {t['query_id'] for t in traces}
        assert all(t['inferred_context'][0] == queries[t['query_id']]['cell_id'] for t in traces)
        if task == sci.RETR:
            for t in traces:
                assert [t['strata'][m] for m in t['top_k_bridge']] == [t['strata'][m] for m in t['top_k_random']]
            audit.update(candidate_scaffolds=entry['disjoint_candidate_scaffolds'],
                         shared_selected=sum(t['shared_top_k'] for t in traces), selected=len(traces)*k)
        for name in methods:
            record = entry['methods'][name]
            ev = out / 'evaluation' / task / name
            for f, sha in sci.load(ev / 'sha256.json').items():
                assert sci.file_hash(ev / f) == sha
            scored = sci.load(ev / 'summary.json')
            assert scored['framework_sha256'] == old['framework_sha256']
            assert scored['results']['reference']['strata'][0]['metrics'] == record['metrics']
            sub = sci.checked(out / 'predictions' / task / (name + '.json'), record['prediction_sha256'])
            assert len(sub['rows']) == len(queries) and {r['query_id'] for r in sub['rows']} == set(queries)
            groups = defaultdict(list)
            for row in sub['rows']:
                assert row['status'] == 'ok' and row['seed'] == 29
                q = queries[row['query_id']]
                if task == sci.PRED:
                    y = np.asarray(q['observed']) - q['baseline']
                    pred = np.asarray(row['response']) - q['baseline']
                    value = np.corrcoef(y, pred)[0, 1]
                else:
                    lib = {item['parent_id']: np.asarray(item['response']) for item in q['library']}
                    assert set(lib) == set(row['scores'])
                    target = np.asarray(q['target'])
                    selected = sorted(lib, key=lambda x: (-row['scores'][x], x))[:k]
                    assert len(selected) == k
                    value = np.mean([np.dot(target, lib[x]) / (np.linalg.norm(target)*np.linalg.norm(lib[x]))
                                     for x in selected])
                groups[q['scaffold_id']].append(value)
            assert len(groups) == entry['groups']
            estimate = float(np.mean([np.mean(v) for v in groups.values()]))
            assert abs(estimate - record['metrics'][metric]['estimate']) < 1e-12
            assert abs(entry['pddgen']['estimate'] - estimate - record['pddgen_minus_reference']['estimate']) < 1e-12
            audit['estimates'][name] = estimate
            del sub
        del data, queries
    return checks


if __name__ == '__main__':
    if sys.argv[1:2] == ['--verify-real']:
        if not __debug__:
            raise RuntimeError('the audit requires Python assertions')
        print(json.dumps(verify_real(Path(sys.argv[2])), indent=2))
    else:
        unittest.main()
