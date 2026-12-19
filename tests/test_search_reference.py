"""Focused mechanics tests; actual measurements are checked by search_reference score."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import search_reference as app
from pddgen.benchmarks.search_reference import (closed_choices, plain_search, query_deltas,
                                               score_selected, select_closed, validate_closed)


class ClosedTest(unittest.TestCase):
    def setUp(self):
        self.lib = list(range(1, 19))
        self.z = np.random.default_rng(1).normal(size=(19, 4))
        self.scaffold = {i: i % 5 for i in self.lib}
        self.visits = []

    def run_control(self):
        def lookup(i):
            self.visits.append(i)
            return self.z[i]
        return closed_choices(self.z[0], self.lib, 98, self.z, self.scaffold, lookup, app.decisions)

    def test_shared_start_and_actual_calls(self):
        arms = self.run_control()
        validate_closed(arms, self.lib, 98)
        self.assertEqual(self.visits, sum((arms[k]['attempts'] for k in ('islands', 'independent', 'single')), []))
        self.assertEqual(27, len(self.visits))  # Three traces, two purely post-hoc selector variants.
        self.assertNotEqual(arms['single']['attempts'], arms['islands']['attempts'])
        self.assertEqual(len({tuple(a['attempts'][:3]) for a in arms.values()}), 1)

    def test_tamper_rejected(self):
        arms = self.run_control()
        for key, mutation in [('attempts', lambda a: a[:-1]), ('attempts', lambda a: a[::-1]),
                              ('selected', lambda a: a[:1] * 3), ('selected', lambda a: [777] + a[1:])]:
            x = copy.deepcopy(arms)
            x['single'][key] = mutation(x['single'][key])
            with self.assertRaises(ValueError):
                validate_closed(x, self.lib, 98)
        with self.assertRaises(ValueError):
            closed_choices(self.z[0], self.lib, 98, self.z, self.scaffold, lambda i: self.z[i],
                           lambda q, lib, seed, z, sc, lookup, flag: [lookup(i) for i in lib[:10]])

    def test_truth_isolation_and_counterfactual(self):
        roles = [(0, self.lib)]
        ix = np.arange(19)
        class QueryOnly:
            def __getitem__(self, ids):
                if ids.tolist() != [0]:
                    raise AssertionError('selection attempted to access a measured candidate')
                return np.ones((1, 4))
        query = query_deltas(roles, ix, QueryOnly(), np.zeros_like(self.z), ix)
        self.assertEqual(query.shape, (1, 4))
        changed = ix.copy(); changed[3] = 0
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            query_deltas(roles, ix, QueryOnly(), np.zeros_like(self.z), changed)
        observed = np.ones_like(self.z)
        def choose():
            prompt = query_deltas(roles, ix, observed, np.zeros_like(observed), ix)[0]
            return closed_choices(prompt, self.lib, 98, self.z, self.scaffold, self.z.__getitem__, app.decisions)
        chosen = choose()
        top = chosen['single']['selected']
        a = score_selected(0, top, observed, self.scaffold, .1)
        observed[1:] *= -1
        self.assertEqual(choose(), chosen)
        b = score_selected(0, top, observed, self.scaffold, .1)
        self.assertGreater(a[0], b[0]); self.assertEqual((a[1], b[1]), (1., -1.))

    def test_ties_and_acyclics(self):
        loss = {i: 1 for i in reversed(range(5))}
        scaffold = [None, 'a', 'a', 'b', 'c']
        self.assertEqual(select_closed(loss, scaffold, True), [1, 3, 4])
        self.assertEqual(select_closed(loss, scaffold, False), [0, 1, 2])


class Decoder(torch.nn.Module):
    latent_dim = 2
    max_length = 12

    def __init__(self):
        super().__init__()
        self.token = torch.nn.Parameter(torch.zeros(1))
        self.rounds = []

    def generate(self, z, **kwargs):
        self.rounds.append(z.clone())
        return [None, 'bad', 'a', 'a'] if len(self.rounds) == 1 else ['b', 'c', 'd', 'e']


class OpenTest(unittest.TestCase):
    def setUp(self):
        self.decoder = Decoder()
        self.opt = dict(islands=2, round_size=4, temperature=1., radius=.5, local_geometry=False)
        self.p = dict(task='conditional_generation', attempts_per_query=8, unique_top_k=3, scoring_calls_per_query=8)
        fake = lambda x: None if x == 'bad' else dict(parent_id=x, scaffold_id='shared')
        mock = patch('pddgen.evaluation.chemistry.describe_smiles', side_effect=fake)
        self.addCleanup(mock.stop); mock.start()

    def test_null_keeps_failures_and_never_scores(self):
        ledger, _ = plain_search(self.decoder, self.p, self.opt, 2)
        self.assertEqual(len(ledger), 8)
        self.assertEqual([a['status'] for a in ledger[:4]], ['decode_failed', 'invalid', 'ok', 'duplicate'])
        self.assertEqual([a['attempt_id'] for a in ledger if 'rank' in a], [3, 5, 6])
        self.assertEqual(sum(a['score_calls'] for a in ledger), 0)
        with self.assertRaises(ValueError):
            plain_search(self.decoder, self.p, self.opt, 2, target=torch.ones(2))

    def test_no_migration_and_no_scaffold_preference(self):
        class Model:
            def encode_parents(self, texts):
                return torch.tensor([[float(ord(t)-96)]*2 for t in texts])
            def response(self, ctx, z):
                return z
        p = dict(self.p, task='population_search', weights=[1, 1], scales=[1, 1],
                 tolerances=[None, None], epsilon=9.)
        result, _ = plain_search(self.decoder, p, self.opt, 23, model=Model(), target=torch.zeros(2), context=0)
        generator = torch.Generator().manual_seed(23)
        torch.randn((4, 2), generator=generator)
        base = torch.randn((4, 2), generator=generator)
        torch.testing.assert_close(self.decoder.rounds[1][::2], 1 + .5 * base[::2])
        torch.testing.assert_close(self.decoder.rounds[1][1::2], base[1::2])
        self.assertEqual([a['rank'] for a in result if 'rank' in a], [1, 2, 3])
        self.assertEqual(sum(a['score_calls'] for a in result), 5)
        with self.assertRaises(ValueError):
            plain_search(self.decoder, p, dict(self.opt, local_geometry=True), 23, model=Model(),
                         target=torch.zeros(2), context=0)


@unittest.skipUnless((app.OUT / 'summary.json').is_file(), 'needs local frozen search run')
class RealArtifactsTest(unittest.TestCase):
    def test_closed_ledger_vs_locked_metrics(self):
        summary = app.load(app.OUT / 'summary.json')
        closed = summary['closed']
        self.assertEqual(app.design(), summary['plan'])
        self.assertEqual(app.file_hash(app.OUT / 'closed/locked.json'), summary['locks_sha256']['closed'])
        sealed = app.load(app.OUT / 'closed/locked.json')
        old = app.load(app.RUN / 'catalog_scored/units.json')
        count = 0
        for f in range(5):
            rows = app.load(app.OUT / 'closed' / f'fold{f}.json')
            units = app.load(app.OUT / 'closed_scored' / f'fold{f}.json')
            roles = app.load(app.RUN / 'matched_replay' / f'eligible_{f}.json')
            self.assertEqual(app.digest(rows), sealed['hashes'][str(f)])
            self.assertEqual(app.digest(units), closed['units_sha256'][str(f)])
            for row, unit, (q, library) in zip(rows, units, roles, strict=True):
                self.assertEqual((row['q'], unit['query'], unit['fold']), (q, q, f))
                validate_closed(row['arms'], library, app.seed_for(f, q))
                self.assertEqual(old[count]['query'], q)
                for k, (hits, cosine) in zip(app.CLOSED[:2], old[count]['metrics'], strict=True):
                    self.assertEqual(hits, unit['metrics'][k][0])
                    # The old scorer batches query norms; our scorer normalizes one query at a time.
                    self.assertAlmostEqual(cosine, unit['metrics'][k][1], delta=np.finfo(float).eps)
                count += 1
            scores = np.array([[u['metrics'][k] for k in app.CLOSED] for u in units])
            np.testing.assert_allclose(scores.mean(0), closed['folds'][f], rtol=0., atol=1e-12)
        self.assertEqual(count, 4058)

    def test_structural_evidence_and_archive_effects(self):
        summary = app.load(app.OUT / 'summary.json')
        sealed = app.load(app.OUT / 'private/locked.json')
        self.assertEqual(app.file_hash(app.OUT / 'private/locked.json'), summary['locks_sha256']['private'])
        for task, arms in app.TASKS.items():
            _, _, original = app.read_task(task)
            for name in arms:
                folder = app.OUT / 'scored' / task / name
                for file, sha in app.load(folder / 'sha256.json').items():
                    self.assertEqual(app.file_hash(folder / file), sha)
                panel = summary[task]['arms'][name]
                self.assertEqual(panel['total']['attempts'], 28 * 128)
                self.assertIsNone(panel['endpoint'])
                self.assertFalse(any('predicted' in k for k in panel['metrics']))
                if name in original:
                    continue
                bundle = app.load(app.OUT / 'private' / task / (name + '.json'))
                self.assertEqual(app.digest(bundle), sealed['hashes'][task][name]['sha256'])
                app.check_traces(bundle, original, name)
                if name == 'single':
                    single = bundle['rows']
                if name == 'single_no_archive':
                    # With one leader, scaffold migration cannot change any proposal.
                    # Predictions and call traces must agree, not just aggregate validity.
                    def strip(row):
                        return [{k: v for k, v in a.items() if k != 'rank'} for a in row['attempts']]
                    pairs = list(zip(single, bundle['rows'], strict=True))
                    self.assertTrue(all(strip(a) == strip(b) for a, b in pairs))
                    self.assertTrue(any(a['attempts'] != b['attempts'] for a, b in pairs))


if __name__ == '__main__':
    unittest.main()
