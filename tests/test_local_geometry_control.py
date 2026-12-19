"""Audit the v1 switch and verify stored accounting, never fit a model."""
import copy
import unittest
from unittest.mock import patch

import torch

from scripts import local_geometry_control as gate
from pddgen.models import search
from pddgen.models.conditional import ConditionalJEPA
from pddgen.evaluation.examples import example


class GeometryControlTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(41)
        self.model = ConditionalJEPA(3, 4, 8, 10).eval()
        self.ctx = self.model.context(torch.zeros(1, 3), torch.ones(1, 2))[1]
        self.p = example('population_search')['protocol']
        self.p.update(attempts_per_query=8, scoring_calls_per_query=8, unique_top_k=2)
        self.opts = dict(round_size=4, islands=1, radius=.3, temperature=.5, local_geometry=False)

    def invoke(self, audited=True):
        # Token placeholders and a synthetic registry; no molecular proposals in tests.
        batches = [['a', 'a', None, None], [None, 'b', 'b', None]]
        registry = lambda x: dict(parent_id=x, scaffold_id=x)
        with patch.object(self.model.molecule, 'generate', side_effect=batches), \
             patch.object(search, 'describe_smiles', side_effect=registry):
            args = self.model, self.ctx, torch.zeros(3), self.p
            if audited:
                return gate.observe(*args, self.opts, 49)
            return search.search(*args, dict(self.opts, local_geometry=True), 49)

    def test_jvps_count_even_if_decode_fails_and_hooks_are_transparent(self):
        ledger, start, record = self.invoke()
        self.assertEqual((ledger, start), self.invoke(audited=False))
        self.assertEqual(ledger[4]['status'], 'decode_failed')
        self.assertEqual(ledger[4]['score_calls'], 2)
        self.assertEqual((record['jvp'], record['jvp_rows'], record['decoded_rows'], record['total']), (2, 2, 2, 4))
        self.assertEqual(record['events'][0]['attempt_id'], 5)
        self.assertFalse(self.opts['local_geometry'])

    def test_misplaced_or_missing_charge_is_rejected(self):
        ledger, _, record = self.invoke()
        moved = copy.deepcopy(ledger)
        moved[4]['score_calls'] -= 2
        moved[6]['score_calls'] += 2
        with self.assertRaisesRegex(ValueError, 'per-attempt'):
            gate.certify(moved, record, 8, 4, 1)
        with self.assertRaisesRegex(ValueError, 'predictor count'):
            gate.certify(ledger, dict(record, jvp_rows=1), 8, 4, 1)
        with self.assertRaisesRegex(ValueError, 'budget'):
            gate.certify(ledger, record, 3, 4, 1)

    def test_no_room_for_jvp(self):
        self.p['scoring_calls_per_query'] = 6
        _, _, record = self.invoke()
        self.assertEqual(record['jvp'], 0)
        self.assertEqual(record['total'], 2)

    def test_instrumentation_restored_after_abort(self):
        originals = search.local_step, torch.autograd.functional.jvp, self.model.molecule.generate
        with self.assertRaisesRegex(ValueError, 'wall time limit'):
            gate.observe(self.model, self.ctx, torch.zeros(3), self.p, self.opts, 49, deadline=0.)
        self.assertEqual(originals, (search.local_step, torch.autograd.functional.jvp, self.model.molecule.generate))
        self.assertFalse(self.model.predictor._forward_pre_hooks)

    def test_guard_rejects_private_inputs(self):
        gate.input_guard('open', (str(gate.VIEWS / gate.TASK / 'public.json'),))
        for path in (gate.VIEWS / gate.TASK / 'private/truth.json', gate.VIEWS / gate.TASK / 'private/assessments.json',
                     gate.BASE / 'predictions' / gate.TASK / 'full.json'):
            with self.assertRaises(ValueError):
                gate.input_guard('open', (str(path),))


@unittest.skipUnless((gate.ROOT_OUT / 'summary.json').is_file(), 'requires the local development run')
class RealGeometryTest(unittest.TestCase):
    def test_all_actual_charges_and_starts(self):
        folder = gate.ROOT_OUT
        summary, ledger, traces, units = [gate.load(folder / (name + '.json'))
                                          for name in ('summary', 'ledger', 'traces', 'queries')]
        old = gate.load(gate.BASE / 'predictions' / gate.TASK / 'full.json')
        self.assertEqual(gate.digest(ledger), summary['receipt']['ledger'])
        self.assertEqual(gate.digest(traces), summary['receipt']['traces'])
        self.assertEqual(gate.digest(units), summary['queries_sha256'])
        self.assertEqual(gate.frozen_inputs()[0], summary['plan'])
        self.assertLessEqual(summary['receipt']['cuda_seconds'], 180.)
        self.assertEqual(len(traces), 28)
        scored = {r['query_id']: r for r in units if r['method'] == 'local_geometry'}
        attempts = jvps = decoded = 0
        for row, ref, trace in zip(ledger['rows'], old['rows'], traces, strict=True):
            self.assertEqual(row['query_id'], ref['query_id'])
            def start(item):
                # Final selection ranks can change after the initial round.
                return [{k: v for k, v in a.items() if k != 'rank'} for a in item['attempts'][:32]]
            self.assertEqual(start(row), start(ref))
            record = scored[row['query_id']]
            self.assertEqual(record['audit']['score_calls'], gate.certify(row['attempts'], trace, 128, 32, 4))
            self.assertEqual(record['audit']['measured'], 0)
            self.assertFalse(any('predicted' in key for key in record['metrics']))
            attempts += len(row['attempts'])
            jvps += trace['jvp']
            decoded += trace['decoded_rows']
        self.assertEqual(attempts, 3584)
        self.assertGreater(jvps, 0)
        self.assertEqual(jvps + decoded, summary['billing']['total'])


if __name__ == '__main__':
    unittest.main()
