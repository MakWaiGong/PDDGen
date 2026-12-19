from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
READY = all(find_spec(k) for k in ('numpy', 'torch', 'rdkit', 'scipy'))
if READY:
    import torch
    from benchmark_r3 import generate, schedule
    from audit_search_r3 import Replay, matched
    from search_r3 import CONFIG, Fork, State, load, validate
    from coverage_search import Elite


@unittest.skipUnless(READY, 'optional research dependencies')
class R3Tests(unittest.TestCase):
    def test_contract(self):
        cfg = load(CONFIG)
        self.assertEqual(validate(cfg)['attempts'], 65536)
        for key, value in [('width', 16), ('rounds', 23), ('initial', False), ('score_ceiling', 1)]:
            invalid = load(CONFIG)
            invalid['large'][key] = value
            with self.assertRaises(ValueError):
                validate(invalid)
        cfg['arms']['local256'][1] = True
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_start_isolation_and_migration_only_when_requested(self):
        init = State(0, 23, 0, {'A', 'B'}, [Elite(None, 1., 'A', 0, False),
                                          Elite(None, 2., 'B', 2, False)], {0: 0, 2: 0}, 4)
        local = Fork(init, 2, False, 1)
        migrated = Fork(init, 2, True, 1)
        self.assertIsNone(local.leaders[1])
        self.assertEqual([x.index for x in migrated.leaders], [0,2])
        local.visited.add('Z')
        local.archive.clear()
        local.depth[0] = 9
        self.assertNotIn('Z', init.visited)
        self.assertEqual(len(migrated.archive), 2)
        self.assertEqual(init.depth[0], 0)
        self.assertEqual(Fork(init, 0, False, 1).leaders, [])

    def test_short_starts_update_only_after_complete_batches(self):
        s = Fork(State(0, 23, 0, attempts=4), 2, False, 2)
        s.reselect([Elite(None, 1., 'A', 4, False)])
        self.assertEqual(s.leaders, [None,None])
        s.reselect([Elite(None, 2., 'B', 6, False)])
        self.assertEqual(s.leaders[0].index, 4)
        self.assertIsNone(s.leaders[1])
        self.assertFalse(s.waiting)
        with self.assertRaises(ValueError):
            Fork(s, 2, False, 1)

    def test_fixed_budget_includes_failures_and_duplicates(self):
        design = load(CONFIG)['original_protocol']
        p = dict(task='population_search', attempts_per_query=128, scoring_calls_per_query=128,
                 unique_top_k=5, weights=[.5,.5], scales=[1,1], tolerances=[None,None], epsilon=.1)
        model = SimpleNamespace(training=False, molecule=SimpleNamespace(max_length=15),
                                encode_parents=lambda seq:torch.zeros((len(seq),2)),
                                response=lambda ctx,z:z)
        values = (torch.zeros((1,2)),)*4
        draws = [None, 'C', 'C', 'N', 'O'] + [None]*27
        with patch('benchmark_r3.decode', return_value=draws) as decode:
            ledgers, _ = generate(model, values, p, design, {}, 29, 'example')
            self.assertEqual(decode.call_count, 13)
        for arm, rows in ledgers.items():
            self.assertEqual(len(rows[0]), 128)
            self.assertEqual([x['attempt_id'] for x in rows[0]], list(range(1,129)))
            self.assertEqual(sum(x['score_calls'] for x in rows[0]), 3)
            self.assertEqual([x['rank'] for x in rows[0] if 'rank' in x], [1,2,3])
            self.assertEqual(rows[0][2]['status'], 'duplicate')
            self.assertEqual(rows[0][1]['prediction'], [0.,0.])
            self.assertEqual(rows[0][33]['status'], 'duplicate')
        with self.assertRaises(ValueError):
            schedule(dict(p,attempts_per_query=65536), design)
        with self.assertRaises(ValueError):
            generate(model, values, dict(p, tolerances=[0,None]), design, {}, 29, 'example')

    def test_replay_uses_first_hit_ordinal_and_checks_ancestry(self):
        start = Replay()
        start.record([0,0,0,[],{'ok':1,'empty':1},[[0,'A','s',2.,0]],[],{'dpb':[1]},[1]],4)
        a = start.branch(2,False,2)
        a.record([0,0,2,[0,None],{'ok':2},[[2,'B','b',1.,1],[3,'C','c',3.,0]],[],{'dpb':[1,3]},[2,2]],4)
        self.assertEqual(a.leaders,[0,None])
        a.record([0,0,4,[0,None],{'duplicate':1,'ok':1},[[5,'D','d',2.,0]],[[4,'duplicate','A']],{'dpb':[2]},[1]],4)
        self.assertEqual(a.leaders,[2,5])
        self.assertEqual(a.first,{1:1,3:3,2:4})
        self.assertEqual(matched(a.first,2),1/8146)
        self.assertEqual(a.snapshot()['valid'],5)
        self.assertEqual(a.snapshot()['productive'],.5)
        self.assertEqual(start.first,{1:1})
        with self.assertRaises(ValueError):
            a.record([0,0,6,[2,5],{'ok':1},[[6,'E','e',1.,1]],[],{'dpb':[]},[]],4)

    def test_unknown_duplicate_and_false_leader_rejected(self):
        with self.assertRaises(ValueError):
            Replay().record([0,0,0,[],{'duplicate':1},[],[[0,'duplicate','A']],{'dpb':[]},[]],4)
        with self.assertRaises(ValueError):
            Replay().record([0,0,0,[7],{'empty':1},[],[],{'dpb':[]},[]],4)


if __name__ == '__main__':
    unittest.main()
