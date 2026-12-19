"""Focused projection/decoder tests and a post-lock independent ledger audit."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rdkit import rdBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import linear_generation_control as g


class TestProjection(unittest.TestCase):
    def test_checkpoint_rejected_before_deserialization(self):
        with patch.object(torch, 'load') as reader:
            with self.assertRaisesRegex(ValueError, 'unrecognized'):
                g.verified_state(b'untrusted')
            reader.assert_not_called()

    def test_affine_solution_and_public_conditions(self):
        x = np.array([[1., 2.], [3., -1.], [2., 2.], [-2., 0.]])
        y = np.array([[0., 1.], [0., 2.], [1., 1.], [-1., 5.]])
        w, b = g.affine(x, y)
        centered = x - x.mean(0)
        scale2 = (centered**2).sum()/len(x)
        direct = np.linalg.solve(centered.T @ centered + scale2*np.eye(2), centered.T @ (y-y.mean(0)))
        np.testing.assert_allclose(w, direct, atol=1e-12)
        np.testing.assert_allclose(x.mean(0) @ w + b, y.mean(0), atol=1e-12)
        params = dict(centroids=np.array([[0., 1.], [5., 5.]]), w0=w, b0=b, w1=-w, b1=-b)
        plan = dict(lines=['A', 'B'], contexts=[{'key': [line, 1000, 24]} for line in ['A', 'B']])
        q = dict(query_id='id', dose_nm=1000, time_h=24, baseline=[1., 1.])
        z, key = g.projected(q, x[0], params, plan)
        self.assertEqual(key[0], 'A')
        np.testing.assert_array_equal(z, g.projected(dict(q, query_id='irrelevant'), x[0], params, plan)[0])
        np.testing.assert_allclose(-z, g.projected(dict(q, baseline=[5., 5.]), x[0], params, plan)[0])
        self.assertFalse(np.allclose(z, g.projected(q, x[1], params, plan)[0]))
        with self.assertRaisesRegex(ValueError, 'no training context'):
            g.projected(dict(q, time_h=12), x[0], params, plan)

    def test_public_view_rejects_test_structures_and_misaligned_pair(self):
        q = dict(query_id='1', baseline=[1., 2.], target=[2., -1.], dose_nm=1000, time_h=24, mismatch_id='2')
        p = dict(task=g.TASK, status='development', protocol_version='fixture', split_id='s',
                 split_kind='unseen_scaffold', group_by='scaffold_id', seeds=[29], minimum_coverage=.8,
                 unique_top_k=5, attempts_per_query=128, scoring_calls_per_query=128, chemistry='rdkit',
                 chemistry_version=rdBase.rdkitVersion, calibrated=False, evaluator_sha256=g.digest('uncalibrated'))
        bindings = dict(protocol_sha256=g.digest(p), training_corpus_sha256=g.digest('training'),
                        panel_sha256=g.digest(['a','b']), split_ids_sha256=g.digest('ids'))
        meta = dict(params=dict(genes=2), config={}, training_corpus_sha256=g.digest('fit'),
                    panel_sha256=bindings['panel_sha256'], environment=dict(rdkit=rdBase.rdkitVersion))
        other = dict(q, query_id='2', mismatch_id='1')
        public = dict(protocol=p, bindings=bindings, fit_sha256=g.digest('fit'), config_sha256=g.digest({}),
                      model_panel_sha256=bindings['panel_sha256'], queries=[q, other])
        self.assertEqual(len(g.visible_inputs(public, meta)[0]), 2)
        for bad in (dict(q, parent_id='C'), dict(q, smiles='CC'), dict(q, observed=[1.,2.]),
                    dict(q, mismatch_id='1'), dict(q, dose_nm=10000)):
            with self.assertRaises(ValueError):
                g.visible_inputs(dict(public, queries=[bad, other]), meta)

    def test_invalid_duplicates_and_unranked_tail_are_retained(self):
        raw = [None, 'C1', 'OCC', 'CCO', 'N', 'C', 'O', 'CO', 'CCCC', 'CCCCC']
        with rdBase.BlockLogs():
            rows = g.ledger(raw, 5, 4, {1: {'reason': 'unterminated'}})
        self.assertEqual([x['status'] for x in rows], ['decode_failed','invalid','ok','duplicate',
                        'ok','ok','ok','ok','ok','filtered'])
        self.assertEqual([(x['attempt_id'], x['rank']) for x in rows if 'rank' in x],
                         [(3,1),(5,2),(6,3),(7,4),(8,5)])
        self.assertEqual([x.get('raw_output') for x in rows], raw)
        self.assertEqual(sum(x['score_calls'] for x in rows), 0)

    def test_unterminated_and_empty_are_not_resampled(self):
        p = dict(attempts_per_query=4, unique_top_k=2)
        with torch.random.fork_rng(devices=[]):
            m = g.MoleculeVAE(2, 4, 5).eval()
        for param in m.parameters():
            param.data.zero_()
        for char, expected in [('C', 'unterminated'), ('', 'empty')]:
            m.readout.bias.data.zero_()
            m.readout.bias.data[g._ALPHABET.index(char)+1 if char else 0] = 5
            attempts, failed = g.decode(m, [1., 2.], p, 0., 29)
            self.assertEqual(len(attempts), 4)
            self.assertTrue(all(a['status'] == 'decode_failed' and a['failure_code'] == expected for a in attempts))
            self.assertEqual([failed[str(i)]['emitted_prefix'] for i in range(1,5)], [char*5]*4)
            self.assertFalse(m.embedding._forward_pre_hooks or m.readout._forward_hooks)


def verify_real(out):
    summary = g.load(out/'summary.json')
    original, spec = g.source()
    lock = g.base.checked(out/'locked.json', summary['replay']['lock_sha256'])
    predictions = g.base.checked(out/'predictions.json', lock['predictions_sha256'])
    trace = g.base.checked(out/'trace.json', lock['trace_sha256'])
    params, fit = g.restore(out, original, spec)
    assert fit == summary['fit'] and g.digest(fit) == lock['fit_sha256']
    for f, sha in g.load(out/'evaluation/sha256.json').items():
        assert g.file_hash(out/'evaluation'/f) == sha
    public = g.base.checked(g.base.VIEWS/g.TASK/'public.json', spec['public_sha256'])
    truth = g.base.checked(g.base.VIEWS/g.TASK/'private/truth.json', spec['truth_sha256'])
    queries = {q['query_id']:q for q in public['queries']}
    private = {q['query_id']:q for q in truth['queries']}
    assert len(queries) == len(trace) == len(predictions['rows']) == 28
    assert set(queries) == set(private) == {r['query_id'] for r in predictions['rows']}
    groups = defaultdict(lambda: defaultdict(list))
    changed = 0
    with rdBase.BlockLogs():
        for row, detail in zip(predictions['rows'], trace, strict=True):
            qid = row['query_id']
            q, qtruth = queries[qid], private[qid]
            assert row['seed'] == 29 and qid == detail['query_id']
            assert detail['decoder_seed'] == int(g.digest([29,qid])[:15],16)
            assert row['mismatch_id'] == q['mismatch_id'] == qtruth['mismatch_id']
            changed += row['attempts'] != row['permuted_attempts']
            for arm, target_id in [('attempts', qid), ('permuted_attempts', q['mismatch_id'])]:
                z, context = g.projected(q, queries[target_id]['target'], params, fit)
                np.testing.assert_array_equal(z, detail[arm]['latent'])
                assert context == detail[arm]['context'] and context[0] == qtruth['cell_id']
                assert len(row[arm]) == 128
                seen, ranks, valid = set(), [], 0
                for idx, item in enumerate(row[arm], 1):
                    assert item['attempt_id'] == idx and item['score_calls'] == 0
                    if item['status'] == 'decode_failed':
                        failure = detail[arm]['failed_decodes'][str(idx)]
                        assert failure['reason'] == item['failure_code']
                        if failure['reason']=='unterminated':
                            assert len(failure['emitted_prefix']) == original['params']['max_length']
                        continue
                    desc = g.describe_smiles(item['raw_output'])
                    if desc is None:
                        assert item['status'] == 'invalid'
                        continue
                    valid += 1
                    parent = desc['parent_id']
                    if parent in seen:
                        assert item['status'] == 'duplicate'
                    elif len(parent) <= original['params']['max_length']:
                        assert item['status'] == 'ok'
                        ranks.append(item.get('rank'))
                    else:
                        assert item['status'] == 'filtered'
                    seen.add(parent)
                assert ranks == [i if i<=5 else None for i in range(1,len(ranks)+1)]
                groups[arm][qtruth['scaffold_id']].append([valid,len(seen),min(len(ranks),5)])
    for arm, totals, prefix in [('attempts','true',''), ('permuted_attempts','mismatch','permuted_')]:
        counts = groups[arm]
        assert len(counts) == 14 and summary['totals'][totals]['attempts']==3584
        micro = np.sum([r for values in counts.values() for r in values], axis=0)
        macro = np.mean([np.mean(values, axis=0) for values in counts.values()], axis=0) / [128,128,5]
        assert list(micro) == [summary['totals'][totals][k] for k in ('valid','unique','selected')]
        expected = [summary['metrics'][prefix+k]['estimate'] for k in ('validity','valid_unique_yield','top_k_fill')]
        np.testing.assert_allclose(macro, expected, rtol=0, atol=1e-12)
        print(arm, micro.tolist(), macro.tolist())
    assert summary['metrics']['conditional_gain']['estimate'] is None
    print('queries with changed output under mismatch', changed, 'summary SHA256', g.file_hash(out/'summary.json'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--verify-real']:
        if not __debug__:
            raise RuntimeError('enable assertions for this audit')
        verify_real(Path(sys.argv[2]))
    else:
        unittest.main()
