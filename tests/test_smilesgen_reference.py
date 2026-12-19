"""Adapter tests use fabricated tensors, not test set labels or saved predictions."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'baselines/adapters')]
AVAILABLE = (find_spec('torch') is not None and find_spec('rdkit') is not None and
             (ROOT / 'baselines/manifests/SmilesGEN.json').exists() and
             (ROOT / 'baselines/upstream/SmilesGEN/model/RNN.py').exists())
if AVAILABLE:
    import torch
    from smilesgen_ref.core import PLAN, DoubleVAE, Vocabulary, verify_source
    from smilesgen_ref.predict import attempts, generate


@unittest.skipUnless(AVAILABLE, 'requires the local pinned upstream source, RDKit and PyTorch')
class SmilesGENTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(3)
        self.vocab = Vocabulary.fit(['AA', 'ABB', 'CB'])
        self.cfg = dict(PLAN, latent=5, emb=6, hidden=10, layers=2, genes=4, gene_widths=[8])
        self.model = DoubleVAE(self.vocab, self.cfg)

    def test_train_only_vocabulary(self):
        original = self.vocab.tokens.copy()
        self.assertEqual(self.vocab.encode('Z'), [1, 3, 2])
        self.assertEqual(original, self.vocab.tokens)
        self.assertEqual(self.vocab.decode(self.vocab.encode('ABC')[1:-1]), 'ABC')
        with self.assertRaises(ValueError):
            self.vocab.encode('A\nB')

    def test_genuine_upstream_cores_and_vectorized_teacher(self):
        self.assertEqual(verify_source()['files_verified'], 15)
        self.assertEqual(type(self.model.smiles.encoder).__module__, '_smilesgen_RNN')
        self.assertEqual(type(self.model.gene).__module__, '_smilesgen_GeneVAE')
        model = self.model.eval()
        tok = self.vocab.batch(['ABC', 'CB'], 'cpu')
        z, cond = torch.randn(2, 5), torch.randn(2, 5)
        expected = model.smiles.decoder(tok[:, 1:], z, cond, temperature=1.)
        torch.testing.assert_close(model.teacher(tok, z, cond), expected)

    def test_joint_gradients_and_public_condition(self):
        tok = self.vocab.batch(['ABC', 'BC'], 'cpu')
        observed, ctrl = torch.rand(2, 4), torch.rand(2, 4)
        self.model.fit_scaler(observed, ctrl)
        self.model.loss(tok, .9, observed, ctrl)[0].backward()
        for sub in (self.model.smiles.encoder, self.model.smiles.decoder,
                    self.model.gene.encoder, self.model.gene.decoder):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                                for p in sub.parameters()))
        self.model.eval()
        zero, one = [0.] * 4, [1.] * 4
        x, fx = self.model.draw(zero, one, 29, 32, 12)
        replay, copy = self.model.draw(zero, one, 29, 32, 12)
        self.assertEqual(x, replay)
        self.assertTrue(torch.equal(fx, copy))
        swapped, fy = self.model.draw(zero, zero, 29, 32, 12)
        self.assertGreater(float((fx - fy).abs().max()), 1e-6)
        self.assertNotEqual(x, swapped)

    def test_budget_invalid_duplicate_and_unterminated(self):
        with patch('smilesgen_ref.predict.describe_smiles', side_effect=lambda s: {'parent_id': s} if s else None):
            rows, trace = attempts(self.vocab, [[4, 2, 5], [2], [4, 2], [5, 5], [5, 2]], 1)
        self.assertEqual([r['status'] for r in rows], ['ok', 'invalid', 'duplicate', 'decode_failed', 'ok'])
        self.assertEqual([r.get('rank') for r in rows], [1, None, None, None, None])
        self.assertEqual(trace, [[4, 2], [2], [4, 2], [5, 5], [5, 2]])
        self.assertEqual(sum(r['score_calls'] for r in rows), 0)

    def test_same_seed_perturbs_target_only(self):
        index = {'a': dict(baseline=[1.]*4, target=[.2]*4, mismatch_id='b'),
                 'b': dict(baseline=[1.]*4, target=[.3]*4, mismatch_id='a')}
        with patch.object(self.model, 'draw', return_value=([[2]] * 128, torch.zeros(128, 3))) as draw, \
                patch('smilesgen_ref.predict.describe_smiles', return_value=None):
            run, _, _ = generate(self.model, {'bindings': {}}, index, ['baseline', 'target'], {'model_sha256': 'f'*64}, {})
        self.assertEqual(len(run['rows']), 2)
        self.assertEqual(draw.call_count, 4)
        a, b = (r.args for r in draw.call_args_list[:2])
        self.assertEqual(a[0], b[0]); self.assertNotEqual(a[1], b[1]); self.assertEqual(a[2:], b[2:])
        self.assertEqual(a[-2], 128)

    def test_process_input_guard(self):
        from scripts.smilesgen_reference import guard_inputs, OUT
        for stage in ('predict', 'fit'):
            with patch('sys.addaudithook') as hook:
                guard_inputs(stage)
            handler = hook.call_args.args[0]
            blocked = ['data/processed/sciplex_views_v2/conditional_generation/private/truth.json',
                       'data/processed/sciplex_v1/private/test.json', 'runs/sciplex_v2/anything']
            train = 'data/processed/sciplex_v1/fit/train.json'
            test_view = 'data/processed/sciplex_views_v2/conditional_generation/public.json'
            blocked.append(train if stage == 'predict' else test_view)
            for name in blocked:
                with self.assertRaises(PermissionError):
                    handler('open', (str(ROOT / name),))
            handler('open', (str(ROOT / (test_view if stage == 'predict' else train)),))
            handler('open', (str(OUT / 'best.npz'),))
