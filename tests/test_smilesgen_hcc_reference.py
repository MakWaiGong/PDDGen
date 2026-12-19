"""Offline tests of the HCC-only adapter, without importing disease or drug activity records."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'baselines/adapters')]
AVAILABLE = (all(find_spec(p) is not None for p in ('torch','rdkit','numpy','pandas','h5py')) and
             (ROOT / 'baselines/upstream/SmilesGEN/model/RNN.py').exists())
if AVAILABLE:
    import torch
    import numpy as np
    from scripts.smilesgen_hcc_reference import guard
    from smilesgen_hcc_ref.data import SEEDS, project
    from smilesgen_hcc_ref.predict import condition_gradient
    from smilesgen_hcc_ref.score import summarize
    from smilesgen_hcc_ref.train import CFG, chunks
    from smilesgen_ref.core import Vocabulary, DoubleVAE


@unittest.skipUnless(AVAILABLE, 'requires pinned source and local PyTorch/RDKit environment')
class HCCBaselineTests(unittest.TestCase):
    def test_project_reads_only_selected_rows_and_coordinates(self):
        c = np.full((4,5), np.nan)
        y = np.full_like(c, np.nan)
        keep, panel = np.array([0,3]), [1,3]
        c[np.ix_(keep,panel)] = [[2.,3.],[4.,3.]]
        y[np.ix_(keep,panel)] = [[2.,5.],[3.,3.]]
        base, signs = project(c, y, keep, panel)
        np.testing.assert_array_equal(base, [[2,3],[4,3]])
        np.testing.assert_array_equal(signs, [[0,1],[-1,0]])
        with self.assertRaises(ValueError):
            project(c, y, np.array([0,1]), panel)

    def test_length_buckets_cover_exactly_once(self):
        vals = np.arange(1,513)
        batches = chunks(vals, np.random.default_rng(42))
        np.testing.assert_array_equal(np.sort(np.concatenate([x for x,_ in batches])), np.arange(len(vals)))
        for idx, width in batches:
            self.assertLessEqual(vals[idx].max(), width)
            self.assertLessEqual(width * len(idx), CFG['max_batch_tokens'])
        with self.assertRaises(ValueError):
            chunks(np.array([513]))

    def test_condition_diagnostic_is_local_and_sensitive(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(33)
        cfg = dict(CFG, emb=6, hidden=12, layers=2, latent=6, genes=4, gene_widths=[12])
        model = DoubleVAE(Vocabulary.fit(['ABC']), cfg).requires_grad_(False).eval()
        base, target = [0.,.2,.3,.1], [-1.,1.,1.,-1.]
        _, first = model.draw(base,target,29,3,5)
        audit = condition_gradient(model,base,target,29,first,3)
        self.assertGreater(audit['margin_gradient_l2'],0)
        self.assertEqual(audit['first_step_max_abs_error'], 0.)
        self.assertFalse(model.smiles.decoder.gru.training)
        with self.assertRaises(ValueError):
            condition_gradient(model,base,target,29,first+1,3)
        self.assertFalse(model.smiles.decoder.gru.training)

    def test_guard_blocks_activity_and_training_reads_in_prediction(self):
        for phase in ('prepare','fit','predict','verify','score'):
            with patch('sys.addaudithook') as add:
                guard(phase)
            callback = add.call_args.args[0]
            denied = ['data/processed/hcc_external_v1/private.json', 'data/raw/chembl37_hcc/activities.json',
                      'runs/hcc_external_v1/summary.json', 'runs/baseline_smilesgen_v1/best.npz']
            if phase == 'fit':
                denied.append('data/processed/hcc_external_v1/public.json')
            if phase != 'prepare':
                denied.append('data/processed/drug_blind_v1/treated.npy')
            if phase in ('predict', 'verify', 'score'):
                denied.append('runs/baseline_smilesgen_hcc_v1/cohort.npz')
            for name in denied:
                with self.assertRaises(PermissionError):
                    callback('open', (str(ROOT / name),))

    def test_structural_ledger_requires_all_seeds_and_failures(self):
        protocol = dict(task='disease_generation',unique_top_k=5,attempts_per_query=128,scoring_calls_per_query=128)
        attempts = [dict(attempt_id=j+1, status='decode_failed', score_calls=0) for j in range(128)]
        batches = [dict(seed=s, attempts=attempts) for s in SEEDS]
        registry = [dict(parent_id='dummy',scaffold_id=None)]
        result = summarize(batches,protocol,registry,[0,1])
        self.assertEqual(result['totals']['attempts'],640)
        self.assertEqual(result['failures']['decode_failed'],640)
        self.assertIsNone(result['means']['novelty'])
        self.assertIsNone(result['heldout_module_cosine'])
        with self.assertRaises(ValueError):
            summarize(batches[:-1],protocol,registry,[0,1])
        with self.assertRaises(ValueError):
            summarize(batches,dict(protocol, attempts_per_query=127),registry,[0,1])
