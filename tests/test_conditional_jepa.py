"""Synthetic checks of prediction/truth isolation and equal-budget, decoded actions."""
import sys
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
AVAILABLE = all(find_spec(x) for x in ('torch', 'rdkit', 'numpy'))
if AVAILABLE:
    import torch
    from pddgen.models.conditional import ConditionalJEPA, same_line_loss, local_step
    from pddgen.models.search import distance, search
    from pddgen.evaluation import TASKS, bindings, digest, evaluate
    from pddgen.evaluation.chemistry import rdkit_version
    from pddgen.evaluation.examples import example
    from pddgen.evaluation.validation import GENERATION, RANKING
    from pddgen.training.fit import audit_folds
    from pddgen.training.predict import predict


@unittest.skipUnless(AVAILABLE, 'model extras absent')
class ConditionalTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(1)
        self.model = ConditionalJEPA(3, 4, 8, 30).eval()
        self.options = dict(islands=2, round_size=4, radius=.3, temperature=.5, local_geometry=False)
        self.meta = dict(params={'genes': 3}, environment={'rdkit': rdkit_version()},
                         config=dict(inference=dict(search=self.options)), training_corpus_sha256=digest('fit'),
                         model_sha256=digest('weight'), panel_sha256=digest(['left','mid','right']))

    def test_anchored_state_and_gradient_paths(self):
        x, y = torch.rand(4, 3), torch.rand(4, 3, requires_grad=True)
        dt = torch.ones(4, 2)
        self.model.fit_coordinates(x, y, dt)
        loss = self.model.objective(self.model.molecule.tokenize(['C','CC','CO','CN']), x, y, dt,
                                    torch.tensor([0, 0, 1, 1]), .001, .1)
        loss['jepa'].backward()
        self.assertIsNone(y.grad)
        for layer in (self.model.molecule.posterior, self.model.state[0], self.model.background[0]):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        ctx = self.model.context(x[:1], dt[:1])[1]
        z = self.model.encode_parents(['CCC', 'CCO'])
        self.assertFalse(torch.allclose(*self.model.response(ctx, z)))
        self.model.no_action = True
        torch.testing.assert_close(*self.model.response(ctx, z))

    def test_line_contrast_positives_and_singletons(self):
        b = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        self.assertLess(same_line_loss(b, torch.tensor([0,0,1,1])), same_line_loss(b, torch.tensor([1,0,1,0])))
        self.assertEqual(same_line_loss(b, torch.arange(4)), 0)
        self.assertEqual(same_line_loss(b, torch.zeros(4)), 0)

    def test_local_metric_and_target_direction(self):
        fn = lambda z: z * torch.tensor([2., .1])
        for tangent in (True, False):
            step = local_step(fn, torch.zeros(2), torch.tensor([1., 0.]), torch.eye(2), .2, tangent)
            if tangent:
                self.assertAlmostEqual(abs(step[1].item()), .2)
            else:
                self.assertAlmostEqual(step[0].item(), .2)

    def test_split_checks_derived_scaffold_and_control_reuse(self):
        r = dict(parent_id='c1ccccc1', scaffold_id='c1ccccc1', replicate_group='a',
                 treatment_ids_sha256='a', baseline=[0])
        for bad in [dict(r, scaffold_id='fake'), dict(r, parent_id='Cc1ccccc1', baseline=[1]),
                    dict(r, parent_id='C1CC1', scaffold_id='C1CC1', replicate_group='b', treatment_ids_sha256='b')]:
            with self.assertRaises(ValueError):
                audit_folds({'train': [r], 'test': [bad]})

    def test_jvp_charged_and_decoded_canonical_action_used(self):
        p = example('population_search')['protocol']
        p.update(attempts_per_query=8, scoring_calls_per_query=7)
        options = dict(self.options, local_geometry=True)
        ctx = self.model.context(torch.zeros(1, 3), torch.ones(1, 2))[1]
        with patch.object(self.model.molecule, 'generate', side_effect=[['OCC','CCO',None,'C C'],['CO','CN','N','CC']]):
            rows, _ = search(self.model, ctx, torch.zeros(3), p, options, 23)
        self.assertEqual([a['status'] for a in rows[:4]], ['ok','duplicate','decode_failed','invalid'])
        self.assertEqual(sum(x['score_calls'] for x in rows), 7)
        self.assertEqual(rows[4]['score_calls'], 3)
        torch.testing.assert_close(torch.tensor(rows[0]['prediction']), self.model.response(ctx, self.model.encode_parents(['CCO']))[0])
        _, hit = distance(torch.tensor([[0., .21, 0.]]), torch.zeros(3), p)
        self.assertFalse(hit.item())

    def bundle(self, task):
        b = example(task)
        p, t = b['protocol'], b['truth']
        items = []
        for q in t['queries']:
            v = dict(query_id=q['query_id'], baseline=[1.,1.,1.], time_h=24, dose_nm=1000)
            if task == 'perturbation_prediction':
                v['smiles'] = 'CC'
            elif task.startswith('disease_'):
                v.update(prompt_indices=[0,2], target=[.1,.2])
            else:
                v['target'] = q['target']
            if task in RANKING:
                v['library'] = ['CC', 'O', 'CCC', 'C1CC1']
                for x, name in zip(q['library'], v['library']):
                    x['parent_id'] = name
            if task in GENERATION:
                p.update(chemistry='rdkit', chemistry_version=rdkit_version())
            if 'mismatch_id' in q:
                v['mismatch_id'] = q['mismatch_id']
            items.append(v)
        tokens = bindings(p,t)
        v = dict(protocol=p, queries=items, bindings=tokens, fit_sha256=digest('fit'),
                 config_sha256=digest(self.meta['config']), model_panel_sha256=self.meta['panel_sha256'])
        a = dict(task=task, chemistry_version=rdkit_version(), results=[], **tokens) if task in GENERATION else None
        if 'evaluator_sha256' in p:
            a['evaluator_sha256'] = p['evaluator_sha256']
        return v, t, a

    def test_all_six_real_model_contracts_and_absent_endpoints(self):
        for task in TASKS:
            with self.subTest(task=task):
                public, truth, assess = self.bundle(task)
                with patch.object(self.model.molecule, 'generate', return_value=['C1CC1','CC','CC','C C']):
                    run = predict(public, self.model, self.meta, 'full', 'cpu')
                report, details = evaluate(public['protocol'], truth, run, assess)
                self.assertEqual(len(details), 2)
                if task in GENERATION:
                    self.assertFalse(report['results']['model']['strata'][0]['primary_available'])
                    self.assertEqual(details[0]['audit']['score_calls'], 2)

    def test_secret_swaps_only_change_evaluation_not_ranking(self):
        public, truth, _ = self.bundle('phenotype_retrieval')
        run = predict(public, self.model, self.meta, 'full', 'cpu')
        for x in truth['queries'][0]['library']:
            x['response'] = [-1.,0.,0.]
        public['bindings'] = bindings(public['protocol'], truth)
        altered = predict(public, self.model, self.meta, 'full', 'cpu')
        self.assertEqual(run['rows'][0]['scores'], altered['rows'][0]['scores'])
        for extra in ('observed','parent_id','response','selectivity','moa','measured','plate_id'):
            bad = deepcopy(public)
            bad['queries'][0][extra] = 'private'
            with self.assertRaisesRegex(ValueError, 'unexpected fields'):
                predict(bad, self.model, self.meta, 'full', 'cpu')
        public['fit_sha256'] = digest('other split')
        with self.assertRaisesRegex(ValueError, 'wrong model data'):
            predict(public, self.model, self.meta, 'full', 'cpu')
