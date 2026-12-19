"""Hand-computable offline tests. The synthetic fixtures are not benchmark scores."""
from copy import deepcopy
import csv
import hashlib
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pddgen.evaluation import TASKS, bindings, digest, evaluate, input_hashes
from pddgen.evaluation.cli import load, main
from pddgen.evaluation.examples import example
from pddgen.evaluation.metrics import Score, auroc, spearman
from pddgen.evaluation.reporting import summarize


def rebind(b):
    for role in ('predictions', 'reference', 'assessments'):
        if role in b:
            b[role].update(bindings(b['protocol'], b['truth']))
    return b


def first(b):
    return evaluate(**rebind(b))[1][0]


def summary(b, method='model'):
    return evaluate(**rebind(b))[0]['results'][method]['strata'][0]['metrics']


class ReplayTest(unittest.TestCase):
    def test_all_tasks_and_differences(self):
        expected = {
            'perturbation_prediction': ('delta_pcc', 1, -0.5),
            'phenotype_retrieval': ('measured_cosine_at_k', 1, 0),
            'conditional_generation': ('conditional_gain', 1, 0),
            'disease_screening': ('enrichment_at_k', 2, 0),
            'disease_generation': ('heldout_module_cosine', 1, 0.5),
            'population_search': ('measured_hit_scaffolds', 1, 1),
        }
        self.assertEqual(expected.keys(), TASKS.keys())
        for task, (metric, value, reference) in expected.items():
            with self.subTest(task=task):
                b = example(task)
                before = digest(b)
                report, rows = evaluate(**b)
                self.assertEqual(digest(b), before)
                self.assertEqual(report['primary_metric'], metric)
                self.assertEqual(report['evidence'], 'synthetic')
                self.assertEqual(len(rows), 4)
                for label, wanted in [('model', value), ('reference', reference),
                                      ('model_minus_reference', value - reference)]:
                    m = report['results'][label]['strata'][0]['metrics'][metric]
                    self.assertAlmostEqual(m['estimate'], wanted)
                    self.assertEqual(m['coverage'], 1)
                    self.assertIsNone(m['interval'])

    def test_missing_denominator_and_common_keys(self):
        b = example('perturbation_prediction')
        b['predictions']['rows'].pop()
        b['reference']['rows'].pop(0)
        m = summary(b)['delta_pcc']
        self.assertEqual((m['eligible_units'], m['total_units']), (1, 2))
        self.assertIsNone(m['estimate'])
        self.assertAlmostEqual(m['observed_only'], 1)
        self.assertEqual(summary(b, 'model_minus_reference')['delta_pcc']['eligible_units'], 0)
        self.assertIn('missing_output', evaluate(**b)[1][1]['reasons'])

    def test_failed_query_not_a_zero(self):
        b = example('disease_screening')
        b['predictions']['rows'] = [dict(query_id='one', seed=17, status='timeout', failure_code='limit')]
        stats = summary(b)
        self.assertEqual(stats['output_returned']['estimate'], 0)
        self.assertIsNone(stats['enrichment_at_k']['observed_only'])
        self.assertEqual(first(b)['audit']['failure_code'], 'limit')

    def test_group_weighting_and_seed_pairing(self):
        queries = {s: {'parent_id': s[0]} for s in ['a', 'ab', 'b']}
        p = dict(status='demo', group_by='parent_id', seeds=[1, 2], minimum_coverage=0.5)
        units = {(q, seed): Score({'m': float(q == 'b')}) for q in queries for seed in p['seeds']}
        units['ab', 2] = Score()
        m = summarize(p, queries, units, 'm')['m']
        self.assertEqual(m['estimate'], 0.5)
        self.assertEqual((m['total_groups'], m['complete_queries'], m['eligible_units']), (2, 2, 5))
        ref = deepcopy(units)
        ref['b', 1].values['m'] = -1
        ref['b', 2] = Score()
        self.assertEqual(summarize(p, queries, units, 'm', ref)['m']['estimate'], 1)

    def test_paired_group_interval_is_reproducible(self):
        p = dict(status='demo', group_by='group', seeds=[0], minimum_coverage=1)
        queries = {str(i): {'group': str(i)} for i in range(12)}
        a = {(q, 0): Score({'m': int(q)}) for q in queries}
        b = {(q, 0): Score({'m': int(q) - 3}) for q in queries}
        self.assertEqual(summarize(p, queries, a, 'm', b)['m']['interval'], [3, 3])
        self.assertEqual(summarize(p, queries, a, 'm'), summarize(p, dict(reversed(list(queries.items()))), a, 'm'))

    def test_cohorts_not_pooled(self):
        b = example('disease_screening')
        b['truth']['queries'][1]['cohort_id'] = 'replication'
        r, _ = evaluate(**rebind(b))
        self.assertEqual([s['cohort'] for s in r['results']['model']['strata']],
                         ['synthetic-cohort', 'replication'])

    def test_wrong_binding_wrong_run_and_unknown_keys(self):
        for key in ('panel_sha256', 'training_corpus_sha256', 'protocol_sha256', 'split_ids_sha256'):
            b = example('population_search')
            b['predictions'][key] = '0' * 64
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                evaluate(**b)
        for edit in ({'seed': 2}, {'query_id': 'missing'}, {'target': [1, 0, 0]},
                     {'seed': True}, {'status': 'skipped'}):
            b = example('perturbation_prediction')
            b['predictions']['rows'][0].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                evaluate(**b)
        b = example('disease_generation')
        b['reference']['model_sha256'] = digest('different')
        with self.assertRaisesRegex(ValueError, 'share'):
            evaluate(**b)

    def test_frozen_requires_real_bindings_and_trusted_receipt(self):
        b = example('perturbation_prediction')
        p = b['protocol']
        p['status'] = 'frozen'
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            evaluate(**rebind(b))
        b['truth']['source'] = 'fixture-for-testing-only'
        with self.assertRaises(ValueError):
            evaluate(**rebind(b))
        tokens = bindings(p, b['truth'])
        tokens.pop('protocol_sha256')
        p['freeze'] = dict(**tokens, eligible_contexts=['context'], primary_metric_version='v1',
                           profile_quality_rule='verified', exclusion_rules_sha256=digest('exclusions'),
                           approved_by='fixture')
        for role in ('predictions', 'reference'):
            b[role].update(code_sha256=digest('code'), visible_fields=['baseline', 'molecule'],
                           pretraining='none', environment='test')
        rebind(b)
        with self.assertRaises(ValueError):
            evaluate(**b)
        receipt = digest(input_hashes(**b))
        self.assertEqual(evaluate(**b, expected_input_sha256=receipt)[0]['input_sha256'], receipt)
        b['predictions']['rows'][0]['response'][0] = 100
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            evaluate(**b, expected_input_sha256=receipt)
        b['truth']['panel'].reverse()
        with self.assertRaisesRegex(ValueError, 'frozen panel'):
            evaluate(**rebind(b), expected_input_sha256=receipt)

    def test_split_leaks_and_repeated_identifiers(self):
        for kind, axis in [('unseen_scaffold_and_cell', 'cell_id'),
                           ('unseen_scaffold_and_cell', 'scaffold_id'), ('unseen_parent', 'parent_id'),
                           ('unseen_cell', 'cell_id'), ('random', 'replicate_group')]:
            b = example('phenotype_retrieval')
            b['protocol']['split_kind'] = kind
            training = b['truth']['training'][0]
            training.update(cell_id='new', context_id='training-context')
            training[axis] = b['truth']['queries'][0][axis]
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'leakage'):
                evaluate(**rebind(b))
        for role, key in [('truth', 'queries'), ('predictions', 'rows'), ('assessments', 'results')]:
            b = example('conditional_generation')
            b[role][key].append(b[role][key][0])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                evaluate(**rebind(b))

    def test_context_and_visibility_must_be_consistent(self):
        b = example('perturbation_prediction')
        b['truth']['queries'][1]['cell_id'] = 'another-cell'
        with self.assertRaisesRegex(ValueError, 'mixed cells'):
            first(b)
        b = example('disease_screening')
        b['predictions']['visible_fields'] = ['selectivity']
        with self.assertRaisesRegex(ValueError, 'private fields'):
            first(b)

    def test_separate_acyclic_clusters(self):
        b = example('perturbation_prediction')
        b['protocol'].update(split_kind='unseen_scaffold', group_by='scaffold_id')
        b['truth']['queries'][0]['scaffold_id'] = None
        with self.assertRaisesRegex(ValueError, 'acyclic_cluster'):
            first(b)
        b['truth']['queries'][0]['acyclic_cluster'] = 'test-cluster'
        self.assertAlmostEqual(first(b)['metrics']['delta_pcc'], 1)
        b['truth']['training'][0].update(scaffold_id=None, acyclic_cluster='test-cluster')
        with self.assertRaisesRegex(ValueError, 'leakage'):
            first(b)

    def test_observation_vs_prediction_evidence(self):
        b = example('population_search')
        b['truth']['source'] = 'fixture-for-testing-only'
        b['protocol']['status'] = 'development'
        m = summary(b)
        self.assertEqual(m['measured_hit_scaffolds']['evidence_type'], 'independent_measurement')
        self.assertEqual(m['predicted_hit_scaffolds']['evidence_type'], 'prediction_only')
        self.assertEqual(m['validity']['evidence_type'], 'structure')


class ForwardAndRankingTest(unittest.TestCase):
    def test_state_and_effect_distinct(self):
        b = example('perturbation_prediction')
        b['truth']['queries'][0].update(baseline=[0, 4, 8], observed=[1, 4, 8])
        b['predictions']['rows'][0]['response'] = [-1, 4, 8]
        values = first(b)['metrics']
        self.assertGreater(values['state_pcc'], 0.9)
        self.assertAlmostEqual(values['delta_pcc'], -1)
        self.assertAlmostEqual(values['delta_mse'], 4 / 3)
        self.assertEqual(values['direction_agreement'], 0)

    def test_plate_centering_and_unidentifiable_residuals(self):
        b = example('perturbation_prediction')
        s = first(b)['metrics']
        self.assertAlmostEqual(s['plate_centered_pcc'], 1)
        self.assertAlmostEqual(s['within_plate_pcc'], 1)
        self.assertAlmostEqual(s['goal_distance_spearman'], 1)
        b['predictions']['rows'][1]['response'] = [2, 1, 1]
        self.assertIsNone(first(b)['metrics']['within_plate_pcc'])

    def test_l5_and_embedding_do_not_invent_state(self):
        for mode, metric in [('delta', 'delta_pcc'), ('embedding', 'embedding_mse')]:
            b = example('perturbation_prediction')
            b['protocol']['representation'] = mode
            with self.assertRaisesRegex(ValueError, 'baseline'):
                first(b)
            for q in b['truth']['queries']:
                del q['baseline']
            s = first(b)['metrics']
            self.assertIn(metric, s)
            self.assertNotIn('state_pcc', s)

    def test_nonfinite_and_malformed_vectors(self):
        for bad in ([0], [0, False, 1], [1, 2, float('nan')], [1, 2, float('inf')]):
            b = example('perturbation_prediction')
            b['predictions']['rows'][0]['response'] = bad
            with self.assertRaises(ValueError):
                evaluate(**b)

    def test_mask_then_rank_label_recall_not_hit(self):
        b = example('phenotype_retrieval')
        self.assertEqual(first(b)['metrics']['moa_recall_at_k'], 0.5)
        self.assertEqual(first(b)['metrics']['moa_hit_at_k'], 1)
        q = b['truth']['queries'][0]
        q['parent_id'] = 'a'
        q['replicate_group'] = 'rep-b'
        s = first(b)
        self.assertEqual(s['audit']['excluded'], 2)
        self.assertEqual(s['metrics']['measured_cosine_at_k'], 0)
        self.assertEqual(s['metrics']['moa_recall_at_k'], 1)

    def test_reject_proxy_for_retrieval_and_library_cherry_picking(self):
        b = example('phenotype_retrieval')
        b['truth']['queries'][0]['library'][0]['evidence_type'] = 'predicted'
        with self.assertRaisesRegex(ValueError, 'independent measurements'):
            first(b)
        b = example('disease_screening')
        del b['predictions']['rows'][0]['scores']['d']
        with self.assertRaisesRegex(ValueError, 'fixed library'):
            first(b)

    def test_original_drug_separate_diagnostic(self):
        b = example('phenotype_retrieval')
        b['protocol']['retrieval_mode'] = 'original_diagnostic'
        for q, name in zip(b['truth']['queries'], ('a', 'b')):
            q['parent_id'] = name
        m = summary(b)
        self.assertEqual(m['reciprocal_rank']['estimate'], 0.75)
        self.assertNotIn('measured_cosine_at_k', m)

    def test_screening_score_direction_ties_and_missingness(self):
        b = example('disease_screening')
        s = first(b)
        self.assertEqual(s['fractions']['library_hit_rate'], [2, 4])
        self.assertEqual(s['metrics']['stratum:synthetic:enrichment_at_k'], 2)
        self.assertAlmostEqual(s['metrics']['sensitivity_auroc'], 1)
        b['protocol']['score_direction'] = 'lower'
        self.assertAlmostEqual(first(b)['metrics']['selectivity_spearman'], -1)
        self.assertEqual(first(b)['metrics']['enrichment_at_k'], 0)
        b['truth']['queries'][0]['library'][-1]['selectivity'] = None
        self.assertIsNone(first(b)['metrics']['enrichment_at_k'])
        self.assertAlmostEqual(auroc([2, 1, 1, 0], [True, True, False, False]), 0.875)
        self.assertAlmostEqual(spearman([1, 1, 3], [1, 2, 3]), 3 ** 0.5 / 2)

    def test_zero_base_rate_undefined(self):
        b = example('disease_screening')
        b['protocol']['sensitivity_threshold'] = 10
        s = first(b)
        self.assertEqual(s['metrics']['library_hit_rate'], 0)
        self.assertIsNone(s['metrics']['enrichment_at_k'])
        self.assertIsNone(s['metrics']['sensitivity_auroc'])


class GenerationTest(unittest.TestCase):
    def test_chemistry_denominators_and_paired_contrast(self):
        r = first(example('conditional_generation'))
        self.assertEqual(r['fractions']['validity'], [3, 4])
        self.assertEqual(r['fractions']['uniqueness'], [2, 3])
        self.assertEqual(r['fractions']['novelty'], [1, 2])
        self.assertAlmostEqual(r['metrics']['internal_diversity'], 2 / 3)
        self.assertEqual(r['metrics']['best_reference_tanimoto'], 1)
        self.assertEqual(r['metrics']['true_contrast'], 1)
        self.assertEqual(r['metrics']['permuted_contrast'], 0)
        self.assertEqual(r['audit']['permuted']['score_calls'], 2)

    def test_no_assessment_is_not_a_negative_or_a_valid_proxy(self):
        for task in ('conditional_generation', 'disease_generation', 'population_search'):
            b = example(task)
            b['assessments']['results'] = []
            report, rows = evaluate(**b)
            primary = report['primary_metric']
            self.assertIsNone(rows[0]['metrics'][primary])
            self.assertEqual(rows[0]['metrics']['validity'], 0.75)
            self.assertFalse(report['results']['model']['strata'][0]['primary_available'])

    def test_conditional_control_identity_and_stratum(self):
        b = example('conditional_generation')
        b['truth']['queries'][0]['signal_bin'] = 'different'
        with self.assertRaisesRegex(ValueError, 'matched permutation'):
            first(b)
        b = example('conditional_generation')
        b['predictions']['rows'][0]['mismatch_id'] = 'one'
        with self.assertRaisesRegex(ValueError, 'permuted query'):
            first(b)
        b = example('conditional_generation')
        b['assessments']['results'][2]['in_domain'] = False
        m = first(b)['metrics']
        self.assertEqual(m['domain_coverage'], 1)
        self.assertEqual(m['permuted_domain_coverage'], 0.5)
        self.assertIsNone(m['conditional_gain'])

    def test_calibration_and_self_evaluation(self):
        for task in ('conditional_generation', 'disease_generation'):
            b = example(task)
            b['predictions']['reranker_sha256'] = b['protocol']['evaluator_sha256']
            with self.assertRaisesRegex(ValueError, 'own evaluator'):
                first(b)
            del b['predictions']['reranker_sha256']
            b['protocol']['calibrated'] = False
            r, rows = evaluate(**rebind(b))
            self.assertIn('uncalibrated_evaluator', rows[0]['reasons'])
            self.assertIsNone(rows[0]['metrics'][r['primary_metric']])

    def test_joint_pass_and_measured_hit_are_per_candidate(self):
        b = example('disease_generation')
        b['assessments']['results'][0]['viability_risk'] = 0.9
        m = first(b)['metrics']
        self.assertEqual(m['heldout_module_cosine'], 1)
        self.assertEqual(m['proxy_joint_pass_rate'], 0)
        self.assertEqual(m['measured_hit_rate'], 0.5)
        b['truth']['queries'][0]['prompt_modules'] = ['mid']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            first(b)

    def test_selection_and_independent_hit_scaffolds(self):
        b = example('population_search')
        s = first(b)
        self.assertEqual(s['audit']['measured_hits'], 2)
        self.assertEqual(s['metrics']['measured_hit_scaffolds'], 1)
        b['assessments']['results'][1].pop('measured')
        s = first(b)
        self.assertIsNone(s['metrics']['measured_hit_scaffolds'])
        self.assertEqual(s['fractions']['observed_subset_hit_rate'], [1, 1])
        self.assertEqual(s['metrics']['measured_coverage'], 0.5)
        self.assertEqual(s['metrics']['predicted_hit_scaffolds'], 1)
        b['assessments']['measurement_source'] = ''
        with self.assertRaisesRegex(ValueError, 'source'):
            first(b)

    def test_distance_and_mandatory_coordinate_tolerance(self):
        b = example('population_search')
        attempts = b['predictions']['rows'][0]['attempts']
        attempts[0].update(prediction=[1, 0.21, 0], score_calls=2)
        attempts[1].update(prediction=[1, 0.2, 0.15])
        b['protocol']['scoring_calls_per_query'] = 3
        s = first(b)['metrics']
        self.assertEqual(s['predicted_pool_hit_rate'], 0.5)
        self.assertEqual(s['calls_to_first_predicted_hit'], 3)
        self.assertEqual(s['attempts_to_first_predicted_hit'], 2)
        attempts[1]['prediction'] = [2, 0, 0]
        s = first(b)['metrics']
        self.assertEqual(s['predicted_hit_scaffolds'], 0)
        self.assertIsNone(s['calls_to_first_predicted_hit'])
        self.assertEqual(s['measured_hit_rate'], 1)
        b['protocol']['scales'] = [4, 1, 1]
        self.assertEqual(first(b)['metrics']['predicted_pool_hit_rate'], 0.5)

    def test_failure_charged_and_invalid_batch(self):
        b = example('population_search')
        attempts = b['predictions']['rows'][0]['attempts']
        attempts[0] = dict(attempt_id=1, status='score_failed', raw_output='x', score_calls=1)
        attempts[1]['rank'] = 1
        r = first(b)
        self.assertEqual(r['metrics']['calls_to_first_predicted_hit'], 2)
        self.assertIsNone(r['metrics']['measured_hit_scaffolds'])
        self.assertEqual(r['audit']['failures']['score_failed'], 1)
        attempts[:] = [dict(attempt_id=i, status='timeout', score_calls=0) for i in range(1, 5)]
        r = first(b)
        self.assertEqual(r['metrics']['validity'], 0)
        self.assertIsNone(r['metrics']['uniqueness'])
        self.assertIsNone(r['metrics']['predicted_pool_hit_rate'])
        self.assertIsNone(r['metrics']['predicted_hit_scaffolds'])

    def test_enforce_n_k_call_budget_and_rank_uniqueness(self):
        for change in (lambda a: a.pop(), lambda a: a[0].update(score_calls=3),
                       lambda a: a[1].update(rank=1), lambda a: a[1].update(attempt_id=3),
                       lambda a: a[1].update(raw_output='x'), lambda a: a[0].update(score_calls=0),
                       lambda a: a[0].update(raw_output='not-in-registry'),
                       lambda a: a[1].update(measured=True), lambda a: a[0].update(rank=None)):
            b = example('population_search')
            change(b['predictions']['rows'][0]['attempts'])
            with self.assertRaises(ValueError):
                evaluate(**b)
        b = example('conditional_generation')
        b['predictions']['rows'][0]['permuted_attempts'][1]['score_calls'] = 20
        with self.assertRaisesRegex(ValueError, 'budget'):
            evaluate(**b)

    def test_no_joint_comparison_with_a_different_start_pool(self):
        for field in ('start_pool_sha256', 'predictor_sha256'):
            b = example('population_search')
            b['reference'][field] = digest('another input')
            with self.assertRaisesRegex(ValueError, field):
                evaluate(**b)

    @unittest.skipUnless(find_spec('numpy'), 'NumPy not installed')
    def test_query_fcd_bound_to_feature_version(self):
        b = example('conditional_generation')
        b['truth']['fcd_reference'] = [[0], [2]]
        b['protocol']['chemnet_sha256'] = digest('chemnet')
        b['assessments'].update(chemnet_sha256=digest('chemnet'), chemnet={'old': [1], 'fresh': [5]})
        s = first(b)['metrics']
        self.assertAlmostEqual(s['query_fcd'], 6)
        self.assertIsNone(s['permuted_query_fcd'])
        b['assessments']['chemnet_sha256'] = digest('other')
        with self.assertRaisesRegex(ValueError, 'ChemNet'):
            first(b)

    @unittest.skipUnless(find_spec('rdkit'), 'RDKit not installed')
    def test_rdkit_end_to_end(self):
        from pddgen.evaluation.chemistry import rdkit_version
        b = example('population_search')
        b.pop('reference')
        a = b['assessments']
        del a['registry']
        a['chemistry_version'] = rdkit_version()
        b['protocol'].update(chemistry='rdkit', chemistry_version=rdkit_version())
        b['truth']['training'][0].update(parent_id='CCO', scaffold_id=None)
        for item in a['results']:
            item['parent_id'] = {'old': 'CCO', 'fresh': 'c1ccccc1', 'other': 'CC'}[item['parent_id']]
        for row in b['predictions']['rows']:
            for attempt, raw in zip(row['attempts'], ['CCO', 'c1ccccc1', 'OCC', 'C.C']):
                attempt['raw_output'] = raw
        r = first(b)
        self.assertEqual(r['metrics']['measured_hit_scaffolds'], 1)
        self.assertEqual(r['metrics']['novelty'], 0.5)
        self.assertEqual(r['metrics']['scaffold_coverage'], 0.5)
        self.assertEqual(r['audit']['measured_hits_without_scaffold'], 1)


class CommandTest(unittest.TestCase):
    def test_real_files_and_exports_for_all_tasks(self):
        for task in TASKS:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
                base = Path(root) / 'inputs'
                dest = Path(root) / 'results'
                self.assertEqual(main(['--task', task, '--write-example', str(base)]), 0)
                args = ['--task', task, '--out', str(dest)]
                for role in example(task):
                    args.extend(['--' + role, str(base / (role + '.json'))])
                self.assertEqual(main(args), 0)
                manifest = load(dest / 'sha256.json')
                for name in ('metrics.csv', 'summary.json', 'queries.jsonl'):
                    self.assertEqual(hashlib.sha256((dest / name).read_bytes()).hexdigest(), manifest[name])
                summary_data = load(dest / 'summary.json')
                with (dest / 'metrics.csv').open(encoding='utf-8') as f:
                    results = [r for r in csv.DictReader(f) if r['metric'] == summary_data['primary_metric']]
                    self.assertEqual(len(results), 3)
                    self.assertAlmostEqual(float(results[2]['estimate']),
                                           float(results[0]['estimate']) - float(results[1]['estimate']))
                with (dest / 'queries.jsonl').open(encoding='utf-8') as f:
                    self.assertEqual(len([json.loads(line) for line in f]), 4)
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(args)
                self.assertEqual(load(dest / 'sha256.json'), manifest)

    def test_parse_strict_and_no_partial_output(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'bad.json'
            for invalid in ('{"a":1,"a":2}', '{"x":NaN}', '{"x":1e999}', '{"x":Infinity}'):
                path.write_text(invalid, encoding='utf-8')
                with self.assertRaises(ValueError):
                    load(path)
            out = Path(root) / 'output'
            with self.assertRaises(SystemExit) as e, redirect_stderr(io.StringIO()):
                main(['--task', 'population_search', '--protocol', str(path), '--truth', str(path),
                      '--predictions', str(path), '--out', str(out)])
            self.assertEqual(e.exception.code, 2)
            self.assertFalse(out.exists())
