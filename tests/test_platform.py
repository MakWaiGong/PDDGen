"""Registry, integrity, and stage contracts using synthetic and temporary data only."""
import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from pddgen import lab
from pddgen.contracts.ranking import ARMS, TASKS, prediction_id, settings, training_id
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import digest, evaluate, export
from pddgen.evaluation.examples import example
from pddgen.lab.paths import inside
from analysis.regression import compare_exports
from data_pipeline.splits import audit_folds
from evaluation import ranking
from experiments.ranking_studies.driver import publish_manifest
from tools.verification.layout import check_dependencies, check_layout


class LayoutTests(unittest.TestCase):
    def test_registries_and_frozen_paths(self):
        client = lab.Lab(ROOT)
        self.assertEqual(check_layout(client)['scripts'], 65)
        self.assertEqual(client.experiments.preview('r4')['runs'], [])
        self.assertEqual(client.methods.describe('smilesgen')['status'], 'adapted')
        self.assertNotIn('scafvae', client.methods.list())

    def test_all_primary_metrics_match_engine_examples(self):
        catalog = lab.Lab(ROOT).tasks
        for name in catalog.list():
            with self.subTest(task=name):
                report, _ = evaluate(**example(name))
                self.assertEqual(report['primary_metric'], catalog.describe(name)['primary'])

    def test_t1_only_registers_the_published_chemical_split(self):
        client = lab.Lab(ROOT)
        task = client.tasks.describe('perturbation_prediction')
        self.assertEqual((task['id'], task['protocol'], task['product'], task['entry']),
                         ('T1', 'chemical_generalization_v1', 'scperturbench_chemical_v1', 'evaluation.chemical_response'))
        self.assertIn(task['product'], client.data.list())
        self.assertFalse(task['rankable'])
        for name in ('drug-blind', 'sciplex', 'r1', 'r3-benchmark', 'r4'):
            record = client.experiments.preview(name)
            self.assertNotIn('perturbation_prediction', record['tasks'])
            if name in ('sciplex', 'r1', 'r3-benchmark'):
                self.assertIn('conditional_generation', record['tasks'])

    def test_split_identity_and_control_leakage(self):
        def row(i):
            return dict(parent_id=i, scaffold_id=i, replicate_group=i,
                        treatment_ids_sha256=i, baseline=[i])

        with patch('data_pipeline.splits.describe_smiles', side_effect=row):
            folds = dict(train=[row('a'), row('a')], validation=[row('b')])
            counts = audit_folds(folds)
            self.assertEqual(counts['train']['parents'], 1)
            for field in ('replicate_group', 'treatment_ids_sha256', 'baseline'):
                changed = copy.deepcopy(folds)
                changed['validation'][0][field] = row('a')[field]
                with self.assertRaisesRegex(ValueError, 'leakage'):
                    audit_folds(changed)


class TemporaryLab(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.lab = lab.Lab(self.root)
        for key in ('history/runs.json', 'methods/registry.json', 'data_pipeline/registry.json'):
            path = self.root / key
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / key, path)

    def test_task_and_score_modules_cannot_import_training(self):
        for folder, statement in [('benchmarks', 'from pddgen import training'),
                                  ('evaluation', 'def score():\n    import torch'),
                                  ('data_pipeline', 'from methods.pddgen import prediction')]:
            with self.subTest(folder=folder):
                module = self.root / folder / 'sample.py'
                module.parent.mkdir(exist_ok=True)
                module.write_text(statement, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'prohibited dependency'):
                    check_dependencies(self.lab.paths)
                module.write_text('from pddgen.evaluation import digest', encoding='utf-8')
                check_dependencies(self.lab.paths)

    def test_untrusted_names_and_paths_rejected(self):
        for rel in ('../bad', '/abs', 'C:/tmp', 'a\\b', 'a//b', 'a/./b', '.', ''):
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                inside(self.root, rel)
        with self.assertRaises(ValueError):
            self.lab.runs.describe('../runs')
        with self.assertRaises(ValueError):
            self.lab.weights.resolve('pddgen', '../x')

    def test_unknown_run_is_not_verifiable(self):
        (self.root / 'runs/scratch').mkdir(parents=True)
        self.assertEqual(self.lab.runs.list(), ['scratch'])
        self.assertEqual(self.lab.runs.describe('scratch')['kind'], 'unregistered')
        with self.assertRaisesRegex(ValueError, 'no registered'):
            self.lab.runs.verify('scratch')
        with self.assertRaises(FileNotFoundError):
            self.lab.runs.verify('sciplex_v2')

    def test_registered_data_missing_and_tampered(self):
        self.assertFalse(self.lab.data.describe('sciplex_v1')['available'])
        with self.assertRaises(FileNotFoundError):
            self.lab.data.resolve('sciplex_v1')
        save(self.root / 'data/processed/sciplex_v1/audit.json', {'wrong': 0})
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.data.resolve('sciplex_v1')

    def test_weights_do_not_load_checkpoints(self):
        folder = self.root / 'weights/pddgen/release'
        folder.mkdir(parents=True)
        weight = folder / 'weights.bin'
        weight.write_bytes(b'not a real model')
        save(folder / 'manifest.json', dict(method='pddgen', version='release', status='approved',
                                            file=weight.name, sha256=file_hash(weight)))
        self.assertEqual(self.lab.weights.list(), [('pddgen', 'release')])
        self.assertEqual(self.lab.weights.resolve('pddgen', 'release'), weight)
        weight.write_bytes(b'drift')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.weights.resolve('pddgen', 'release')

    def test_exact_exports_and_tampering(self):
        report, rows = evaluate(**example('phenotype_retrieval'))
        folder = self.root / 'scores'
        export(folder, report, rows)
        receipt = file_hash(folder / 'sha256.json')
        self.assertEqual(compare_exports(report, rows, folder, receipt)['rows'], 4)
        with self.assertRaisesRegex(ValueError, 'diverged'):
            compare_exports(report, rows[::-1], folder, receipt)
        (folder / 'metrics.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            compare_exports(report, rows, folder, receipt)

    def prepare_ranking(self):
        # Dummy opaque model bytes. Scoring must verify them without loading a model.
        out = self.root / 'runs/temporary-test'
        config = settings()
        save(out / 'plan.json', dict(code=training_id(), ranking=config, config={'steps': 1}))
        entries = {}
        for arm in ARMS:
            folder = out / arm
            folder.mkdir()
            for ext in ('pt', 'npz'):
                (folder / ('M5_29.' + ext)).write_bytes((arm + ext).encode())
            entries[arm] = dict(arm='M5', variant=arm, seed=29, weight=config['weight'] if arm == 'rank' else 0,
                                history=[0.1, 0.1], updates=[{}], step=0, val_mse=0.1,
                                model=file_hash(folder / 'M5_29.pt'), prediction=file_hash(folder / 'M5_29.npz'))
        save(out / 'locked.json', dict(plan=file_hash(out / 'plan.json'), results=entries))
        manifest = {'tasks': {task: dict(queries=2, groups=2) for task in TASKS}}
        batches = {task: example(task) for task in TASKS}
        files = {}
        for task, batch in batches.items():
            for arm in ARMS:
                bundle = dict(batch['predictions' if arm == 'rank' else 'reference'],
                              run_id=f'{task}-r4-{arm}', code_sha256=prediction_id(),
                              model_sha256=entries[arm]['model'])
                rel = f'{task}/{arm}.json'
                save(out / 'predictions' / rel, bundle)
                files[rel] = digest(bundle)
        lock = out / 'predictions/locked.json'
        save(lock, dict(fit=file_hash(out / 'locked.json'), manifest=digest(manifest),
                        code=prediction_id(), files=files))
        return out, file_hash(lock), manifest, batches

    def test_bad_prediction_rejected_before_any_scoring(self):
        out, expected, manifest, _ = self.prepare_ranking()
        (out / 'predictions/phenotype_retrieval/rank.json').write_bytes(b'{}')
        with patch.object(ranking, 'DevelopmentViews') as views, patch.object(ranking, 'scoring_inputs') as private:
            views.return_value.manifest = manifest
            with self.assertRaisesRegex(ValueError, 'unbound prediction'):
                ranking.score(out, expected)
            private.assert_not_called()
        self.assertFalse((out / 'scores').exists())

    def test_staged_scoring_and_verifiable_manifest(self):
        out, expected, manifest, batches = self.prepare_ranking()
        with patch.object(ranking, 'DevelopmentViews') as views, patch.object(ranking, 'scoring_inputs') as inputs:
            views.return_value.manifest = manifest
            views.return_value.ridge.side_effect = lambda task: batches[task]['reference']
            inputs.side_effect = lambda _, task: (batches[task]['protocol'], batches[task]['truth'])
            with redirect_stdout(io.StringIO()):
                receipt = ranking.score(out, expected)
            with self.assertRaises(FileExistsError):
                ranking.score(out, expected)
        anchor = publish_manifest(out, expected, receipt)
        with self.assertRaises(FileExistsError):
            publish_manifest(out, expected, receipt)
        with self.assertRaisesRegex(ValueError, 'independently'):
            self.lab.runs.verify(out.name)
        self.assertEqual(self.lab.runs.verify(out.name, expected=anchor)['checked'], 29)
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.runs.verify(out.name, expected='0' * 64)
        (out / 'scores/phenotype_retrieval/control/queries.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.lab.runs.verify(out.name, expected=anchor)
