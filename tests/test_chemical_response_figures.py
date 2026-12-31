"""Offline replay, protocol separation and rendering tests; no actual model runs."""
import copy
import csv
import hashlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import shutil
from statistics import stdev
import sys
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT)]
from analysis.reference_checks import scperturbench as reference
from analysis.visualization.tasks.perturbation_prediction import chemical_inputs as inputs
from analysis.visualization.tasks.perturbation_prediction.chemical_panels import draw
from pddgen.contracts import chemical_response as contract

SCIENTIFIC = all(find_spec(name) for name in ('numpy', 'scipy'))
PLOTTING = find_spec('matplotlib') and find_spec('numpy')


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Output(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'bundle'

    def render(self, expected, origin):
        target = self.root / 'figures'
        before = _sha(self.out / 'panels.json')
        status = draw(self.out, target)
        self.assertEqual(before, _sha(self.out / 'panels.json'))
        self.assertEqual(status, json.loads((target / 'status.json').read_bytes()))
        self.assertEqual(set(status), set(inputs.PANELS))
        for name, value in status.items():
            folder = target / name
            if name not in expected:
                self.assertEqual(value, 'no_frozen_input')
                self.assertFalse(folder.exists())
                continue
            self.assertEqual(value, 'rendered')
            receipt = json.loads((folder / 'receipt.json').read_bytes())
            self.assertEqual(receipt['origin'], origin)
            self.assertIs(receipt['official'], False)
            self.assertEqual(receipt['input_sha256'], before)
            self.assertEqual(receipt['source_figure'], inputs.PANELS[name])
            outputs = {f'{name}.png', f'{name}.svg', 'data.csv'}
            if name == 'PP-F24':
                outputs.add('fit.json')
            self.assertEqual(receipt['outputs'], {k: _sha(folder / k) for k in outputs})
            with (folder / f'{name}.png').open('rb') as image:
                self.assertEqual(image.read(8), b'\x89PNG\r\n\x1a\n')
            svg = (folder / f'{name}.svg').read_bytes()
            self.assertTrue(ElementTree.fromstring(svg).tag.endswith('svg'))
            self.assertEqual(b'SYNTHETIC   /   TEST ONLY' in svg, origin == 'synthetic_test')
        with self.assertRaises(FileExistsError):
            draw(self.out, target)
        return target


class PaperReplay(_Output):
    def test_reference_without_long_tables(self):
        result = reference.verify()
        self.assertEqual(result['historical_rows'], 29)
        self.assertEqual(result['formula_checks'], 13)
        self.assertFalse(result['external_tables_replayed'])
        self.assertFalse(result['metrics_recomputed_from_cells'])
        self.assertEqual([r['no_raw'] for r in result['table_checks']], [522, 522])
        self.assertEqual(result['table_checks'][0]['overall_rank_out_of_range'], 725)
        indices = result['indices']
        self.assertEqual(indices['paired_summary_values'], 174)
        self.assertEqual(indices['printed_labels'], 42)
        self.assertEqual(indices['printed_split_review'], 4)
        self.assertEqual(indices['chemical_web_charts'], 80)
        self.assertEqual(indices['chemical_version_rows'], 20)
        self.assertEqual(set(indices['chemical_panels']), set(inputs.PANELS))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            reference.verify(tables=[reference.DEFAULT_SOURCE / 'historical.csv'] * 5)

    def test_reject_changed_companion_indices(self):
        origin = reference.DEFAULT_SOURCE.parents[2]
        source = shutil.copytree(reference.DEFAULT_SOURCE, self.root / 'checks/chemical/replay')
        for name in ('panels.tsv', 'figures.json', 'tables/printed_ranks.csv', 'author_charts.csv',
                     'website/source_manifest.csv', 'website/version_matrix.csv',
                     'website/file_inventory.csv', 'website/coverage.csv',
                     'checks/derived/common_top100.csv', 'checks/derived/excluded.csv'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin / name, path)
        self.assertTrue(reference.verify(source)['indices'])
        for name, old, new in [('panels.tsv', b'PP-F24', b'PP-F05'),
                               ('tables/printed_ranks.csv', b'split_review', b'historical_label'),
                               ('website/version_matrix.csv', next(iter(reference.TABLES.values())).encode(), b'0' * 64)]:
            with self.subTest(name=name):
                path = self.root / name
                raw = path.read_bytes()
                self.assertIn(old, raw)
                path.write_bytes(raw.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    reference.verify(source)
                path.write_bytes(raw)

    def test_cannot_reseal_changed_paper(self):
        folder = shutil.copytree(reference.DEFAULT_SOURCE, self.root / 'paper')
        self.assertIsNone(reference.verify(folder)['indices'])
        with self.assertRaisesRegex(ValueError, 'replay'):
            inputs.history(folder, folder / 'new')
        table = folder / 'historical.csv'
        table.write_bytes(table.read_bytes().replace(b'CPA,', b'PRnet,'))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            inputs.history(folder, self.out)
        receipt = json.loads((folder / 'receipt.json').read_bytes())
        receipt['files']['historical.csv'] = _sha(table)
        (folder / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            reference.verify(folder)
        self.assertFalse(self.out.exists())

    def test_history_pool_and_tamper(self):
        bundle = inputs.history(reference.DEFAULT_SOURCE, self.out)
        self.assertEqual(bundle, inputs.load_frozen(self.out))
        self.assertEqual(bundle['origin'], 'historical_only')
        p = bundle['panels']
        self.assertEqual(set(p), {'PP-F05', 'PP-F23'})
        self.assertEqual(p['PP-F05']['coverage']['sciplex3_K562'], [184, 336])
        self.assertEqual(p['PP-F23']['coverage']['sciplex3_comb'], [59, 59])
        self.assertEqual([len(panel['rows']) for panel in p.values()], [48, 30])
        self.assertFalse(any(r['method'] == 'PRnet' for panel in p.values() for r in panel['rows']))
        path = self.out / 'panels.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'input changed'):
            draw(self.out, self.root / 'rejected')
        self.assertFalse((self.root / 'rejected').exists())
        p['PP-F10'] = {'rows': []}
        path.write_text(json.dumps(bundle), encoding='utf-8')
        (self.out / 'SHA256').write_text(_sha(path), encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'historical'):
            inputs.load_frozen(self.out)

    @unittest.skipUnless(PLOTTING, 'requires NumPy and Matplotlib')
    def test_history_does_not_invent_missing_panels(self):
        inputs.history(reference.DEFAULT_SOURCE, self.out)
        self.render({'PP-F05', 'PP-F23'}, 'historical_only')


@unittest.skipUnless(SCIENTIFIC, 'requires NumPy and SciPy')
class Candidate(_Output):
    @classmethod
    def setUpClass(cls):
        from fixtures.chemical_response import fixtures
        from pddgen.evaluation.chemical_response import batch

        qs, controls, truths, answers, cls.strength = fixtures()
        cls.requests = qs
        cls.units = {m: batch(qs, controls, truths, a)['units'] for m, a in answers.items()}

    def freeze(self, units=None, **kwargs):
        return inputs.candidate(self.out, 'test-run', self.requests, units or self.units,
                                synthetic=True, **kwargs)

    def test_protocol_binding(self):
        for key, wrong in [('metric_version', 'other'), ('metric_sha256', 'a' * 64),
                           ('metric_source', 'historical'), ('split_source', 'reconstructed'),
                           ('split_version', 'other'), ('budget_id', 'larger'), ('de', 'scanpy'),
                           ('level', 5000), ('official', True), ('truth_sha256', 'a' * 64),
                           ('rank_axis_sha256', 'a' * 64), ('n_control', 18), ('effective_genes', 99)]:
            with self.subTest(key=key):
                units = copy.deepcopy(self.units)
                units['fixture_cells'][0][key] = wrong
                with self.assertRaises(ValueError):
                    self.freeze(units)
        for key in ('metric_version', 'metric_sha256', 'split_source', 'budget_id'):
            with self.subTest(missing=key):
                units = copy.deepcopy(self.units)
                del units['fixture_mean'][0][key]
                with self.assertRaises(ValueError):
                    self.freeze(units)
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            inputs.candidate(self.out, 'not-a-real-run', self.requests, self.units)
        self.assertFalse(self.out.exists())

    def test_observation_sample_is_paired_not_prediction_size(self):
        units = copy.deepcopy(self.units)
        cells = units['fixture_cells']
        units['other'] = copy.deepcopy(cells)
        row = units['other'][0]
        row['observed_sample_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'observed sample'):
            self.freeze(units)
        row['observed_sample_sha256'] = cells[0]['observed_sample_sha256']
        row['n_predicted'] += 1
        with self.assertRaisesRegex(ValueError, 'sample sizes'):
            self.freeze(units)
        row['sample_n'][0] += 1
        self.freeze(units)

    def test_missing_duplicate_and_foreign_units(self):
        units = copy.deepcopy(self.units)
        missing = units['fixture_mean'].pop()
        with self.assertRaises(ValueError):
            self.freeze(units)
        units['fixture_mean'].append(units['fixture_mean'][0])
        with self.assertRaises(ValueError):
            self.freeze(units)
        units['fixture_mean'][-1] = dict(missing, request_sha256='c' * 64)
        with self.assertRaises(ValueError):
            self.freeze(units)

    def test_no_imputation_or_per_method_denominator_changes(self):
        units = copy.deepcopy(self.units)
        first = units['fixture_cells'][0]
        first['status'] = 'missing'
        with self.assertRaises(ValueError):
            self.freeze(units)
        first['metrics'] = {}
        panel = self.freeze(units)['panels']['PP-F05']
        coverage = panel['coverage_by_method']['fixture_cells']['sciplex3_A549']
        self.assertEqual((coverage['expected'], coverage['ok'], coverage['mse']), (8, 7, 7))
        row = next(r for r in panel['rows'] if r['method'] == 'fixture_cells' and r['metric'] == 'mse')
        self.assertEqual(row['valid_datasets'], 2)
        self.assertIsNone(row['estimate'])
        self.assertIsNone(row['sem'])

    def test_unevaluable_welch_axis(self):
        units = copy.deepcopy(self.units)
        for rows in units.values():
            rows[0].update(n_observed=1, effective_genes=0, rank_axis_sha256=None,
                           metrics=dict.fromkeys(inputs.NEW), notes=['insufficient_private_welch_support'])
            rows[0].pop('sample_n', None)
            rows[0].pop('observed_sample_sha256', None)
        with self.assertRaisesRegex(ValueError, 'strength'):
            self.freeze(units, strength=self.strength)
        coverage = self.freeze(units)['panels']['PP-F05']['coverage_by_method']
        for method in units:
            self.assertEqual(coverage[method]['sciplex3_A549']['ok'], 8)
            self.assertEqual(coverage[method]['sciplex3_A549']['mse'], 7)

    def test_sample_sem_and_isolated_metrics(self):
        bundle = self.freeze()
        self.assertEqual(bundle['metric_sha256'], contract.METRIC_SHA256)
        self.assertEqual(bundle['split_source'], contract.SPLIT_SOURCE)
        self.assertEqual(bundle['origin'], 'synthetic_test')
        panels = bundle['panels']
        self.assertEqual(panels['PP-F23']['metrics'], inputs.NEW)
        self.assertTrue(all(r['sem'] is None for r in panels['PP-F23']['rows']))
        for row in panels['PP-F05']['rows']:
            if row['method'] == 'fixture_mean' and row['metric'] in inputs.NEW[2:]:
                self.assertIsNone(row['estimate'])
            else:
                self.assertAlmostEqual(row['sem'], stdev(row['values']) / math.sqrt(3))
        path = self.out / 'panels.json'
        bundle['metric_sha256'] = 'a' * 64
        path.write_text(json.dumps(bundle), encoding='utf-8')
        (self.out / 'SHA256').write_text(_sha(path), encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'protocol'):
            inputs.load_frozen(self.out)

    def test_traces_and_strength(self):
        from fixtures.chemical_response import traces
        from scipy.stats import pearsonr

        resources, stress = traces()
        resources[-1]['minutes'] = 0
        with self.assertRaises(ValueError):
            self.freeze(resources=resources)
        resources[-1].update(minutes=None, hardware='different')
        with self.assertRaises(ValueError):
            self.freeze(resources=resources)
        with self.assertRaises(ValueError):
            self.freeze(stress=stress[:-1])
        with self.assertRaises(ValueError):
            self.freeze(strength={**self.strength, 'wrong': 1})
        with self.assertRaises(ValueError):
            inputs.regression([(1, 2)] * 4)
        x, y = [0., 1., 2., 3., 4.], [.2, .7, .6, 1., 1.2]
        fit = inputs.regression(list(zip(x, y)))
        r, p = pearsonr(x, y)
        self.assertAlmostEqual(fit['r'], r)
        self.assertAlmostEqual(fit['p'], p)
        self.assertTrue(all(lo < mean < hi for _, mean, lo, hi in fit['line']))

    @unittest.skipUnless(PLOTTING, 'requires Matplotlib')
    def test_render_five_panels(self):
        from fixtures.chemical_response import traces

        resources, stress = traces()
        bundle = self.freeze(resources=resources, stress=stress, strength=self.strength)
        self.assertEqual(inputs.load_frozen(self.out), bundle)
        target = self.render(set(inputs.PANELS), 'synthetic_test')
        with (target / 'PP-F10' / 'data.csv').open(encoding='utf-8-sig', newline='') as f:
            oom = next(row for row in csv.DictReader(f) if row['status'] == 'oom')
        self.assertEqual((oom['cpu_gb'], oom['minutes']), ('', ''))
        fit = json.loads((target / 'PP-F24' / 'fit.json').read_bytes())
        self.assertEqual(fit, bundle['panels']['PP-F24']['models'])
        self.assertEqual([model['n'] for model in fit.values()], [8, 8])


if __name__ == '__main__':
    unittest.main()
