"""All release queries, no private data: admit real-axis fixtures, score a separate synthetic copy."""
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src'), str(ROOT)]
from analysis.visualization.tasks.perturbation_prediction import chemical_inputs as panels
from analysis.visualization.tasks.perturbation_prediction.chemical_panels import draw
from data_pipeline.scperturbench import queries
from evaluation import chemical_response as runner
from pddgen.evaluation.cli import load
from pddgen.evaluation import chemical_response as scores
from pddgen.evaluation.validation import digest
from pddgen.contracts import chemical_response as wire
from pddgen.data.artifacts import file_hash, save
from pddgen.lab import Lab
from pddgen.lab.paths import identifier, inside, verified

RUN = os.environ.get('PDDGEN_CHEMICAL_PUBLIC_RUN')
SEED = 17
BUDGET = 'synthetic_public_check_v1'
METHODS = {'fixture_mean': 'mean', 'fixture_cells': 'cells'}


def predictions(requests, mode):
    """Only request metadata crosses this boundary. No samples, targets or gene rankings."""
    import numpy as np
    for q in requests:
        rng = np.random.default_rng(int(digest([mode, q['query_id'], q['seed']])[:16], 16))
        n = len(q['genes'])
        yield wire.answer(q, mode, rng.integers(0, 5, size=n if mode == 'mean' else (3, n)))


@unittest.skipUnless(RUN, 'set PDDGEN_CHEMICAL_PUBLIC_RUN to a fresh run ID for public-index checks')
class PublicRelease(unittest.TestCase):
    def seal(self, out):
        data = Lab(ROOT).data
        product = data.resolve(wire.PRODUCT)
        record = data.describe(wire.PRODUCT)
        locks = {}
        for dataset in wire.DATASETS:
            counts = (22, 20, 17) if dataset == wire.DATASETS[-1] else (36, 148, 152)
            for fold, count in enumerate(counts, 1):
                rel = f'public/{dataset}_{fold}.json'
                public = load(verified(inside(product, rel), record['files'][rel]))
                requests = list(queries(public, SEED))
                self.assertEqual((public['dataset'], public['split_seed'], len(requests)), (dataset, fold, count))
                for method, mode in METHODS.items():
                    name = f'{method}/{dataset}_{fold}.json'
                    path = out / 'predictions' / name
                    save(path, dict(method=method, run_id=RUN, budget_id=BUDGET, dataset=dataset,
                                    fold=fold, seed=SEED, code_sha256=file_hash(__file__),
                                    model_sha256=digest(['no_model', method]), config_sha256=digest([SEED, mode]),
                                    metric_sha256=wire.METRIC_SHA256, product_sha256=record['sha256'],
                                    split_sha256=public['split_sha256'], predictions=list(predictions(requests, mode))))
                    locks[name] = file_hash(path)
        self.assertEqual(len(locks), 24)
        ledger = out / 'locks.json'
        save(ledger, dict(run_id=RUN, product_sha256=record['sha256'], seed=SEED, budget_id=BUDGET,
                          synthetic_predictions=True, official=False, files=locks))
        return file_hash(ledger)

    def reject_bad_width(self, out, locks):
        # Keep the rank valid and change only the last row's gene width.
        name = f'fixture_mean/{wire.DATASETS[0]}_1.json'
        bad = runner.locked(out / 'predictions' / name, locks[name], BUDGET)
        bad['predictions'][-1]['values'] = [1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.json'
            save(path, bad)
            target = Path(tmp) / 'must-not-exist'
            with self.assertRaisesRegex(ValueError, 'width mismatch'):
                runner.evaluate(ROOT, path, file_hash(path), BUDGET, target)
            self.assertFalse(target.exists())

    @patch.object(runner, 'open_fold', side_effect=AssertionError('private access not permitted'))
    def test_all_public_queries(self, private):
        import numpy as np
        from fixtures.chemical_response import traces

        out = inside(ROOT, 'runs/' + identifier(RUN))
        out.mkdir(mode=0o700, exist_ok=False)
        lock = self.seal(out)
        ledger = load(verified(out / 'locks.json', lock))
        self.reject_bad_width(out, ledger['files'])
        requests, strength, summaries = [], {}, {}
        by_method = {k: [] for k in METHODS}
        rng = np.random.default_rng(20261231)
        for dataset in wire.DATASETS:
            for fold in (1, 2, 3):
                admitted = {}
                for method, mode in METHODS.items():
                    name = f'{method}/{dataset}_{fold}.json'
                    run, _, _, public, pairs = runner.prepare(
                        ROOT, out / 'predictions' / name, ledger['files'][name], BUDGET)
                    self.assertEqual((run['method'], run['dataset'], run['fold'], run['seed'], run['run_id']),
                                     (method, dataset, fold, SEED, RUN))
                    self.assertEqual(len(pairs), len(run['predictions']))
                    self.assertTrue(all(a['status'] == 'ok' and a['representation'] == mode for _, a in pairs))
                    admitted[method] = pairs
                # Original bindings above are immutable. The score probe has a different scale,
                # control and source binding. It cannot be submitted against the release index.
                width = len(public['genes'])
                control = rng.normal(size=(4, width))
                control_id = wire.matrix_id(control)
                for matched in zip(*admitted.values(), strict=True):
                    source, first = matched[0]
                    self.assertTrue(all(a['request_sha256'] == first['request_sha256'] for _, a in matched))
                    q = dict(source, scale='synthetic', control_sha256=control_id,
                             data_sha256=digest(['synthetic', source['data_sha256']]),
                             split_sha256=digest(['synthetic', source['split_sha256']]))
                    key = wire.validate_request(q)
                    self.assertNotEqual(key, first['request_sha256'])
                    requests.append(q)
                    observed = rng.normal(size=(3, width))
                    truth = dict(request_sha256=key, observed=observed)
                    if dataset == wire.DATASETS[0]:
                        strength[key] = scores.energy(observed, control)
                    for method, (_, answer) in zip(admitted, matched, strict=True):
                        probe = dict(answer, request_sha256=key)
                        unit = scores.score(q, control, truth, probe, budget_id=BUDGET)
                        by_method[method].append(unit)
                for method, pairs in admitted.items():
                    n = len(pairs)
                    stats = scores.summarize(by_method[method][-n:], n)
                    self.assertEqual((stats['expected'], stats['ok']), (n, n))
                    for metric, count in stats['evaluable'].items():
                        enabled = METHODS[method] == 'cells' or metric in ('mse', 'delta_pcc')
                        self.assertEqual(count, n if enabled else 0)
                    summaries[f'{method}/{dataset}_{fold}'] = stats
        private.assert_not_called()
        self.assertEqual((len(requests), len(strength)), (1067, 336))
        self.assertEqual(len({q['query_id'] for q in requests}), 1067)
        self.assertEqual(sum(len(q['members']) == 2 for q in requests), 52)
        probe = out / 'synthetic'
        save(probe / 'folds.json', summaries)
        for method, units in by_method.items():
            save(probe / (method + '.json'), units)
        resources, stress = traces()
        bundle = panels.candidate(probe / 'inputs', RUN, requests, by_method, synthetic=True,
                                  strength=strength, resources=resources, stress=stress)
        self.assertEqual(panels.load_frozen(probe / 'inputs'), bundle)
        self.assertEqual(bundle['origin'], 'synthetic_test')
        for panel_id, datasets in panels.GROUPS.items():
            panel = bundle['panels'][panel_id]
            for row in panel['rows']:
                metric = row['metric']
                units = by_method[row['method']]
                if METHODS[row['method']] == 'mean' and metric not in ('mse', 'delta_pcc'):
                    self.assertIsNone(row['estimate'])
                    continue
                values = [np.mean([u['metrics'][metric] for u in units if u['dataset'] == d]) for d in datasets]
                self.assertAlmostEqual(row['estimate'], np.mean(values))
                if len(values) == 3:
                    self.assertAlmostEqual(row['sem'], np.std(values, ddof=1) / np.sqrt(3))
                else:
                    self.assertIsNone(row['sem'])
        dest = out / 'figures' / runner.TASK / runner.PROTOCOL / 'synthetic'
        status = draw(probe / 'inputs', dest)
        self.assertEqual(status, dict.fromkeys(panels.PANELS, 'rendered'))
        for name, panel in bundle['panels'].items():
            folder = dest / name
            receipt = load(folder / 'receipt.json')
            self.assertEqual(receipt['origin'], 'synthetic_test')
            self.assertEqual(receipt['input_sha256'], file_hash(probe / 'inputs/panels.json'))
            self.assertIn(b'SYNTHETIC   /   TEST ONLY', (folder / f'{name}.svg').read_bytes())
            for filename, expected in receipt['outputs'].items():
                verified(inside(folder, filename), expected)
            with (folder / 'data.csv').open(encoding='utf-8-sig', newline='') as src:
                for actual, row in zip(csv.DictReader(src), panel['rows'], strict=True):
                    self.assertEqual(actual, {k: json.dumps(v) if isinstance(v, list) else
                                              '' if v is None else str(v) for k, v in row.items()})
        report = dict(run_id=RUN, locks_sha256=lock, official=False, private_truth_used=False,
                      public_queries=len(requests), submissions=len(summaries), methods=list(METHODS),
                      score_inputs='synthetic_controls_and_observations', predictions='synthetic',
                      software=dict(python=platform.python_version(), **{k: version(k) for k in
                                    ('numpy', 'scipy', 'matplotlib')}), panels=status,
                      files={p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob('*'))
                             if p.is_file() and 'predictions' not in p.relative_to(out).parts})
        save(out / 'receipt.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'files'}), file_hash(out / 'receipt.json'))


if __name__ == '__main__':
    unittest.main()
