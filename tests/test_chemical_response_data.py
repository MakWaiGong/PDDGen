"""Opt-in checks using authorized local data. No training and no benchmark scores."""

import os, sys, tempfile, unittest, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from pddgen.contracts import chemical_response as contract
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import chemical_response as ce
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.evaluation.perturbation_prediction import PerturbationPrediction
from pddgen.lab import Lab
from data_pipeline.scperturbench import open_fold, queries, verify
from evaluation.chemical_response import evaluate, locked

DATA = os.environ.get('PDDGEN_CHEMICAL_TEST_ROOT')
if DATA:
    import numpy as np
    from scipy import stats
    from scipy.spatial.distance import pdist, squareform


def submission(**kwargs):
    base = dict(
        method='fixture_only',
        run_id='not_a_model',
        budget_id='unit_test',
        code_sha256='a' * 64,
        model_sha256='b' * 64,
        config_sha256='c' * 64,
        metric_sha256=contract.METRIC_SHA256,
        dataset=contract.DATASETS[0],
        fold=1,
        seed=7,
        product_sha256='d' * 64,
        split_sha256='e' * 64,
        predictions=[],
    )
    return {**base, **kwargs}


class Locks(unittest.TestCase):
    def test_synthetic_runner_receipt_without_private_data(self):
        from contextlib import nullcontext
        from importlib.util import find_spec
        from unittest.mock import patch
        from evaluation import chemical_response as runner

        if not all(find_spec(k) for k in ('numpy', 'scipy', 'anndata', 'h5py', 'pandas')):
            self.skipTest('requires scientific packages for the runner receipt')
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            rng = np.random.default_rng(17)
            control, observed = rng.normal(size=(2, 3, 128))
            dataset = contract.DATASETS[0]
            public = dict(dataset=dataset, data_sha256=digest('synthetic'), scale='synthetic',
                          genes=[str(i) for i in range(128)], split_seed=1, split_sha256=digest('split'),
                          split_id=contract.split_column(dataset, 1)[0], control_sha256=contract.matrix_id(control),
                          queries=[dict(condition_id='demo', context_id='mock', members=['x'], dose='mock')])
            rel = f'public/{dataset}_1.json'
            save(folder / rel, public)
            save(folder / 'receipt.json', dict(files={rel: file_hash(folder / rel)}))
            product_hash = file_hash(folder / 'receipt.json')
            q, = queries(public, 7)
            path, out = folder / 'predictions.json', folder / 'out'
            save(path, submission(product_sha256=product_hash, split_sha256=public['split_sha256'],
                                  predictions=[contract.answer(q, 'mean', rng.normal(size=128))]))
            lock = file_hash(path)

            def read(role, condition):
                self.assertEqual((role, condition), ('observed', 'demo'))
                return observed

            with patch.object(runner, 'Lab') as lab, patch.object(runner, 'open_fold') as opened:
                lab.return_value.data.describe.return_value = {'sha256': product_hash}
                lab.return_value.data.resolve.return_value = folder
                opened.return_value = nullcontext((public, {}, control, read))
                result = runner.evaluate(ROOT, path, lock, 'unit_test', out)
                opened.assert_called_once_with(ROOT, folder, product_hash, dataset, 1, None)
            self.assertEqual((result['expected'], result['returned'], result['ok']), (1, 1, 1))
            receipt = load(out / 'receipt.json')
            self.assertEqual(receipt['predictions_sha256'], lock)
            self.assertEqual(receipt['expected_queries_sha256'], digest([digest(q)]))
            self.assertEqual(receipt['truth_sha256'], digest([contract.matrix_id(observed)]))
            self.assertEqual(receipt['files'], {n: file_hash(out / n) for n in ('summary.json', 'units.json')})
            self.assertEqual(load(out / 'summary.json'), result)
            self.assertFalse(receipt['official'])

    def test_independent_digest_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'responses.json'
            save(p, submission())
            h = file_hash(p)
            self.assertEqual(locked(p, h, 'unit_test'), submission())
            with self.assertRaises(ValueError):
                locked(p, h, 'other')
            with p.open('ab') as f:
                f.write(b' ')
            with self.assertRaises(ValueError):
                locked(p, h, 'unit_test')

    def test_wrong_scorer_and_nested_results(self):
        for v in (submission(scores=[]), submission(metric_sha256='0' * 64), submission(fold=4)):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'responses.json'
                save(p, v)
                with self.assertRaises(ValueError):
                    locked(p, file_hash(p), 'unit_test')


def numeric(
    q,
    c,
    y,
    x,
):
    # A diagnostic only: x is a separate batch of controls, NOT a trained model or published baseline.
    private = {'request_sha256': digest(q), 'observed': y}
    pred = contract.answer(q, 'cells', x)
    got = ce.score(q, c, private, pred)
    m = got['metrics']
    check(not got['official'], 'review scope')

    def ranking(a):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = np.abs(stats.ttest_ind(a, c, axis=0, equal_var=False).statistic)
        r[np.isnan(r)] = 0
        return np.argsort(-r, kind='stable')[:100]

    pick = ranking(y)
    guess = ranking(x)
    check(digest([q['genes'][i] for i in pick]) == got['rank_axis_sha256'], 'ranking vs scipy')
    a, b, h = x[:, pick], y[:, pick], c[:, pick]
    u, v, w = a.mean(0), b.mean(0), h.mean(0)
    # Check the existing class on the same private subset; no invented chemical parent goes on a real leaderboard.
    obj = dict(
        query_id='numeric_fixture',
        parent_id='fixture_only',
        observed=v.tolist(),
        baseline=w.tolist(),
        context_id='fixture_only',
    )
    engine = PerturbationPrediction(
        {'representation': 'paired_expression'},
        {'training': [], 'panel': pick},
        {'numeric_fixture': obj},
    )
    out = engine.score(
        obj, dict(query_id='numeric_fixture', seed=0, status='ok', response=u.tolist())
    ).values
    z = squareform(pdist(np.vstack([a, b])))
    t = len(a)
    e = 2 * z[:t, t:].mean() - z[:t, :t].mean() - z[t:, t:].mean()
    f = []
    for i in range(a.shape[1]):
        s1, s2 = a[:, i].std() + 1e-8, b[:, i].std() + 1e-8
        d = a[:, i].mean() - b[:, i].mean()
        f.append(
            np.log(s2 / s1)
            + (s1 * s1 + d * d) / (2 * s2 * s2)
            - 0.5
            + np.log(s1 / s2)
            + (s2 * s2 + d * d) / (2 * s1 * s1)
            - 0.5
        )
    k = np.log2(1 + round(sum(f) / len(f), 4))
    p = stats.pearsonr(v - w, u - w).statistic
    ref = {
        'mse': np.linalg.norm(v - u) ** 2 / len(pick),
        'delta_pcc': p,
        'energy_l2': e,
        'kl_sym_log2': k,
        'w1_unregularized': stats.wasserstein_distance_nd(a, b),
        'common_degs_rebuilt': len(set(pick) & set(guess)) / 100,
    }
    delta = {'err_' + name: abs(float(ref[name]) - m[name]) for name in ref}
    delta['err_t1_mse'] = abs(out['state_mse'] - m['mse'])
    delta['err_t1_pcc'] = abs(out['delta_pcc'] - m['delta_pcc'])
    check(max(delta.values()) < 1e-8, f'differential failure: {delta}')
    return max(delta.values())


@unittest.skipUnless(DATA, 'set PDDGEN_CHEMICAL_TEST_ROOT for local data checks')
class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(DATA).resolve()
        lab = Lab(cls.root)
        cls.product = lab.data.resolve(contract.PRODUCT)
        cls.h = lab.data.describe(contract.PRODUCT)['sha256']
        cls.receipt = verify(cls.root, cls.product, cls.h)

    def test_twelve_real_matrix_samples(self):
        errors = []
        coverage = 0
        for row in self.receipt['folds']:
            ds, fold = row['dataset'], row['fold']
            with self.subTest(dataset=ds, fold=fold), open_fold(
                self.root, self.product, self.h, ds, fold
            ) as (public, conditions, ctrl, read):
                qs = list(queries(public, 0))
                coverage += len(qs)
                q = qs[0]
                self.assertFalse({q['condition_id'] for q in qs} & conditions.keys())
                y = contract.matrix(read('observed', q['condition_id'])[:16])
                self.assertGreaterEqual(len(y), 3)
                x = contract.matrix(ctrl[: len(y)])
                c = contract.matrix(ctrl[16:32])
                self.assertEqual(len(c), 16)
                test_q = dict(q, control_sha256=contract.matrix_id(c), query_id='fixture_only')
                errors.append(numeric(test_q, c, y, x))
        self.assertEqual(coverage, 1067)
        self.assertEqual(len(errors), 12)
        print('12-fold differential max absolute error:', max(errors), flush=True)

    def test_locked_roundtrip_with_incomplete_coverage(self):
        ds = contract.DATASETS[0]
        pub = load(self.product / 'public' / (ds + '_1.json'))
        q = next(queries(pub, 7))
        p = contract.answer(q, 'delta', np.zeros(len(q['genes'])))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'raw.json'
            out = folder / 'audit'
            save(
                path,
                submission(
                    product_sha256=self.h, split_sha256=pub['split_sha256'], predictions=[p]
                ),
            )
            summary = evaluate(self.root, path, file_hash(path), 'unit_test', out, folder)
            self.assertEqual((summary['expected'], summary['returned'], summary['ok']), (36, 1, 1))
            self.assertEqual(summary['evaluable']['mse'], 1)
            self.assertTrue(all(v is None for v in summary['estimates'].values()))
            self.assertEqual(len(load(out / 'units.json')), 36)
            receipt = load(out / 'receipt.json')
            self.assertEqual(receipt['predictions_sha256'], file_hash(path))
            self.assertEqual(
                receipt['files'], {f: file_hash(out / f) for f in ['summary.json', 'units.json']}
            )
            self.assertFalse(receipt['official'])
            with self.assertRaises(ValueError):
                evaluate(self.root, path, file_hash(path), 'unit_test', out, folder)
