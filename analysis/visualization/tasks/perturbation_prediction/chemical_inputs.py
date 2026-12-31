"""Freeze figure statistics from scored T1 chemical units or a separate historical replay.

No inference, cell-level truth, scoring, imputation or leaderboard construction.
Only the optional A549 regression needs NumPy and SciPy.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from analysis.reference_checks.scperturbench import COLS, DEFAULT_SOURCE, PANELS, RECEIPT_SHA256, read_history
from pddgen.contracts.chemical_response import (
    DATASETS, METRIC_SHA256, METRIC_VERSION, SPLIT_SOURCE, SPLIT_VERSION, VERSION, validate_request,
)
from pddgen.evaluation.validation import (
    boolean, check, digest, fields, integer, number, sequence, sha, text,
)


NEW = ['mse', 'delta_pcc', 'energy_l2', 'w1_unregularized', 'kl_sym_log2', 'common_degs_rebuilt']
GROUPS = {'PP-F05': DATASETS[:3], 'PP-F23': DATASETS[3:]}
SIZES = (5000, 20000, 50000, 150000)
LEVELS = (0, .1, .3, .5, .7, .9)
STATUSES = ('ok', 'oom', 'failed', 'unsupported', 'missing')
PROJECT = dict(metric_version=METRIC_VERSION, metric_sha256=METRIC_SHA256, metric_source='project',
               split_source=SPLIT_SOURCE, split_version=SPLIT_VERSION, de='welch', level=100)


def _check_bundle(d):
    historical = d['origin'] == 'historical_only'
    check(d['origin'] in ('historical_only', 'synthetic_test', 'candidate_only'), 'unknown origin')
    check(d['contract'] == VERSION and d['official'] is False, 'not a chemical figure bundle')
    text(d['run_id'])
    sha(d['source_sha256'])
    panels = d['panels']
    check(bool(panels) and panels.keys() <= PANELS.keys() and panels.keys() & GROUPS.keys(),
          'unexpected panel set')
    if historical:
        check(panels.keys() == GROUPS.keys() and d.get('receipt_sha256') == RECEIPT_SHA256
              and not (PROJECT.keys() & d.keys()), 'not an isolated historical overview')
    else:
        check(all(d.get(k) == v for k, v in PROJECT.items()) and 'receipt_sha256' not in d,
              'incompatible scoring or split protocol')
        text(d.get('budget_id'))
        sha(d.get('split_binding_sha256'))
    for name, datasets in GROUPS.items():
        if name in panels:
            p = panels[name]
            check(p['datasets'] == list(datasets) and p['metrics'] == (COLS if historical else NEW),
                  'incompatible dataset or metric family')
            check(('coverage' in p) == historical and ('coverage_by_method' in p) != historical,
                  'incompatible coverage')


def _freeze(out, origin, run_id, source_hash, panels, **bindings):
    manifest = dict(contract=VERSION, run_id=run_id, source_sha256=source_hash, origin=origin,
                    official=False, panels=panels, **bindings)
    _check_bundle(manifest)
    payload = json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'panels.json').write_bytes(payload)
    (out / 'SHA256').write_text(hashlib.sha256(payload).hexdigest() + '\n', encoding='ascii')
    return manifest


def load_frozen(folder, *, with_sha=False):
    folder = Path(folder)
    raw = (folder / 'panels.json').read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    check(fingerprint == (folder / 'SHA256').read_text('ascii').strip(), 'figure input changed')
    manifest = json.loads(raw)
    _check_bundle(manifest)
    return (manifest, fingerprint) if with_sha else manifest


def _overview(rows, metrics):
    by = {(r['dataset'], r['method']): r for r in rows}
    check(len(by) == len(rows), 'duplicate dataset/method')
    panels = {}
    for name, datasets in GROUPS.items():
        methods = sorted({m for d, m in by if d in datasets}, key=lambda m: (m.casefold(), m))
        if not methods:
            continue
        check(all((d, m) in by for d in datasets for m in methods), 'incomplete dataset grid')
        data = []
        for method in methods:
            for metric in metrics:
                values = [by[d, method][metric] for d in datasets]
                valid = sum(v is not None for v in values)
                complete = valid == len(values)
                data.append(dict(method=method, metric=metric, values=values, valid_datasets=valid,
                                 estimate=fmean(values) if complete else None,
                                 sem=stdev(values) / math.sqrt(valid) if complete and valid > 1 else None))
        panel = dict(datasets=list(datasets), metrics=list(metrics), rows=data,
                     aggregation='equal dataset mean; sample SEM for three datasets only; not rank')
        if metrics == NEW:
            panel['coverage_by_method'] = {m: {d: by[d, m]['coverage'] for d in datasets} for m in methods}
        else:
            panel['coverage'] = {d: [by[d, methods[0]][k] for k in ('n_common', 'n_union')]
                                 for d in datasets}
        panels[name] = panel
    return panels


def history(folder, out):
    """Prepare only the two views supported by the archived common-condition means."""
    check(not Path(out).resolve().is_relative_to(Path(folder).resolve()), 'do not write into a replay')
    receipt, rows = read_history(folder)
    return _freeze(out, 'historical_only', 'wei-paper-table-common-op', receipt['files']['historical.csv'],
                   _overview(rows, COLS), receipt_sha256=RECEIPT_SHA256)


def _trace(rows, methods, *, resources):
    seen, hardware = set(), set()
    grid = set(SIZES) if resources else {(k, v) for k in ('noise', 'sparsity') for v in LEVELS}
    columns = ('minutes', 'cpu_gb') if resources else ('delta_pcc', 'mse')
    for row in sequence(rows):
        fields(row, 'method status ' + ('cells minutes cpu_gb hardware' if resources else
                                        'factor level delta_pcc mse'))
        method = text(row['method'])
        if resources:
            hardware.add(text(row['hardware']))
            point = integer(row['cells'])
        else:
            point = text(row['factor']), number(row['level'])
        check(method in methods and point in grid and (method, point) not in seen, 'unexpected trace point')
        seen.add((method, point))
        check(row['status'] in STATUSES, 'unknown trace status')
        for col in columns:
            value = row[col]
            if row['status'] == 'ok':
                check(-1 <= number(value) <= 1 if col == 'delta_pcc' else number(value) >= 0,
                      'invalid trace value')
            else:
                check(value is None, 'failed trace requires null')
    check(len(hardware) <= 1 and len(seen) == len(grid) * len(methods), 'mixed hardware or incomplete trace')
    return {'rows': rows}


def regression(points):
    """Descriptive line and pointwise CI for the fitted mean, not a prediction interval."""
    import numpy as np
    from scipy import stats

    check(len(points) >= 3, 'at least three strength pairs required')
    x, y = np.asarray(points, float).T
    check(np.isfinite(x).all() and np.isfinite(y).all() and min(x) >= 0 and min(y) >= 0
          and np.ptp(x) > 0 and np.ptp(y) > 0, 'invalid regression data')
    fit = stats.linregress(x, y, alternative='two-sided')
    grid = np.linspace(x.min(), x.max(), 100)
    line = fit.intercept + fit.slope * grid
    residual = y - (fit.intercept + fit.slope * x)
    sigma = np.sqrt(residual @ residual / (len(x) - 2))
    centered = x - x.mean()
    width = (stats.t.ppf(.975, len(x) - 2) * sigma *
             np.sqrt(1 / len(x) + (grid - x.mean()) ** 2 / (centered @ centered)))
    return dict(n=len(x), r=float(fit.rvalue), p=float(fit.pvalue), slope=float(fit.slope),
                intercept=float(fit.intercept), ci='95% pointwise OLS mean; two-sided Pearson; unadjusted',
                line=np.c_[grid, line, line - width, line + width].tolist())


def _requests(requests, synthetic):
    expected, ids, folds, releases = {}, set(), {}, {}
    for q in sequence(requests):
        key = validate_request(q)
        uid = q['query_id'], q['seed']
        check(uid not in ids, 'repeated query/seed')
        check(len(q['genes']) >= 100, 'panel smaller than Top100')
        ids.add(uid)
        expected[key] = q
        dataset = q['dataset']
        release = q['data_sha256'], q['scale']
        check(releases.setdefault(dataset, release) == release, 'mixed release or scale across folds')
        check(synthetic or q['scale'] != 'synthetic', 'synthetic request requires synthetic=True')
        fold = dataset, q['split_seed']
        info = q['split_sha256'], digest(q['genes'])
        check(folds.setdefault(fold, info) == info, 'mixed split or gene axis in one fold')
    return expected, digest(sorted((d, s, info[0]) for (d, s), info in folds.items()))


def _unit(u, q, paired):
    check(u.get('protocol') == VERSION and u.get('official') is False
          and all(u.get(k) == v for k, v in PROJECT.items()), 'protocol mismatch')
    check(all(q[k] == u.get(k) for k in ('query_id', 'dataset', 'split_seed', 'seed')), 'wrong unit label')
    check(u.get('status') in STATUSES, 'unexpected status')
    truth = sha(u.get('truth_sha256'))
    check(paired.setdefault('truth', truth) == truth, 'truth mismatch')
    metrics = u.get('metrics')
    if u['status'] != 'ok':
        check(metrics == {}, 'failed unit must have empty metrics')
        return
    check(isinstance(metrics, dict) and metrics.keys() == set(NEW), 'unexpected score schema')
    check(u.get('ranking') == 'reconstructed_abs_welch' and u.get('representation') in ('mean', 'delta', 'cells'),
          'incompatible gene selection or output type')
    counts = integer(u.get('n_observed'), 1), integer(u.get('n_control'), 1)
    check(paired.setdefault('counts', counts) == counts, 'inconsistent observation counts')
    if min(counts) < 2:
        check(u.get('effective_genes') == 0 and u.get('rank_axis_sha256') is None
              and all(value is None for value in metrics.values()), 'scores without a valid Welch axis')
        return
    for key, value in metrics.items():
        if value is not None or key == 'mse':
            number(value)
    check(metrics['mse'] >= 0 and (metrics['delta_pcc'] is None or -1 <= metrics['delta_pcc'] <= 1),
          'invalid mean score')
    check(u.get('effective_genes') == 100, 'incomplete top100')
    axis = sha(u.get('rank_axis_sha256'))
    check(paired.setdefault('axis', axis) == axis, 'inconsistent gene selection')
    if u['representation'] == 'cells':
        sizes = sequence(u.get('sample_n'))
        check(sizes == [min(n, 2000) for n in (integer(u.get('n_predicted'), 1), *counts)],
              'inconsistent sample sizes')
        sample = sha(u.get('observed_sample_sha256'))
        check(paired.setdefault('observed_sample', sample) == sample, 'different observed sample')
    else:
        check(all(metrics[k] is None for k in NEW[2:]), 'distribution scores require cell predictions')


def candidate(out, run_id, requests, by_method, *, resources=None, stress=None, strength=None, synthetic=False):
    """Use the evaluator's batch()['units'] per method; no raw predictions or private arrays."""
    expected, split_binding = _requests(requests, boolean(synthetic))
    check(isinstance(by_method, dict) and by_method, 'empty method pool')
    if strength is not None:
        keys = {h for h, q in expected.items() if q['dataset'] == DATASETS[0]}
        check(keys and isinstance(strength, dict) and strength.keys() == keys, 'strength must cover A549 only')
    rows, budgets = [], set()
    paired, points = defaultdict(dict), defaultdict(list)
    for method, units in by_method.items():
        text(method)
        seen, groups = set(), defaultdict(list)
        for u in sequence(units):
            key = sha(u.get('request_sha256'))
            check(key in expected and key not in seen, 'duplicated or foreign unit')
            seen.add(key)
            q = expected[key]
            _unit(u, q, paired[key])
            budgets.add(text(u.get('budget_id'), 'budget_id'))
            groups[q['dataset']].append(u)
            if strength is not None and key in strength:
                check(u['metrics'].get('mse') is not None, 'incomplete A549 strength series')
                points[method].append((number(strength[key]), u['metrics']['mse']))
        check(seen == expected.keys(), 'missing units; require explicit missing status')
        for dataset, group in groups.items():
            coverage = dict(expected=len(group), ok=sum(u['status'] == 'ok' for u in group))
            entry = dict(method=method, dataset=dataset, coverage=coverage)
            for metric in NEW:
                values = [u['metrics'].get(metric) for u in group]
                coverage[metric] = sum(v is not None for v in values)
                entry[metric] = fmean(values) if coverage[metric] == len(group) else None
            rows.append(entry)
    check(len(budgets) == 1, 'mixed budgets')
    panels = _overview(rows, NEW)
    if resources is not None:
        panels['PP-F10'] = _trace(resources, by_method, resources=True)
    if stress is not None:
        panels['PP-F09'] = _trace(stress, by_method, resources=False)
    if strength is not None:
        panels['PP-F24'] = dict(rows=[dict(method=m, strength=x, mse=y)
                                      for m, ps in points.items() for x, y in ps],
                                models={m: regression(ps) for m, ps in points.items()})
    fingerprint = digest(dict(methods=by_method, requests=sorted(expected), resources=resources,
                              stress=stress, strength=strength))
    return _freeze(out, 'synthetic_test' if synthetic else 'candidate_only', run_id, fingerprint, panels,
                   **PROJECT, budget_id=budgets.pop(), split_binding_sha256=split_binding)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', '--from-replay', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--out', type=Path, required=True, help='new directory for historical statistics')
    args = parser.parse_args()
    bundle = history(args.source, args.out)
    print(bundle['run_id'], list(bundle['panels']))
