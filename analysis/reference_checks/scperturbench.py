"""Read-only checks of the Wei chemical *paper* tables, never of predictions.

By default, verify the archived replay and its companion evidence indices, not a fresh computation.
An independent --source replay folder without the published hierarchy needs only the four replay files.
With all five paper CSVs, also replay the formula, rank and common-key checks.
Website scores and printed ranks are not alternative inputs to this comparison.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

from pddgen.evaluation.validation import check, digest, sha


DEFAULT_SOURCE = (Path(__file__).resolve().parents[2] / 'benchmarks/tasks/perturbation_prediction'
                  / 'references/wei_scperturbench_nm2025/checks/chemical/replay')
PANELS = {'PP-F05': '5a', 'PP-F23': '5b', 'PP-F10': '5c', 'PP-F09': '5d', 'PP-F24': '5e-A549'}
COMMITS = {'web': 'e9800bd01039afacdfc7197dbe406731d2f998f0',
           'paper': '6e24e7a9827e55d4567d2139427be9af0d1e7a6c',
           'fix': '698f8ff5ed19530bff171e4205be9b42a46a769d',
           'main': '63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77'}
COLS = ['mse', 'cor', 'edistance', 'wasserstein', 'sym_kldiv', 'DEG_score']
RECEIPT_SHA256 = '85837c4e14d535edc205264341ba7d5fbc6238a7224633b1f38eadeb2cee7289'
# Pinned paper release, not a caller-supplied manifest. Order is also the --tables order.
TABLES = {
    'all_dataset_chemical.csv': '541452ad9b3c3f0635cf7d6df6611909d3ebd2c29de7ad85f761fda09a9195b0',
    'chemical_single_performance_top100.csv': 'd912ab80f053a619b3e6d3447744de89fdbcfbddbdb0b9fda26cc31b6f6d8d86',
    'chemical_combo_performance_top100.csv': 'd0507fc054a2ddee1d0635f399c1355eae9b2d066873732ef0a4435ad4a5d382',
    'chemical_single_performance_top5000.csv': '698f4a785130d5b43745a4fbaab11c31ccd141f0f81100597cdc83b173201545',
    'chemical_combo_performance_top5000.csv': '420e896a78c3daecbc97038a71ca5b9f7f836f088b17b291fd7bbaa6ec404fa6',
}
# (common op keys, published union, digest of sorted common keys) from the paired audit.
COVERAGE = {
    'sciplex3_A549': (336, 336, 'bffb540ac7a787659148c30e43a8ee4f0975e0cd710c113faa26cd23e1a826cd'),
    'sciplex3_K562': (184, 336, '4879dee3a112ac0a90a1a55e90f8e6fd5a6599a9b0bdea8a574025f803de0528'),
    'sciplex3_MCF7': (334, 336, 'ac33d43e2701cb7d2cf9d339dddeccc87d67bb6b16d1fc32f79990401af32913'),
    'sciplex3_comb': (59, 59, 'd9052afd1221d13017a719d494a384fb7aa6202d6d6a550ac79d344c4865f191'),
}
SCORES = {'mse_score': 'Rank_mse', 'cor': 'Rank_pcc', 'edistance_score': 'Rank_edistance',
          'sym_score': 'Rank_sym', 'was_score': 'Rank_was', 'DEG_score': 'Rank_deg'}
DISTANCES = {'mse': 'mse_score', 'edistance': 'edistance_score', 'sym_kldiv': 'sym_score',
             'wasserstein': 'was_score'}


def _verified(path, expected):
    data = Path(path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f'unrecognized SHA256: {Path(path).name}')
    return data


def _rows(path, expected):
    with io.TextIOWrapper(io.BytesIO(_verified(path, expected)), encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def read_history(folder=DEFAULT_SOURCE):
    """Read the sealed subset; only the receipt and historical.csv are needed for plots."""
    folder = Path(folder)
    receipt = json.loads(_verified(folder / 'receipt.json', RECEIPT_SHA256))
    check(receipt['origin'] == 'published_tables_only' and receipt['official'] is False
          and receipt['metrics_recomputed_from_cells'] is False, 'not a paper-table replay')
    rows = list(_rows(folder / 'historical.csv', receipt['files']['historical.csv']))
    check(len({(r['dataset'], r['method']) for r in rows}) == len(rows) == 29, 'method coverage')
    for row in rows:
        counts = tuple(int(row[k]) for k in ('n_common', 'n_union'))
        check(row['method'] != 'PRnet' and counts == COVERAGE[row['dataset']][:2], 'wrong pool')
        row['n_common'], row['n_union'] = counts
        for key in COLS:
            row[key] = float(row[key])
            check(math.isfinite(row[key]), 'invalid table value')
    return receipt, rows


def _index(path, count):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t' if path.suffix == '.tsv' else ','))
    check(len(rows) == count and all(None not in r and None not in r.values() for r in rows),
          f'invalid index shape: {path.name}')
    return rows


def _panel_index(root):
    rows = _index(root / 'panels.tsv', 53)
    figures = json.loads((root / 'figures.json').read_bytes())
    check(rows == figures['panels'] and figures['official_website'] == 'author_charts.csv',
          'panel index differs from figure registry')
    selected = [r for r in rows if r['task_figure']]
    mapping = {r['task_figure']: r['panel'] for r in selected}
    check(len(selected) == len(PANELS) and mapping == {k: 'Fig.' + v.split('-')[0] for k, v in PANELS.items()},
          'incorrect chemical figure mapping')
    for row in rows:
        key = row['task_figure']
        if not key:
            check(row['t1_scope'] == 'index_only' and row['check_status'] == 'not_adopted', 'panel scope')
            continue
        scope = 'chemical_right_only' if key == 'PP-F24' else 'chemical'
        status = 'historical_accuracy_only' if key in ('PP-F05', 'PP-F23') else 'synthetic_only'
        check(row['pdf_page'] == '11' and row['t1_scope'] == scope and row['check_status'] == status
              and row['source_candidate_id'] == key, 'unsupported chemical panel evidence')

    # These are printed labels, never recomputed ranks or allowed additions to the paired pool.
    ranks = list(_rows(root / 'tables/printed_ranks.csv',
                       '7da81ae5edba303d70afae7fafd799a37b3844c5dad5e4dade894880d3600c6c'))
    labels = [r for r in ranks if r['figure'] in mapping.values()]
    metrics = ('Overall', 'MSE', 'PCC-delta', 'E-distance', 'Wasserstein', 'KL-divergence', 'Common-DEGs')
    keys = {(r['figure'], r['field'], r['rank_as_printed']) for r in labels}
    check(len(ranks) == 141 and len(labels) == len(keys) == 42 and keys == {
        (mapping[k], m, rank) for k in ('PP-F05', 'PP-F23') for m in metrics for rank in '123'
    }, 'printed rank coverage')
    for row in labels:
        status = 'split_review' if row['method'] == 'PRnet' else 'historical_label'
        check(row['pdf_page'] == '11' and row['scope'] == 'across_panel' and row['status'] == status,
              'printed rank status')
    return dict(panel_rows=len(rows), chemical_panels=mapping, printed_labels=len(labels),
                printed_split_review=sum(r['status'] == 'split_review' for r in labels))


def _website_index(root, checks):
    site, task = root / 'website', 'Chemical_perturbation'
    manifest = _index(site / 'source_manifest.csv', 73)
    sources = {r['repo_path']: r for r in manifest if r['repo_path']}
    charts = _index(root / 'author_charts.csv', 820)
    pages = Counter(r['source_page'] for r in charts)
    check(len(pages) == 41 and set(pages.values()) == {20}
          and len({r['repo_path'] for r in charts}) == len(charts), 'chart index coverage')
    chemical = [r for r in charts if r['task'] == task]
    display = {k.replace('sciplex3_', 'Sciplex3-') for k in COVERAGE}
    check(Counter(r['dataset_display'] for r in chemical) == {d: 20 for d in display}, 'chemical charts')
    for row in chemical:
        page = f"Task_{task}_Dataset_{row['dataset_display']}_Accuracy.html"
        source = sources['docs/' + page]
        check(row['source_page'] == page and row['page_url'] == source['fixed_url']
              and source['commit'] == COMMITS['web'] and row['level'] in ('top100', 'all')
              and row['view'] in ('ScoreBased', 'RankBased') and row['repo_path'].endswith('.png')
              and 0 < int(row['bytes']) < 500000, 'web figure provenance')
        sha(row['sha256'])

    prefix = f'Results/{task}/'
    matrix = [r for r in _index(site / 'version_matrix.csv', 70) if r['repo_path'].startswith(prefix)]
    expected = {(prefix + name, version) for version in COMMITS for name in TABLES}
    check(len(matrix) == len(expected) and {(r['repo_path'], r['version']) for r in matrix} == expected,
          'missing chemical version')
    for row in matrix:
        path, version = row['repo_path'], row['version']
        web = sources[path]
        relation = 'reference' if version == 'web' else 'identical'
        check(row['commit'] == COMMITS[version] and row['relative_to_website'] == relation
              and row['sha256'] == web['sha256'] == TABLES[path.removeprefix(prefix)]
              and row['git_blob_sha1'] == web['git_blob_sha1'] and web['commit'] == COMMITS['web'],
              'chemical release differs from pinned paper tables')
    inventory = {r['repo_path'].removeprefix(prefix): int(r['data_rows'])
                 for r in _index(site / 'file_inventory.csv', 17) if r['repo_path'].startswith(prefix)}
    levels = {int(r['DEG']): r for r in _index(site / 'coverage.csv', 16) if r['task'] == task}
    check(inventory.keys() == TABLES.keys() and levels.keys() == {20, 50, 100, 5000}
          and sum(int(r['raw_metrics']) for r in levels.values()) == inventory['all_dataset_chemical.csv'],
          'web long-table coverage')
    for record in checks:
        level = record['level']
        coverage = levels[level]
        count = sum(n for name, n in inventory.items() if name.endswith(f'_top{level}.csv'))
        check(count == int(coverage['score_rows']) == record['summary']
              and int(coverage['no_raw_case']) == record['no_raw']
              and int(coverage['verified_component_ranks']) == record['n_rank_match']
              and int(coverage['rank_above_n_methods']) == record['overall_rank_out_of_range'],
              'web and paper diagnostics disagree')
    return dict(web_chart_rows=len(charts), chemical_web_charts=len(chemical),
                chemical_version_rows=len(matrix), web_pages=len(pages))


def _paired_index(root, rows):
    folder = root / 'checks/derived'
    excluded = [r for r in _index(folder / 'excluded.csv', 72) if r['track'].startswith('chemical_')]
    check(len(excluded) == 4 and {r['dataset'] for r in excluded} == COVERAGE.keys()
          and all(r['method'] == 'PRnet' and r['reason'] == 'split3_copies_split2_risk' for r in excluded),
          'unexpected chemical exclusions')
    restored = {(r['dataset'], r['method']): r for r in rows}
    paired = [r for r in _index(folder / 'common_top100.csv', 492) if r['track'].startswith('chemical_')]
    check(len(paired) == len(restored) and {(r['dataset'], r['method']) for r in paired} == restored.keys(),
          'paired method coverage')
    for row in paired:
        ref = restored[row['dataset'], row['method']]
        check((int(row['n_common']), int(row['n_union']), row['op_list_sha256']) == COVERAGE[row['dataset']]
              and all(math.isclose(float(row[k]), ref[k], rel_tol=1e-9, abs_tol=1e-10) for k in COLS),
              'paired summary differs from replay')
    return dict(paired_summary_values=len(paired) * len(COLS), excluded_method_rows=len(excluded))


def _method(row):
    return {'bioLord': 'biolord', 'controlMean': 'baseControl'}.get(row['method'], row['method'])


def _long_table(path):
    raw = {100: defaultdict(dict), 5000: defaultdict(dict)}
    for row in _rows(path, TABLES['all_dataset_chemical.csv']):
        level = int(row['DEG'])
        if level not in raw:
            continue
        key = row['DataSet'], row['perturb'] + '_' + row['seed'], _method(row)
        point = raw[level][key]
        counts = tuple(int(row[k]) for k in ('Ncontrol', 'Nstimulated', 'Nimputed'))
        check(point.setdefault('counts', counts) == counts, 'inconsistent long-table counts')
        check(row['metric'] not in point, 'duplicate long-table metric')
        point[row['metric']] = float(row['performance'])
    return raw


def _near(left, right):
    return math.isclose(left, right, abs_tol=1e-8, rel_tol=0)


def _level(level, paths, raw):
    groups = defaultdict(dict)
    for part in ('single', 'combo'):
        name = f'chemical_{part}_performance_top{level}.csv'
        for row in _rows(paths[name], TABLES[name]):
            group = groups[row['DataSet'], row['op']]
            method = _method(row)
            check(method not in group, 'duplicate summary key')
            group[method] = {k: float(v) for k, v in row.items() if k not in ('', 'DataSet', 'op', 'method')}

    stats = Counter(level=level, overall_rank_out_of_range=0)
    checked, matches = Counter(), Counter()
    pool, union = defaultdict(dict), defaultdict(set)

    def compare(label, x, y):
        checked[label] += 1
        matches[label] += _near(x, y)

    for (dataset, op), group in groups.items():
        union[dataset].add(op)
        fields = {k: rank for k, rank in SCORES.items() if k in next(iter(group.values()))}
        paired = {m: raw[dataset, op, m] for m in group if (dataset, op, m) in raw}
        stats['summary'] += len(group)
        stats['raw_supported'] += len(paired)
        stats['no_raw'] += len(group) - len(paired)
        for method, row in group.items():
            stats['ac_score_match'] += _near(fmean(row[k] for k in fields), row['ac_score'])
            stats['ac_rank_match'] += _near(fmean(row[r] for r in fields.values()), row['ac_rank'])
            stats['overall_rank_out_of_range'] += row['Rank'] > len(group)
            for k, rank in fields.items():
                stats['n_rank_checks'] += 1
                stats['n_rank_match'] += row[rank] == 1 + sum(v[k] > row[k] for v in group.values())
            if method not in paired:
                continue
            point, cor = paired[method], row['cor']
            stats['negative_cor'] += cor < 0
            for label, val in [('positive_part', max(0, cor)), ('signed', cor), ('one_minus_cor', 1 - cor)]:
                compare('pearson_distance_vs_' + label, val, point['pearson_distance'])
            if level == 100 and method != 'PRnet':
                pool[dataset, method][op] = dict(point, cor=cor, DEG_score=row['DEG_score'])
        # Only complete, nonconstant method groups identify the inverse scaling.
        if len(paired) == len(group):
            for metric, score in DISTANCES.items():
                if score not in fields:
                    continue
                values = [p[metric] for p in paired.values()]
                lo, hi = min(values), max(values)
                if hi > lo:
                    for m, p in paired.items():
                        compare('inverse_minmax_' + metric, (hi - p[metric]) / (hi - lo), group[m][score])
    check(stats['raw_supported'] == len(raw), 'unmatched long-table key')
    return dict(stats), {(level, k): (v, matches[k]) for k, v in checked.items()}, pool, union


def _common_means(pool, union, rows):
    expected = {(r['dataset'], r['method']): r for r in rows}
    check(pool.keys() == expected.keys(), 'wrong method pool')
    errors = []
    for dataset, coverage in COVERAGE.items():
        methods = {m: ops for (d, m), ops in pool.items() if d == dataset}
        common = sorted(set.intersection(*(set(ops) for ops in methods.values())))
        check((len(common), len(union[dataset]), digest(common)) == coverage, 'condition keys changed')
        # Counts are a diagnostic, not proof that individual cells were identical.
        check(all(len({ops[op]['counts'][:2] for ops in methods.values()}) == 1 for op in common),
              'control or treated counts differ')
        for method, ops in methods.items():
            for k in COLS:
                actual = fmean(ops[op][k] for op in common)
                ref = expected[dataset, method][k]
                check(math.isclose(actual, ref, rel_tol=1e-9, abs_tol=1e-10), f'{dataset}/{method}/{k}')
                errors.append(abs(actual - ref))
    return {'means_checked': len(errors), 'max_abs_error': max(errors), 'rtol': 1e-9, 'atol': 1e-10}


def verify(source=DEFAULT_SOURCE, *, tables=None):
    """Verify the replay; optionally pass five local paper files in TABLES order."""
    source = Path(source)
    receipt, rows = read_history(source)
    checks = [{k: int(v) for k, v in row.items()}
              for row in _rows(source / 'table_checks.csv', receipt['files']['table_checks.csv'])]
    check(checks == receipt['table_checks'], 'table checks disagree with receipt')
    formulas = {(int(r['level']), r['formula']): (int(r['checked']), int(r['match']))
                for r in _rows(source / 'formula_checks.csv', receipt['files']['formula_checks.csv'])}
    report = dict(origin=receipt['origin'], official=False, metrics_recomputed_from_cells=False,
                  receipt_sha256=RECEIPT_SHA256, historical_rows=len(rows), table_checks=checks,
                  formula_checks=len(formulas), external_tables_replayed=False)
    # The deployed hierarchy carries the companion indices; a portable four-file replay does not.
    report['indices'] = None
    if source.resolve().parts[-3:] == ('checks', 'chemical', 'replay'):
        root = source.resolve().parents[2]
        report['indices'] = {**_panel_index(root), **_website_index(root, checks), **_paired_index(root, rows)}
    if tables is not None:
        paths = dict(zip(TABLES, tables, strict=True))
        raw = _long_table(paths['all_dataset_chemical.csv'])
        actual = {}
        for expected in checks:
            level = expected['level']
            stats, metrics, pool, union = _level(level, paths, raw[level])
            check(stats == expected, f'Top{level} table diagnostics differ: {stats}')
            actual.update(metrics)
            if level == 100:
                report.update(_common_means(pool, union, rows))
        check(actual == formulas, 'formula diagnostics differ')
        report.update(external_tables_replayed=True, paper_sha256=TABLES,
                      common_conditions={k: v[0] for k, v in COVERAGE.items()})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE, help='archived replay folder')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--tables-dir', type=Path, help='directory containing the five paper CSVs')
    group.add_argument('--tables', type=Path, nargs=5,
                       metavar=('LONG', 'SINGLE100', 'COMBO100', 'SINGLE5000', 'COMBO5000'))
    args = parser.parse_args()
    files = [args.tables_dir / name for name in TABLES] if args.tables_dir else args.tables
    print(json.dumps(verify(args.source, tables=files), indent=2))
