"""Run accounting, hierarchical macro estimates and paired group bootstrap."""
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from .metrics import average


def evidence_type(p, name):
    if p['status'] == 'demo':
        return 'synthetic'
    if name in ('elapsed_ms', 'score_calls', 'permuted_score_calls', 'output_returned', 'top_k_fill'):
        return 'accounting'
    if name.startswith(('measured_', 'observed_subset_')):
        return 'independent_measurement'
    if p['task'] == 'perturbation_prediction':
        return 'prediction_vs_observation'
    if p['task'] == 'disease_screening':
        return 'sensitivity_weak_endpoint'
    if p['task'] == 'phenotype_retrieval':
        return 'independent_measurement' if name == 'sign_agreement_at_k' else 'retrieval_label'
    if ('predicted' in name or 'contrast' in name or 'proxy' in name or 'domain' in name
            or name in ('conditional_gain', 'stress_risk', 'viability_risk', 'heldout_module_cosine')):
        return 'prediction_only'
    return 'structure'


def interval(values):
    """Percentile interval, resampling independent groups, not seeds or attempts."""
    n = len(values)
    if n < 10:
        return None
    rng = random.Random(0)
    draws = sorted(fsum(rng.choices(values, k=n)) / n for _ in range(1000))
    return [draws[24], draws[974]]


def summarize(p, queries, units, primary, reference=None):
    """Form paired differences *before* aggregation, on identical query/seed keys."""
    keys = {primary}
    for unit in units.values():
        keys.update(unit.values)
    if reference is not None:
        keys.update(k for u in reference.values() for k in u.values)
    groups = {qid: (q.get(p['group_by']) if q.get(p['group_by']) is not None else
                    ('acyclic', q['acyclic_cluster'])) for qid, q in queries.items()}
    total = len(groups) * len(p['seeds'])
    summary = {}
    for name in sorted(keys):
        by_group = defaultdict(list)
        count = complete = eligible = 0
        for qid in sorted(groups):
            values = []
            for seed in p['seeds']:
                key = qid, seed
                value = units[key].values.get(name)
                if value is None:
                    continue
                if reference is not None:
                    other = reference[key].values.get(name)
                    if other is None:
                        continue
                    value -= other
                values.append(value)
            if values:
                count += len(values)
                eligible += 1
                complete += len(values) == len(p['seeds'])
                by_group[groups[qid]].append(average(values))
        means = [average(by_group[group]) for group in sorted(by_group, key=repr)]
        coverage = count / total
        sufficient = coverage >= p['minimum_coverage']
        estimate = average(means)
        summary[name] = {
            'evidence_type': evidence_type(p, name),
            'estimate': estimate if sufficient else None, 'observed_only': estimate,
            'eligible_units': count, 'total_units': total, 'coverage': coverage,
            'eligible_queries': eligible, 'complete_queries': complete, 'total_queries': len(groups),
            'eligible_groups': len(means), 'total_groups': len(set(groups.values())),
            'interval': interval(means) if name == primary and sufficient else None,
        }
    return summary


def details(run, units):
    for (qid, seed), result in sorted(units.items()):
        yield {'run_id': run['run_id'], 'query_id': qid, 'seed': seed,
               'metrics': result.values, 'fractions': result.fractions,
               'reasons': result.reasons, 'audit': result.audit}


def counts(units):
    reasons = Counter(reason for u in units.values() for reason in u.reasons)
    failures = Counter()
    for u in units.values():
        for batch in (u.audit, u.audit.get('permuted', {})):
            failures.update(batch.get('failures', {}))
    return {'query_seed_reasons': dict(reasons), 'attempt_failures': dict(failures)}


def _safe_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def csv_summary(report):
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    columns = ('evidence_type', 'estimate', 'observed_only', 'eligible_units', 'total_units', 'coverage',
               'eligible_queries', 'complete_queries', 'total_queries', 'eligible_groups', 'total_groups')
    writer.writerow(['task', 'protocol_version', 'split_id', 'status', 'comparison', 'run_id',
                     'cohort', 'metric', *columns, 'ci_low', 'ci_high'])
    p = report['protocol']
    for key, result in report['results'].items():
        for stratum in result['strata']:
            for metric, data in stratum['metrics'].items():
                row = [p['task'], p['protocol_version'], p['split_id'], p['status'], key,
                       result['run_id'], stratum['cohort'], metric, *(data[c] for c in columns),
                       *(data['interval'] or [None, None])]
                writer.writerow(map(_safe_cell, row))
    return out.getvalue()


def encode(obj, indent=2):
    return json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n'


def write_files(directory, contents):
    """Never overwrite a run. A missing final hash list means an interrupted export."""
    directory = Path(directory)
    files = {k: value.encode('utf-8') for k, value in contents.items()}
    hashes = {k: hashlib.sha256(data).hexdigest() for k, data in files.items()}
    directory.mkdir(exist_ok=False, parents=True)
    for name, data in files.items():
        with (directory / name).open('xb') as handle:
            handle.write(data)
    with (directory / 'sha256.json').open('xb') as handle:
        handle.write(encode(hashes).encode('utf-8'))


def export(directory, report, records):
    write_files(directory, {'summary.json': encode(report), 'metrics.csv': csv_summary(report),
                            'queries.jsonl': ''.join(encode(row, None) for row in records)})
