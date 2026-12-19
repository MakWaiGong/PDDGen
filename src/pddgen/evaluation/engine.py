"""Shared offline scoring API; no model or data access outside the supplied artifacts."""
import hashlib
import platform
from pathlib import Path

from .conditional_generation import ConditionalGeneration
from .disease_generation import DiseaseGeneration
from .disease_screening import DiseaseScreening
from .metrics import Score
from .perturbation_prediction import PerturbationPrediction
from .phenotype_retrieval import PhenotypeRetrieval
from .population_search import PopulationSearch
from .reporting import counts, details, summarize
from .validation import (GENERATION, TASKS, check, digest, sha, validate_inputs,
                         validate_run)


SCORERS = {
    'perturbation_prediction': PerturbationPrediction,
    'phenotype_retrieval': PhenotypeRetrieval,
    'conditional_generation': ConditionalGeneration,
    'disease_screening': DiseaseScreening,
    'disease_generation': DiseaseGeneration,
    'population_search': PopulationSearch,
}


def input_hashes(protocol, truth, predictions, assessments=None, reference=None):
    artifacts = dict(protocol=protocol, truth=truth, predictions=predictions,
                     assessments=assessments, reference=reference)
    return {k: digest(v) for k, v in artifacts.items() if v is not None}


def _score(p, queries, rows, scorer):
    units = {}
    for qid, query in queries.items():
        for seed in p['seeds']:
            key = qid, seed
            row = rows.get(key)
            ok = row is not None and row['status'] == 'ok'
            if ok:
                try:
                    s = scorer.score(query, row)
                except ValueError as exc:
                    raise ValueError(f'query_id={qid}, seed={seed}: {exc}') from exc
            else:
                status = row['status'] if row else 'missing_output'
                s = Score(reasons=[status])
                if row and 'failure_code' in row:
                    s.audit['failure_code'] = row['failure_code']
            s.values['output_returned'] = int(ok)
            if row and 'elapsed_ms' in row:
                s.values['elapsed_ms'] = row['elapsed_ms']
            units[key] = s
    if isinstance(scorer, PerturbationPrediction):
        scorer.finish(p, queries, rows, units)
    return units


def _strata(p, queries, units, primary, other=None):
    # Distinct disease cohorts never share an overall point estimate.
    cohorts = {}
    for qid, q in queries.items():
        cohort = q['cohort_id'] if p['task'].startswith('disease_') else None
        cohorts.setdefault(cohort, {})[qid] = q
    result = []
    for cohort, subset in cohorts.items():
        metrics = summarize(p, subset, units, primary, other)
        result.append({'cohort': cohort, 'primary_available': metrics[primary]['estimate'] is not None,
                       'metrics': metrics})
    return result


def evaluate(protocol, truth, predictions, assessments=None, reference=None,
             *, expected_input_sha256=None):
    """Return a JSON-safe summary and private per-query records, without writing files."""
    hashes = input_hashes(protocol, truth, predictions, assessments, reference)
    computed = digest(hashes)
    p = protocol
    queries, tokens = validate_inputs(p, truth)
    if p['status'] == 'frozen' or expected_input_sha256 is not None:
        check(sha(expected_input_sha256) == computed, 'trusted input digest mismatch')
    task = p['task']
    check(p['status'] == 'demo' or truth['source'] != 'synthetic',
          'synthetic fixture must use demo status')
    if task in GENERATION:
        scorer = SCORERS[task](p, truth, queries, assessments, tokens)
    else:
        check(assessments is None, 'unexpected assessments')
        scorer = SCORERS[task](p, truth, queries)
    sources = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
               for f in Path(__file__).parent.glob('*.py')}
    report = {
        'framework': 'pddgen.offline.v1', 'framework_sha256': digest(sources),
        'python': platform.python_version(), 'task_name': TASKS[task], 'protocol': p,
        'source': truth['source'], 'bindings': tokens, 'input_sha256': computed,
        'artifact_sha256': hashes, 'primary_metric': scorer.primary,
        'estimator': 'mean over seeds, then queries within group, then groups',
        'interval': 'primary only; 1000 group bootstrap means, seed 0, 95%, minimum 10 groups',
        'evidence': 'synthetic' if p['status'] == 'demo' else 'offline_replay',
        'results': {},
    }
    if assessments is not None:
        report['measurement_source'] = assessments.get('measurement_source')
    details_rows, runs = [], {}
    for label, run in [('model', predictions), ('reference', reference)]:
        if label == 'reference' and run is None:
            continue
        rows = validate_run(run, tokens, queries, p)
        if label == 'reference':
            check(run['run_id'] != predictions['run_id'], 'duplicate run_id')
            for k in ('start_pool_sha256', 'predictor_sha256', 'pretraining'):
                check(run.get(k) == predictions.get(k), f'incomparable {k}')
            check(set(run.get('visible_fields', [])) == set(predictions.get('visible_fields', [])),
                  'incomparable model input fields')
            if task == 'disease_generation':
                for k in ('model_sha256', 'reranker_sha256'):
                    check(run.get(k) == predictions.get(k), f'disease targets must share {k}')
        units = _score(p, queries, rows, scorer)
        runs[label] = units
        details_rows.extend(details(run, units))
        report['results'][label] = {
            **{k: v for k, v in run.items() if k != 'rows' and k not in tokens},
            **counts(units), 'strata': _strata(p, queries, units, scorer.primary),
        }
    if reference is not None:
        report['results']['model_minus_reference'] = {
            'run_id': predictions['run_id'] + ' - ' + reference['run_id'],
            'strata': _strata(p, queries, runs['model'], scorer.primary, runs['reference']),
        }
    # Validate results as well as inputs: never publish JSON NaN or Infinity.
    digest(report)
    for record in details_rows:
        digest(record)
    return report, details_rows
