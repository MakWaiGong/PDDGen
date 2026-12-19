"""Tiny artificial files for contract tests. No real compounds, genes or donors."""
from .validation import GENERATION, PROXY, RANKING, TASKS, bindings, digest


def _attempts(parents, search):
    items = []
    for i, parent in enumerate(parents, 1):
        attempt = dict(attempt_id=i, status='ok', raw_output=parent, score_calls=1, rank=i)
        if search:
            attempt['prediction'] = [1, 0, 0] if parent != 'z' else [0, 1, 0]
        items.append(attempt)
    items.append(dict(attempt_id=3, raw_output=parents[0], status='duplicate', score_calls=0))
    items.append(dict(attempt_id=4, raw_output='!', status='invalid', score_calls=0))
    return items


def _library(q, task):
    library = []
    for i, name in enumerate('abcd'):
        item = dict(parent_id=name, context_id=q['context_id'])
        if task == 'phenotype_retrieval':
            item.update(replicate_group='rep-' + name, moa=['shared' if i % 2 == 0 else 'other'],
                        response=[1, 0, 0] if i < 2 else [0, 1, 0],
                        endpoint_source='synthetic-holdout', evidence_type='independent_measurement')
        else:
            item.update(selectivity=[3, 2, 1, 0][i], viability_stratum='synthetic')
        library.append(item)
    return library


def example(task):
    """Build the same JSON objects accepted by evaluate() and the file CLI."""
    if task not in TASKS:
        raise ValueError('unknown task')
    disease = task.startswith('disease_')
    p = dict(task=task, status='demo', protocol_version='synthetic-v1', split_id='demo-test',
             split_kind='unseen_donor' if disease else 'unseen_parent',
             group_by='donor_id' if disease else 'parent_id', seeds=[17], minimum_coverage=1)
    truth = dict(task=task, split_id=p['split_id'], source='synthetic', panel=['left', 'mid', 'right'],
                 queries=[], training=[dict(donor_id='train-subject', parent_id='old', scaffold_id='ring',
                                            plate_id='batch', context_id='context', delta=[0, 0, 0])])
    if task != 'perturbation_prediction':
        p['unique_top_k'] = 2
    if task in RANKING:
        p['score_direction'] = 'higher'
    if task in GENERATION:
        p.update(attempts_per_query=4, scoring_calls_per_query=2, chemistry='registry',
                 chemistry_version='synthetic-mapping')
    if task in PROXY:
        p.update(evaluator_sha256=digest('independent proxy'), calibrated=True)
    if task == 'perturbation_prediction':
        p['representation'] = 'paired_expression'
    if task == 'phenotype_retrieval':
        p['retrieval_mode'] = 'discovery'
    if task == 'disease_screening':
        p['sensitivity_threshold'] = 2
    if task == 'population_search':
        p.update(assay_top_k=2, epsilon=0.25, weights=[1, 1, 1], scales=[1, 1, 1],
                 tolerances=[None, 0.2, None])
    if task == 'disease_generation':
        p.update(assay_top_k=2, module_threshold=0.8, max_stress=0.3, max_viability_risk=0.3)
    for i, qid in enumerate(('one', 'two')):
        q = dict(query_id=qid, context_id='context', parent_id='parent-' + qid,
                 scaffold_id='scaffold-' + qid, cell_id='cell', replicate_group='rep-' + qid)
        if disease:
            q.update(cohort_id='synthetic-cohort', donor_id='subject-' + qid)
        if task == 'perturbation_prediction':
            q.update(plate_id='batch', baseline=[1, 1, 1], observed=[[2, 1, 1], [1, 2, 1]][i],
                     goal=[1, 0, 0])
        elif task == 'phenotype_retrieval':
            q.update(target=[1, 0, 0], moa=['shared'], library=_library(q, task))
        elif task == 'disease_screening':
            q.update(endpoint_source='synthetic-sensitivity', evidence_type='independent_sensitivity',
                     library=_library(q, task))
        else:
            q.update(target=[1, 0, 0], reference_fingerprint=[1, 2])
            if task == 'conditional_generation':
                q.update(signal_bin='matched', mismatch_id=('two', 'one')[i],
                         target=[[1, 0, 0], [0, 1, 0]][i])
            if task == 'disease_generation':
                q.update(prompt_modules=['hidden'])
        truth['queries'].append(q)

    tokens = bindings(p, truth)
    bundle = dict(protocol=p, truth=truth)
    if task in GENERATION:
        a = dict(task=task, chemistry_version=p['chemistry_version'], results=[], registry={
            'x': dict(parent_id='old', scaffold_id='ring', fingerprint=[1, 2]),
            'y': dict(parent_id='fresh', scaffold_id='ring', fingerprint=[1, 3]),
            'z': dict(parent_id='other', scaffold_id='bridge', fingerprint=[4]), '!': None,
        }, **tokens)
        if task in PROXY:
            a.update(evaluator_sha256=p['evaluator_sha256'])
        if task != 'conditional_generation':
            a['measurement_source'] = 'synthetic-measurements'
        for q in truth['queries']:
            for parent in ('old', 'fresh', 'other'):
                item = dict(query_id=q['query_id'], parent_id=parent)
                if task in PROXY:
                    target = q['target']
                    item.update(in_domain=True, response=target if parent != 'other' else target[::-1])
                    if task == 'conditional_generation' and parent == 'other':
                        item['response'] = [target[1], target[0], 0]
                if task == 'disease_generation':
                    item.update(stress_risk=0.1 if parent == 'old' else 0.5, viability_risk=0.2,
                                measured=parent == 'fresh')
                if task == 'population_search':
                    item.update(measured=[1, 0, 0] if parent != 'other' else [0, 1, 0])
                a['results'].append(item)
        bundle['assessments'] = a
    for role in ('predictions', 'reference'):
        ref = role == 'reference'
        run = dict(task=task, method='toy-' + role, run_id='demo-' + role, rows=[],
                   model_sha256=digest('same-generator' if task == 'disease_generation' else role),
                   **tokens)
        if task == 'population_search':
            run.update(start_pool_sha256=digest('same-start'), predictor_sha256=digest('same-predictor'))
        for q in truth['queries']:
            row = dict(query_id=q['query_id'], seed=17, status='ok')
            if task == 'perturbation_prediction':
                row.update(response=[1, 1, 2] if ref else q['observed'][:])
            elif task in RANKING:
                row.update(scores=dict(zip('abcd', [1, 2, 3, 4] if ref else [4, 3, 2, 1])))
            else:
                row.update(attempts=_attempts('zx' if ref else 'xy', task == 'population_search'))
                if task == 'conditional_generation':
                    row.update(mismatch_id=q['mismatch_id'], permuted_attempts=_attempts('zx', False))
            run['rows'].append(row)
        bundle[role] = run
    return bundle
