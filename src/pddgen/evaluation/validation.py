"""Validate the offline replay boundary; no training code or network access."""
import hashlib
import json
import math
import re


TASKS = {
    'perturbation_prediction': '细胞扰动响应预测',
    'phenotype_retrieval': '表型引导的分子检索',
    'conditional_generation': '表型条件分子生成',
    'disease_screening': '疾病逆转虚拟筛选',
    'disease_generation': '疾病逆转分子生成',
    'population_search': '多种群表型分子搜索',
}
GENERATION = {'conditional_generation', 'disease_generation', 'population_search'}
PROXY = {'conditional_generation', 'disease_generation'}
RANKING = {'phenotype_retrieval', 'disease_screening'}
SPLITS = {
    'random': (), 'unseen_parent': ('parent_id',), 'unseen_scaffold': ('scaffold_id',),
    'unseen_cell': ('cell_id',), 'unseen_scaffold_and_cell': ('scaffold_id', 'cell_id'),
    'unseen_donor': ('donor_id',), 'external': ('source_id',),
    'external_deduplicated': ('source_id', 'parent_id', 'plate_id'),
}
BINDINGS = 'protocol_sha256 split_ids_sha256 training_corpus_sha256 panel_sha256'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, required='', optional=''):
    check(isinstance(obj, dict), 'expected a JSON object')
    missing = set(required.split()) - obj.keys()
    extra = obj.keys() - set((required + ' ' + optional).split())
    check(not missing, f'missing fields: {sorted(missing)}')
    check(not extra, f'unexpected fields: {sorted(extra)}')


def text(value, name='identifier'):
    check(isinstance(value, str) and value.strip() == value and value and value.isprintable(),
          f'{name} must be a nonempty single-line string without outer whitespace')
    return value


def integer(value, low=0):
    check(type(value) is int and value >= low, f'expected integer >= {low}')
    return value


def number(value):
    check(type(value) in (int, float) and math.isfinite(value), 'expected finite number')
    return value


def probability(value):
    check(0 <= number(value) <= 1, 'expected a probability in [0,1]')
    return value


def boolean(value):
    check(type(value) is bool, 'expected boolean')
    return value


def sequence(value, allow_empty=False):
    check(isinstance(value, list) and (value or allow_empty), 'expected nonempty list')
    return value


def identifiers(value, allow_empty=False):
    names = [text(x) for x in sequence(value, allow_empty)]
    check(len(names) == len(set(names)), 'duplicate identifier')
    return names


def vector(value, n):
    check(isinstance(value, list) and len(value) == n, f'expected vector of length {n}')
    for v in value:
        number(v)
    return value


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def sha(value):
    check(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid sha256')
    return value


def bindings(protocol, truth):
    """Only opaque provenance tokens need to cross the prediction boundary."""
    split = {k: truth[k] for k in ('split_id', 'queries', 'training')}
    split['validation'] = truth.get('validation', [])
    return {'protocol_sha256': digest(protocol), 'split_ids_sha256': digest(split),
            'training_corpus_sha256': digest(truth['training']),
            'panel_sha256': digest(truth['panel'])}


def validate_protocol(p, n):
    common = 'task status protocol_version split_id split_kind group_by seeds minimum_coverage'
    task = p.get('task') if isinstance(p, dict) else None
    check(isinstance(task, str) and task in TASKS, 'unknown task')
    additional = {
        'perturbation_prediction': 'representation',
        'phenotype_retrieval': 'score_direction retrieval_mode',
        'disease_screening': 'score_direction sensitivity_threshold',
        'conditional_generation': '',
        'disease_generation': 'assay_top_k module_threshold max_stress max_viability_risk',
        'population_search': 'assay_top_k scales weights tolerances epsilon',
    }[task]
    if task != 'perturbation_prediction':
        common += ' unique_top_k'
    if task in GENERATION:
        common += ' attempts_per_query scoring_calls_per_query chemistry'
    if task in PROXY:
        common += ' evaluator_sha256 calibrated'
    fields(p, common + ' ' + additional, 'freeze chemistry_version chemnet_sha256')
    check(p['status'] in ('demo', 'development', 'frozen'), 'unrecognized protocol status')
    check(p['split_kind'] in SPLITS, 'unknown split_kind')
    check(p['group_by'] in ('parent_id', 'scaffold_id', 'donor_id', 'group_id', 'cell_id'),
          'invalid independent grouping')
    for key in ('protocol_version', 'split_id'):
        text(p[key], key)
    seeds = [integer(s) for s in sequence(p['seeds'])]
    check(len(seeds) == len(set(seeds)), 'duplicate seeds')
    check(probability(p['minimum_coverage']) > 0, 'minimum_coverage must be positive')
    if task != 'perturbation_prediction':
        integer(p['unique_top_k'], 1)
    if task in RANKING:
        check(p['score_direction'] in ('higher', 'lower'), 'unknown score direction')
    if task == 'perturbation_prediction':
        check(p['representation'] in ('paired_expression', 'delta', 'embedding'),
              'unknown representation')
    if task == 'phenotype_retrieval':
        check(p['retrieval_mode'] in ('discovery', 'original_diagnostic'), 'bad retrieval mode')
    if task.startswith('disease_'):
        check(p['group_by'] == 'donor_id', 'group disease queries by donor_id')
    if task == 'disease_screening':
        number(p['sensitivity_threshold'])
    if task in GENERATION:
        check(integer(p['attempts_per_query'], 1) >= p['unique_top_k'], 'K exceeds N')
        integer(p['scoring_calls_per_query'])
        check(p['chemistry'] in ('registry', 'rdkit'), 'unsupported chemistry policy')
        text(p.get('chemistry_version'), 'chemistry_version')
        if 'chemnet_sha256' in p:
            sha(p['chemnet_sha256'])
        if task != 'conditional_generation':
            check(integer(p['assay_top_k'], 1) <= p['unique_top_k'], 'assay_top_k exceeds K')
    else:
        check(not {'chemnet_sha256', 'chemistry_version'}.intersection(p), 'unexpected chemistry')
    if task in PROXY:
        sha(p['evaluator_sha256'])
        boolean(p['calibrated'])
    if task == 'disease_generation':
        check(-1 <= number(p['module_threshold']) <= 1, 'bad module threshold')
        probability(p['max_stress'])
        probability(p['max_viability_risk'])
    if task == 'population_search':
        check(p['scoring_calls_per_query'] >= p['unique_top_k'], 'not enough scoring calls for K')
        check(number(p['epsilon']) >= 0, 'negative epsilon')
        check(min(vector(p['scales'], n)) > 0, 'scales must be positive')
        check(min(vector(p['weights'], n)) >= 0 and any(p['weights']), 'bad weights')
        check(len(sequence(p['tolerances'])) == n and
              all(t is None or number(t) >= 0 for t in p['tolerances']), 'bad tolerances')


def validate_inputs(p, truth):
    fields(truth, 'task split_id source panel training queries', 'validation fcd_reference')
    n = len(identifiers(truth['panel']))
    validate_protocol(p, n)
    check(truth['task'] == p['task'] and truth['split_id'] == p['split_id'], 'truth mismatch')
    text(truth['source'])
    check(('fcd_reference' in truth) == ('chemnet_sha256' in p), 'FCD configuration mismatch')
    training = sequence(truth['training'])
    valid = sequence(truth.get('validation', []), True)
    queries = sequence(truth['queries'])
    axes = set(SPLITS[p['split_kind']])
    if p['task'].startswith('disease_'):
        axes.add('donor_id')
    # A repeated intervention or split entity must never move across partitions.
    seen = {}
    contexts = {}
    parent_scaffolds = {}
    for partition, rows in [('train', training), ('validation', valid), ('test', queries)]:
        for row in rows:
            check(isinstance(row, dict), 'expected split record')
            if 'context_id' in row and 'cell_id' in row:
                context = text(row['context_id'])
                cell = text(row['cell_id'])
                check(contexts.setdefault(context, cell) == cell, 'mixed cells in one context')
            for axis in sorted(axes | ({'replicate_group'} if 'replicate_group' in row else set())):
                value = row.get(axis)
                if axis == 'scaffold_id' and value is None:
                    # Acyclics must be explicitly clustered, never one empty-scaffold bin.
                    value = ('acyclic', text(row.get('acyclic_cluster'), 'acyclic_cluster'))
                else:
                    text(value, axis)
                previous = seen.setdefault((axis, value), partition)
                check(previous == partition, f'{axis} leakage: {previous} vs {partition}')
            if 'parent_id' in row and 'scaffold_id' in row:
                parent = text(row['parent_id'])
                scaf = row['scaffold_id']
                if scaf is not None:
                    text(scaf)
                check(parent_scaffolds.setdefault(parent, scaf) == scaf, 'inconsistent scaffold')
    if p['task'] in GENERATION:
        for row in training:
            text(row.get('parent_id'))
            check('scaffold_id' in row, 'missing training scaffold')
    lookup = {}
    for q in queries:
        qid = text(q.get('query_id'), 'query_id')
        check(qid not in lookup, 'duplicate truth query')
        text(q.get('context_id'), 'context_id')
        if p['group_by'] == 'scaffold_id' and q.get('scaffold_id') is None:
            text(q.get('acyclic_cluster'), 'acyclic_cluster')
        else:
            text(q.get(p['group_by']), p['group_by'])
        if p['task'].startswith('disease_'):
            text(q.get('cohort_id'), 'cohort_id')
        lookup[qid] = q
    tokens = bindings(p, truth)
    if p['status'] == 'frozen':
        check(truth['source'] != 'synthetic', 'synthetic fixture cannot be a frozen benchmark')
        f = p.get('freeze')
        fields(f, 'eligible_contexts split_ids_sha256 training_corpus_sha256 panel_sha256 '
                  'primary_metric_version profile_quality_rule exclusion_rules_sha256 approved_by',
               'calibration_sha256')
        for key in ('split_ids_sha256', 'training_corpus_sha256', 'panel_sha256'):
            check(tokens[key] == f[key], f'frozen {key} mismatch')
        check({q['context_id'] for q in queries} <= set(identifiers(f['eligible_contexts'])),
              'context outside freeze')
        for key in ('primary_metric_version', 'profile_quality_rule', 'approved_by'):
            text(f[key], key)
        sha(f['exclusion_rules_sha256'])
        if p.get('calibrated'):
            sha(f.get('calibration_sha256'))
    else:
        check('freeze' not in p, 'freeze is only for frozen protocols')
    return lookup, tokens


def validate_link(obj, tokens, p):
    check(obj['task'] == p['task'], 'task mismatch')
    for key, expected in tokens.items():
        check(obj[key] == expected, f'{key} mismatch')


def validate_run(run, tokens, queries, p):
    fields(run, 'task run_id method model_sha256 rows ' + BINDINGS,
           'reranker_sha256 code_sha256 visible_fields pretraining environment start_pool_sha256 predictor_sha256')
    validate_link(run, tokens, p)
    for key in ('run_id', 'method'):
        text(run[key], key)
    for key in ('model_sha256', 'reranker_sha256', 'code_sha256', 'start_pool_sha256', 'predictor_sha256'):
        if key == 'model_sha256' or key in run:
            sha(run[key])
            if p.get('calibrated') and key in ('model_sha256', 'reranker_sha256'):
                check(run[key] != p['evaluator_sha256'], 'cannot use a model as its own evaluator')
    if p['task'] == 'population_search':
        sha(run.get('start_pool_sha256'))
        sha(run.get('predictor_sha256'))
    if 'visible_fields' in run:
        names = set(identifiers(run['visible_fields']))
        forbidden = {'query_id', 'parent_id', 'scaffold_id', 'split_id', 'moa', 'measured',
                     'private_truth', 'drug_name', 'selectivity', 'reference_fingerprint'}
        check(not names.intersection(forbidden), 'private fields declared as model inputs')
    if p['status'] == 'frozen':
        sha(run.get('code_sha256'))
        identifiers(run.get('visible_fields'))
        text(run.get('environment'))
        text(run.get('pretraining'))
    rows = {}
    for row in sequence(run['rows'], True):
        check(isinstance(row, dict), 'prediction row must be an object')
        key = text(row.get('query_id')), integer(row.get('seed'))
        check(key[0] in queries and key[1] in p['seeds'], 'unknown query or seed')
        check(key not in rows, 'duplicate query and seed')
        check(row.get('status') in ('ok', 'failed', 'timeout', 'abstain'), 'unknown row status')
        if row['status'] != 'ok':
            fields(row, 'query_id seed status', 'failure_code elapsed_ms')
            if 'failure_code' in row:
                text(row['failure_code'])
        if 'elapsed_ms' in row:
            check(number(row['elapsed_ms']) >= 0, 'negative runtime')
        rows[key] = row
    return rows
