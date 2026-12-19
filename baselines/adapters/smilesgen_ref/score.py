"""Score sealed outputs in a separate process, without importing any neural model."""
from collections import Counter
import json
from pathlib import Path

from rdkit import rdBase

from pddgen.data.artifacts import save, file_hash
from pddgen.evaluation import evaluate, export
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


ROOT = Path(__file__).resolve().parents[3]
TASK = 'conditional_generation'
VIEWS = ROOT / 'data/processed/sciplex_views_v2'
REF = ROOT / 'runs/sciplex_v2/predictions'


def counts(records, key, permuted=False):
    audits = [x['audit'] for x in records if x['run_id'] == key]
    if permuted:
        audits = [x['permuted'] for x in audits if 'permuted' in x]
    total = {k: sum(x[k] for x in audits) for k in ('attempts', 'valid', 'unique', 'selected', 'score_calls')}
    failures = Counter()
    for audit in audits:
        failures.update(audit.get('failures', {}))
    check(total['attempts'] == len(audits)*128, 'incomplete ledger')
    return dict(queries=len(audits), **total, failures=dict(failures))


def check_selection(out, plan, fit):
    check(fit['plan_sha256'] == digest(plan) and file_hash(out / 'epochs.jsonl') == fit['log_sha256']
          and fit['model_sha256'] == file_hash(out / 'best.npz'), 'training artifacts drifted')
    history = [json.loads(row) for row in (out / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    for phase in ('warm', 'joint'):
        check([r['epoch'] for r in history if r['phase'] == phase] ==
              list(range(1, plan['training'][phase + '_epochs']+1)), 'bad epochs')
    winner = min((r['validation_token_nll'], r['epoch']) for r in history if r['phase'] == 'joint')
    check(winner == (fit['best_validation_token_nll'], fit['best_epoch']), 'selection mismatch')


def score(out):
    lock, replay = load(out / 'locked.json'), load(out / 'replay.json')
    check(replay['lock_sha256'] == digest(lock) and replay['exact_predictions'], 'unverified output lock')
    check(set(lock['artifacts']) == {'predictions.json', 'tokens.json', 'condition_check.json'} and
          all(file_hash(out / k) == v for k, v in lock['artifacts'].items()), 'changed prediction artifacts')
    fit, plan = load(out / 'fit.json'), load(out / 'plan.json')
    check_selection(out, plan, fit)
    run, reference = load(out / 'predictions.json'), load(REF / TASK / 'full.json')
    check(lock['fit_sha256'] == digest(fit) and fit['model_sha256'] == run['model_sha256'], 'wrong checkpoint')
    manifest, ref_lock = load(VIEWS / 'manifest.json'), load(REF / 'locked.json')
    check(digest(manifest) == lock['manifest_sha256'] == ref_lock['manifest_sha256'] and
          digest(ref_lock) == 'e22f84c4701505aaeaf3183e8ea0aff73f21461278f1444a9854f45bbaeaf903' and
          digest(reference) == ref_lock['predictions'][TASK]['full'], 'unexpected PDDGen v1 reference')
    data = manifest['tasks'][TASK]
    check(data['public_sha256'] == lock['public_sha256'], 'wrong public split')
    inputs = {}
    for k in ('protocol', 'truth', 'assessments'):
        folder = VIEWS / TASK if k == 'protocol' else VIEWS / TASK / 'private'
        inputs[k] = load(folder / (k + '.json'))
        check(digest(inputs[k]) == data[k + '_sha256'], 'changed scoring input: ' + k)
    # Independently link the visible fit corpus to the evaluator's membership records.
    for fold, part in [('train', 'training'), ('validation', 'validation')]:
        rows = load(ROOT / 'data/processed/sciplex_v1/fit' / (fold + '.json'))
        check(digest(rows) == plan['input_sha256'][fold] and
              [digest(r) for r in rows] == [r['record_sha256'] for r in inputs['truth'][part]],
              'fit/evaluator corpus mismatch')
    pub = load(VIEWS / TASK / 'public.json')
    check(digest(pub) == lock['public_sha256'] and len(pub['queries']) == data['queries'] == 28,
          'query count or content mismatch')
    public_by_id = {x['query_id']: x for x in pub['queries']}
    for row in inputs['truth']['queries']:
        q = public_by_id[row['query_id']]
        check(q['target'] == row['target'] and q.get('mismatch_id') == row.get('mismatch_id'),
              'wrong public prompt or matched control')
    with rdBase.BlockLogs():
        report, records = evaluate(**inputs, predictions=run, reference=reference)
    summary = dict(method=run['method'], training=fit, data=plan['counts'], protocol=inputs['protocol'],
                   evaluation_input_sha256=report['input_sha256'], code_sha256=run['code_sha256'],
                   evaluator_sha256=report['framework_sha256'], score_wrapper_sha256=file_hash(__file__),
                   condition_check={k: v for k, v in load(out / 'condition_check.json').items() if k != 'by_query'},
                   replay=replay, model={}, reference={},
                   note='Development structure-only diagnostic. Matched attempt cap, no internal reranking for '
                        'SmilesGEN. Not upstream reproduction, measured activity, or efficacy evidence.')
    for label in ('model', 'reference'):
        item = report['results'][label]
        main = counts(records, item['run_id'])
        control = counts(records, item['run_id'], True)
        check(main['queries'] == 28 and control['queries'] == summary['condition_check']['paired_queries'],
              'query omitted')
        estimates = {k: v['estimate'] for k, v in item['strata'][0]['metrics'].items()}
        check(estimates['conditional_gain'] is None, 'unexpected functional result')
        summary[label] = dict(method=item['method'], main=main, permuted=control, metrics=estimates)
        print(label, main, {k: estimates[k] for k in ('validity', 'uniqueness', 'novelty', 'internal_diversity',
                                                      'valid_unique_yield', 'top_k_fill', 'conditional_gain')})
    export(out / 'evaluation', report, records)
    files = load(out / 'evaluation/sha256.json')
    check(all(file_hash(out / 'evaluation' / name) == value for name, value in files.items()),
          'failed evaluation export checksum')
    summary['evaluation_files'] = files
    save(out / 'summary.json', summary)
