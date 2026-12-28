"""Verify every R4 submission before reading any private outcome."""
from data_pipeline.sciplex import DevelopmentViews
from pddgen.contracts.ranking import ARMS, ROOT, TASKS, fitted, prediction_id
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import evaluate, export
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, sha
from .sciplex import scoring_inputs


def sealed_predictions(out, expected, views):
    src = out / 'predictions'
    check(file_hash(src / 'locked.json') == sha(expected), 'wrong prediction lock')
    lock = load(src / 'locked.json')
    _, entries = fitted(out, lock['fit'])
    required = {f'{task}/{arm}.json' for task in TASKS for arm in ARMS}
    check(lock['code'] == prediction_id() and digest(views.manifest) == lock['manifest'] and
          set(lock['files']) == required, 'incomplete or stale prediction set')
    batches = {}
    for task in TASKS:
        for arm in ARMS:
            path = f'{task}/{arm}.json'
            bundle = load(src / path)
            check(digest(bundle) == lock['files'][path] and bundle['model_sha256'] == entries[arm]['model']
                  and bundle['run_id'] == f'{task}-r4-{arm}' and bundle['code_sha256'] == lock['code']
                  and bundle['task'] == task, 'unbound prediction: ' + path)
            batches[task, arm] = bundle
    return batches


def score(out, expected):
    views = DevelopmentViews(ROOT)
    batches = sealed_predictions(out, expected, views)
    dest = out / 'scores'
    dest.mkdir(exist_ok=False)
    summary = {}
    for task in TASKS:
        rec = views.manifest['tasks'][task]
        protocol, truth = scoring_inputs(views, task)
        for name, reference in [('control', batches[task, 'control']), ('ridge', views.ridge(task))]:
            report, rows = evaluate(protocol, truth, batches[task, 'rank'], reference=reference)
            primary = report['primary_metric']
            metrics = {key: result['strata'][0]['metrics'][primary]
                       for key, result in report['results'].items()}
            check(all(x['total_queries'] == rec['queries'] and x['total_groups'] == rec['groups']
                      for x in metrics.values()), 'changed evaluation denominator')
            target = dest / task / name
            export(target, report, rows)
            summary[f'{task}/rank-minus-{name}'] = dict(primary=primary, metrics=metrics,
                                                        files=file_hash(target / 'sha256.json'))
    save(dest / 'summary.json', dict(predictions=expected, results=summary))
    receipt = file_hash(dest / 'summary.json')
    print('score receipt', receipt, flush=True)
    return receipt
