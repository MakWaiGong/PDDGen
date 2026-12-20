"""Offline sci-Plex comparison: train, seal public predictions, then score separately."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark_r3 import VIEWS, params_for
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation import evaluate, export
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, sha
from pddgen.models.search import distance
from pddgen.training.fit import runtime
from pddgen.training.predict import visible_inputs
from pddgen.training.ranking_experiment import ARMS, fit, fitted, training_id
from pddgen.training.response_function import ROOT, reload_arm


TASKS = ('perturbation_prediction', 'phenotype_retrieval')
INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'


def code_id():
    return digest([training_id(), file_hash(__file__), file_hash(ROOT / 'scripts/benchmark_r3.py'),
                   source_hash('training/predict.py', 'models/search.py', 'data/views.py', 'data/sciplex.py')])


def reference_files():
    index = ROOT / 'reports/run_index.json'
    check(file_hash(index) == INDEX_SHA, 'wrong archived development index')
    pins = load(index)['sha256']

    def pinned(path):
        check(file_hash(path) == pins[path.relative_to(ROOT).as_posix()], 'changed ' + path.name)
        return load(path)

    manifest = pinned(VIEWS / 'manifest.json')
    check(manifest['code_sha256'] == source_hash('data/sciplex.py', 'data/views.py'),
          'changed development view builder')
    return manifest, pinned


@torch.no_grad()
def public_predictions(model, plan, entry, task, public, device, code):
    meta = dict(config=plan['old_config'], params={'genes': model.head.genes},
                training_corpus_sha256=plan['config']['fold_sha256']['train'],
                panel_sha256=plan['config']['fold_sha256']['panel'], environment=plan['env'])
    lookup, visible = visible_inputs(public, meta)
    protocol = public['protocol']
    check(protocol['task'] == task and protocol['status'] == 'development' and
          protocol['seeds'] == [entry['seed']], 'not the paired development protocol')
    queries = list(lookup.values())
    rows = [dict(query_id=q, seed=entry['seed'], status='ok') for q in lookup]
    if task == 'perturbation_prediction':
        x, context = params_for(model, None, queries, device)
        pred = x + model.response(context, model.encode_parents([q['smiles'] for q in queries]))
        for row, response in zip(rows, pred.tolist(), strict=True):
            row['response'] = response
    else:
        check(protocol['retrieval_mode'] == 'discovery' and protocol['score_direction'] == 'higher'
              and protocol['unique_top_k'] == 5, 'unexpected retrieval rule')
        context, targets = params_for(model, None, queries, device)
        for i, (query, row) in enumerate(zip(queries, rows, strict=True)):
            library = query['library']
            pred = model.response(context[i:i+1], model.encode_parents(library))
            scores = -distance(pred, targets[i], protocol)[0]
            row['scores'] = dict(zip(library, scores.tolist(), strict=True))
    arm = entry['variant']
    return dict(task=task, run_id=f'{task}-r4-{arm}', method=f'PDDGen/M5-R4-{arm}',
                visible_fields=visible, model_sha256=entry['model'], code_sha256=code,
                pretraining='none external', rows=rows, **public['bindings'])


def predict(out, expected, device):
    plan, entries = fitted(out, expected)
    manifest, _ = reference_files()
    check(manifest['config_sha256'] == digest(plan['old_config']), 'wrong manifest configuration')
    dest = out / 'predictions'
    dest.mkdir(exist_ok=False)
    code = code_id()
    env = runtime(device, plan['ranking']['training_seed'])
    models = {arm: reload_arm(out / arm, plan, {'results': {f"M5_{e['seed']}": e}},
                              'M5', e['seed'], device) for arm, e in entries.items()}
    files = {}
    for task in TASKS:
        public = load(VIEWS / task / 'public.json')
        record = manifest['tasks'][task]
        check(digest(public) == record['public_sha256'] and len(public['queries']) == record['queries'],
              'changed public view: ' + task)
        for arm in ARMS:
            bundle = public_predictions(models[arm], plan, entries[arm], task, public, device, code)
            path = f'{task}/{arm}.json'
            save(dest / path, bundle)
            files[path] = file_hash(dest / path)
    check(code == code_id() and file_hash(out / 'locked.json') == expected, 'changed during prediction')
    save(dest / 'locked.json', dict(fit=expected, code=code, manifest=digest(manifest), env=env, files=files))
    print('prediction lock', file_hash(dest / 'locked.json'), flush=True)


def score(out, expected):
    # Only this stage opens candidate measurements. No fitting or reranking here.
    src = out / 'predictions'
    check(file_hash(src / 'locked.json') == sha(expected), 'wrong prediction lock')
    lock = load(src / 'locked.json')
    manifest, pinned = reference_files()
    _, entries = fitted(out, lock['fit'])
    required = {f'{task}/{arm}.json' for task in TASKS for arm in ARMS}
    check(lock['code'] == code_id() and digest(manifest) == lock['manifest'] and
          set(lock['files']) == required, 'incomplete or stale prediction set')
    batches = {}
    for task in TASKS:
        for arm in ARMS:
            path = f'{task}/{arm}.json'
            bundle = load(src / path)
            check(digest(bundle) == lock['files'][path] and bundle['model_sha256'] == entries[arm]['model']
                  and bundle['run_id'] == f'{task}-r4-{arm}' and bundle['code_sha256'] == lock['code'],
                  'unbound prediction: ' + path)
            batches[task, arm] = bundle
    dest = out / 'scores'
    dest.mkdir(exist_ok=False)
    summary = {}
    for task in TASKS:
        rec = manifest['tasks'][task]
        protocol = load(VIEWS / task / 'protocol.json')
        truth = load(VIEWS / task / 'private/truth.json')
        check(digest(protocol) == rec['protocol_sha256'] and digest(truth) == rec['truth_sha256'] and
              protocol['status'] == 'development', 'wrong evaluation inputs')
        ridge = pinned(ROOT / 'runs/sciplex_v2/predictions' / task / 'ridge.json')
        for name, reference in [('control', batches[task, 'control']), ('ridge', ridge)]:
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
    print('score receipt', file_hash(dest / 'summary.json'), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'predict', 'score'))
    p.add_argument('--out', type=Path, required=True, help='new experiment directory for fit; reuse for later stages')
    p.add_argument('--expected', help='previous stage lock SHA-256; required for predict and score')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = p.parse_args()
    if (args.action == 'fit') != (args.expected is None):
        p.error('--expected must be supplied only for predict and score')
    if args.action == 'fit':
        fit(args.out, args.device)
    elif args.action == 'predict':
        predict(args.out, args.expected, args.device)
    else:
        score(args.out, args.expected)


if __name__ == '__main__':
    main()
