"""Run exactly one stage of the paired development study. No implicit execution."""
import argparse
from pathlib import Path

from data_pipeline.sciplex import DevelopmentViews
from pddgen.contracts.ranking import ARMS, ROOT, TASKS, fitted, prediction_id
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.lab.assets import verify_files


def predict(out, expected, device):
    from methods.pddgen.prediction import public_predictions
    from pddgen.training.fit import runtime
    from pddgen.training.response_function import reload_arm

    plan, entries = fitted(out, expected)
    views = DevelopmentViews(ROOT)
    check(views.manifest['config_sha256'] == digest(plan['old_config']), 'wrong manifest configuration')
    dest = out / 'predictions'
    dest.mkdir(exist_ok=False)
    code = prediction_id()
    env = runtime(device, plan['ranking']['training_seed'])
    models = {arm: reload_arm(out / arm, plan, {'results': {f"M5_{e['seed']}": e}},
                              'M5', e['seed'], device) for arm, e in entries.items()}
    files = {}
    for task in TASKS:
        public = views.public(task)
        for arm in ARMS:
            bundle = public_predictions(models[arm], plan, entries[arm], task, public, device, code)
            path = f'{task}/{arm}.json'
            save(dest / path, bundle)
            files[path] = file_hash(dest / path)
    check(code == prediction_id() and file_hash(out / 'locked.json') == expected, 'changed during prediction')
    save(dest / 'locked.json', dict(fit=expected, code=code, manifest=digest(views.manifest), env=env, files=files))
    print('prediction lock', file_hash(dest / 'locked.json'), flush=True)


def publish_manifest(out, expected, score_receipt):
    """Join the chain of receipts, never discover run membership by globbing."""
    prediction_lock = out / 'predictions/locked.json'
    summary = out / 'scores/summary.json'
    check(file_hash(prediction_lock) == expected and file_hash(summary) == score_receipt,
          'receipt changed after scoring')
    predictions, scores = load(prediction_lock), load(summary)
    check(scores['predictions'] == expected and predictions['code'] == prediction_id(), 'unbound scores')
    plan, entries = fitted(out, predictions['fit'])
    files = {'plan.json': file_hash(out / 'plan.json'), 'locked.json': predictions['fit'],
             'predictions/locked.json': expected, 'scores/summary.json': score_receipt}
    files.update({'predictions/' + name: value for name, value in predictions['files'].items()})
    for arm, entry in entries.items():
        base = f"{arm}/M5_{entry['seed']}"
        files[base + '.pt'] = entry['model']
        files[base + '.npz'] = entry['prediction']
    comparisons = {f'{task}/rank-minus-{ref}': f'scores/{task}/{ref}/'
                   for task in TASKS for ref in ('control', 'ridge')}
    check(scores['results'].keys() == comparisons.keys(), 'incomplete comparisons')
    for key, folder in comparisons.items():
        receipt = folder + 'sha256.json'
        files[receipt] = scores['results'][key]['files']
        contents = load(out / receipt)
        check(set(contents) == {'summary.json', 'metrics.csv', 'queries.jsonl'}, 'incomplete evaluation')
        files.update({folder + name: value for name, value in contents.items()})
    verify_files(out.resolve(), files)
    manifest = dict(run_id=out.resolve().name, experiment='r4', method='pddgen', status='development',
                    tasks=TASKS, parent_runs=['response_sciplex_r1', 'sciplex_v2'],
                    view_manifest=predictions['manifest'], training_code=plan['code'],
                    prediction_code=predictions['code'], files=files)
    save(out / 'manifest.json', manifest)
    return file_hash(out / 'manifest.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'predict', 'score'))
    parser.add_argument('--out', type=Path, required=True, help='new directory for fit; reuse for later stages')
    parser.add_argument('--expected', help='previous stage lock SHA-256; required for predict and score')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    if (args.action == 'fit') != (args.expected is None):
        parser.error('--expected must be supplied only for predict and score')
    if args.action == 'fit':
        from pddgen.training.ranking_experiment import fit
        fit(args.out, args.device)
    elif args.action == 'predict':
        predict(args.out, args.expected, args.device)
    else:
        from evaluation.ranking import score
        receipt = score(args.out, args.expected)
        print('run manifest', publish_manifest(args.out, args.expected, receipt), flush=True)


if __name__ == '__main__':
    main()
