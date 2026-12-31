"""Trusted offline runner for a single registered chemical dataset/fold/seed."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from data_pipeline.scperturbench import open_fold, queries
from pddgen.contracts.chemical_response import (
    METRIC_SHA256, METRIC_VERSION, PRODUCT, SPLIT_SOURCE, SPLIT_VERSION, split_column,
)
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation.chemical_response import plan, score, summarize
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, fields, integer, sequence, sha, text
from pddgen.lab import Lab
from pddgen.lab.paths import inside, verified


TASK = 'perturbation_prediction'
PROTOCOL = 'chemical_generalization_v1'
BASE = 'benchmarks/tasks/' + TASK + '/protocols/' + PROTOCOL + '/'
REQUIRED = ('method run_id budget_id code_sha256 model_sha256 config_sha256 metric_sha256 '
            'split_sha256 product_sha256 dataset fold seed predictions')


def locked(path, expected, budget_id):
    """The custodian supplies an independent byte lock, not a hash inside the submission."""
    path = Path(path)
    submission = load(verified(path, expected))
    verified(path, expected)
    fields(submission, REQUIRED)
    for key in ('method', 'run_id', 'budget_id'):
        text(submission[key])
    for key in ('model_sha256', 'config_sha256', 'code_sha256', 'product_sha256', 'split_sha256'):
        sha(submission[key])
    check(submission['budget_id'] == text(budget_id), 'budget mismatch')
    check(submission['metric_sha256'] == METRIC_SHA256, 'metric mismatch')
    split_column(submission['dataset'], submission['fold'])
    integer(submission['seed'])
    sequence(submission['predictions'], allow_empty=True)
    return submission


def prepare(root, predictions, expected_sha256, budget_id):
    """Custodian-side admission using only the locked submission, protocol and public index."""
    run = locked(predictions, expected_sha256, budget_id)
    root = Path(root).resolve()
    lab = Lab(root)
    policy = load(inside(root, BASE + 'metrics/' + METRIC_VERSION + '.json'))
    protocol = load(inside(root, BASE + 'protocol.json'))
    check(protocol['metric_sha256'] == digest(policy) == METRIC_SHA256 and
          protocol['metric_version'] == METRIC_VERSION and protocol['split_source'] == SPLIT_SOURCE and
          protocol['split_version'] == SPLIT_VERSION and protocol['data_product'] == PRODUCT and
          protocol['task'] == TASK and protocol['protocol'] == PROTOCOL and
          protocol['status'] == 'development', 'protocol mismatch')
    product_hash = lab.data.describe(PRODUCT)['sha256']
    check(run['product_sha256'] == product_hash, 'product mismatch')
    product = lab.data.resolve(PRODUCT)
    receipt = load(verified(inside(product, 'receipt.json'), product_hash))
    dataset, fold = run['dataset'], run['fold']
    public_file = f'public/{dataset}_{fold}.json'
    public = load(verified(inside(product, public_file), receipt['files'][public_file]))
    check(run['split_sha256'] == public['split_sha256'] and public['dataset'] == dataset and
          public['split_seed'] == fold, 'split mismatch')
    requests = list(queries(public, run['seed']))
    pairs = plan(requests, run['predictions'])
    return run, protocol, product, public, pairs


def evaluate(root, predictions, expected_sha256, budget_id, out, scratch=None):
    out = Path(out).resolve()
    check(not out.exists(), 'use a new output directory')
    root = Path(root).resolve()
    run, protocol, product, public, pairs = prepare(root, predictions, expected_sha256, budget_id)
    # Only after validating the lock, split and complete set of response identities may
    # the trusted process open the private row map. No user code is imported or executed.
    units = []
    with open_fold(root, product, run['product_sha256'], run['dataset'], run['fold'], scratch) as (
        meta, _, control, read
    ):
        check(meta == public, 'public metadata changed')
        for q, pred in pairs:
            truth = dict(request_sha256=pred['request_sha256'], observed=read('observed', q['condition_id']))
            units.append(score(q, control, truth, pred, budget_id=budget_id))
    summary = summarize(units, len(run['predictions']))
    runner = Path(__file__).resolve()
    import data_pipeline.scperturbench as importer
    receipt = dict(task=TASK, protocol_id=PROTOCOL, status='development', blind_claim=False,
                   official=False, metric_source='project', metric_version=METRIC_VERSION,
                   split_source=SPLIT_SOURCE, split_version=SPLIT_VERSION, data_product=PRODUCT,
                   data_sha256=public['data_sha256'], protocol_sha256=digest(protocol),
                   control_sha256=public['control_sha256'], panel_sha256=digest(public['genes']),
                   truth_sha256=digest([u['truth_sha256'] for u in units]),
                   expected_queries_sha256=digest([u['request_sha256'] for u in units]),
                   predictions_sha256=expected_sha256, scale=public['scale'],
                   program_sha256=source_hash('contracts/chemical_response.py', 'evaluation/chemical_response.py',
                                              'evaluation/metrics.py', 'evaluation/validation.py', 'evaluation/cli.py'),
                   runner_sha256=file_hash(runner), importer_sha256=file_hash(importer.__file__),
                   software=dict(python=platform.python_version(), **{k: version(k) for k in
                                 ('numpy', 'scipy', 'anndata', 'h5py', 'pandas')}),
                   **{k: v for k, v in run.items() if k != 'predictions'})
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    save(out / 'units.json', units)
    save(out / 'summary.json', summary)
    receipt['files'] = {name: file_hash(out / name) for name in ('summary.json', 'units.json')}
    save(out / 'receipt.json', receipt)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--expected-sha256', required=True, help='custodian lock on prediction file bytes')
    parser.add_argument('--budget-id', required=True, help='independently approved budget label')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.predictions, args.expected_sha256, args.budget_id, args.out, args.scratch)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
