"""Verify artifacts and use the independent offline evaluator. No training, no inference."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pddgen.data.artifacts import save
from pddgen.evaluation import evaluate, export, digest
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check


def replay(views, runs, out):
    from contextlib import nullcontext
    from rdkit import rdBase
    manifest = load(views / 'manifest.json')
    locks = load(runs / 'locked.json')
    check(locks['manifest_sha256'] == digest(manifest), 'unexpected benchmark manifest')
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for task, record in manifest['tasks'].items():
        src, sub = views / task, runs / task
        p = load(src / 'protocol.json')
        check(p['status'] == 'development' and digest(p) == record['protocol_sha256'], 'wrong protocol')
        truth = load(src / 'private/truth.json')
        a = load(src / 'private/assessments.json') if record['assessments_sha256'] else None
        check(digest(truth) == record['truth_sha256'] and (a is None or digest(a)==record['assessments_sha256']),
              'altered scoring inputs')
        entries = locks['predictions'][task]
        check('full' in entries and len(entries) >= 2, 'incomplete predictions')
        bundles = {k: load(sub / (k+'.json')) for k in entries}
        check({k: digest(v) for k, v in bundles.items()} == entries, 'predictions changed after locking')
        for method, control in bundles.items():
            if method == 'full':
                continue
            with rdBase.BlockLogs() if a else nullcontext():
                report, records = evaluate(p, truth, bundles['full'], a, control)
            export(out / task / method, report, records)
            result = {k: item['strata'][0]['metrics'][report['primary_metric']]
                      for k, item in report['results'].items()}
            results[task+'/'+method] = dict(input_sha256=report['input_sha256'], primary=report['primary_metric'],
                                            estimates=result)
            print(task, method, report['primary_metric'], {k: v['estimate'] for k,v in result.items()})
    save(out / 'primary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('views', 'runs', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    replay(**vars(parser.parse_args()))
