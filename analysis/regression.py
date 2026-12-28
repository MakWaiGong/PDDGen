"""Compare the native evaluator exports without writing private records anywhere."""
from pddgen.evaluation.cli import load
from pddgen.evaluation.reporting import csv_summary, encode
from pddgen.evaluation.validation import check
from pddgen.lab.paths import inside, verified


def compare_exports(report, rows, directory, receipt_sha256):
    expected = load(verified(inside(directory, 'sha256.json'), receipt_sha256))
    payloads = {'summary.json': encode(report), 'metrics.csv': csv_summary(report),
                'queries.jsonl': ''.join(encode(row, None) for row in rows)}
    check(payloads.keys() == expected.keys(), 'unexpected archived export set')
    for name, content in payloads.items():
        path = verified(inside(directory, name), expected[name])
        check(content.encode('utf-8') == path.read_bytes(), f'replay diverged: {name}')
    keys = {(r['run_id'], r['query_id'], r['seed']) for r in rows}
    check(len(keys) == len(rows), 'duplicate query record')
    primary = report['primary_metric']
    metrics = {k: obj['strata'][0]['metrics'][primary] for k, obj in report['results'].items()}
    result = metrics['model_minus_reference']
    return dict(status=report['protocol']['status'], task=report['protocol']['task'],
                primary=primary, queries=result['total_queries'], groups=result['total_groups'],
                rows=len(rows), estimates={k: v['estimate'] for k, v in metrics.items()},
                paired_interval=result['interval'], byte_identical=sorted(payloads))
