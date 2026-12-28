"""Local project inventory and verification. Only download contacts the Hub or installs assets."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.lab import Lab


def execute(lab, args):
    command = args.command
    if command == 'overview':
        return dict(root=str(lab.paths.root()), **{key: len(getattr(lab, key).list()) for key in
                    ('data', 'methods', 'tasks', 'experiments', 'weights', 'runs')})
    if command == 'check':
        from tools.verification.layout import check_layout
        return check_layout(lab)
    if command == 'history':
        return lab.verify_history()
    if command == 'replay-r3':
        from evaluation.replay import replay_r3
        from analysis.regression import compare_exports
        return compare_exports(*replay_r3(lab))
    if command == 'splits':
        from data_pipeline.splits import verify
        directory = lab.data.resolve('sciplex_v1')
        return verify(directory, lab.data.describe('sciplex_v1')['sha256'], include_test=args.include_test)
    if command == 'verify-run':
        return lab.runs.verify(args.name, expected=args.expected)
    if command == 'weights':
        if args.version is not None:
            return lab.weights.describe(args.method, args.version)
        return lab.weights.list(args.method)
    if command in ('status', 'verify', 'download'):
        service = getattr(lab, args.asset)
        keys = (args.product,) if args.asset == 'data' else (args.method, args.version)
        result = getattr(service, command)(*keys)
        return {'path': str(result)} if command == 'download' else result
    if command == 'preview':
        return lab.experiments.preview(args.name)
    section = getattr(lab, command)
    return section.list() if getattr(args, 'name', None) is None else section.describe(args.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('overview', 'check', 'history', 'replay-r3'):
        sub.add_parser(name)
    weights = sub.add_parser('weights')
    weights.add_argument('method', nargs='?')
    weights.add_argument('version', nargs='?')
    for action in ('status', 'verify', 'download'):
        assets = sub.add_parser(action).add_subparsers(dest='asset', required=True)
        assets.add_parser('data').add_argument('product')
        by_version = assets.add_parser('weights')
        by_version.add_argument('method')
        by_version.add_argument('version')
    for name in ('methods', 'data', 'tasks', 'experiments', 'runs'):
        sub.add_parser(name).add_argument('name', nargs='?')
    sub.add_parser('preview').add_argument('name')
    run = sub.add_parser('verify-run')
    run.add_argument('name')
    run.add_argument('--expected', help='trusted SHA-256 for a new run manifest')
    sub.add_parser('splits').add_argument('--include-test', action='store_true',
                                          help='custodian only: also read the private fold')
    args = parser.parse_args(argv)
    try:
        result = execute(Lab(ROOT), args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
