"""Model-independent replay of PDDGen benchmark artifacts (JSON, offline)."""
import argparse
import json
import math
from pathlib import Path

from .engine import evaluate
from .examples import example
from .reporting import encode, export, write_files
from .validation import TASKS, check, validate_inputs


def _object(pairs):
    obj = {}
    for k, value in pairs:
        check(k not in obj, f'duplicate JSON key: {k}')
        obj[k] = value
    return obj


def _finite(value):
    number = float(value)
    check(math.isfinite(number), 'non-finite JSON value')
    return number


def load(path):
    with path.open(encoding='utf-8-sig') as handle:
        return json.load(handle, object_pairs_hook=_object, parse_float=_finite, parse_constant=_finite)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=sorted(TASKS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo', action='store_true', help='score synthetic inputs, never real results')
    mode.add_argument('--write-example', type=Path, metavar='DIR', help='write editable example inputs')
    mode.add_argument('--bindings', action='store_true', help='print opaque binding tokens only')
    artifacts = ['protocol', 'truth', 'predictions', 'assessments', 'reference']
    for role in artifacts:
        parser.add_argument('--' + role, type=Path, metavar='JSON')
    parser.add_argument('--expected-input-sha256', help='trusted composite digest; required for frozen runs')
    parser.add_argument('--out', type=Path, help='new private results directory (otherwise stdout summary)')
    args = parser.parse_args(argv)
    try:
        files = {name: getattr(args, name) for name in artifacts if getattr(args, name) is not None}
        if args.demo or args.write_example:
            check(not files and not args.expected_input_sha256, 'examples cannot be mixed with input files')
            bundle = example(args.task)
            if args.write_example:
                check(args.out is None, 'use --write-example DIR without --out')
                write_files(args.write_example, {k + '.json': encode(v) for k, v in bundle.items()})
                print('Synthetic input templates:', args.write_example)
                return 0
        else:
            required = {'protocol', 'truth'} if args.bindings else {'protocol', 'truth', 'predictions'}
            check(required <= files.keys(), f'missing inputs: {sorted(required - files.keys())}')
            if args.bindings:
                check(files.keys() == required and not args.out and not args.expected_input_sha256,
                      '--bindings takes only --task, --protocol and --truth')
            bundle = {k: load(v) for k, v in files.items()}
            check(all(isinstance(obj, dict) for obj in bundle.values()), 'expected JSON objects')
            check(bundle['protocol'].get('task') == args.task, 'command task differs from protocol')
            if args.bindings:
                _, tokens = validate_inputs(bundle['protocol'], bundle['truth'])
                print(encode(tokens), end='')
                return 0
        report, records = evaluate(**bundle, expected_input_sha256=args.expected_input_sha256)
        if args.out:
            export(args.out, report, records)
            print(f"{report['protocol']['status']} | {args.task} | {report['primary_metric']} | {args.out}")
        else:
            print(encode(report), end='')
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))
