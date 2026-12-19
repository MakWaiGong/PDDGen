"""Local experiment driver. No network, no implicit dataset or evaluator access."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pddgen.evaluation.cli import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='action', required=True)
    setup = cmd.add_parser('prepare-sciplex')
    setup.add_argument('--matrix', type=Path, required=True)
    setup.add_argument('--design', type=Path, required=True)
    train = cmd.add_parser('fit')
    train.add_argument('--fit-dir', type=Path, required=True)
    train.add_argument('--no-action', action='store_true')
    train.add_argument('--device', default='cpu')
    views = cmd.add_parser('views')
    views.add_argument('--cohort', type=Path, required=True)
    predict = cmd.add_parser('predict')
    predict.add_argument('--public', required=True, type=Path)
    predict.add_argument('--checkpoint', required=True, type=Path)
    predict.add_argument('--method', choices=['full', 'no_action', 'prior', 'random'], default='full')
    predict.add_argument('--device', default='cpu')
    predict.add_argument('--out', required=True, type=Path)
    submit_all = cmd.add_parser('submit-sciplex')
    for name in ('views', 'fit-dir', 'weights', 'out'):
        submit_all.add_argument('--'+name, required=True, type=Path)
    submit_all.add_argument('--device', default='cpu')
    for tool in (setup, train, views):
        tool.add_argument('--config', required=True, type=Path)
        tool.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare-sciplex':
        from pddgen.data.sciplex import prepare
        prepare(load(args.config), args.matrix, args.design, args.out)
    elif args.action == 'fit':
        from pddgen.training.fit import fit
        fit(args.fit_dir, load(args.config), args.out, args.device, args.no_action)
    elif args.action == 'views':
        from pddgen.data.views import make_views
        make_views(args.cohort, load(args.config), args.out)
    elif args.action == 'predict':
        from pddgen.training.predict import submit
        submit(args.public, args.checkpoint, args.method, args.device, args.out)
    elif args.action == 'submit-sciplex':
        from pddgen.training.submit import submit_all as submit_cohort
        submit_cohort(args.views, args.fit_dir, args.weights, args.out, args.device)


if __name__ == '__main__':
    main()
