"""Run the published drug-blind task in explicit, non-overwriting stages."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.evaluation.cli import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='stage', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--raw', type=Path, required=True)
    prep.add_argument('--ids', type=Path, required=True)
    fit = commands.add_parser('fit')
    fit.add_argument('--device', default='cpu')
    fit.add_argument('--data', type=Path, required=True)
    score = commands.add_parser('score')
    for key in ('data', 'runs', 'out'):
        score.add_argument('--'+key, type=Path, required=True)
    for stage in (prep, fit):
        stage.add_argument('--config', type=Path, required=True)
        stage.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.stage == 'prepare':
        from pddgen.data.drug_blind import prepare
        prepare(a.raw, a.ids, load(a.config), a.out)
    elif a.stage == 'fit':
        from pddgen.training.drug_blind import fit_all
        fit_all(a.data, load(a.config), a.out, a.device)
    elif a.stage == 'score':
        from pddgen.benchmarks.drug_blind import score as evaluate
        evaluate(a.data,a.runs,a.out)


if __name__ == '__main__':
    main()
