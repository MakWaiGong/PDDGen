"""Separate aggregate external case, without any fake patient-level rows."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.benchmarks.hcc import prepare, submit, score
from pddgen.evaluation.cli import load


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name, keys in [('prepare', ('config','data','source')), ('predict', ('public','runs')),
                       ('score', ('views','predictions'))]:
        stage = stages.add_parser(name)
        for key in (*keys,'out'):
            stage.add_argument('--'+key, type=Path, required=True)
        if name=='predict':
            stage.add_argument('--device',default='cpu')
    a = parser.parse_args()
    if a.stage == 'prepare':
        prepare(load(a.config),a.data,a.source,a.out)
    elif a.stage == 'predict':
        submit(a.public,a.runs,a.out,a.device)
    else:
        score(a.views,a.predictions,a.out)
