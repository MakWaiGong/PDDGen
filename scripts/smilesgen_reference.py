"""Run a single stage in a new process: fit, predict, score or verify."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'baselines/adapters')]
OUT = ROOT / 'runs/baseline_smilesgen_v1'


def guard_inputs(stage):
    """Guard Python file operations in this process; not an OS security boundary."""
    allow = {ROOT / 'data/processed/sciplex_v1/fit' / (k + '.json')
             for k in ('train', 'validation', 'panel')} if stage == 'fit' else {
        ROOT / 'data/processed/sciplex_views_v2/conditional_generation/public.json',
        ROOT / 'data/processed/sciplex_views_v2/manifest.json'}
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        item = Path(os.fsdecode(args[0])).resolve()
        if (ROOT / 'data' in item.parents and item not in allow) or (
                ROOT / 'runs' in item.parents and OUT not in item.parents):
            raise PermissionError('out-of-stage data access: ' + str(item))
    sys.addaudithook(guard)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'score', 'verify'))
    args = parser.parse_args()
    if args.stage != 'score':
        guard_inputs(args.stage)
    if args.stage == 'fit':
        from smilesgen_ref.fit import fit
        fit(OUT, 'cuda')
    elif args.stage == 'score':
        from smilesgen_ref.score import score
        score(OUT)
    else:
        from smilesgen_ref.predict import predict
        predict(OUT, verify=args.stage == 'verify')
