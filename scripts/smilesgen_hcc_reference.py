"""Local HuH-7 structure-only control. Run each stage as a separate process."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'baselines/adapters')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'


def guard(stage):
    allowed = {'data/processed/hcc_external_v1/public.json'} if stage != 'fit' else set()
    if stage == 'prepare':
        allowed.update('data/processed/drug_blind_v1/' + name for name in
                       ('public.npz', 'receipt.json', 'controls.npy', 'treated.npy'))
    if stage == 'fit':
        artifacts = {'fold.json', 'cohort.npz', 'plan.json', 'epochs.jsonl', 'best.npz', 'fit.json'}
    elif stage == 'prepare':
        artifacts = {'cohort.npz', 'fold.json', 'registry.json'}
    else:
        artifacts = {'fold.json', 'plan.json', 'epochs.jsonl', 'best.npz', 'fit.json', 'prediction.json',
                     'locked.json', 'replay.json'}
        if stage == 'score':
            artifacts.update({'registry.json', 'summary.json'})
    allowed.update('runs/baseline_smilesgen_hcc_v1/' + k for k in artifacts)
    paths = {ROOT / p for p in allowed}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if (ROOT / 'data' in path.parents or ROOT / 'runs' in path.parents) and path not in paths:
                raise PermissionError('Non-stage data denied: ' + str(path))
    sys.addaudithook(audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'fit', 'predict', 'verify', 'score'))
    phase = parser.parse_args().stage
    guard(phase)
    if phase == 'prepare':
        from smilesgen_hcc_ref.data import prepare
        prepare()
    elif phase == 'fit':
        from smilesgen_hcc_ref.train import train
        train()
    elif phase == 'score':
        from smilesgen_hcc_ref.score import score
        score()
    else:
        from smilesgen_hcc_ref.predict import predict
        predict(verify=phase == 'verify')
