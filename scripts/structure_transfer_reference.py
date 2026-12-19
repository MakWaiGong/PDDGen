"""CPU-only structural residual transfer. Execute context, fit, then score in fresh processes.

No external weights. No upstream code import. Stages write new artifacts only; `verify`
recomputes the frozen contexts and all five predictions without reopening any result for writing.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

DATA = ROOT / 'data/processed/drug_blind_v1'
BASE = ROOT / 'runs/drug_blind_v1'
OUT = ROOT / 'runs/baseline_transfer_v1'
INDEX = ROOT / 'reports/run_index.json'
INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'


def original(index, path):
    expected = index[path.relative_to(ROOT).as_posix()]
    check(file_hash(path) == expected, 'changed frozen input: ' + path.name)
    return expected


def frozen_inputs():
    check(file_hash(INDEX) == INDEX_SHA, 'not the frozen v1 run index')
    index = load(INDEX)['sha256']
    for path in (BASE/'plan.json', BASE/'locked.json', DATA/'receipt.json'):
        original(index, path)
    for source in ('models/conditional.py', 'models/molecule.py', 'training/drug_blind.py',
                   'data/drug_blind.py', 'benchmarks/drug_blind.py', 'evaluation/chemistry.py'):
        original(index, ROOT / 'src/pddgen' / source)
    receipt, plan, lock = load(DATA/'receipt.json'), load(BASE/'plan.json'), load(BASE/'locked.json')
    check(plan['dataset_sha256'] == digest(receipt) and lock['plan_sha256'] == digest(plan)
          and plan['config'] == receipt['config'], 'inconsistent v1 run')
    return index, receipt, lock


def context(index, receipt, lock, verify=False):
    """Evaluate each distinct raw control exactly once; no fitted transform on pooled controls."""
    import torch
    from pddgen.training.drug_blind import WideContext

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = receipt['config']
    check(file_hash(DATA/'controls.npy') == receipt['data_sha256']['controls.npy'], 'changed controls')
    x = np.load(DATA/'controls.npy', mmap_mode='r', allow_pickle=False)
    _, first, code = np.unique([hashlib.sha256(row).hexdigest() for row in x],
                               return_index=True, return_inverse=True)
    first, code = first.ravel(), code.ravel()
    controls = torch.from_numpy(x[first])
    del x
    if verify:
        check(np.array_equal(np.load(OUT/'control_index.npy', allow_pickle=False), code), 'control map mismatch')
    else:
        OUT.mkdir(exist_ok=True)
        with (OUT/'control_index.npy').open('xb') as f:
            np.save(f, code, allow_pickle=False)
    info = dict(index_sha256=INDEX_SHA, driver_sha256=file_hash(__file__), torch=str(torch.__version__),
                control_index_sha256=file_hash(OUT/'control_index.npy'), control_count=len(first), folds=[])
    for fold in range(5):
        base = BASE / f'fold{fold}'
        folder = OUT / f'fold{fold}'
        params = base / 'no_action/best.pt'
        sha = original(index, params)
        fit_sha = original(index, base/'no_action/fit.json')
        fit = load(base/'no_action/fit.json')
        check(original(index, base/'lock.json') == lock['folds'][base.name], 'wrong fold lock')
        fold_lock = load(base/'lock.json')
        check(fit['no_action'] is True and fit['model_sha256'] == sha and
              fit_sha == fold_lock['artifacts']['no_action']['fit'] and
              fold_lock['split_ids'] == cfg['fold_ids_sha256'][fold], 'wrong fold/arm')
        state = torch.load(params, map_location='cpu', weights_only=True, mmap=True)
        model = WideContext(cfg, no_action=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        del state
        dest = folder / 'background.npy'
        if not verify:
            folder.mkdir(exist_ok=False)
        y = (np.load(dest, mmap_mode='r', allow_pickle=False) if verify else
             np.lib.format.open_memmap(dest, mode='w+', dtype=np.float32, shape=tuple(controls.shape)))
        with torch.inference_mode():
            for i in range(0, len(controls), 256):
                c = controls[i:i+256]
                dt = c.new_tensor([10000., 24.]).expand(len(c), -1)
                z = c.new_zeros((len(c), cfg['model']['latent_dim']))
                b = model.response(model.context(c, dt)[1], z).numpy()
                check(np.isfinite(b).all(), 'nonfinite background')
                if verify:
                    check(np.array_equal(y[i:i+len(c)], b), 'background replay failed')
                else:
                    y[i:i+len(c)] = b
        del y, model
        check(np.load(dest, mmap_mode='r', allow_pickle=False).shape == tuple(controls.shape),
              'invalid background matrix header')
        info['folds'].append(dict(fold=fold, model_sha256=sha, background_sha256=file_hash(dest)))
        print('replayed' if verify else 'cached', fold, 'no-action; unique controls', len(first), flush=True)
    if verify:
        check(info == load(OUT/'context.json'), 'changed background provenance')
    else:
        save(OUT/'context.json', info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('context', 'fit', 'score', 'verify'))
    stage = p.parse_args().stage
    index, receipt, lock = frozen_inputs()
    if stage in ('context', 'verify'):
        context(index, receipt, lock, stage == 'verify')
    if stage != 'context':
        from pddgen.benchmarks.structure_transfer_reference import run
        run(stage, ROOT, DATA, BASE, OUT, index, receipt, INDEX_SHA, file_hash(__file__))


if __name__ == '__main__':
    main()
