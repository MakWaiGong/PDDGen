"""Post-run replay from saved, trusted weights; no training or private target inputs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.training.drug_blind import WideContext, encode, response
from pddgen.training.fit import runtime, training_code, restore
from pddgen.training.predict import predict


@torch.no_grad()
def verify_drug_blind(data, runs, device):
    receipt,plan = load(data/'receipt.json'),load(runs/'plan.json')
    check(digest(receipt)==plan['dataset_sha256'] and plan['training_sha256']==training_code()
          and plan['driver_sha256']==source_hash('training/drug_blind.py'), 'wrong model or dataset')
    config = plan['config']
    for name in ('public.npz','controls.npy'):
        check(file_hash(data/name)==receipt['data_sha256'][name], 'wrong replay input')
    controls = np.load(data/'controls.npy',mmap_mode='r',allow_pickle=False)
    runtime(device,config['training_seed'])
    checked = {}
    with np.load(data/'public.npz',allow_pickle=False) as z:
        for f in config['folds']:
            ix = np.flatnonzero(z['group']==f)
            x = torch.as_tensor(controls[ix],device=device)
            for arm in config['arms']:
                root = runs/f'fold{f}'/arm
                meta = load(root/'fit.json')
                check(file_hash(root/'best.pt')==meta['model_sha256'], 'changed checkpoint')
                model = WideContext(config,meta['no_action'])
                model.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True))
                model.to(device).eval()
                actions = encode(model.molecule,z['smiles'][ix],device)
                actual = response(model,x,actions,x.new_tensor([10000.,24.]).expand(len(ix),-1)).cpu().numpy()
                with np.load(root/'predictions.npz',allow_pickle=False) as pred:
                    check(np.array_equal(ix,pred['row']) and np.array_equal(pred['ids'],z['ids'][ix]), 'wrong IDs')
                    err = float(np.max(np.abs(actual-pred['delta'])))
                    check(err<=1e-6, 'prediction mismatch')
                checked[f'fold{f}/{arm}'] = dict(n=len(ix),max_abs_error=err,weight=meta['model_sha256'])
    return checked


def verify_sciplex(views, runs, device):
    from rdkit import rdBase
    scores = {}
    locks = load(runs/'predictions/locked.json')
    for task, arms in locks['predictions'].items():
        public = load(views/task/'public.json')
        for arm in arms:
            if arm in ('ridge','random'):
                continue
            model,meta = restore(runs/('no_action' if arm=='no_action' else 'full'),device)
            with rdBase.BlockLogs():
                run = predict(public,model,meta,arm,device)
            expected = load(runs/'predictions'/task/(arm+'.json'))
            check(digest(expected)==arms[arm], 'predictions changed')
            for obj in (run,expected):
                for row in obj['rows']:
                    row.pop('elapsed_ms',None)
            check(digest(run)==digest(expected), 'replay mismatch')
            scores[f'{task}/{arm}'] = dict(n=len(run['rows']), payload_sha256=digest(run))
            print(task,arm,'matched',flush=True)
    return scores


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--track',choices=['drug_blind','sciplex'],required=True)
    for key in ('data','runs','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    results = (verify_drug_blind if a.track=='drug_blind' else verify_sciplex)(a.data,a.runs,a.device)
    save(a.out,results)
    print(a.track,'verified',len(results),'arms')
