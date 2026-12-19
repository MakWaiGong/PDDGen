"""An explicitly CLOSED-LIBRARY diagnostic, never counted as de novo evidence.

At most nine distinct held-out response lookups per query, same first three and
same selector. Only the second stage opens the candidates' measured endpoints.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.benchmarks.drug_blind import cluster_ci
from pddgen.data.artifacts import file_hash,save
from pddgen.data.drug_blind import read_prepared,members
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest

DESIGN = dict(name='secondary only: nine-call finite-library projection', seed=29,
              arms=['islands','independent'], calls=9, islands=3, assay_k=3, cosine_cutoff=.10)


def decisions(query, library, seed, z, scaffold, prediction, adaptive):
    """Only query signature, candidates' coordinates/structures, and a lookup oracle."""
    rng = np.random.default_rng(seed)
    pool = list(rng.permutation(library).tolist())
    leaders, history = [None]*3, []
    for t in range(9):
        j = t % 3
        if adaptive and t>=3:
            # Mutation projected to an untried molecule in the local latent neighborhood.
            center = z[leaders[j][1]]
            point = center + .3*rng.standard_normal(len(center))
            idx = int(np.square(z[pool]-point).sum(1).argmin())
        else:
            idx = 0
        i = pool.pop(idx)
        error = float(np.square(prediction(i)-query).mean())
        history.append((error,i))
        if leaders[j] is None or error < leaders[j][0]:
            leaders[j] = (error,i)
    best, reserve, seen = [], [], set()
    for _,i in sorted(history):
        if scaffold[i] and scaffold[i] not in seen:
            best.append(i)
            seen.add(scaffold[i])
        else:
            reserve.append(i)
    return dict(attempts=[i for _,i in history], selected=(best+reserve)[:3])


def run(data, runs, out, device):
    import torch
    from pddgen.training.drug_blind import WideContext, runtime, encode
    arrays,receipt = read_prepared(data)
    plan = load(runs/'plan.json')
    check(plan['dataset_sha256']==digest(receipt), 'incompatible weights')
    config = plan['config']
    runtime(device,config['training_seed'])
    summary = load(runs/'matched_replay/summary.json')
    out.mkdir(exist_ok=False,parents=True)
    save(out/'plan.json',dict(**DESIGN,code=file_hash(Path(__file__)),dataset=digest(receipt)))
    sealed = {}
    for f in range(5):
        root = runs/f'fold{f}'
        _,_,ix = members(arrays['group'],f)
        roles = load(runs/f'matched_replay/eligible_{f}.json')
        check(summary['folds'][f]['roles_sha256']==digest(roles),'changed eligibility')
        folder = root/'full'
        check(load(folder/'fit.json')['model_sha256']==file_hash(folder/'best.pt'), 'checkpoint drift')
        check(load(root/'lock.json')['artifacts']['full']['predictions']==file_hash(folder/'predictions.npz'), 'changed scores')
        model = WideContext(config)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
        model.to(device).eval()
        z = encode(model.molecule, arrays['smiles'][ix],device).cpu().numpy()
        with np.load(folder/'predictions.npz',allow_pickle=False) as cache:
            check(np.array_equal(cache['row'],ix),'row order drift')
            prediction = cache['delta']
        catalog = {j for _,lib in roles for j in lib}
        scaffold = {j:describe_smiles(arrays['smiles'][ix[j]])['scaffold_id'] for j in catalog}
        check(not catalog.intersection(q for q,_ in roles),'overlapping roles')
        choices = []
        for q,lib in roles:
            # No candidate treatment data are supplied to decisions().
            query = arrays['treated'][ix[q]]-arrays['control'][ix[q]]
            seed = int(digest([DESIGN['seed'],f,q])[:15],16)
            choices.append(dict(q=q, arms=[decisions(query,lib,seed,z,scaffold,prediction.__getitem__,a)
                                          for a in [True,False]]))
        save(out/f'fold{f}.json',choices)
        sealed[str(f)] = digest(choices)
    save(out/'locked.json',sealed)


def score(data,runs,folder,out):
    arrays,receipt = read_prepared(data)
    locks = load(folder/'locked.json')
    plan = load(folder/'plan.json')
    check(plan==dict(**DESIGN,code=file_hash(Path(__file__)),dataset=digest(receipt)), 'changed case design')
    folds, diff, rows = [], [], []
    for f in range(5):
        decisions_f = load(folder/f'fold{f}.json')
        check(digest(decisions_f)==locks[str(f)], 'choices changed after ranking')
        roles = load(runs/f'matched_replay/eligible_{f}.json')
        check(len(decisions_f)==len(roles),'query dropped')
        _,_,ix = members(arrays['group'],f)
        mat = (arrays['treated'][ix]-arrays['control'][ix]).astype(float)
        # A near-zero signature cannot establish a directional hit.
        norm = np.linalg.norm(mat,axis=1)
        keep = {i for q,lib in roles for i in [q,*lib]}
        check(min(norm[list(keep)])>1e-12,'no direction')
        scaf = {j:describe_smiles(arrays['smiles'][ix[j]])['scaffold_id'] for j in keep}
        paired = []
        for (q,lib), choice in zip(roles,decisions_f):
            check(choice['q']==q and len(choice['arms'])==2 and choice['arms'][0]['attempts'][:3]==choice['arms'][1]['attempts'][:3], 'unmatched starts')
            result = []
            for arm in choice['arms']:
                a,top = arm['attempts'],arm['selected']
                check(len(set(a))==len(a)==9 and len(set(top))==len(top)==3 and set(top)<=set(a)<=set(lib),'wrong budget')
                cos = (mat[top]@mat[q])/(norm[top]*norm[q])
                hits = {scaf[j] for j,v in zip(top,cos) if v>=DESIGN['cosine_cutoff'] and scaf[j]}
                result.append([len(hits),float(cos.mean())])
            paired.append(result)
            rows.append(dict(fold=f, query=q, metrics=result))
        matrix = np.asarray(paired)
        diff.append((arrays['drugs'][ix[[q for q,_ in roles]]],matrix[:,0,0]-matrix[:,1,0]))
        folds.append(matrix.mean(0))
    means = np.asarray(folds).mean(0)
    save(out/'units.json',rows)
    result = dict(design=DESIGN,n=len(rows),folds=np.asarray(folds).tolist(),
                  columns=['measured_hit_scaffolds','measured_cosine'], means=means.tolist(),
                  ci95=cluster_ci(diff), units_sha256=digest(rows), arms_sha256=digest(locks),
                  caveat='Closed library; exploratory, not independent synthesis or a de novo hit rate.')
    save(out/'summary.json',result)
    print(result['n'],result['means'],result['ci95'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['run','score'])
    for key in ('data','runs','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--decisions',type=Path)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.stage=='run':
        run(a.data,a.runs,a.out,a.device)
    else:
        check(a.decisions is not None,'missing locked decisions')
        score(a.data,a.runs,a.decisions,a.out)
