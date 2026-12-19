"""Post-hoc development check. Lock the rankings before evaluating rep2 candidates.

This is not a blind test: validation responses previously participated in early stopping.
Only the evaluation path below compares predictions to a candidate's observed response.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.evaluation.metrics import cosine
from pddgen.models.response_prior import functional_loss
from pddgen.training.fit import restore,runtime
from pddgen.training.response_function import inputs,locked,reload_arm,OLD


def tasks(rows):
    ref={}; by=defaultdict(dict); names={}
    for r in rows:
        m=r['parent_id']; c=r['context_id']; names[m]=r['scaffold_id']
        if r['replicate']=='rep1':
            y=np.asarray(r['observed'])-r['baseline']
            by[m][c]=(r['baseline'],[r['dose_nm'],r['time_h']],y.tolist())
        else:
            ref[m,c]=r['treatment_ids_sha256']
    panel=sorted({c for _,c in ref})
    result=[]
    for m,visible in sorted(by.items()):
        sets=[[c] for c in sorted(visible)]
        if set(panel)==set(visible):sets.append(panel)
        for contexts in sets:
            pool=sorted(j for j in names if names[j]!=names[m] and all((j,c) in ref for c in contexts))
            check(len(pool)>=5,'incomplete rank task')
            result.append(dict(id=digest(['dev-retrieval',m,contexts]),group=digest(names[m]),contexts=contexts,
                               features=[visible[c] for c in contexts],library=pool))
    return result


@torch.no_grad()
def predict(model,q,old):
    x,dt,target=[torch.tensor(t,dtype=torch.float32,device=next(model.parameters()).device)
                 for t in zip(*q['features'])]
    c=model.context(x,dt)
    if old:c=c[1]
    z=model.encode_parents(q['library'])
    pred=torch.stack([model.response(row[None],z) for row in c],dim=1)
    loss=functional_loss(pred,target.expand_as(pred),torch.ones_like(pred,dtype=torch.bool),
                         torch.ones_like(pred[:,:,0]))
    check(torch.isfinite(loss).all(),'nonfinite query loss')
    # A direct float64 implementation evaluates the same functional independently.
    np.testing.assert_allclose(loss.cpu().numpy(),np.mean((pred.cpu().numpy().astype('f8')-
                              target.cpu().numpy())**2,axis=(1,2)),atol=1.e-9,rtol=1.e-5)
    return torch.argsort(loss,stable=True).cpu().tolist()


def macro(values):
    groups=defaultdict(list)
    for group,value in values:groups[group].append(value)
    return {g:float(np.mean(v)) for g,v in groups.items()}


def evaluate(rows,qs,ranks,k):
    ref={(r['parent_id'],r['context_id']):np.array(r['observed'])-r['baseline']
         for r in rows if r['replicate']=='rep2'}
    result={}
    for mode in ('single','panel'):
        estimates=defaultdict(list);sizes=[]
        for j,q in enumerate(qs):
            if (len(q['contexts'])==1)!=(mode=='single'):continue
            y=np.array([v[2] for v in q['features']]);x=np.stack([[ref[m,c] for c in q['contexts']] for m in q['library']])
            sim=np.array([[cosine(a,b) for a,b in zip(row,y)] for row in x]).mean(1)
            error=np.mean((y-x)**2,axis=(1,2)); sizes.append(len(sim))
            check(np.isfinite(sim).all(),'undefined candidate cosine')
            for label,values in [('mse',error),('cosine',sim)]:
                estimates['random',label].append((q['group'],values.mean()))
                for name,rankings in ranks.items():
                    order=rankings[j];check(sorted(order)==list(range(len(values))),'incomplete ranks')
                    arm=name.split('_')[0]
                    estimates[arm,label].append((q['group'],values[order[:k]].mean()))
        scores={key:macro(v) for key,v in estimates.items()};groups=sorted(scores['random','cosine'])
        table={}
        for arm,metric in scores:
            a=np.array([scores[arm,metric][g] for g in groups]); b=np.array([scores['random',metric][g] for g in groups])
            shift=(a-b).mean();uncertainty=1.96*np.std(a-b,ddof=1)/np.sqrt(len(groups))
            table.setdefault(arm,{})[metric]=dict(value=a.mean(),minus_random=shift,
                fixed_pool_scaffold95=[shift-uncertainty,shift+uncertainty])
        result[mode]=dict(tasks=len(sizes),query_scaffolds=len(groups),library=[min(sizes),max(sizes)],scores=table)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args();plan,lock=locked(args.out,args.expected);cfg,_,_,val,_=inputs();runtime(args.device,29)
    qs=tasks(val);dest=args.out/'retrieval';dest.mkdir(exist_ok=False)
    save(dest/'plan.json',dict(fit=args.expected,queries=digest(qs),code=file_hash(__file__),k=5,
         rule='All available rep1 queries, candidate rep2 in same condition, different scaffold; '
              'no conditioning on matching experimental outcome. Macro mean over query scaffolds. '
              'Fixed candidate pool; intervals ignore shared candidate and checkpoint selection effects.'))
    ranks={}
    for name,item in lock['results'].items():
        if name in ('M1','M1_old'):continue
        model=restore(OLD/'full',args.device)[0] if name=='M0' else reload_arm(args.out,plan,lock,item['arm'],item['seed'],args.device)
        ranks[name]=[predict(model,q,name=='M0') for q in qs]
    save(dest/'orders.json',ranks)
    save(dest/'locked.json',dict(plan=file_hash(dest/'plan.json'),ranks=file_hash(dest/'orders.json')))
    scores=evaluate(val,qs,load(dest/'orders.json'),5)
    save(dest/'scores.json',dict(lock=file_hash(dest/'locked.json'),**scores))
    for mode,row in scores.items():
        print(mode,row['tasks'],row['query_scaffolds'],row['library'])
        for arm,r in row['scores'].items():print(arm,r['mse']['value'],r['cosine']['value'],r['cosine']['fixed_pool_scaffold95'])
    print('retrieval scores',file_hash(dest/'scores.json'))


if __name__=='__main__':main()
