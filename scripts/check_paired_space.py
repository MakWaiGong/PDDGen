"""Refit the validation probe via Gram matrices; perform blocked training-label shuffles.

All validation responses are for evaluation only. No tuning, model checkpoint, or
test view. The randomization distribution is a post-hoc diagnostic, not a proof.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired_space_pilot as p
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.validation import check

LOCK='49ad877c85527949b0716fc95720429bf81b123d493cc9298f169100f11ce66f'
RESULT='88f0681a014aff78057e2d365e2eb14a9f16e0ea69feb6823e83a5a9302ad27f'
DRAWS=999
SEED=20261219


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    check(np.isfinite(x).all() and (norm>1e-12).all(),'undefined norm')
    return x/norm


def normalized_rank(x):
    return unit(rankdata(x,axis=-1,method='average')-(x.shape[-1]+1)/2)


def permutations(train):
    ids=sorted(set().union(*(v.keys() for v in train.values())))
    by_mask=defaultdict(list)
    for m in ids:
        by_mask[tuple((k,tuple(sorted(z[m]))) for k,z in sorted(train.items()) if m in z)].append(m)
    rng=np.random.default_rng(SEED);orders={}
    for group in by_mask.values():
        shuffled=[list(range(len(group)))]+[rng.permutation(len(group)).tolist() for _ in range(DRAWS)]
        for j,name in enumerate(group):orders[name]=[group[x[j]] for x in shuffled]
    return orders,sorted(map(len,by_mask.values()))


def recompute(train,val,k,perms,locked,idx):
    names=sorted(train[k]);ix={m:i for i,m in enumerate(names)}
    perm=np.asarray([[ix[x] for x in perms[m]] for m in names]).T
    check(np.all(np.sort(perm,axis=1)==np.arange(len(names))),'invalid permutation')
    hold=sorted(m for m,v in val[k].items() if len(v)==2)
    scaffolds=np.array([p.base.chemistry(m)[0] for m in hold])
    # Rebuild training response Gram; score all shuffles via cheap small-matrix products.
    Y=np.stack([np.mean(list(train[k][m].values()),axis=0) for m in names]);Y-=Y.mean(0)
    G=Y@Y.T
    w=p.kernel(hold,names)@np.linalg.inv(p.kernel(names,names)+np.eye(len(names)))
    S=p.kernel(hold,hold)
    kernels=[]
    for i in range(0,len(perm),32):
        a=perm[i:i+32];h=w@G[a[:,:,None],a[:,None,:]]@w.T
        norm=np.sqrt(h.diagonal(axis1=-2,axis2=-1))
        kernels.append((1+h/(norm[:,:,None]*norm[:,None,:]))/2)
    kernels=np.concatenate(kernels)
    check(np.allclose(kernels[0],locked[f'{idx}_predicted'],atol=1e-12,rtol=0),'Gram refit mismatch')
    U,V=[np.stack([val[k][m][r] for m in hold]) for r in ('rep1','rep2')]
    diff=-np.mean((U[:,None,:]-U[None,:,:])*(V[:,None,:]-V[None,:,:]),axis=-1)
    direction=(unit(U)@unit(V).T+unit(V)@unit(U).T)/2
    def rankings(matrix):
        return [normalized_rank(matrix[...,i,scaffolds!=scaffolds[i]]) for i in range(len(hold))]
    views={n:p.fusion(S,kernels[0],wgt) for n,wgt in p.WEIGHTS.items()}
    preds={n:rankings(t) for n,t in views.items()};null=rankings(kernels)
    rows={}
    for measure,truth in [('cross_distance',diff),('cross_direction',direction)]:
        actual=rankings(truth)
        for i,m in enumerate(hold):
            r={n:float(pred[i]@actual[i]) for n,pred in preds.items()}
            r['permutations']=null[i]@actual[i]
            rows[measure,scaffolds[i],m]=r
    return rows


def run():
    audit=p.metadata();locked=p.base.checked(p.OUT/'lock.json',LOCK);summary=p.base.checked(p.REPORT,RESULT)
    check(summary['lock']==LOCK and locked['code']==file_hash(p.__file__) and locked['helpers']==p.base.code_hash()
          and locked['predictions']==file_hash(p.OUT/'kernels.npz'),'unbound run')
    def get(role):return p.grouped(p.base.checked(p.base.FIT/(role+'.json'),audit[role]['records_sha256']),True)
    train=get('train');perm,masks=permutations(train);val=get('validation')
    blocks=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    with np.load(p.OUT/'kernels.npz',allow_pickle=False) as data:
        for i,k in enumerate(sorted(train)):
            for (endpoint,sc,m),scores in recompute(train,val,k,perm,data,i).items():
                for method,vals in scores.items():blocks[endpoint][method][sc][m].append(vals)
    result={}
    for measure,methods in blocks.items():
        values={}
        for name,scs in methods.items():
            check(len(scs)==21 and sum(map(len,scs.values()))==23,'wrong scaffold strata')
            values[name]=np.mean([np.mean([np.mean(v,axis=0) for v in mols.values()],axis=0) for mols in scs.values()],axis=0)
        if measure=='cross_distance':
            for m in p.WEIGHTS:check(abs(values[m]-summary['results'][m]['mean'])<1e-12,'invalid rank replay')
        v=values.pop('permutations');check(abs(v[0]-values['predicted'])<1e-12,'different identity permutation')
        null=v[1:];ge=int(np.sum(null>=v[0]))
        result[measure]=dict(scores=values,shuffle_mean=float(null.mean()),shuffle_range95=np.quantile(null,[.025,.975]).tolist(),
                             n_at_least_observed=ge,upper_tail_fraction=(ge+1)/(DRAWS+1))
    record=dict(pilot=RESULT,code=file_hash(__file__),seed=SEED,draws=DRAWS,availability_group_sizes=masks,
                structure='Exchange all training outcomes of a parent together within its exact context and replicate availability. '
                          'Singles fixed. Random permutations may include fixed points. Non-confirmatory. Cross-direction is a secondary check.',
                results=result)
    path=p.ROOT/'reports/paired_space_check.json'
    save(path,record);print(record);print('verified',file_hash(path))


if __name__=='__main__':run()
