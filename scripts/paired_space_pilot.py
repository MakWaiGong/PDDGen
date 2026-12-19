"""Development-only geometry probe. No test observations, no generated compounds.

Use `view`, `fit`, then `score --expected <lock>`. The splitter exports only
validation identities; fit never sees validation effects. Scores are descriptive,
not an optimized model or an independent test of a newly selected architecture.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sci_reference as base
from pddgen.data.artifacts import save, file_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

ROOT=base.ROOT
OUT=ROOT/'runs/paired_space_pilot'
REPORT=ROOT/'reports/paired_space_pilot.json'
INDEX='ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
WEIGHTS={'structure':(1.,0.,0.), 'predicted':(0.,1.,0.), 'equal':(.5,.5,0.),
         'functional_first':(.25,.75,0.), 'interaction':(.2,.6,.2)}


def metadata():
    base.checked(ROOT/'reports/run_index.json',INDEX)
    a=base.pinned(base.FIT.parent/'audit.json')
    check(base.environment()['rdkit']==base.pinned(ROOT/'configs/experiments/sciplex_scaffold.json')['rdkit'],
          'structure policy changed')
    return a


def grouped(rows, effects):
    by=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        k,m,rep=r['context_id'],r['parent_id'],r['replicate']
        check(rep in ('rep1','rep2') and rep not in by[k][m] and base.chemistry(m)[0]==r['scaffold_id'],
              'duplicate, unknown replicate or scaffold drift')
        d=np.asarray(r['observed'],dtype='f8')-np.asarray(r['baseline'],dtype='f8') if effects else None
        if effects:check(d.shape==(977,) and np.isfinite(d).all(),'bad response')
        by[k][m][rep]=d
    return by


def view():
    a=metadata(); OUT.mkdir(parents=True,exist_ok=False)
    val=grouped(base.checked(base.FIT/'validation.json',a['validation']['records_sha256']),False)
    records={k:sorted(m for m,v in z.items() if len(v)==2) for k,z in val.items()}
    check(len(records)==8 and sum(map(len,records.values()))==179,'wrong number of response pairs')
    save(OUT/'view.json',records)
    print('view',file_hash(OUT/'view.json'))


def kernel(xs,ys):
    return np.asarray([[base.Atlas.similarity(x,y) for y in ys] for x in xs])


def functional(pred):
    norms=np.linalg.norm(pred,axis=1,keepdims=True)
    check(np.isfinite(pred).all() and np.all(norms>1.e-12),'degenerate prediction')
    z=pred/norms
    return (1.+z@z.T)*.5


def fusion(s,f,weight):
    a,b,c=weight
    check(min(weight)>=0 and abs(a+b+c-1.)<1.e-12,'not a convex mixture')
    return a*s+b*f+c*s*f


def fit():
    a=metadata();v=load(OUT/'view.json')
    train=grouped(base.checked(base.FIT/'train.json',a['train']['records_sha256']),True)
    check(set(v)==set(train) and sum(map(len,train.values()))==819,'train view drift')
    scaffolds={base.chemistry(m)[0] for group in train.values() for m in group}
    check(not scaffolds.intersection(base.chemistry(m)[0] for names in v.values() for m in names),'scaffold overlap')
    lock=dict(index=INDEX,code=file_hash(__file__),helpers=base.code_hash(),env=base.environment(),
              view=file_hash(OUT/'view.json'),train=a['train']['records_sha256'],alpha=1.,
              weights=WEIGHTS,endpoint='anchor Spearman vs negative replicate cross-distance, other scaffolds only',
              macro='average contexts within anchor parent, parents within scaffold, then equal scaffolds',
              seed=29,control='one fixed non-identity cyclic order per context',stats=[])
    data={}
    for j,k in enumerate(sorted(train)):
        rows=train[k];names=sorted(rows);names_v=v[k]
        check(names_v==sorted(set(names_v)) and len(names_v)>3,'bad validation identities')
        y=np.stack([np.mean(list(rows[m].values()),axis=0) for m in names]); y-=y.mean(0)
        gram=kernel(names,names)+lock['alpha']*np.eye(len(names))
        cross=kernel(names_v,names);s=kernel(names_v,names_v)
        weights=np.linalg.solve(gram,cross.T).T
        check(np.max(abs(weights@gram-cross))<1e-10,'unstable solve')
        pred=weights@y;f=functional(pred)
        order=sorted(range(len(names)),key=lambda i:digest([29,k,names[i]]))
        swap=np.empty(len(order),dtype=int);swap[order]=order[1:]+order[:1]
        check((swap!=np.arange(len(names))).all(),'fixed point in negative control')
        for group,matrix in {'structure':s,'predicted':f,'shuffled':functional(weights@y[swap])}.items():
            check(np.linalg.eigvalsh(matrix).min()>-1e-9,'invalid similarity matrix')
            data[f'{j}_{group}']=matrix
        lock['stats'].append(dict(context=k,train=len(names),train_twice=sum(len(i)==2 for i in rows.values()),
                                  val_twice=len(names_v),train_order=digest(names),validation_order=digest(names_v)))
    with (OUT/'kernels.npz').open('xb') as fp:np.savez(fp,**data)
    lock['predictions']=file_hash(OUT/'kernels.npz');save(OUT/'lock.json',lock)
    print('locked',file_hash(OUT/'lock.json'))


def cross_distance(u,v):
    check(u.shape==v.shape and u.ndim==2 and np.isfinite(u).all() and np.isfinite(v).all(),'invalid replicates')
    gram=u@v.T/u.shape[1]
    return gram.diagonal()[:,None]+gram.diagonal()[None,:]-gram-gram.T


def correlation(a,b):
    x=rankdata(a); y=rankdata(b)
    check(len(x)==len(y) and np.ptp(x)>0 and np.ptp(y)>0,'undefined rank comparison')
    return float(np.corrcoef(x,y)[0,1])


def score(expected):
    a=metadata();lock=base.checked(OUT/'lock.json',expected)
    check(lock['index']==INDEX and lock['code']==file_hash(__file__) and lock['helpers']==base.code_hash() and
          lock['train']==a['train']['records_sha256'] and lock['env']==base.environment() and
          lock['predictions']==file_hash(OUT/'kernels.npz'),'locked source differs')
    ids=base.checked(OUT/'view.json',lock['view'])
    val=grouped(base.checked(base.FIT/'validation.json',a['validation']['records_sha256']),True)
    check(ids=={k:sorted(m for m,v in z.items() if len(v)==2) for k,z in val.items()},'mismatched candidate view')
    units=defaultdict(lambda:defaultdict(list));contexts=[];edges=0;negative=0
    methods=[*WEIGHTS,'shuffled','repeat_agreement']
    with np.load(OUT/'kernels.npz',allow_pickle=False) as z:
        for j,rec in enumerate(lock['stats']):
            k=rec['context'];names=ids[k]
            check(digest(names)==rec['validation_order'],'row order drift')
            u,v=(np.stack([val[k][m][r] for m in names]) for r in ('rep1','rep2'))
            target=-cross_distance(u,v);d1=-cross_distance(u,u);d2=-cross_distance(v,v)
            s=z[f'{j}_structure'];f=z[f'{j}_predicted']
            kernels={name:fusion(s,f,w) for name,w in WEIGHTS.items()}
            kernels['shuffled']=z[f'{j}_shuffled']
            check(all(np.linalg.eigvalsh(t).min()>-1e-9 for t in kernels.values()),'bad kernel')
            sc=np.array([base.chemistry(m)[0] for m in names]);rows=[]
            for i,m in enumerate(names):
                take=sc!=sc[i];edges+=int(take.sum());negative+=int((target[i,take]>0).sum())
                vals=[correlation(t[i,take],target[i,take]) for t in kernels.values()]
                vals.append(correlation(d1[i,take],d2[i,take]))
                rows.append(vals);units[sc[i]][m].append(vals)
            contexts.append(dict(context=k,anchors=len(names),means=dict(zip(methods,np.mean(rows,axis=0).tolist(),strict=True))))
    macro=np.array([np.mean([np.mean(vals,axis=0) for vals in parents.values()],axis=0) for parents in units.values()])
    check(len(macro)==21 and sum(len(r) for r in units.values())==23,'incomplete validation anchors')
    def stats(values):
        loo=(values.sum()-values)/(len(values)-1)
        return dict(mean=float(values.mean()),leave_one_anchor_scaffold_out_range=[float(loo.min()),float(loo.max())],
                    positive_scaffolds=int((values>0).sum()))
    results={name:stats(macro[:,i]) for i,name in enumerate(methods)}
    diffs={x+'_minus_'+y:stats(macro[:,methods.index(x)]-macro[:,methods.index(y)]) for x,y in [
        ('predicted','shuffled'),('interaction','functional_first'),('interaction','predicted'),
        ('interaction','structure'),('equal','structure')]}
    summary=dict(lock=expected,validation_sha256=a['validation']['records_sha256'],training_rows=a['train']['rows'],
                 train_contexts=sum(r['train'] for r in lock['stats']),train_paired=sum(r['train_twice'] for r in lock['stats']),
                 validation_contexts=sum(map(len,val.values())),paired=sum(map(len,ids.values())),anchors=23,scaffolds=21,
                 unordered_comparisons=edges//2,negative_cross_products=negative//2,results=results,contrasts=diffs,
                 contexts=contexts,scope='Exploratory scaffold-disjoint validation only. No test input or synthetic supervision. '
                 'Leave-one-anchor ranges keep the reference pool fixed; not confidence intervals. Shared controls and noisy repeats.')
    save(REPORT,summary);print('scores',results);print('contrasts',diffs);print('sha256',file_hash(REPORT))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['view','fit','score']);p.add_argument('--expected')
    args=p.parse_args()
    if args.stage=='view':view()
    elif args.stage=='fit':fit()
    else:score(args.expected)
