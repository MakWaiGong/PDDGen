"""Score locked validation predictions. No model selection and no test partition."""
from collections import defaultdict
from math import sqrt

import numpy as np
import torch
from scipy.stats import rankdata

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.validation import check
from ..models.response_function import interaction_gain
from ..training.fit import runtime
from ..training.response_function import Design, inputs, locked, reload_arm


def projected_gain_numpy(parents, conditions, obs, pred):
    """Independent endpoint: no torch SVD and no expansion of the square."""
    x = np.column_stack([np.eye(len(np.unique(v)))[np.unique(v, return_inverse=True)[1]]
                         for v in (parents,conditions)])
    projector = np.eye(len(x)) - x @ np.linalg.pinv(x)
    check(np.trace(projector) > .5, 'no usable contrasts')
    h = projector @ obs
    return np.mean(h**2) - np.mean((projector @ (obs-pred))**2, axis=(-1,-2))


def cosine(x,y):
    length = np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide(np.sum(x*y,axis=-1),length,out=np.full(length.shape,np.nan),where=length>1e-14)


def neighbor_rank(design, pred):
    """Within context, distinct scaffold only; average anchors, then scaffolds."""
    i,c = np.asarray(design.pairs).T
    sc = np.asarray(design.scaffolds)
    repeated = design.delta.numpy().astype('f8')[design.reps.numpy()]
    by = defaultdict(list)
    for k in np.unique(c):
        take = c == k
        u,v = repeated[take].transpose(1,0,2)
        y = pred[take]
        gram = u @ v.T / u.shape[1]
        measured = gram.diagonal()[:,None]+gram.diagonal()[None,:]-gram-gram.T
        for j,idx in enumerate(i[take]):
            other = sc[i[take]] != sc[idx]
            a,b = measured[j,other], ((y[other]-y[j])**2).mean(1)
            if len(a)>1 and np.ptp(a)>1e-15 and np.ptp(b)>1e-15:
                by[idx].append(float(np.corrcoef(rankdata(a),rankdata(b))[0,1]))
    groups = defaultdict(list)
    for j,values in by.items():
        groups[sc[j]].append(np.mean(values))
    return (float(np.mean([np.mean(v) for v in groups.values()])) if groups else None,
            sum(map(len,by.values())))


def contrast(before, after, key, loo):
    vals = after-before
    d = loo[1]-loo[0]
    n = len(d)
    se = np.sqrt((n-1)/n*np.sum((d-d.mean())**2))
    delta = float(np.mean(vals))
    return dict(metric=key,delta=delta,paired_seeds=vals.tolist(),
                leave_one_range=[float(d.min()),float(d.max())],
                jackknife95_normal=[delta-1.96*se,delta+1.96*se])


def score(out, expected, device):
    plan,lock = locked(out,expected)
    cfg,_,_,val,_ = inputs()
    runtime(device,29)
    d=Design(val,'cpu'); obs=d.delta.numpy().astype('f8')
    names = ['M0','M1_old','M1']+[f'{a}_{s}' for a in cfg['arms'] for s in cfg['seeds']]
    check(set(names)==set(lock['results']) and len(names)==len(set(names)), 'incomplete or aliased arms')
    check(file_hash(out/'warmup.pt')==lock['warmup'], 'damaged warmup')
    y=obs[d.reps.numpy()].mean(1)
    predictions, per, grouped = [],{},defaultdict(list)
    for j,name in enumerate(names):
        entry = lock['results'][name]; path = out/(name+'.npz')
        check(file_hash(path)==entry['prediction'],'wrong prediction file')
        with np.load(path,allow_pickle=False) as f:
            p=f['delta'].astype('f8')
            check(p.shape==obs.shape and np.isfinite(p).all(),'bad prediction')
            detail={}
            if 'model' in entry:
                check(name==f"{entry['arm']}_{entry['seed']}" and entry['step']==np.argmin(entry['history']) and
                      len(entry['history'])==cfg['steps']+1, 'wrong checkpoint selection')
                model=reload_arm(out,plan,lock,entry['arm'],entry['seed'],device)
                z=model.encode_parents(d.names)
                ctx=model.context(d.x.to(device),d.dt.to(device))
                replay=model.response(ctx,z[d.i.to(device)]).cpu().numpy()
                np.testing.assert_allclose(replay,p,atol=1e-7,rtol=1e-5)
                features=model.head.coordinates(z,model.scale).cpu().numpy()
                np.testing.assert_allclose(features,f['coordinates'],atol=1e-7,rtol=1e-5)
                np.testing.assert_allclose(np.mean((p-obs)**2),min(entry['history']),atol=1e-9)
                detail=dict(step=entry['step'],head_parameters=entry['parameters'],
                            terminal_mse=float(np.mean((f['terminal']-obs)**2)),
                            geometry_error=entry['coordinate_error'],replay_max=float(abs(replay-p).max()))
            elif 'val_mse' in entry:
                np.testing.assert_allclose(np.mean((p-obs)**2),entry['val_mse'],atol=1e-9)
        pair=p[d.reps.numpy()].mean(1)
        rank,anchors=neighbor_rank(d,pair)
        gain=interaction_gain(d.q,torch.from_numpy(y),torch.from_numpy(pair)).item()
        pcc=cosine(obs-obs.mean(1,keepdims=True),p-p.mean(1,keepdims=True))
        per[name]=dict(mse=float(((obs-p)**2).mean()),pcc=float(np.nanmean(pcc)),
                       cosine=float(np.nanmean(cosine(obs,p))),gain=gain,rank=rank,anchors=anchors,**detail)
        predictions.append(p);grouped[entry['arm']].append(j)
    predictions=np.stack(predictions)
    paired=predictions[:,d.reps.numpy(),:].mean(2)
    i,c=np.asarray(d.pairs).T; sc=np.array(d.scaffolds)
    gains=projected_gain_numpy(i,c,y,paired)
    np.testing.assert_allclose(gains,[per[k]['gain'] for k in names],rtol=1e-6,atol=1e-14)
    # Refit the *evaluation projection*, not the models, on each reduced validation design.
    loo_g,loo_m=[],[]
    for s in sorted(set(sc)):
        keep=sc[i]!=s; mask=sc[d.i.numpy()]!=s
        loo_g.append(projected_gain_numpy(i[keep],c[keep],y[keep],paired[:,keep]))
        loo_m.append(((predictions[:,mask]-obs[mask])**2).mean((1,2)))
    tables={}
    for arm,ix in grouped.items():
        row={}
        for metric in ['mse','pcc','cosine','gain','rank','anchors']:
            values=[per[names[k]][metric] for k in ix]
            row[metric]=float(np.mean(values)) if None not in values else None
        tables[arm]=dict(**row,runs=len(ix))
        print(arm,tables[arm],flush=True)
    contrasts={}
    for a,b in [('M1','M2'),('M2','M3'),('M3','M4'),('M4','M5'),('scale','M4'),('concat','M4'),
                ('M0','M4'),('M0','M5'),('M1_old','M5'),('M2','M5'),('concat','M5')]:
        cols={}
        for key,array in [('gain',np.array(loo_g)),('mse',np.array(loo_m))]:
            x,y0=[np.array([per[names[k]][key] for k in grouped[arm]]) for arm in (a,b)]
            cols[key]=contrast(x,y0,key,[array[:,grouped[arm]].mean(1) for arm in (a,b)])
        contrasts[b+'-'+a]=cols
    result=dict(training_lock=expected,code=source_hash('benchmarks/response_function.py'),
                methodology='Scaffold-held-out development. Seed-mean scores, not ensemble. Fixed selected models; '
                            'normal jackknife over validation scaffolds is descriptive, not a test of generalization.',
                results=per,arms=tables,contrasts=contrasts,scaffolds=len(set(sc)),pairs=len(i),
                max_independent_error=float(abs(gains-[per[k]['gain'] for k in names]).max()))
    save(out/'scores.json',result)
    print('scores',file_hash(out/'scores.json'))
