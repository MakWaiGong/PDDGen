"""Retrospective budget and population diagnostic on an existing finite catalogue.

No training or de novo generation. Selection and evaluation run in different
processes. Only the summary is exported; all traces remain in the local runs tree.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_reference as ref
from pddgen.benchmarks.search_reference import select_closed
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

ROOT = ref.ROOT
RUN = ROOT / 'runs/search_budget_v1'
REPORT = ROOT / 'reports/search_budget_v1.json'
PARENT = ROOT / 'reports/baseline_suite_v1_audit.json'
AUDIT = '03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157'
SEEDS = (29, 31, 37, 41, 43)
BUDGETS = (3, 6, 9, 12, 18, 24)
# Initial draws are included in every budget. Width comparison holds starts fixed at six.
ARMS = {'random': (3, 0), 'single': (3, 1), 'islands': (3, 3),
        'start6_one': (6, 1), 'start6_three': (6, 3), 'start6_six': (6, 6)}


def protocol():
    check(file_hash(PARENT) == AUDIT, 'parent audit changed')
    files = load(PARENT)['sha256']
    for name in ('scripts/search_reference.py', 'src/pddgen/benchmarks/search_reference.py'):
        check(file_hash(ROOT / name) == files[name], 'changed replay source')
    return dict(parent=AUDIT, v1=ref.INDEX_SHA, code=file_hash(__file__), seeds=list(SEEDS),
                budgets=list(BUDGETS), start_and_leaders={k:list(v) for k,v in ARMS.items()},
                sample='all at 9; fixed n>=24 cohort at 3/6/9/12/18/24 and exhaustive',
                selection='Frozen v1 float32 squared error; prioritize distinct non-empty scaffolds; choose 3.',
                primary='distinct selected scaffolds with observed cosine >= 0.10; mean over seeds per query then equal folds',
                upper='post-hoc attainable among visited or entire library, capped at three; not a selection policy',
                uncertainty='2000 paired query-drug resamples within five fixed folds. No multiplicity correction, no retraining.',
                scope='Exploratory closed-library diagnostic. Not a de novo or clinical experiment.')


def trace(lib, seed, z, scaffold, lookup, initial, width, budget):
    check(len(set(lib)) == len(lib) >= budget >= initial >= 3 and 0 <= width <= initial, 'invalid budget')
    rng = np.random.default_rng(seed)
    pool = rng.permutation(lib).tolist()
    leaders, loss, snapshots = [None]*width, {}, []
    for i in range(budget):
        pos = 0
        if width:
            slot = i % width
            if i >= initial:
                center = z[leaders[slot][1]]
                point = center + .3*rng.standard_normal(len(center))
                pos = int(np.square(z[pool]-point).sum(1).argmin())
        item = pool.pop(pos)
        value = lookup(item)
        check(np.isfinite(value) and item not in loss, 'invalid score or repeat')
        loss[item] = value
        if width and (leaders[slot] is None or value < leaders[slot][0]):
            leaders[slot] = (value, item)
        if len(loss) in BUDGETS:
            snapshots.append(select_closed(loss,scaffold,True))
    return list(loss), snapshots


def run():
    import torch
    from pddgen.training.drug_blind import WideContext, encode, runtime
    frozen = ref.check_frozen(); plan = protocol()
    arrays, cfg, locks = ref.closed_inputs()
    runtime('cpu',cfg['training_seed'])
    RUN.mkdir(parents=True,exist_ok=False)
    save(RUN/'plan.json',plan)
    stamp = dict(plan=digest(plan), folds=[])
    for f in range(5):
        ix, roles, scaffold = ref.fold_inputs(arrays,f)
        root = ref.RUN / f'fold{f}'
        for path in (root/'lock.json',root/'full/best.pt',root/'full/predictions.npz'):
            check(file_hash(path)==frozen[path.relative_to(ROOT).as_posix()],'frozen weight or prediction changed')
        check(file_hash(root/'lock.json') == locks['folds'][root.name], 'fold binding')
        meta=load(root/'lock.json')['artifacts']['full']
        pred=ref._read_arm(root/'full',meta,ix,arrays['ids'][ix],'full')
        m=WideContext(cfg)
        m.load_state_dict(torch.load(root/'full/best.pt',map_location='cpu',weights_only=True),strict=True)
        z=encode(m.molecule.eval(), arrays['smiles'][ix], 'cpu').numpy()
        del m
        prompts=ref.query_deltas(roles,ix,arrays['treated'],arrays['control'],arrays['drugs'])
        old=load(ref.RUN/f'catalog/fold{f}.json')
        prev=ref.OUT/f'closed/fold{f}.json'
        check(file_hash(prev)==load(PARENT)['sha256'][prev.relative_to(ROOT).as_posix()], 'changed single arm')
        history=load(prev)
        paths=np.full((len(roles),len(SEEDS),len(ARMS),24),-1,dtype=np.int32)
        choices=np.full((*paths.shape[:-1],len(BUDGETS),3),-1,dtype=np.int32)
        all_pool=[]
        for j,((q,lib),target,oldrow,control) in enumerate(zip(roles,prompts,old,history,strict=True)):
            check(q==oldrow['q']==control['q'], 'wrong role')
            def lookup(i):
                return float(np.square(pred[i]-target).mean())
            budget=24 if len(lib)>=24 else 9
            for a,k in enumerate(SEEDS):
                seed=int(digest([k,f,q])[:15],16)
                for b,(name,(start,width)) in enumerate(ARMS.items()):
                    seq,top=trace(lib,seed,z,scaffold,lookup,start,width,budget)
                    paths[j,a,b,:budget]=seq
                    choices[j,a,b,:len(top)]=top
                    if not a and b<3:
                        archived=control['arms']['independent' if name=='random' else name]
                        check(seq[:9]==archived['attempts'] and top[2]==archived['selected'], 'original trace mismatch')
                        if name!='single':
                            check(archived==oldrow['arms'][int(name=='random')], 'v1 trajectory mismatch')
            all_pool.append(select_closed({i:lookup(i) for i in lib},scaffold,True))
        dest=RUN/f'fold{f}.npz'
        with dest.open('xb') as fp:
            np.savez(fp,paths=paths,choices=choices,exhaustive=all_pool)
        stamp['folds'].append(dict(roles=digest(roles),n=len(roles),sha=file_hash(dest)))
        print('sealed fold',f,len(roles),flush=True)
    save(RUN/'locked.json',stamp)
    print('commitment:',file_hash(RUN/'locked.json'))


def commitment(expected):
    lock=load(RUN/'locked.json')
    check(file_hash(RUN/'locked.json')==expected==digest(lock) and len(lock['folds'])==5 and
          load(RUN/'plan.json')==protocol() and lock['plan']==digest(protocol()),'changed plan or decisions')
    return lock


def check_choices(visits, top, exhaustive, lib):
    limit=24 if len(lib)>=24 else 9
    check(visits.shape==(5,6,24) and top.shape==(5,6,6,3) and len(set(exhaustive))==3
          and set(exhaustive)<=set(lib),'wrong output shape or full selection')
    check(np.all(visits[:,:,:3]==visits[:,:1,:3]) and np.all(visits[:,3:,:6]==visits[:,:1,:6]),'unequal starts')
    for seq,sets in zip(visits.reshape(-1,24),top.reshape(-1,6,3),strict=True):
        check(len(set(seq[:limit]))==limit and set(seq[:limit])<=set(lib) and np.all(seq[limit:]==-1),'bad visits')
        for b,idx in zip(BUDGETS,sets,strict=True):
            if b>limit:check(np.all(idx==-1),'invalid padding')
            else:check(len(set(idx))==3 and set(idx)<=set(seq[:b]),'lookahead or duplicate')


def evaluate_query(q,lib,y,scaffolds,visits,selected,exhaustive):
    check_choices(visits,selected,exhaustive,lib)
    # Measurements are used *after* selections are locked. The headroom diagnostics
    # count attainable hits but never use those hits to rerank a submitted result.
    cs=(y[lib]@y[q])/(np.linalg.norm(y[lib],axis=1)*np.linalg.norm(y[q]))
    check(np.isfinite(cs).all(),'bad endpoint')
    cos=dict(zip(lib,cs.tolist(),strict=True))
    hits={i:scaffolds[i] for i in lib if cos[i]>=.10 and scaffolds[i]}
    def possible(seq):return min(3,len({hits[i] for i in seq if i in hits}))
    metrics=np.full((5,6,6,3),np.nan)
    for i,seed in enumerate(visits.tolist()):
        for j,path in enumerate(seed):
            for k,b in enumerate(BUDGETS):
                if b>9 and len(lib)<24:continue
                ids=selected[i,j,k].tolist()
                metrics[i,j,k]=possible(ids),sum(cos[h] for h in ids)/3,possible(path[:b])
    full=[possible(exhaustive), sum(cos[h] for h in exhaustive)/3,possible(lib)]
    return metrics,full


def contrast(ids, rows, pools):
    return dict(estimate=float(np.mean([r.mean() for r in rows])),ci95=ref.cluster_ci(list(zip(ids,rows,strict=True))),
                by_pool_ci95=ref.cluster_ci(list(zip(pools,rows,strict=True))),
                positive_folds=sum(int(r.mean()>0) for r in rows))


def score(expected):
    ref.check_frozen(); lock=commitment(expected)
    arrays,_,_=ref.closed_inputs()
    ids=[];scores=[];sizes=[];exhaustive=[];receipts=[]; seen=set();libraries=[]
    for f,rec in enumerate(lock['folds']):
        ix,roles,scaffolds=ref.fold_inputs(arrays,f); path=RUN/f'fold{f}.npz'
        check(digest(roles)==rec['roles'] and len(roles)==rec['n'] and file_hash(path)==rec['sha'],'wrong file')
        y=(arrays['treated'][ix]-arrays['control'][ix]).astype('f8')
        pairs=[]; full=[]
        with np.load(path,allow_pickle=False) as z:
            for (q,lib),v,t,a in zip(roles,z['paths'],z['choices'],z['exhaustive'],strict=True):
                row,all_pool=evaluate_query(q,lib,y,scaffolds,v,t,a.tolist())
                pairs.append(row);full.append(all_pool)
        ids.append(arrays['drugs'][ix[[q for q,_ in roles]]]);seen.update(ids[-1].tolist())
        libraries.append(np.array([digest(lib) for _,lib in roles]))
        sizes.append(np.array([len(lib) for _,lib in roles]));scores.append(np.array(pairs));exhaustive.append(np.array(full))
        dest=RUN/f'outcome{f}.npz'
        with dest.open('xb') as fp:np.savez(fp,metrics=scores[-1],full=full,drug=ids[-1],size=sizes[-1])
        receipts.append(file_hash(dest))
    size=np.concatenate(sizes)
    check(len(seen)==len(size)==4058 and (size>=24).sum()==2614,'denominator changed')
    for index,name in enumerate(('independent','single','islands')):
        val=np.mean([a[:,0,index,2,:2].mean(0) for a in scores],axis=0)
        base=load(ref.OUT/'summary.json')['closed']['means'][name]
        check(np.allclose(val,[base[k] for k in ref.COLS],rtol=0,atol=1e-12),'original score not reproduced')
    report=dict(protocol=protocol(),lock=expected,metrics=['hits','cosine','attainable_at_3'],outputs=receipts,
                libraries=dict(n=len(size),median=float(np.median(size)),min=int(size.min()),max=int(size.max()),
                               mean_nine_coverage=float((9/size).mean())),cohorts={})
    for cohort,limit in [('all',9),('fixed24',24)]:
        idx=[s>=limit for s in sizes]
        groups=[x[i] for x,i in zip(ids,idx,strict=True)]
        pools=[x[i] for x,i in zip(libraries,idx,strict=True)]
        data=[x[i].mean(1) for x,i in zip(scores,idx,strict=True)]
        complete=[x[i] for x,i in zip(exhaustive,idx,strict=True)]
        summary=dict(n=sum(map(len,groups)),fold_n=list(map(len,groups)),distinct_pools=sum(len(set(p)) for p in pools),
                     full=np.mean([x.mean(0) for x in complete],0).tolist(),
                     budgets={},differences={})
        for k,b in enumerate(BUDGETS):
            if b>limit:continue
            val=np.mean([a[:,:,k].mean(0) for a in data],axis=0)
            summary['budgets'][str(b)]=dict(zip(ARMS,val.tolist(),strict=True))
            pairs=[('three_minus_random',2,0),('three_minus_single',2,1),('six_minus_one_from6',5,3),('six_minus_three_from6',5,4)]
            summary['differences'][str(b)]={label:contrast(groups,[x[:,i,k,0]-x[:,j,k,0] for x in data],pools) for label,i,j in pairs}
        if limit==24:
            summary['islands_24_minus_9']=contrast(groups,[x[:,2,5,0]-x[:,2,2,0] for x in data],pools)
            summary['interaction_24_vs_9']=contrast(groups,[x[:,2,5,0]-x[:,0,5,0]-x[:,2,2,0]+x[:,0,2,0] for x in data],pools)
            summary['islands_vs_random_by_seed_24']=np.mean([(x[i,:,2,5,0]-x[i,:,0,5,0]).mean(0) for x,i in zip(scores,idx,strict=True)],axis=0).tolist()
        report['cohorts'][cohort]=summary
        print(cohort,summary['n'],summary['full'])
        for b,v in summary['budgets'].items():print(b, 'hits', [round(j[0],5) for j in v.values()], 'visited ceiling',round(v['islands'][2],5))
    save(REPORT,report)
    print('digest',file_hash(REPORT))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['run','score'])
    cli.add_argument('--expected');args=cli.parse_args()
    if args.stage=='run':run()
    else:score(args.expected)
