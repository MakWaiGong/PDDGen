"""Secondary, closed-library test: change the published prediction source, not the policy.

Use the same nine historical random visits for every model. Only score() reads
the measured candidate profiles. This is NOT a run of an open generator.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import rdBase

from dpb_retrieval_reference import load_prediction, locked_data, releases, ROOT, members, REPLAY, RUNS
from pddgen.benchmarks.drug_blind import cluster_ci
from pddgen.benchmarks.search_reference import query_deltas, select_closed
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

MODELS = ('PDDGen','XPert','TranSiGen','DeepCE','MultiDCP','NoDrug','StructureTransfer')
AUDIT = '03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157'
RULE = 'Frozen independent 9, ascending float32 MSE then row ID, prefer distinct nonempty scaffolds, K=3; cosine >= 0.10'


def inputs():
    path = ROOT/'reports/baseline_suite_v1_audit.json'
    check(file_hash(path) == AUDIT, 'unexpected comparator snapshot')
    pins = load(path)['sha256']
    for k,v in pins.items():
        if k.startswith(('runs/baseline_catalog_v1/', 'runs/baseline_transfer_v1/', 'runs/baseline_dpb_v1/')):
            check(file_hash(ROOT/k)==v, 'changed comparator: '+k)
    data, hashes, _ = locked_data()
    return data, hashes


def panel(data, hashes, f):
    ix = members(data['group'],f)[2]
    def read(path):
        check(file_hash(path)==hashes[path.relative_to(ROOT).as_posix()], 'unbound decision')
        return load(path)
    roles = read(REPLAY/f'eligible_{f}.json')
    frozen = read(RUNS/f'catalog/fold{f}.json')
    choices = []
    for (q, library), prev in zip(roles, frozen, strict=True):
        visits = prev['arms'][1]['attempts']
        check(prev['q']==q and len(set(visits))==len(visits)==9 and set(visits)<=set(library)
              and visits[:3]==prev['arms'][0]['attempts'][:3] and q not in library, 'invalid nine')
        choices.append(visits)
    visited = {i for row in choices for i in row}
    check(not visited.intersection(q for q,_ in roles), 'candidate/query overlap')
    sc = {i:describe_smiles(data['smiles'][ix[i]])['scaffold_id'] for i in visited}
    return ix, roles, frozen, choices, sc


def decide(out):
    data, hashes = inputs()
    records = releases()
    out.mkdir(exist_ok=False,parents=True)
    plan = dict(rule=RULE, audit=AUDIT, models=list(MODELS), code=file_hash(__file__),
                selector=file_hash(ROOT/'src/pddgen/benchmarks/search_reference.py'))
    save(out/'plan.json',plan)
    locks = []
    for f in range(5):
        ix, roles, frozen, visits, sc = panel(data,hashes,f)
        targets = query_deltas(roles,ix,data['treated'],data['control'],data['drugs'])
        decisions = {}
        for name in MODELS:
            pred, sha = load_prediction(name,f,records,hashes,ix,data)
            check(pred.shape == (len(ix),978), 'bad fold')
            selected = []
            for q, ids in zip(targets,visits,strict=True):
                loss = np.square(pred[ids]-q).mean(axis=1)
                check(np.isfinite(loss).all(), 'nonfinite score')
                selected.append(select_closed(dict(zip(ids,loss.tolist(),strict=True)),sc,True))
            if name == 'PDDGen':
                check(selected == [row['arms'][1]['selected'] for row in frozen], 'selection drift')
            decisions[name] = dict(source=sha, top=selected)
            del pred
        row = dict(fold=f,queries=[q for q,_ in roles],roles=digest(roles),visits=visits,decisions=decisions)
        save(out/f'fold{f}.json',row)
        locks.append(digest(row))
    save(out/'locked.json',dict(plan=digest(plan),folds=locks))
    print('catalog lock',file_hash(out/'locked.json'))


def score(out, expected):
    check(file_hash(out/'locked.json')==expected,'missing prior commitment')
    locks = load(out/'locked.json')
    plan = load(out/'plan.json')
    check(locks['plan']==digest(plan) and plan['models']==list(MODELS) and plan['rule']==RULE and
          plan['code']==file_hash(__file__) and plan['selector']==file_hash(ROOT/'src/pddgen/benchmarks/search_reference.py')
          and len(locks['folds'])==5, 'changed rules')
    data, hashes = inputs()
    results = defaultdict(list)
    drugs = []
    totals = []
    for f, sha in enumerate(locks['folds']):
        ix, roles, _, visits, sc = panel(data,hashes,f)
        row = load(out/f'fold{f}.json')
        queries = [q for q,_ in roles]
        check(digest(row)==sha and row['fold']==f and row['roles']==digest(roles) and visits==row['visits'] and
              row['queries']==queries and row['decisions'].keys()==set(MODELS), 'changed visits')
        historical = load(ROOT/f'runs/baseline_catalog_v1/scored/fold{f}.json')
        check([v['query'] for v in historical]==queries, 'different query order')
        drugs.append(data['drugs'][ix[queries]])
        observed = (data['treated'][ix]-data['control'][ix]).astype('f8')
        norms = np.linalg.norm(observed,axis=1)
        for name in MODELS:
            top = row['decisions'][name]['top']
            check(all(len(set(t))==len(t)==3 and set(t)<=set(v) for t,v in zip(top,visits,strict=True)), 'out of budget')
            selected = np.array(top)
            denom = norms[queries,None]*norms[selected]
            check(np.all(denom>1e-12), 'undefined response direction')
            cos = np.einsum('ig,ikg->ik',observed[queries],observed[selected])/denom
            hits = [len({sc[i] for i,z in zip(ids,vals) if z>=.10 and sc[i]}) for ids,vals in zip(top,cos)]
            unit = np.column_stack([hits,cos.mean(1)])
            if name=='PDDGen':
                np.testing.assert_allclose(unit,[v['metrics']['independent'] for v in historical],atol=1e-12,rtol=0)
            results[name].append(unit)
        for name in ('islands','vs_maxmin','tanimoto_gp_ucb'):
            results[name].append(np.array([v['metrics'][name] for v in historical]))
        path = out/f'units{f}.npz'
        with path.open('xb') as fh:
            np.savez(fh,queries=queries,**{k:v[-1] for k,v in results.items()})
        totals.append(file_hash(path))
    check(len(set(np.concatenate(drugs)))==sum(map(len,drugs))==4058,'missing query')
    report = {}
    for name, units in results.items():
        folds = np.array([v.mean(0) for v in units])
        diffs = [a-b for a,b in zip(results['PDDGen'],units,strict=True)]
        ci = [cluster_ci([(ids,v[:,i]) for ids,v in zip(drugs,diffs,strict=True)]) for i in (0,1)]
        report[name] = dict(folds=folds.tolist(), means=folds.mean(0).tolist(),
                            pddgen_minus=np.mean([v.mean(0) for v in diffs],0).tolist(), ci95=ci,
                            visits='fixed-nine' if name in MODELS else 'other-policy')
    save(out/'summary.json',dict(lock=expected,n=4058,units=totals,columns=['hit_scaffolds','cosine'],results=report))
    print('catalog score',file_hash(out/'summary.json'))
    for k,v in report.items():
        print(k,v['means'],v['ci95'][0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['decide','score'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected')
    args=p.parse_args()
    with rdBase.BlockLogs():
        if args.stage=='decide':
            decide(args.out)
        else:
            score(args.out,args.expected)
