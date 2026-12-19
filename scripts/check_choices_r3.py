"""Decision-side cross-checks for R3: re-rank from OOF arrays, check charges and selection.

Never use candidate outcomes here. The comparisons are retrospective; the
on-disk access boundary is not a sandbox or a blinded evaluation service.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import rdBase

from audit_benchmark_r3 import DESCRIBE, HISTORY, OLD, ROOT, VIEWS, BUCKET, check, load, file_hash, digest, save
from dpb_reference import PUBLISHED, STORE, OLD as RELEASED_OLD, releases, validate_identity


def choose(cost, labels, k):
    """Reference selector. Ties fall to smaller original index, not visit position."""
    ids = sorted(cost, key=lambda i:(cost[i],i))
    used = set()
    first, reserve = [], []
    for i in ids:
        scaffold = labels[i]
        if scaffold and scaffold not in used:
            used.add(scaffold)
            first.append(i)
        else:
            reserve.append(i)
    return (first+reserve)[:k]


def source(name, f, data, ix, rec, pins, sha):
    if name in ('PDDGen','NoDrug','StructureTransfer'):
        if name=='StructureTransfer':
            path = ROOT/f'runs/baseline_transfer_v1/fold{f}/predictions.npz'
        else:
            path = BUCKET/f'fold{f}'/('full' if name=='PDDGen' else 'no_action')/'predictions.npz'
        check(file_hash(path)==pins[path.relative_to(ROOT).as_posix()]==sha, 'wrong local model')
        with np.load(path,allow_pickle=False) as z:
            check(np.array_equal(z['row'],ix) and np.array_equal(z['ids'],data['ids'][ix]), 'sample order')
            return z['delta']
    item = rec[name,f]
    identity = item['test_identities']['sha256']
    validate_identity(PUBLISHED/(identity+'.csv'),identity,data,ix)
    path = (PUBLISHED if name in RELEASED_OLD else STORE)/(sha+'.npy')
    check(file_hash(path)==sha==item['predictions']['sha256'], 'wrong OOF file')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def catalog_check(root, replay, pins):
    data_dir = ROOT/'data/processed/drug_blind_v1'
    receipt = load(data_dir/'receipt.json')
    for name, sha in receipt['data_sha256'].items():
        check(file_hash(data_dir/name)==sha,'changed L1000 input')
    x = np.load(data_dir/'controls.npy',mmap_mode='r',allow_pickle=False)
    y = np.load(data_dir/'treated.npy',mmap_mode='r',allow_pickle=False)
    sources = releases()
    data = {}
    with np.load(data_dir/'public.npz',allow_pickle=False) as p:
        for key in ('group','drugs','lines','ids','smiles'):
            data[key] = p[key]
    n = top5 = 0
    locks = load(root/'locked.json')
    check(file_hash(root/'plan.json')==locks['plan'] and load(root/'plan.json')['code']==file_hash(ROOT/'scripts/catalog_r3.py'),
          'catalog plan changed')
    ids = set()
    for f in range(5):
        ix = np.flatnonzero(data['group']==f)
        fold = load(root/f'fold{f}.json')
        roles = load(BUCKET/f'matched_replay/eligible_{f}.json')
        check(digest(fold)==locks['folds'][f] and digest(roles)==fold['roles'] and
              fold['queries']==[q for q,_ in roles] and len(roles)==len(fold['visits']), 'changed cohort')
        keys = data['drugs'][ix[fold['queries']]].tolist()
        check(len(set(keys))==len(keys) and not ids.intersection(keys), 'duplicated query')
        ids.update(keys)
        expected = {'PDDGen','NoDrug','XPert','TranSiGen','MultiDCP','DeepCE','StructureTransfer'}
        check(set(fold['decisions'])==expected, 'model list changed')
        eligible = {i for _,lib in roles for i in lib}
        check(not set(keys) & set(data['drugs'][ix[list(eligible)]]), 'drug leakage')
        sc = {i:DESCRIBE(str(data['smiles'][ix[i]]))['scaffold_id'] for i in eligible}
        choices = replay/f'dpb_retrieval/choices_{f}.npz'
        check(file_hash(choices)==pins[f'runs/baseline_dpb_retrieval_v1/choices_{f}.npz'],'retrieval input changed')
        with np.load(choices,allow_pickle=False) as a:
            for name,record in fold['decisions'].items():
                pred = source(name,f,data,ix,sources,pins,record['source'])
                check(pred.dtype==np.float32 and pred.shape==(len(ix),978),'array type or shape')
                targets = a[name+'__mse'].tolist()
                for (q,lib),visits,selected,top in zip(roles,fold['visits'],record['top'],targets,strict=True):
                    seed = int(digest([29,f,q])[:15],16)
                    check(visits==np.random.default_rng(seed).permutation(lib).tolist()[:9],'sampled pool drift')
                    t = y[ix[q]]-x[ix[q]]
                    costs = {i:float(np.mean((pred[i]-t)**2)) for i in visits}
                    check(choose(costs,sc,3)==selected,'recomputed top three differ')
                    # The independent retrieval task uses float64 and stable library order, not row ID.
                    view = pred[lib].astype('f8')-t.astype('f8')
                    err = np.square(view).mean(1)
                    check([lib[j] for j in sorted(range(len(lib)),key=err.__getitem__)[:5]]==top,
                          'recomputed retrieval differs')
                    n += 1
                    top5 += 1
                del pred
    check(n==top5==7*4058 and len(ids)==4058,'incomplete model/row coverage')
    return dict(top3=n,top5=top5,queries=len(ids))


def check_charge(attempts, task, target=None, expected_size=128):
    check(len(attempts)==expected_size,'wrong ledger size')
    costs, labels, ranks = {},{},{}
    for i,item in enumerate(attempts):
        ok = item['status']=='ok'
        check(type(item['score_calls']) is int and item['score_calls']==int(ok) and item['attempt_id']==i+1,
              'incorrect per-attempt cost')
        check(('prediction' in item)==(ok and task=='population_search'), 'prediction/charge mismatch')
        if 'rank' in item:
            check(ok and item['rank'] not in ranks,'unscored or repeated rank')
            ranks[item['rank']] = i
        if ok and task=='population_search':
            error = np.asarray(item['prediction'],dtype='f8')-target
            check(error.shape==target.shape and np.isfinite(error).all(), 'bad response')
            costs[i] = np.sqrt(np.mean(error*error))
            labels[i] = DESCRIBE(item['raw_output'])['scaffold_id']
    if task=='population_search':
        order = []
        for hit in (True,False):
            tier={i:v for i,v in costs.items() if (v<=.10)==hit}
            order.extend(choose(tier,labels,5))
        check([ranks[k] for k in sorted(ranks)]==order[:5], 'top five differ from recorded vector scores')
    return sum(item['score_calls'] for item in attempts)


def benchmark_check(new):
    lock = load(new/'locked.json')
    check(file_hash(new/'plan.json')==lock['plan'] and load(new/'plan.json')['code']==load(new/'scores/summary.json')['code'],
          'plan drift')
    for k,h in lock['files'].items():
        check(file_hash(new/k)==h,'bundle changed')
    counts=Counter()
    totals=load(new/'scores/summary.json')['results']
    for task in ('conditional_generation','population_search','perturbation_prediction','phenotype_retrieval'):
        pub = load(VIEWS/task/'public.json')
        check(digest(pub)==load(VIEWS/'manifest.json')['tasks'][task]['public_sha256'],'public hash mismatch')
        queries={q['query_id']:q for q in pub['queries']}
        generative = task in ('conditional_generation','population_search')
        for arm in (['four','wide','local','prior'] if generative else ['M5']):
            bundle=load(new/task/(arm+'.json'))
            if arm!='prior':
                directory=new/'scores'/task/arm
                for name,sha in load(directory/'sha256.json').items():
                    check(file_hash(directory/name)==sha,'summary digest mismatch')
                info=load(directory/'summary.json')
                m=info['results']['model']['strata'][0]['metrics']
                check(info['artifact_sha256']['predictions']==digest(bundle) and
                      {k:v['estimate'] for k,v in m.items()}==totals[task+'/'+arm], 'unbound point estimates')
            if not generative:
                continue
            if task=='population_search':
                p=pub['protocol']
                check(p['epsilon']==.10 and set(p['tolerances'])=={None} and set(p['scales'])=={1} and
                      set(p['weights'])=={1/977},'not RMSE')
                check(digest([[a.get('raw_output') for a in row['attempts'][:32]] for row in bundle['rows']])==
                      bundle['start_pool_sha256'],'start commitment drift')
            for row in bundle['rows']:
                for k in ['attempts']+(['permuted_attempts'] if task=='conditional_generation' else []):
                    counts['calls'] += check_charge(row[k],task,np.array(queries[row['query_id']]['target']))
                    counts['logical'] += len(row[k])
                    if arm=='prior':
                        counts['reuse_calls']+=3*sum(x['score_calls'] for x in row[k][:32])
                        counts['reuse_attempts']+=3*32
    hcc=load(new/'hcc.json')
    for seed, arms in hcc['attempts'].items():
        for arm,v in arms.items():
            counts['calls']+=check_charge(v,'disease_generation')
            counts['logical']+=len(v)
            if arm=='prior':
                counts['reuse_calls']+=3*sum(x['score_calls'] for x in v[:32])
                counts['reuse_attempts']+=3*32
    for arm in ('four','wide','local'):
        pair=load(new/f'scores/{arm}_predictions.json')
        check(digest(pair)==totals['hcc/'+arm]['predictions_sha256'] and
              pair['attempts']=={s:[m[arm],m['prior']] for s,m in hcc['attempts'].items()},'incorrect disease arm')
    counts['physical']=counts['logical']-counts['reuse_attempts']
    counts['physical_calls']=counts['calls']-counts['reuse_calls']
    check(counts['logical']==89*4*128 and counts['physical']==89*(32+4*96),'wrong original budget')
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('new','replay','catalog','out'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--audit',required=True)
    args=p.parse_args()
    check(file_hash(args.new/'audit.json')==args.audit,'unknown audit')
    audit=load(args.new/'audit.json')
    for name,sha in audit['inputs'].items():
        check(file_hash(ROOT/name)==sha,'stale audit input')
    ix = load(ROOT/'reports/run_index.json')['sha256'] | load(HISTORY)['sha256']
    with rdBase.BlockLogs():
        result=dict(audit=args.audit,code=file_hash(__file__),ledger=benchmark_check(args.new),
                    selections=catalog_check(args.catalog,args.replay,ix))
    save(args.out,result)
    print(result, file_hash(args.out))
