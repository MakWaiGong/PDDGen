"""Recheck every raw development output using the locked chemistry and original query."""
import json
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem, rdBase

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.cli import load
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.validation import check, digest
from ..models.grammar import accepts
from ..models.response_prior import ResponsePrior, posterior_kl
from ..training.fit import runtime
from ..training.response_function import inputs, locked, reload_arm
from ..training.response_generation import generation_code, plans, public_queries, query_parameters, validate_budget


@lru_cache(16384)
def inspect_raw(text):
    if text is None:
        return 'empty',None,None,None
    desc=describe_smiles(text)
    mol=Chem.MolFromSmiles(text,sanitize=False)
    if desc is None:
        return ('syntax' if mol is None else 'chemistry'),None,None,None
    return 'valid',desc['parent_id'],desc['scaffold_id'],mol.GetNumHeavyAtoms()


def rerank(row, k):
    """Rebuild the scaffold-first selection without calling the search implementation."""
    order=sorted((item['rmse'],idx) for idx,item in enumerate(row) if item['status']=='ok')
    first,rest,seen=[],[],set()
    for _,idx in order:
        scaffold=row[idx]['scaffold']
        if scaffold and scaffold not in seen:
            first.append(idx);seen.add(scaffold)
        else:
            rest.append(idx)
    return (first+rest)[:k]


def verify_row(row,known,limit,cfg,groups):
    attempts=row['attempts'];width=cfg['round_size']
    check(len(attempts)==cfg['attempts'] and len(row['rounds'])*width==len(attempts),'lost attempt or round')
    seen,scaffolds,scored,heavy=set(),set(),[],[]
    for j,item in enumerate(attempts):
        status,parent,scaffold,size=inspect_raw(item['raw'])
        if item['raw'] is not None and row['arm']!='M5raw':
            check(accepts(item['raw']), 'outside stated grammar')
        if parent is not None:
            check(parent==item['parent'] and scaffold==item['scaffold'] and item['known']==(parent in known),
                  'wrong parent, scaffold or novelty')
            status='duplicate' if parent in seen else ('length' if len(parent)>limit else 'ok')
            seen.add(parent)
            if status=='ok':
                scored.append(item); heavy.append(size)
                if scaffold:scaffolds.add(scaffold)
        check(status==item['status'] and (status=='ok')==('rmse' in item),'incorrect status or calls')
        if (j+1)%width==0:
            stat=row['rounds'][j//width]
            check(stat['end']==j+1 and stat['scored']==len(scored) and stat['distinct_scaffolds']==len(scaffolds),
                  'invalid checkpoint counts')
            slots=Counter(idx%groups for idx,t in enumerate(attempts[j+1-width:j+1]) if groups and t['status']=='ok')
            eff=sum(slots.values())**2/sum(v*v for v in slots.values()) if slots else None
            check(stat['active']==len(slots) and stat['effective']==eff,'wrong effective island count')
    top=rerank(attempts,cfg['top_k'])
    check({j:t['rank'] for j,t in enumerate(attempts) if 'rank' in t}=={j:r for r,j in enumerate(top,1)},
          'mismatched rank')
    counts=Counter(t['status'] for t in attempts)
    return dict(counts=dict(counts),unique=len(seen),scored=len(scored),novel=len(seen-known),
                scaffolds=len(scaffolds),heavy=heavy,parents=sorted(seen),
                selected=[attempts[j]['parent'] for j in top],
                top_proxy=float(np.mean([attempts[j]['rmse'] for j in top])) if len(top)==cfg['top_k'] else None,
                rounds=row['rounds'])


def aggregate(rows, cfg):
    counts=sum((Counter(v['counts']) for v in rows),Counter())
    n=len(rows)*cfg['attempts']; check(sum(counts.values())==n, 'bad denominator')
    u=sum(t['unique'] for t in rows); h=[x for t in rows for x in t['heavy']]
    eff=[s['effective'] for t in rows for s in t['rounds'][1:] if s['effective'] is not None]
    full=[t['top_proxy'] for t in rows if t['top_proxy'] is not None]
    return dict(attempts=n,counts=dict(counts),valid=u+counts['duplicate'],unique=u,unique_yield=u/n,
                archive_union=len({p for t in rows for p in t['parents']}),novel=sum(t['novel'] for t in rows),
                queries=len(rows),filled=len(full),mean_scaffolds=float(np.mean([t['scaffolds'] for t in rows])),
                mean_scaffolds_by_round=np.mean([[s['distinct_scaffolds'] for s in t['rounds']] for t in rows],0).tolist(),
                heavy_median=float(np.median(h)) if h else None,under_ten_heavy=sum(v<10 for v in h),
                mean_top_proxy=float(np.mean(full)) if full else None,effective_nonempty=float(np.mean(eff)) if eff else None,
                empty_after_initial=sum(not s['scored'] for t in rows for s in t['rounds'][:1]),
                no_new_active=sum(not s['active'] for t in rows for s in t['rounds'][1:]) if eff else None)


def paired_delta(rows, a,b,cfg,scaffold):
    """Seed-average within query, delete whole query scaffolds for sensitivity."""
    result={}
    for metric in ('unique','scaffolds','top_proxy'):
        data=defaultdict(list)
        for s in cfg['seeds']:
            for j,(x,y) in enumerate(zip(rows[a,s],rows[b,s],strict=True)):
                if x[metric] is not None and y[metric] is not None:
                    data[j].append(x[metric]-y[metric])
        means={j:np.mean(v) for j,v in data.items() if len(v)==len(cfg['seeds'])}
        groups=sorted({scaffold[j] for j in means})
        if len(groups)<2:
            result[metric]=dict(n=len(means),mean=None);continue
        v=float(np.mean(list(means.values())))
        loo=np.array([np.mean([x for j,x in means.items() if scaffold[j]!=g]) for g in groups])
        se=float(np.std(loo)*np.sqrt(len(loo)-1))
        result[metric]=dict(n=len(means),mean=v,jackknife95_normal=[v-1.96*se,v+1.96*se])
    return result


@torch.no_grad()
def score_generation(out, dest, expected, device):
    check(file_hash(dest/'locked.json')==expected,'incorrect generation lock')
    lock=load(dest/'locked.json'); plan=load(dest/'plan.json')
    check(file_hash(dest/'plan.json')==lock['plan'] and file_hash(dest/'prior.pt')==lock['prior']
          and generation_code()==plan['code'],'changed generation assets')
    train_plan,train_lock=locked(out,plan['base'])
    cfg,old,train,val,_=inputs();g=cfg['generation']; validate_budget(g)
    check(g==plan['cfg'] and rdkit_version()==plan['env']['rdkit'],'configuration changed')
    runtime(device,g['source_seed'])
    model=reload_arm(out,train_plan,train_lock,g['source'],g['source_seed'],device)
    prior=ResponsePrior(model.head.genes,model.head.contexts,model.molecule.latent_dim,g['prior_width'])
    prior.load_state_dict(torch.load(dest/'prior.pt',map_location='cpu',weights_only=True))
    prior.to(device).eval()
    dose=old['inference']['generation_dose'];queries=public_queries(val,dose)
    check(digest(queries)==plan['queries'] and len(queries)==plan['n'],'wrong query order')
    ctx,target,mu,sd,other=query_parameters(model,prior,queries)
    controls=[v for v in val if v['dose_nm']==dose and v['replicate']=='rep1']
    scaffolds=[v['scaffold_id'] for v in controls]
    posterior=model.molecule.encode(model.molecule.tokenize([v['parent_id'] for v in controls]))
    lv=2*sd.log()
    kl={k:posterior_kl(*posterior,*v).mean().item() for k,v in {
        'true':(mu,lv),'swapped':(mu[other],lv[other]),'standard':(torch.zeros_like(mu),torch.zeros_like(mu))}.items()}
    # Rep2 is opened for matching only after the sampler has sealed its outputs.
    matching={(v['context_id'],v['parent_id']) for v in val if v['replicate']=='rep2'}
    known={r['parent_id'] for r in train}
    rows={};result={};per_seed={};max_error=0.;total=0;num_scored=0
    check(set(lock['logs'])=={f'{a}_{s}.jsonl' for a,_ in plans(g) for s in g['seeds']},'incomplete logs')
    with rdBase.BlockLogs():
        for arm,groups in plans(g):
            for seed in g['seeds']:
                name=f'{arm}_{seed}.jsonl';log=lock['logs'][name];path=dest/name
                check(file_hash(path)==log['sha256'],'changed raw records')
                with path.open(encoding='utf8') as f:
                    data=[json.loads(line) for line in f]
                check(len(data)==len(queries) and all((r['arm'],r['seed'],r['query'])==(arm,seed,j)
                      for j,r in enumerate(data)),'misordered trial')
                start=digest([[t['raw'] for t in r['attempts'][:g['initial']]] for r in data])
                check(start==log['initial'] and (not groups or start==lock['logs'][f'M7_{seed}.jsonl']['initial']),
                      'mismatched common pool')
                items=[verify_row(row,known,model.molecule.max_length,g,groups) for row in data]
                rows[arm,seed]=items
                # Different batching and independent numerical formula for every scored object.
                pending=[(j,t) for j,row in enumerate(data) for t in row['attempts'] if t['status']=='ok']
                for first in range(0,len(pending),113):
                    chunk=pending[first:first+113]; ix=[j for j,t in chunk]
                    z=model.encode_parents([t['parent'] for j,t in chunk])
                    pred=model.response(ctx[ix],z).double().cpu().numpy()
                    ref=target[ix].double().cpu().numpy()
                    actual=np.sqrt(np.mean((pred-ref)**2,axis=1)); recorded=[t['rmse'] for j,t in chunk]
                    np.testing.assert_allclose(actual,recorded,atol=1e-7,rtol=1e-5)
                    max_error=max(max_error,float(np.max(abs(actual-recorded))))
                num_scored+=len(pending); total+=len(data)*g['attempts']
                per_seed[name]=aggregate(items,g)
            both=[v for s in g['seeds'] for v in rows[arm,s]]
            result[arm]=aggregate(both,g)
            result[arm]['assessed_matches']=sum((controls[j]['context_id'],p) in matching for s in g['seeds']
                   for j,v in enumerate(rows[arm,s]) for p in v['selected'])
            print(arm,result[arm],flush=True)
    check(total==plan['budget'],'wrong total attempts')
    contrasts={a+'-'+b:paired_delta(rows,a,b,g,scaffolds) for a,b in [('M6','M5raw'),('M7','M6'),('M7','M7_swap')]
               +[(f'M8_{n}','M7') for n in g['islands']]}
    summary=dict(generation_lock=expected,attempts=total,verified_predictions=num_scored,max_rmse_error=max_error,
                 validation_kl=kl,per_seed=per_seed,arms=result,contrasts=contrasts,
                 scoring_code=source_hash('benchmarks/response_generation.py'),
                 note='Development only. Counts per query and seed unless archive_union. No independent efficacy claims. '
                      'Proxy comparison uses full top-k in both runs and both seeds only. KL is not an assay.')
    save(dest/'scores.json',summary)
    print('generation scores',file_hash(dest/'scores.json'),'kl',kl,flush=True)
