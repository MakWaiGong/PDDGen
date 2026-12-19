"""Bounded development pilot. No test records; no generated response is an assay."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from time import monotonic

import numpy as np
import torch
from rdkit import Chem, rdBase

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.validation import check, digest
from ..models import grammar
from ..models.response_prior import ResponsePrior, functional_loss, posterior_kl
from ..models.search import Elite, select
from .fit import runtime
from .response_function import Design, inputs, locked, reload_arm, save_state


def generation_code():
    return source_hash('training/response_generation.py','models/response_prior.py','models/grammar.py',
                       'models/search.py','evaluation/chemistry.py')


def validate_budget(cfg):
    n, n0, width, islands = (cfg[k] for k in ('attempts','initial','round_size','islands'))
    check(all(type(v) is int and v > 0 for v in (n,n0,width,cfg['top_k'],*islands))
          and cfg['top_k']<=n and n>n0 and (n-n0)%width==0 and n<=128 and n0==width,
          'development budget must have equal complete rounds, up to 128 attempts')
    check(len(set(islands))==len(islands)>0 and all(width%p==0 for p in islands), 'unbalanced islands')
    check(cfg['radius']>0 and cfg['temperature']>0 and cfg['prior_steps']>0 and cfg['seeds']
          and len(cfg['seeds'])==len(set(cfg['seeds'])), 'invalid pilot')


def learn_prior(model, tr, cfg, device):
    """Use all training records, weighting parent-condition combinations equally.

    Alternate singleton and multi-observation queries. The latter pool actual observed
    conditions of one training molecule only; absent observations have zero weight.
    """
    prior = ResponsePrior(model.head.genes,model.head.contexts,model.molecule.latent_dim,cfg['prior_width']).to(device)
    opt = torch.optim.AdamW(prior.parameters(),lr=cfg['prior_lr'])
    context=model.context(tr.x,tr.dt)
    y=tr.delta/model.scale
    mu,lv=model.molecule.encode(model.molecule.tokenize(tr.names))
    mask=torch.ones_like(y,dtype=torch.bool)
    count = 2 * len(tr.keys)
    indices=torch.zeros((len(tr.names),count),dtype=torch.long,device=device)
    weight=y.new_zeros(indices.shape)
    for (i,c),rs in tr.replicates.items():
        for j,idx in enumerate(rs.values()):
            indices[i,2*c+j]=idx
            weight[i,2*c+j]=1./len(rs)
    curve=[]
    for step in range(cfg['prior_steps']):
        if step%2:
            params=prior(context[indices],y[indices],mask[indices],weight)
            loss=posterior_kl(mu,lv,*params).mean()
        else:
            params=prior(context[:,None],y[:,None],mask[:,None],torch.ones_like(y[:,:1]))
            loss=(posterior_kl(mu[tr.i],lv[tr.i],*params)*tr.weights).sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(prior.parameters(),5.,error_if_nonfinite=True)
        opt.step();curve.append(loss.item())
    return prior.eval().requires_grad_(False),curve


def public_queries(rows, dose):
    """Separate development prompts. Never pass parent or replicate 2 data to the sampler."""
    queries=[]; within=defaultdict(list)
    for row in rows:
        if row['replicate']!='rep1' or row['dose_nm']!=dose:
            continue
        key=digest([row['baseline'],row['dose_nm'],row['time_h']])
        within[key].append(len(queries))
        queries.append(dict(qid=digest(['dev',row['treatment_ids_sha256']]),x=row['baseline'],
                            dt=[row['dose_nm'],row['time_h']],target=(np.array(row['observed'])-row['baseline']).tolist()))
    check(queries and len({r['qid'] for r in queries})==len(queries),'empty or duplicated query')
    for group in within.values():
        check(len(group)>1,'no matched prompt')
        order=sorted(group,key=lambda j:queries[j]['qid'])
        for idx,other in zip(order,order[1:]+order[:1]):
            queries[idx]['other']=other
    return queries


def query_parameters(model,prior,queries):
    device=model.scale.device
    x,dt,t=[torch.tensor([r[key] for r in queries],device=device,dtype=torch.float32) for key in ('x','dt','target')]
    other=torch.tensor([r['other'] for r in queries],device=device)
    check(torch.equal(x,x[other]) and torch.equal(dt,dt[other]) and
          torch.all(other!=torch.arange(len(x),device=device)), 'mismatch context')
    ctx=model.context(x,dt)
    mu,lv=prior(ctx[:,None],t[:,None]/model.scale,torch.ones_like(t[:,None],dtype=torch.bool),torch.ones_like(t[:,:1]))
    return ctx,t,mu,(0.5*lv).exp(),other


@lru_cache(16384)
def classify(text):
    if text is None:
        return 'empty',None,None
    info=describe_smiles(text)
    if not info:
        return ('syntax' if Chem.MolFromSmiles(text,sanitize=False) is None else 'chemistry'),None,None
    return 'valid',info['parent_id'],info['scaffold_id']


def streams(seed, round_id, device):
    return [torch.Generator(device=device).manual_seed(int(digest(['response-pilot',seed,round_id,purpose])[:15],16))
            for purpose in ('proposal','decoder')]


def update_leaders(archive, leaders):
    """Migrate only to empty/repeated-scaffold islands; do not clone within a round."""
    used=set(); replacements=[]
    for i,lead in enumerate(leaders):
        if lead is None or not lead.scaffold or lead.scaffold in used:
            replacements.append(i)
        else:
            used.add(lead.scaffold)
    for candidate in select(archive,len(leaders)):
        if replacements and candidate.scaffold and candidate.scaffold not in used:
            leaders[replacements.pop(0)] = candidate
            used.add(candidate.scaffold)


def plans(cfg):
    return [('M5raw',0),('M6',0),('M7',0),('M7_swap',0)]+[(f'M8_{n}',n) for n in cfg['islands']]


@torch.no_grad()
def trial(model,params,cfg,seed,arm,islands,known):
    """Independent trajectories vectorised across validation queries, no cross-query migration."""
    ctx,target,mu,sd,other=params
    device=target.device
    n,width,k=cfg['attempts'],cfg['round_size'],cfg['top_k']
    count=len(ctx); dim=model.molecule.latent_dim
    if arm=='M7_swap':
        mu,sd=mu[other],sd[other]
    ledgers=[[] for _ in range(count)];archives=[[] for _ in range(count)]
    leaders=[[None]*islands for _ in range(count)]
    seen=[set() for _ in range(count)]; stats=[[] for _ in range(count)]
    for r in range(n//width):
        noise_gen,token_gen=streams(seed,r,device)
        noise=torch.randn((count,width,dim),generator=noise_gen,device=device)
        proposal=noise if arm in ('M5raw','M6') else mu[:,None]+sd[:,None]*noise
        if islands and r:
            for q,row in enumerate(leaders):
                for j,leader in enumerate(row):
                    if leader is not None:
                        proposal[q,j::islands]=leader.action+cfg['radius']*noise[q,j::islands]
        z=proposal.flatten(0,1)
        options=dict(temperature=cfg['temperature'],generator=token_gen)
        raw=(model.molecule.generate(z,**options) if arm=='M5raw' else grammar.generate(model.molecule,z,**options))
        check(len(raw)==count*width,'decoder changed the denominator')
        pending=[]
        for j,text in enumerate(raw):
            q,pos=divmod(j,width)
            status,parent,scaffold=classify(text)
            item=dict(raw=text,status=status)
            ledgers[q].append(item)
            if parent is None:
                continue
            item.update(parent=parent,scaffold=scaffold,known=parent in known)
            if parent in seen[q]:
                item['status']='duplicate';continue
            seen[q].add(parent)
            if len(parent)>model.molecule.max_length:
                item['status']='length';continue
            pending.append((q,pos,item))
        for start in range(0,len(pending),256):
            chunk=pending[start:start+256]
            indices=torch.tensor([q for q,_,_ in chunk],device=device)
            z=model.encode_parents([item['parent'] for _,_,item in chunk])
            y=model.response(ctx[indices],z)[:,None]
            # All comparisons, including swapped generation, use the original target.
            err=functional_loss(y,target[indices,None],torch.ones_like(y,dtype=torch.bool),
                                torch.ones_like(y[:,:,0])).sqrt()
            for j,((q,pos,item),loss) in enumerate(zip(chunk,err.tolist(),strict=True)):
                check(np.isfinite(loss),'invalid score')
                item.update(status='ok',rmse=loss)
                e=Elite(z[j].clone(),loss,item['scaffold'],r*width+pos,False)
                archives[q].append(e)
                if islands:
                    p=pos%islands; current=leaders[q][p]
                    if current is None or e.loss<current.loss:
                        leaders[q][p]=e
        for q,archive in enumerate(archives):
            if islands:
                update_leaders(archive,leaders[q])
            a=Counter(i%islands for i,item in enumerate(ledgers[q][-width:]) if islands and item['status']=='ok')
            stats[q].append(dict(end=(r+1)*width,scored=len(archive),active=len(a),
                                 effective=sum(a.values())**2/sum(x*x for x in a.values()) if a else None,
                                 distinct_scaffolds=len({x.scaffold for x in archive if x.scaffold}),
                                 leader_count=sum(v is not None for v in leaders[q])))
    for q,archive in enumerate(archives):
        for j,elite in enumerate(select(archive,k),1):
            ledgers[q][elite.index]['rank']=j
    return [dict(arm=arm,seed=seed,query=q,attempts=row,rounds=stats[q]) for q,row in enumerate(ledgers)]


def generate(out,expected,dest,device):
    plan,lock=locked(out,expected)
    cfg,old,train,valid,_=inputs()
    g=cfg['generation']; validate_budget(g)
    env=runtime(device,g['source_seed'])
    check(rdkit_version()==old['rdkit'],'RDKit changed')
    model=reload_arm(out,plan,lock,g['source'],g['source_seed'],device)
    tr=Design(train,device); known=set(tr.names)
    q=public_queries(valid,old['inference']['generation_dose'])
    check(len(q)==45,'wrong development cohort')
    dest.mkdir(parents=True,exist_ok=False)
    run_plan=dict(base=expected,env=env,code=generation_code(),cfg=g,queries=digest(q),n=len(q),
                  arms=plans(g),grammar_train_covered=sum(grammar.accepts(m) for m in known),
                  train_parents=len(known),budget=len(plans(g))*len(g['seeds'])*len(q)*g['attempts'])
    save(dest/'plan.json',run_plan)
    prior,curve=learn_prior(model,tr,g,device)
    prior_hash=save_state(dest/'prior.pt',prior)
    params=query_parameters(model,prior,q)
    logs={}
    with rdBase.BlockLogs():
        for seed in g['seeds']:
            first=None
            for arm,islands in plans(g):
                classify.cache_clear();begin=monotonic()
                rows=trial(model,params,g,seed,arm,islands,known)
                initial=digest([[t['raw'] for t in row['attempts'][:g['initial']]] for row in rows])
                if arm=='M7':first=initial
                if islands:check(first==initial,'unmatched starting pool')
                path=dest/f'{arm}_{seed}.jsonl'
                with path.open('x',encoding='utf8') as stream:
                    for row in rows:
                        print(json.dumps(row,allow_nan=False,separators=(',',':')),file=stream)
                logs[path.name]=dict(sha256=file_hash(path),initial=initial,seconds=monotonic()-begin)
                print(path.name,Counter(t['status'] for row in rows for t in row['attempts']),flush=True)
    check(generation_code()==run_plan['code'], 'generation code changed during run')
    save(dest/'locked.json',dict(plan=file_hash(dest/'plan.json'),prior=prior_hash,kl=curve,logs=logs))
    print('locked generation',file_hash(dest/'locked.json'),flush=True)
