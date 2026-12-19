"""Bounded local structural-coverage experiment. R1 weights and budgets are untouched."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from rdkit import rdBase

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pddgen.data.artifacts import file_hash,save
from pddgen.evaluation.chemistry import rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest
from pddgen.models import grammar
from pddgen.models.response_prior import ResponsePrior,functional_loss
from pddgen.models.search import Elite
from pddgen.training.fit import runtime
from pddgen.training.response_function import locked,reload_arm,CONFIG,FIT
from pddgen.training.response_generation import (classify,generation_code,public_queries,
                                                query_parameters,update_leaders)

SETTINGS=ROOT/'configs/experiments/coverage_sciplex_r2.json'
R1=ROOT/'runs/response_sciplex_r1'


def budget(cfg):
    iso,j=cfg['isolation'],cfg['joint']
    w=iso['batch_width']; steps=iso['continue_at']; n=len(cfg['prompt_indices'])
    check(n==8 and len(set(cfg['prompt_indices']))==n and all(type(i) is int and i>=0 for i in cfg['prompt_indices']),
          'invalid prompt indices')
    check(steps==[[0,256],[128,32],[1024,8]] and w==32 and iso['checkpoints']==[32,64,128,256,512,1024,2048,4096],
          'unregistered continuation design')
    counts=[(end-start)*size*n for (start,size),end in zip(steps,[x[0] for x in steps[1:]]+[max(iso['checkpoints'])])]
    check(j['groups']==[0,1,4,16,64,256] and j['initial']==2048 and j['round_width']==256 and j['feedback_rounds']==24,
          'unregistered joint design')
    check(len(set(j['seeds']))==len(j['seeds'])==2 and cfg['decoder_batch']==1024,'unexpected draw count')
    per=j['initial']+j['round_width']*j['feedback_rounds']; draws=len(j['seeds'])*n
    shared=j['initial']*draws*(len(j['groups'])-1)
    logical=sum(counts)+draws*per*len(j['groups'])
    check(logical==cfg['logical_ceiling']==1474560,'unexpected logical budget')
    return dict(isolated=sum(counts),joint=draws*per*len(j['groups']),logical=logical,
                physical=logical-shared,joint_per_trajectory=per)


def load_model(cfg,device):
    base,fit=locked(R1,cfg['base']); r=R1/'generation'
    check(file_hash(r/'locked.json')==cfg['generation'],'changed R1 generation')
    gen=load(r/'locked.json'); plan=load(r/'plan.json')
    check(file_hash(r/'plan.json')==gen['plan'] and plan['base']==cfg['base'] and
          generation_code()==plan['code'] and file_hash(r/'prior.pt')==gen['prior'],'changed R1 inputs')
    check(plan['env']['rdkit']==rdkit_version() and plan['env']['torch']==str(torch.__version__), 'environment drift')
    g=plan['cfg']; check(g==base['config']['generation'],'configuration drift')
    model=reload_arm(R1,base,fit,g['source'],g['source_seed'],device)
    prior=ResponsePrior(model.head.genes,model.head.contexts,model.molecule.latent_dim,g['prior_width'])
    prior.load_state_dict(torch.load(r/'prior.pt',map_location='cpu',weights_only=True));prior.eval().to(device)
    val=load(FIT/'validation.json');check(digest(val)==load(CONFIG)['fold_sha256']['validation'],'validation changed')
    q=public_queries(val,base['old_config']['inference']['generation_dose'])
    check(digest(q)==plan['queries'],'prompt drift')
    strata=defaultdict(list)
    for i,v in enumerate(q):strata[digest([v['x'],v['dt']])].append(i)
    take=[j for _,group in sorted(strata.items()) for j in sorted(group,key=lambda i:digest(['coverage-R2',q[i]['qid']]))[:4]]
    check(take==cfg['prompt_indices'],'unmatched query sample')
    params=tuple(x[take] for x in query_parameters(model,prior,q)[:4])
    return model,params,g,[q[i]['qid'] for i in take]


@dataclass
class State:
    query: int
    stream: int
    groups: int
    leaders: list=field(init=False)
    visited: set=field(default_factory=set)
    archive: list=field(default_factory=list)
    depth: dict=field(default_factory=dict)
    attempts: int=0

    def __post_init__(self):
        self.leaders=[None]*self.groups

    def branch(self,groups):
        # Fork only after the common non-adaptive initialization. Elites are immutable here.
        result=State(self.query,self.stream,groups, self.visited.copy(), self.archive.copy(),self.depth.copy(),self.attempts)
        result.reselect(self.archive)
        return result

    def reselect(self,fresh):
        if not self.groups:return
        for item in fresh:
            slot=item.index%self.groups
            if self.leaders[slot] is None or item.loss<self.leaders[slot].loss:self.leaders[slot]=item
        update_leaders(self.archive,self.leaders)


def generator(device,seed):
    return torch.Generator(device=device).manual_seed(int(digest(seed)[:15],16))


def decode(model,params,states,width,stream,options,chunk):
    ctx,target,mu,std=params;device=mu.device
    check(all(s.attempts==states[0].attempts and (not s.groups or width%s.groups==0) for s in states),'round drift')
    # Each row receives an independent slice of the same deterministic random stream.
    # Arms re-use the entire slice, including decoder noise. Distinct rounds are keyed separately.
    idx=torch.tensor([s.query for s in states],device=device)
    noise=torch.randn((len(states),width,mu.size(1)),generator=generator(device,[stream,'latent']),device=device)
    z=mu[idx,None]+std[idx,None]*noise
    for i,state in enumerate(states):
        for j,lead in enumerate(state.leaders):
            if lead is not None:
                z[i,j::state.groups]=lead.action+options['radius']*noise[i,j::state.groups]
    raw=[]
    for i,block in enumerate(z.flatten(0,1).split(chunk)):
        raw.extend(grammar.generate(model.molecule,block,temperature=options['temperature'],
                                    generator=generator(device,[stream,'decoder',i])))
    check(len(raw)==len(states)*width,'lost attempts')
    return raw


def advance(model,params,states,width,stream,options,chunk,handle):
    raw=decode(model,params,states,width,stream,options,chunk)
    ctx,target=params[:2];pending=[]; records=[]; pools=[[] for _ in states]
    for k,text in enumerate(raw):
        i,pos=divmod(k,width);s=states[i]
        status,parent,scaffold=classify(text)
        item=[status,text]
        records.append(item)
        if parent is None:continue
        if parent in s.visited:
            item[0]='duplicate';continue
        s.visited.add(parent)
        if len(parent)>model.molecule.max_length:
            item[0]='length';continue
        pending.append((i,pos,parent,scaffold,item))
    for start in range(0,len(pending),256):
        batch=pending[start:start+256];ix=[states[t[0]].query for t in batch]
        action=model.encode_parents([t[2] for t in batch]); pred=model.response(ctx[ix],action)[:,None]
        loss=functional_loss(pred,target[ix,None],torch.ones_like(pred,dtype=torch.bool),torch.ones_like(pred[:,:,0])).sqrt()
        check(torch.isfinite(loss).all(),'nonfinite score')
        for j,((i,pos,parent,scaffold,item),err) in enumerate(zip(batch,loss.tolist(),strict=True)):
            s=states[i];index=s.attempts+pos
            lead=s.leaders[index%s.groups] if s.groups else None
            depth=0 if lead is None else 1+s.depth[lead.index]
            s.depth[index]=depth
            pools[i].append(Elite(action[j].clone(),err,scaffold,index,False))
            item[0]='ok';item.extend((parent,scaffold,err,depth))
    for i,s in enumerate(states):
        leader_ids=[None if t is None else t.index for t in s.leaders]
        s.archive.extend(pools[i]);s.reselect(pools[i])
        record=[s.query,s.stream,s.attempts,leader_ids,records[i*width:(i+1)*width]]
        handle.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
        s.attempts+=width
    return len(raw),len(pending)


@torch.no_grad()
def run(out,device):
    cfg=load(SETTINGS);sizes=budget(cfg);env=runtime(device,cfg['isolation']['seed'])
    model,params,g,ids=load_model(cfg,device);n=len(ids)
    out.mkdir(exist_ok=False,parents=True)
    plan=dict(cfg=cfg,budget=sizes,source=file_hash(__file__),env=env,prompt_ids=ids,
              temperature=g['temperature'],radius=g['radius'],latent=model.molecule.latent_dim)
    save(out/'plan.json',plan);print('plan',file_hash(out/'plan.json'),sizes,flush=True)
    logs={};begin=monotonic()
    def stage(tag,states,width,until,kind):
        start=monotonic();path=out/(tag+'.jsonl.gz');draws=calls=0;first=states[0].attempts
        with path.open('xb') as fh,gzip.open(fh,'wt',encoding='utf8',compresslevel=1) as log:
            while states[0].attempts<until:
                stream=['coverage-R2',kind,states[0].attempts]
                a,b=advance(model,params,states,width,stream,g,cfg['decoder_batch'],log)
                draws+=a;calls+=b
                if (states[0].attempts-first)%(width*16)==0:
                    print(tag,states[0].attempts,draws,calls,round(monotonic()-start,1),flush=True)
        check(all(x.attempts==until for x in states) and draws==(until-first)*len(states),'incomplete stage')
        entry=dict(hash=file_hash(path),count=len(states),width=width,start=first,end=until,
                   draws=draws,calls=calls,seconds=monotonic()-start)
        logs[tag]=entry;save(out/(tag+'.json'),entry);print('sealed',tag,entry,flush=True)
    with rdBase.BlockLogs():
        iso=cfg['isolation'];j=cfg['joint']
        states=[State(q,i,1) for q in range(n) for i in range(256)]
        for (start,keep),end in zip(iso['continue_at'],[128,1024,4096],strict=True):
            states=[s for s in states if s.stream<keep]
            stage('single_'+str(end),states,iso['batch_width'],end,['isolated',iso['seed']])
        del states
        common=[State(q,seed,0) for seed in j['seeds'] for q in range(n)]
        stage('initial',common,j['initial'],j['initial'],['joint',j['seeds']])
        for p in j['groups']:
            states=[s.branch(p) for s in common]
            stage('joint_'+str(p),states,j['round_width'],sizes['joint_per_trajectory'],['joint',j['seeds']])
    check(sum(v['draws'] for v in logs.values())==sizes['physical'],'physical budget drift')
    check(file_hash(__file__)==plan['source'] and cfg==load(SETTINGS),'changed protocol')
    save(out/'locked.json',dict(plan=file_hash(out/'plan.json'),logs=logs,seconds=monotonic()-begin))
    print('coverage lock',file_hash(out/'locked.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu');args=p.parse_args();run(args.out,args.device)
