"""Compute actual coverage unions, ancestry and overlap on the sealed structural panels."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import copy
import gzip
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np
from coverage_index import sources,file_hash,load,save,check,digest


def mean(x):
    return float(np.mean(x)) if len(x) else None


def fingerprint(v):
    b=0
    for i in v:b |= 1<<i
    return b


def distance(x,y):
    return 1-(x&y).bit_count()/(x|y).bit_count()


def next_leaders(before,archive,new):
    """Replay using only tuple comparisons, not the training code's selection functions."""
    p=len(before); winners=before.copy()
    if p==0:return winners
    for i in new:
        j=i%p
        if winners[j] is None or archive[i][0]<archive[winners[j]][0]:winners[j]=i
    holes=[];used=set()
    for j,i in enumerate(winners):
        s=None if i is None else archive[i][1]
        if not s or s in used:holes.append(j)
        else:used.add(s)
    if holes:
        unique={}
        for i in sorted(archive,key=lambda k:(archive[k][0],k)):
            sc=archive[i][1]
            if sc:unique.setdefault(sc,i)
            if len(unique)==p:break
        for j,i in zip(holes,(i for s,i in unique.items() if s not in used)):
            winners[j]=i
    return winners


class Track:
    def __init__(self,p,cuts):
        self.p=p; self.leaders=[None]*p; self.masks=[0]*len(cuts)
        self.archive={}; self.parents=set();self.scaffolds=set();self.totals=Counter()
        self.founder=None;self.dist=[];self.edge=[];self.rounds=[];self.steps=0

    def fork(self,p):
        t=copy.deepcopy(self);t.p=p
        t.leaders=next_leaders([None]*p,t.archive,t.archive)
        return t

    def add(self,row):
        q,s,first,leaders,counts,events,bits=row
        check(first==self.steps and leaders==self.leaders,'changed father, order or migration')
        width=sum(counts.values());check(self.p==0 or width%self.p==0,'inconsistent slots')
        self.steps+=width;self.totals.update(counts)
        self.masks=[a|int.from_bytes(bytes.fromhex(b),'little') for a,b in zip(self.masks,bits,strict=True)]
        check(all(a&b==b for a,b in zip(self.masks,self.masks[1:])), 'non-nested thresholds')
        if leaders and self.p==1 and self.founder is None and leaders[0] is not None:
            self.founder=leaders[0]
        new=[];slot_counts=Counter();n_parented=0;good=set()
        for idx,fp,parent,sc,loss,depth in events:
            check(first<=idx<self.steps and parent not in self.parents and idx not in self.archive,'duplicate event')
            slot=idx%self.p if self.p else None
            lead=leaders[slot] if self.p else None
            check(depth==(0 if lead is None else self.archive[lead][2]+1),'wrong depth')
            root=idx if lead is None else self.archive[lead][3]; x=fingerprint(fp)
            self.archive[idx]=(loss,sc,depth,root,x);self.parents.add(parent);new.append(idx)
            if sc:self.scaffolds.add(sc)
            if self.p:slot_counts[slot]+=1
            if lead is not None:
                n_parented+=1;good.add(slot)
                if self.p==1:
                    self.edge.append(distance(x,self.archive[lead][4]))
                    if root==self.founder:self.dist.append(distance(x,self.archive[root][4]))
        check(len(events)==counts.get('ok',0),'missing new scores')
        if first:
            lead_count=sum(x is not None for x in leaders)
            effective=(len(events)**2/sum(x*x for x in slot_counts.values())) if slot_counts else 0.
            previous=self.rounds[-1]['start'] if self.rounds else 0
            fresh=sum(x is not None and x>=previous for x in leaders)
            self.rounds.append(dict(start=first,occupied=lead_count,productive=len(good),fresh=fresh,
                                    effective=effective,parented=n_parented,scored=len(events),
                                    inherited_attempts=width*lead_count//self.p if self.p else 0))
        self.leaders=next_leaders(leaders,self.archive,new)

    def snapshot(self,panels):
        total=len(self.archive);lhs=self.rounds
        row=dict(scored=total,scaffolds=len(self.scaffolds),unique=total+self.totals['length'],
                 duplicates=self.totals['duplicate'],rounds=len(lhs),
                 max_depth=max((a[2] for a in self.archive.values()),default=None),
                 best_depth=self.archive[min(self.archive,key=lambda j:(self.archive[j][0],j))][2] if total else None,
                 radius90=float(np.quantile(self.dist,.9)) if self.dist else None,
                 step50=float(np.median(self.edge)) if self.edge else None,founder_descendants=len(self.dist),
                 founder_close=(sum(d<=.6 for d in self.dist)/len(self.dist)) if self.dist else None,
                 occupied_rounds=sum(t['occupied'] for t in lhs)/self.p if self.p else None,
                 productive_rounds=sum(t['productive'] for t in lhs)/self.p if self.p else None,
                 fresh_rounds=sum(t['fresh'] for t in lhs)/self.p if self.p else None,
                 mean_effective=mean([t['effective'] for t in lhs]) if self.p else None,
                 initial_occupied=lhs[0]['occupied'] if lhs and self.p else None,
                 inherited=sum(t['inherited_attempts'] for t in lhs),parented=sum(t['parented'] for t in lhs))
        for k,(names,scaffolds) in panels.items():
            row[k+'_exact']=len(names&self.parents);row[k+'_scaffold']=len(scaffolds&self.scaffolds)
        return row


def indexed(out,tag,seal,reference,cutoffs):
    file=out/(tag+'.index.gz'); receipt=load(out/(tag+'.index.json'))
    check(file_hash(file)==receipt['index'] and file_hash(Path(__file__).with_name('coverage_index.py'))==receipt['code']
          and receipt['reference']==reference and receipt['cuts']==cutoffs and receipt['source']==seal[tag]['hash'] and
          file_hash(out/(tag+'.jsonl.gz'))==receipt['source'] and file_hash(out/(tag+'.json'))==receipt['stage'] and
          load(out/(tag+'.json'))==seal[tag], 'mismatched stage: '+tag)
    n=0;total=Counter()
    with gzip.open(file,'rt',encoding='utf8') as stream:
        for row in map(json.loads,stream):
            check(len(row)==7 and sum(row[4].values())==seal[tag]['width'],'wrong index schema')
            n+=1;total.update(row[4]);yield row
    check(n*seal[tag]['width']==seal[tag]['draws'] and total==receipt['totals'] and total['ok']==seal[tag]['calls'],
          'stage count mismatch')


def stats(rows):
    summary={}
    for key in rows[0]:
        vals=[r[key] for r in rows if r[key] is not None]
        summary[key]=dict(mean=mean(vals),median=float(np.median(vals)) if vals else None,n=len(vals))
    return summary


def extract(mask,left,right):
    return (mask>>left)&((1<<(right-left))-1)


def union_curve(vectors,nref,grid,perms):
    """Without replacement: exact mean of all random P-subsets. Bootstrap is not needed."""
    n=len(vectors);grid=[p for p in grid if p<=n]
    check(n==grid[-1] and min(grid)==1,'incomplete union grid')
    dense=np.unpackbits(np.frombuffer(b''.join(v.to_bytes((nref+7)//8,'little') for v in vectors),dtype=np.uint8)
                        .reshape(n,-1),axis=1,bitorder='little')[:,:nref]
    hits=np.bincount(dense.sum(0,dtype=np.int32),minlength=n+1)
    coverage={};previous=0.
    for p in grid:
        prob=[1.-comb(n-k,p)/comb(n,p) if n-k>=p else 1. for k in range(n+1)]
        value=float(hits@prob)/nref
        coverage[p]=dict(mean=value,marginal=value-previous);previous=value
    # Direct union at both ends, plus order sensitivity for intermediate P.
    check(abs(coverage[1]['mean']-sum(v.bit_count() for v in vectors)/(n*nref))<1.e-12,'inconsistent P=1')
    running=0
    for v in vectors:running|=v
    check(abs(coverage[n]['mean']-running.bit_count()/nref)<1.e-12,'union error')
    if perms is not None:
        vals=defaultdict(list);check(perms.shape[1]==n,'permutation width')
        for order in perms:
            current=0
            for p,idx in enumerate(order,1):
                current|=vectors[idx]
                if p in coverage:vals[p].append(current.bit_count()/nref)
        for p,arr in vals.items():coverage[p]['order10_90']=np.quantile(arr,[.1,.9]).tolist()
    return coverage


def isolated(out,seal,reference,plan,cols,panels):
    cfg=plan['cfg'];iso=cfg['isolation'];cov=cfg['coverage'];cuts=cov['tanimoto'];rng=np.random.default_rng(cov['seed'])
    running={};samples={};solo=[];curves=[];details=[]
    for end in [128,1024,4096]:
        tag='single_'+str(end)
        keep=seal[tag]['count']//8
        running={k:v for k,v in running.items() if k[1]<keep}
        for row in indexed(out,tag,seal,reference,cuts):
            q,i=row[:2];key=(q,i)
            if key not in running:running[key]=Track(1,cuts)
            track=running[key];track.add(row)
            if track.steps not in iso['checkpoints']:continue
            snap=track.snapshot(panels)
            for j,cut in enumerate(cuts):
                for panel,(a,b) in cols.items():
                    snap[f'{panel}_{cut}']=extract(track.masks[j],a,b).bit_count()/(b-a)
            samples[key]=(snap,track.masks.copy());details.append(dict(query=q,stream=i,budget=track.steps,**snap))
            if len(samples)!=keep*8:continue
            check(all(x.steps==track.steps for x in running.values()),'unsynchronized frontier')
            budget=track.steps
            for count in sorted({8,keep}):
                rows=[v[0] for (a,b),v in samples.items() if b<count]
                solo.append(dict(budget=budget,starts=count*8,stats=stats(rows),
                                 zero_coverage=sum(r['dpb_0.4']==0 for r in rows),empty=sum(r['scored']==0 for r in rows)))
            per=defaultdict(list)
            for key_q in range(8):
                perms=np.array([rng.permutation(keep) for _ in range(cov['permutations'])])
                for panel,(a,b) in cols.items():
                    for j,cut in enumerate(cuts):
                        vectors=[extract(samples[key_q,k][1][j],a,b) for k in range(keep)]
                        stats_p=union_curve(vectors,b-a,iso['groups'],perms if cut==cov['primary'] and panel=='dpb' else None)
                        for p,t in stats_p.items():per[panel,cut,p].append(t)
            for (panel,cut,p),rows in per.items():
                v=[x['mean'] for x in rows]
                record=dict(per_island=budget,groups=p,total=budget*p,panel=panel,cut=cut,
                            mean=mean(v),minimum=min(v),maximum=max(v),by_query=v,
                            marginal=mean([x['marginal'] for x in rows]),reached=sum(a>=cov['target'] for a in v))
                if 'order10_90' in rows[0]:record['order10_90']=np.mean([x['order10_90'] for x in rows],axis=0).tolist()
                curves.append(record)
            samples={}
        check(not samples and len(running)==keep*8 and all(t.steps==end for t in running.values()),'incomplete depth run')
    return solo,curves,details


def compare(arr):
    v=np.asarray(arr,dtype='f8');n=len(v);check(n==8,'expect eight prompt means')
    flips=np.array(list(itertools.product((-1.,1.),repeat=n)))
    diff=float(v.mean()); spread=float(v.std(ddof=1)/np.sqrt(n)*2.364624251)
    return dict(delta=diff,wins=int(sum(v>0)),losses=int(sum(v<0)),by_query=v.tolist(),
                paired_t95=[diff-spread,diff+spread],sign_flip=float(np.mean(abs(flips@v/n)>=abs(diff)-1e-15)))


def joint(out,seal,reference,plan,cols,panels):
    cfg=plan['cfg'];j=cfg['joint'];cuts=cfg['coverage']['tanimoto'];initial={};details=[]
    for row in indexed(out,'initial',seal,reference,cuts):
        key=tuple(row[:2]);check(key not in initial,'repeated initialization')
        t=initial[key]=Track(0,cuts);t.add(row)
    check(len(initial)==16,'wrong joint denominator')
    for p in j['groups']:
        states={key:t.fork(p) for key,t in initial.items()}
        def snap(q,seed,t):
            d=t.snapshot(panels)
            for k,c in enumerate(cuts):
                for name,(a,b) in cols.items():d[f'{name}_{c}']=extract(t.masks[k],a,b).bit_count()/(b-a)
            details.append(dict(p=p,query=q,seed=seed,budget=t.steps,**d))
        for (q,s),t in states.items():snap(q,s,t)
        for row in indexed(out,'joint_'+str(p),seal,reference,cuts):
            q,s=row[:2];t=states[q,s];t.add(row)
            if t.steps in j['checkpoints']:snap(q,s,t)
        check(all(t.steps==max(j['checkpoints']) for t in states.values()),'unfinished joint trajectories')
    grouped=defaultdict(list)
    for d in details:grouped[d['budget'],d['p']].append(d)
    aggregate=[];contrasts=[]
    for budget in j['checkpoints']:
        for p in j['groups']:
            rows=grouped[budget,p]
            check(len(rows)==len(initial) and {(r['query'],r['seed']) for r in rows}==set(initial),'incomplete arm')
            aggregate.append(dict(budget=budget,p=p,stats=stats(rows)))
        def values(n,p,metric):
            return np.array([mean([t[metric] for t in grouped[n,p] if t['query']==q]) for q in range(8)])
        if budget==j['initial']:continue
        for p in j['groups'][1:]:
            for control in (0,1):
                if p==control:continue
                for metric in ('dpb_0.4','dpb_0.3','m7_0.4','val_0.4','scaffolds','scored','dpb_scaffold'):
                    delta=values(budget,p,metric)-values(budget,control,metric)
                    item=dict(budget=budget,p=p,control=control,metric=metric,**compare(delta))
                    if budget==max(j['checkpoints']):
                        small=j['checkpoints'][1]
                        item['growth']=compare(delta-(values(small,p,metric)-values(small,control,metric)))
                    contrasts.append(item)
    return aggregate,contrasts,details


def analyze(out,expected,reference):
    check(file_hash(out/'locked.json')==expected,'different simulation')
    plan,cols,_=sources(out,reference);lock=load(out/'locked.json'); seal=lock['logs']
    check(lock['plan']==file_hash(out/'plan.json') and sum(v['draws'] for v in seal.values())==plan['budget']['physical'],
          'simulation not complete')
    data=load(out/'references.json')
    panels={k:(set(v),{data['identity'][m][1] for m in v}-{None}) for k,v in data['panels'].items()}
    del data
    solo,curves,single_rows=isolated(out,seal,reference,plan,cols,panels)
    aggregate,contrasts,joint_rows=joint(out,seal,reference,plan,cols,panels)
    entries={k:load(out/(k+'.index.json')) for k in seal}
    results=dict(search=expected,references=reference,code=file_hash(__file__),
                 indices={k:file_hash(out/(k+'.index.json')) for k in seal},
                 pairs_verified=sum(v['independent_pairs'] for v in entries.values()),
                 worst_error=max(v['max_error'] for v in entries.values()),
                 physical_calls=sum(v['calls'] for v in seal.values()),
                 solo=solo,unions=curves,joint=aggregate,contrasts=contrasts)
    save(out/'single_details.json',single_rows);save(out/'joint_details.json',joint_rows)
    results['details']=[file_hash(out/k) for k in ('single_details.json','joint_details.json')]
    save(out/'curves.json',results)
    for d in solo:
        if d['starts']==64:print('single',d['budget'],[round(d['stats'][k]['mean'] or 0,6) for k in
            ('scored','scaffolds','dpb_0.4','m7_0.4','occupied_rounds','productive_rounds','max_depth','best_depth','radius90')])
    for d in aggregate:
        if d['budget']==8192:print('joint',d['p'],[round(d['stats'][k]['mean'] or 0,6) for k in
            ('scored','scaffolds','dpb_0.4','dpb_0.3','m7_0.4','productive_rounds','max_depth','best_depth','mean_effective')])
    print('curve digest',file_hash(out/'curves.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);p.add_argument('--references',required=True)
    args=p.parse_args();analyze(args.out,args.expected,args.references)
