"""Verify full unions with a second algorithm and measure coverage at equal score counts."""
import argparse
from collections import defaultdict
import json
import gzip
from pathlib import Path

import numpy as np
import torch

from coverage_curves import indexed,extract,compare,load,save,file_hash,digest,check,sources


def dense(bits, device):
    length=np.array([len(a) for a in bits])
    x=np.zeros((len(bits),2048),dtype=np.uint8)
    x[np.repeat(np.arange(len(bits)),length),np.concatenate(bits)]=1
    check(np.array_equal(length,x.sum(1)), 'nonunique fingerprint bit')
    return torch.as_tensor(x,device=device,dtype=torch.float16)


def intersections(batch,ref,ref_sizes,device):
    # 0/1 inputs; every dot and intermediate sum is an integer <= 2048 (exact in FP16).
    x=dense(batch,device); both=(x@ref).int()
    union=x.sum(1,dtype=torch.int32)[:,None]+ref_sizes[None,:]-both
    # floor(10*T) >= k iff 10*intersection >= k*union (including boundary ties).
    return torch.div(both*10,union,rounding_mode='floor').byte().cpu().numpy()


def same_budget(paths,primary,dpb,plan):
    j=plan['cfg']['joint'];stats={};q_total=len(plan['prompt_ids']);a,b=dpb
    for cap in ['first100','matched_min','pairwise_256_64']:
        arms=[64,256] if cap=='pairwise_256_64' else j['groups']
        table={p:[] for p in arms};each=[]
        for seed in j['seeds']:
            for q in range(q_total):
                init=paths['initial',q,seed]; k=min(len(paths[f'joint_{p}',q,seed]) for p in arms)
                if cap=='first100':k=100
                start=0
                for _,hit in init:start|=hit
                for p in arms:
                    series=paths[f'joint_{p}',q,seed];check(len(series)>=k,'insufficient denominator')
                    mask=start
                    for _,hit in series[:k]:mask|=hit
                    calls=len(init)+k;points=mask.bit_count()
                    row=dict(seed=seed,q=q,groups=p,new_calls=k,calls=calls,attempt_prefix=series[k-1][0]+1,
                             covered=points,fraction=points/(b-a))
                    table[p].append(row);each.append(row)
        pre={p:np.array([np.mean([v['fraction'] for v in arr if v['q']==q]) for q in range(q_total)]) for p,arr in table.items()}
        means={p:{key:float(np.mean([v[key] for v in arr])) for key in ('calls','new_calls','attempt_prefix','covered','fraction')}
               for p,arr in table.items()}
        stats[cap]=dict(rows=each,summary=means,contrast={str(p)+'-'+str(arms[0]):compare(pre[p]-pre[arms[0]]) for p in arms[1:]})
    return stats


def verify(out,expected,device):
    check(file_hash(out/'curves.json')==expected,'unexpected curves')
    curves=load(out/'curves.json'); r=curves['references'];plan,cols,bits=sources(out,r)
    check(file_hash(out/'locked.json')==curves['search'] and curves['code']==file_hash(Path(__file__).with_name('coverage_curves.py')),
          'unmatched analysis code')
    for name,sha in zip(('single_details','joint_details'),curves['details']):
        check(file_hash(out/(name+'.json'))==sha,'stale detailed results')
    pre=load(out/'isolated_precheck.json') if (out/'isolated_precheck.json').exists() else None
    if pre is not None:
        check(pre['curves']==curves['unions'] and pre['solo']==curves['solo'] and
              digest(load(out/'single_details.json'))==pre['rows_digest'],'precheck changed')
    seal=load(out/'locked.json')['logs'];ref=dense(bits,device).T.contiguous();sizes=ref.sum(0,dtype=torch.int32)
    cuts=plan['cfg']['coverage']['tanimoto']; thresholds=[int(round(c*10)) for c in cuts]
    check(all(k/10==c for k,c in zip(thresholds,cuts)),'requires decimal tenths')
    primary=plan['cfg']['coverage']['primary'];floor=int(round(primary*10));left,right=cols['dpb']
    calls=0;count=0;prefix=defaultdict(list);isol=defaultdict(int);unique=defaultdict(set)
    snapshots={};union=defaultdict(int);blocks=0;total_hits=0
    for tag in ('single_128','single_1024','single_4096','initial',*[f'joint_{p}' for p in plan['cfg']['joint']['groups']]):
        check(file_hash(out/(tag+'.index.json'))==curves['indices'][tag],'changed index')
        batch=[];per=0
        def flush():
            nonlocal blocks,total_hits
            flat=[event[1] for row in batch for event in row[5]]
            arr=intersections(flat,ref,sizes,device) if flat else None
            offset=0
            for row in batch:
                q,s,start,leaders,counts,events,bitmaps=row
                endpoint=start+sum(counts.values());raw=arr[offset:offset+len(events)] if events else None
                top=raw.max(0) if events else np.zeros(len(bits),'u1');blocks+=1
                for k,bitmap in zip(thresholds,bitmaps,strict=True):
                    flags=np.packbits(top>=k,bitorder='little').tobytes()
                    check(flags.hex()==bitmap,'independent threshold bitmap mismatch')
                if tag.startswith('single'):
                    mask=int.from_bytes(np.packbits(top[left:right]>=floor,bitorder='little').tobytes(),'little')
                    isol[q,s]|=mask
                    if endpoint in (128,1024,4096):
                        union[endpoint,q]|=isol[q,s]
                else:
                    if events:
                        batch_bits=np.packbits(raw[:,left:right]>=floor,axis=1,bitorder='little')
                        for event,vec in zip(events,batch_bits,strict=True):
                            key=tag,q,s;parent=event[2]
                            check(parent not in unique[key] and (tag=='initial' or parent not in unique['initial',q,s]),
                                  'incorrect deduplication')
                            unique[key].add(parent);mask=int.from_bytes(vec.tobytes(),'little')
                            prefix[key].append((event[0],mask));total_hits+=mask.bit_count()
                            union[key]|=mask
                    if tag!='initial' and endpoint in plan['cfg']['joint']['checkpoints']:
                        snapshots[int(tag.split('_')[1]),q,s,endpoint]=(union[tag,q,s]|union['initial',q,s]).bit_count()
                offset+=len(events)
            check(offset==len(flat),'mismatched batch')
        with gzip.open(out/(tag+'.jsonl.gz'),'rt',encoding='utf8') as stream:
            for row,raw in zip(indexed(out,tag,seal,r,cuts),map(json.loads,stream),strict=True):
                check(row[:4]==raw[:4],'event stream drift')
                accepted=[[row[2]+i,*t[2:]] for i,t in enumerate(raw[4]) if t[0]=='ok']
                check(accepted==[[t[0],*t[2:]] for t in row[5]],'missing accepted event')
                calls+=len(accepted);count+=len(raw[4]);per+=len(accepted);batch.append(row)
                if per>=384 or len(batch)>=128:flush();batch=[];per=0
            if batch:flush()
        print('verified',tag,calls,count,flush=True)
    check(calls==curves['physical_calls'] and count==plan['budget']['physical'],'missing draws')
    for v in load(out/'joint_details.json'):
        p,q,s,end=(v[k] for k in ('p','query','seed','budget'))
        n=union['initial',q,s].bit_count() if end==2048 else snapshots[p,q,s,end]
        check(abs(n-v['dpb_0.4']*(right-left))<1.e-9,'incorrect joint union')
    iso={};comparisons={}
    for u in curves['unions']:
        if u['panel']=='dpb' and u['cut']==primary and u['total']==32768:
            iso[u['groups']]=np.array([union[u['per_island'],q].bit_count()/(right-left) for q in range(8)])
            np.testing.assert_allclose(iso[u['groups']],u['by_query'],atol=1.e-14,rtol=0)
    for p in (8,32):comparisons[f'256-{p}']=compare(iso[256]-iso[p])
    matched=same_budget(prefix,primary,cols['dpb'],plan)
    for label,item in matched.items():print(label,item['summary'],item['contrast'].get('256-0',item['contrast'].get('256-64')))
    result=dict(curves=expected,code=file_hash(__file__),events=calls,sim_pairs=calls*len(bits),draws=count,blocks=blocks,
                method='independent dense integer intersections and exact threshold comparisons; all 5 bitmaps per round',
                equal_score_prefix=matched,restart_contrasts=comparisons,posthoc=True)
    save(out/'verify.json',result);print('audit',file_hash(out/'verify.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    args=p.parse_args();verify(args.out,args.expected,args.device)
