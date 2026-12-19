"""Post-hoc checks only: v1 decoder transfer and a common full response panel."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch
from rdkit import rdBase
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.validation import check, digest
from pddgen.evaluation.cli import load
from pddgen.models import grammar
from pddgen.training.fit import restore
from pddgen.training.response_function import Design, OLD, inputs, locked
from pddgen.training.response_generation import classify, streams, generation_code, public_queries
from pddgen.benchmarks.response_generation import inspect_raw, paired_delta


def full_ranks(out, lock, val):
    design=Design(val,'cpu')
    n,k=len(design.names),len(design.keys)
    selected=[i for i in range(n) if all((i,c) in design.pairs for c in range(k))]
    index=np.array([[[design.replicates[i,c][r] for c in range(k)] for i in selected] for r in ('rep1','rep2')])
    scaffolds=np.array(design.scaffolds)[selected]
    a,b=design.delta.numpy().astype('f8')[index].reshape(2,len(selected),-1)
    truth=np.mean((a[:,None]-a[None])*(b[:,None]-b[None]),axis=2)
    def rank(ds):
        group=defaultdict(list)
        for j,s in enumerate(scaffolds):
            use=scaffolds!=s
            if np.ptp(ds[j,use])<=1.e-14:return None
            group[s].append(spearmanr(ds[j,use],truth[j,use]).statistic)
        return float(np.mean([np.mean(v) for v in group.values()]))
    scores=defaultdict(list);errors=[]
    for name,row in lock['results'].items():
        path=out/(name+'.npz')
        check(file_hash(path)==row['prediction'],'modified prediction')
        with np.load(path,allow_pickle=False) as f:
            profiles=f['delta'].astype('f8')[index].mean(0).reshape(len(selected),-1)
            ds=squareform(pdist(profiles)) / np.sqrt(profiles.shape[1])
            if 'coordinates' in f:
                encoded=squareform(pdist(f['coordinates'][selected]))
                errors.append(float(abs(encoded-ds).max()))
                np.testing.assert_allclose(encoded,ds,rtol=3.e-4,atol=1.e-8)
            if row['arm'] not in ('M1','M1_old'):
                scores[row['arm']].append(rank(ds))
    return dict(parents=len(selected),scaffolds=len(set(scaffolds)),max_error=max(errors),
                rank_by_seed=dict(scores),macro={k:float(np.mean(v)) for k,v in scores.items()})


@torch.no_grad()
def transfer(vae,g,count,known,folder):
    result={};w=g['round_size'];device=next(vae.parameters()).device
    for seed in g['seeds']:
        for arm in ('raw','grammar'):
            data=[[] for _ in range(count)]
            for r in range(g['attempts']//w):
                gen,dec=streams(seed,r,device)
                z=torch.randn((count,w,vae.latent_dim),generator=gen,device=device).flatten(0,1)
                args=dict(temperature=g['temperature'],generator=dec)
                texts=vae.generate(z,**args) if arm=='raw' else grammar.generate(vae,z,**args)
                check(len(texts)==count*w,'attempt budget')
                for j,text in enumerate(texts):data[j//w].append(text)
            path=folder/f'v1_{arm}_{seed}.json'
            save(path,data)
            counts=defaultdict(int); per=[]
            for block in load(path):
                seen=set();scaffolds=set();eligible=0
                for text in block:
                    status,parent,s=classify(text)
                    check(inspect_raw(text)[:3]==(status,parent,s),'raw check mismatch')
                    if arm=='grammar' and text is not None:check(grammar.accepts(text),'constraint violated')
                    counts[status]+=1
                    if parent is None or parent in seen:continue
                    seen.add(parent)
                    if len(parent)<=vae.max_length:
                        eligible+=1
                        if s:scaffolds.add(s)
                per.append(dict(unique=len(seen),scaffolds=len(scaffolds),eligible=eligible,novel=len(seen-known)))
            result[arm,seed]=dict(log=file_hash(path),totals=dict(counts),per_query=per)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--expected',required=True)
    p.add_argument('--generation-lock',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args();out=args.out;folder=out/'supplement';dest=out/'generation'
    plan,lock=locked(out,args.expected);cfg,old,train,val,_=inputs();g=cfg['generation']
    check(file_hash(dest/'locked.json')==args.generation_lock,'wrong generation run')
    gen=load(dest/'locked.json');gp=load(dest/'plan.json')
    check(file_hash(dest/'plan.json')==gen['plan'] and gp['base']==args.expected and gp['code']==generation_code(),
          'unmatched protocol')
    dose=old['inference']['generation_dose']; queries=public_queries(val,dose)
    check(digest(queries)==gp['queries'],'query order changed')
    model,meta=restore(OLD/'full',args.device)
    folder.mkdir(exist_ok=False)
    save(folder/'plan.json',dict(base=args.expected,generation=args.generation_lock,code=file_hash(__file__),
        role='post hoc; v1 decoder only; unconditional paired streams, no search, no target',
        seeds=g['seeds'],arms=['raw','grammar'],attempts=g['attempts'],batches=len(queries),v1=meta['model_sha256']))
    ranks=full_ranks(out,lock,val)
    print('complete-panel ranks',ranks,flush=True)
    with rdBase.BlockLogs():
        scored=transfer(model.molecule,g,len(queries),{r['parent_id'] for r in train},folder)
    summary={}
    for arm in ['raw','grammar']:
        items=[v for s in g['seeds'] for v in scored[arm,s]['per_query']]
        summary[arm]=dict(attempts=g['attempts']*len(items),unique=sum(t['unique'] for t in items),
                          eligible=sum(t['eligible'] for t in items),filled=sum(t['eligible']>=g['top_k'] for t in items),
                          scaffolds=float(np.mean([t['scaffolds'] for t in items])))
    rows={};scaffolds=[v['scaffold_id'] for v in val if v['dose_nm']==dose and v['replicate']=='rep1']
    for n in g['islands']:
        for s in g['seeds']:
            path=dest/f'M8_{n}_{s}.jsonl'
            check(file_hash(path)==gen['logs'][path.name]['sha256'],'changed trial')
            with path.open(encoding='utf8') as f: blocks=[json.loads(line) for line in f]
            items=[]
            for row in blocks:
                attempts=row['attempts']; top=[v['rmse'] for v in attempts if 'rank' in v]
                items.append(dict(unique=len({v['parent'] for v in attempts if 'parent' in v}),
                                  scaffolds=row['rounds'][-1]['distinct_scaffolds'],
                                  top_proxy=float(np.mean(top)) if len(top)==g['top_k'] else None))
            rows[n,s]=items
    diff={str(n)+'-1':paired_delta(rows,n,1,g,scaffolds) for n in g['islands'] if n!=1}
    print('v1',summary,'island contrasts',diff)
    save(folder/'scores.json',dict(protocol=file_hash(folder/'plan.json'),full_panel=ranks,decoder=summary,
           by_seed={f'{k}_{s}':v for (k,s),v in scored.items()},island_delta=diff))
    print('supplement',file_hash(folder/'scores.json'))


if __name__=='__main__':main()
