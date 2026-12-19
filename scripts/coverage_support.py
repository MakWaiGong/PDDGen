"""Post-hoc finite-support diagnostic. A fraction of an observed union is not global coverage."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from math import comb,ceil,log1p

import numpy as np

from coverage_curves import check,load,save,file_hash,extract,indexed,sources,mean


def hit_curve(vectors,denominator):
    n=len(vectors);multiplicity=Counter()
    for mask in vectors:
        while mask:
            bit=mask&-mask;multiplicity[bit]+=1;mask-=bit
    hist=Counter(multiplicity.values())
    estimates=[]
    for k in range(1,n+1):
        total=comb(n,k)
        estimates.append(sum(count*(1.-comb(n-f,k)/total) for f,count in hist.items()))
    found=len(multiplicity);check(found<=denominator and found>0 and abs(estimates[-1]-found)<1e-9,'empty support')
    return np.array(estimates),found,hist[1]/found


def union(items):
    mask=0
    for x in items:mask|=x
    return mask


def run(out,expected):
    check(file_hash(out/'verify.json')==expected,'changed coverage audit')
    v=load(out/'verify.json');check(file_hash(out/'curves.json')==v['curves'],'changed curves')
    curves=load(out/'curves.json');plan,cols,_=sources(out,curves['references'])
    check(file_hash(out/'locked.json')==curves['search'],'wrong search')
    lock=load(out/'locked.json');cp=plan['cfg']['coverage'];cuts=cp['tanimoto'];k=cuts.index(cp['primary'])
    depth=plan['cfg']['isolation']['continue_at'];support=defaultdict(int);result=[]
    for (_,n),size in zip(depth,[128,1024,4096],strict=True):
        tag='single_'+str(size)
        for row in indexed(out,tag,lock['logs'],curves['references'],cuts):
            support[row[0],row[1]]|=int.from_bytes(bytes.fromhex(row[-1][k]),'little')
        a,b=cols['dpb'];values=[];ends=[];singletons=[];held=[];loss=[]
        for q in range(8):
            masks=[extract(support[q,i],a,b) for i in range(n)]
            trace,total,sparse=hit_curve(masks,b-a);values.append(trace);ends.append(total);singletons.append(sparse)
            x,y=union(masks[:n//2]),union(masks[n//2:]);z=(x&y).bit_count()
            held.append(mean([z/x.bit_count(),z/y.bit_count()]))
            loss.append(1-total/sum(mask.bit_count() for mask in masks))
        trace=np.stack(values);relative=trace/np.array(ends)[:,None]
        for check_row in curves['unions']:
            if check_row['panel']=='dpb' and check_row['cut']==cp['primary'] and check_row['per_island']==size:
                np.testing.assert_allclose(trace[:,check_row['groups']-1]/(b-a),check_row['by_query'],atol=1e-12,rtol=0)
        thresholds={}
        for goal in sorted(cp['sensitivity']+[cp['target']]):
            met=np.mean(relative>=goal,axis=0)>=cp['minimum_query_fraction']
            thresholds[str(goal)]=int(np.flatnonzero(met)[0])+1
        p=thresholds['0.9'];rate=mean(ends)/(b-a)
        record=dict(each=size,n=n,full_union=mean(ends),union_fraction=rate,relative_count=thresholds,
                    at_relative90=mean(trace[:,p-1])/(b-a),singleton_share=mean(singletons),
                    split_half_recall=mean(held),overlap_fraction=mean(loss),
                    optimistic_blocks=ceil(log1p(-cp['target'])/log1p(-rate)),
                    mean_relative=relative.mean(0).tolist(),mean_absolute=(trace.mean(0)/(b-a)).tolist())
        result.append(record);print({key:x for key,x in record.items() if not isinstance(x,list)})
    save(out/'support.json',dict(verify=expected,code=file_hash(__file__),results=result,
        scope='Relative to measured single-island union only. Plug-in IID optimistic block count is not a recommended or guaranteed budget.'))
    print('support',file_hash(out/'support.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);args=p.parse_args();run(args.out,args.expected)
