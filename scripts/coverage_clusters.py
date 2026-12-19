"""Seven-scaffold sensitivity analysis and identity conflict audit for R2."""
from collections import defaultdict
from hashlib import sha256
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t

from coverage_curves import check,load,save,file_hash,digest,indexed,sources


def cluster(d,groups):
    check(len(d)==len(groups),'unpaired population')
    values=np.array([np.mean([v for v,h in zip(d,groups) if h==g]) for g in sorted(set(groups))])
    est=float(values.mean());half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return dict(n=len(values),delta=est,interval=[est-half,est+half],wins=int(sum(values>0)),
                by_scaffold=values.tolist())


def main(out,expected):
    check(file_hash(out/'support.json')==expected,'support changed')
    support=load(out/'support.json');check(support['verify']==file_hash(out/'verify.json'),'audit changed')
    verify=load(out/'verify.json');check(verify['curves']==file_hash(out/'curves.json'),'curves changed')
    curves=load(out/'curves.json');ref=curves['references'];plan,cols,bits=sources(out,ref)
    check(curves['search']==file_hash(out/'locked.json'),'search changed')
    root=Path(__file__).resolve().parents[1]
    old=load(root/'configs/experiments/response_sciplex.json')
    val=load(root/'data/processed/sciplex_v1/fit/validation.json')
    check(digest(val)==old['fold_sha256']['validation'],'validation changed')
    lookup={digest(['dev',r['treatment_ids_sha256']]):r for r in val if r['replicate']=='rep1'}
    prompts=[lookup[i] for i in plan['prompt_ids']]
    groups=[digest(r['scaffold_id']) for r in prompts]
    check(len(set(groups))==len(set(r['parent_id'] for r in prompts))==7,'different clusters')
    contrasts={}
    for c in curves['contrasts']:
        if c['budget']==8192 and c['metric']=='dpb_0.4':
            k=str(c['p'])+'-'+str(c['control']);contrasts[k]=cluster(c['by_query'],groups)
            contrasts[k]['growth']=cluster(c['growth']['by_query'],groups)
    for label,c in verify['equal_score_prefix'].items():
        key='256-64' if label=='pairwise_256_64' else '256-0'
        contrasts[label]=cluster(c['contrast'][key]['by_query'],groups)
    for key,c in verify['restart_contrasts'].items():contrasts['restart_'+key]=cluster(c['by_query'],groups)
    # Check whether first-pass features of the same exact canonical string ever conflict.
    seen={};collisions=set();overlap_refs=set();n=0
    refs=load(out/'references.json')['identity']
    for tag in curves['indices']:
        for row in indexed(out,tag,load(out/'locked.json')['logs'],ref,plan['cfg']['coverage']['tanimoto']):
            for idx,fp,parent,sc,score,dep in row[5]:
                identity=sha256(parent.encode('ascii')).digest(); sig=bytes.fromhex(digest([fp,sc]))
                n+=1
                if seen.setdefault(identity,sig)!=sig:collisions.add(identity.hex())
                if parent in refs and refs[parent]!=[fp,sc]:overlap_refs.add(identity.hex())
    check(n==verify['events'],'identity accounting')
    outdata=dict(support=expected,code=file_hash(__file__),groups=groups,contrasts=contrasts,physical_events=n,
                 unique_parents=len(seen),changed_firstpass=sorted(collisions),changed_reference=sorted(overlap_refs))
    save(out/'clusters.json',outdata)
    print('n, unique, conflicts, refs',n,len(seen),len(collisions),len(overlap_refs))
    for k in ['256-0','256-1','first100','matched_min','pairwise_256_64','restart_256-8']:
        d=contrasts[k];print(k,d['wins'],d['delta'],d['interval']);
        if 'growth' in d:print('growth',d['growth']['interval'])
    print('clusters',file_hash(out/'clusters.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',required=True);args=p.parse_args();main(args.out,args.expected)
