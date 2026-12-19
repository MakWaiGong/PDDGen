"""Lock the evaluation-only structure references independently of newly generated outputs."""
import argparse
from pathlib import Path
import sys
import json

import numpy as np
from rdkit import rdBase

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pddgen.data.artifacts import file_hash,save,source_hash
from pddgen.evaluation.chemistry import describe_smiles,rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest


def prepare(out):
    cfg=load(ROOT/'configs/experiments/coverage_sciplex_r2.json')
    plan=load(out/'plan.json')
    check(cfg==plan['cfg'] and rdkit_version()==plan['env']['rdkit'],'unmatched coverage run')
    r=ROOT/'runs/response_sciplex_r1/generation';d=ROOT/'data/processed/drug_blind_v1'
    check(file_hash(r/'locked.json')==cfg['generation'],'R1 changed')
    check(file_hash(d/'receipt.json')==cfg['receipt'] and
          file_hash(d/'public.npz')==load(d/'receipt.json')['data_sha256']['public.npz']==cfg['public_structures'],
          'unmatched DPB structure file')
    old=load(ROOT/'configs/experiments/response_sciplex.json')
    def names(key):
        path=ROOT/f'data/processed/sciplex_v1/fit/{key}.json'
        check(file_hash(path)==old['fold_sha256'][key],'unexpected sci-Plex fold')
        return {x['parent_id'] for x in load(path)}
    train,val=names('train'),names('validation')
    check(not train&val and len(train)==103 and len(val)==23,'unexpected fold sizes')
    prior_info={};logs=load(r/'locked.json')['logs']
    for seed in old['generation']['seeds']:
        name=f'M7_{seed}.jsonl';path=r/name
        check(file_hash(path)==logs[name]['sha256'],'changed reference draws')
        with path.open(encoding='utf8') as f:
            for row in map(json.loads,f):
                check(row['arm']=='M7' and row['seed']==seed,'wrong arm')
                for t in row['attempts']:
                    if t['status']!='ok':continue
                    x=describe_smiles(t['raw'])
                    check(x and x['parent_id']==t['parent'] and x['scaffold_id']==t['scaffold'] and
                          prior_info.setdefault(t['parent'],x)==x,'conflicting R1 identity')
    prior=set(prior_info)
    check(len(prior)==1039,'different M7 support')
    with np.load(d/'public.npz',allow_pickle=False) as z:
        raw=sorted(set(z['smiles'].tolist()))
    with rdBase.BlockLogs():
        info={s:describe_smiles(s) for s in raw}
        normalized={}
        for x in info.values():
            if x is not None:check(normalized.setdefault(x['parent_id'],x)==x,'conflicting external identity')
        dpb=set(normalized)-train-val
        for s in val:
            x=describe_smiles(s)
            check(x and x['parent_id']==s, 'ambiguous parent identity in old support')
            normalized[s]=x
        # A second cleanup is not the frozen evaluation policy. Use the original raw output once.
        for s,x in prior_info.items():check(normalized.setdefault(s,x)==x,'reference descriptor mismatch')
        drift=sum(describe_smiles(s)!=x for s,x in prior_info.items())
    sets={'dpb':sorted(dpb),'val':sorted(val),'m7':sorted(prior)}
    ids=sorted(set.union(*(set(v) for v in sets.values())))
    counts=dict(public_smiles=len(raw),unresolved=sum(x is None for x in info.values()),
                resolved_parents=len({x['parent_id'] for x in info.values() if x}),
                excluded_sci=len({x['parent_id'] for x in info.values() if x}-dpb),
                m7_overlap_dpb=len(prior&dpb),m7_overlap_val=len(prior&val),
                dpb=len(dpb),val=len(val),m7=len(prior),m7_second_pass_drift=drift)
    metadata=dict(counts=counts,scaffolds={k:len({normalized[s]['scaffold_id'] for s in v}-{None}) for k,v in sets.items()},
                  sets={k:digest(v) for k,v in sets.items()},plan=file_hash(out/'plan.json'),code=file_hash(__file__),
                  chemistry=source_hash('evaluation/chemistry.py'),method='Morgan 2, 2048 bit, achiral; canonical parent ID; distinct nonempty Murcko ID')
    save(out/'references.json',dict(panels=sets,identity={s:[normalized[s]['fingerprint'],normalized[s]['scaffold_id']] for s in ids}))
    save(out/'reference_lock.json',dict(**metadata,references=file_hash(out/'references.json')))
    print(counts,metadata['scaffolds'],'references locked:',file_hash(out/'reference_lock.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
