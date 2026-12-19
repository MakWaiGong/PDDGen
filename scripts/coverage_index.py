"""Streaming nearest-reference audit. Never feed a reference into the search process.

Each bit in a checkpoint union represents one reference parent, not one visit.
Store coverage sets as compressed bitmaps, not candidate-by-library distance matrices.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from rdkit import rdBase,DataStructs
from scipy.sparse import csr_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pddgen.data.artifacts import file_hash,save,source_hash
from pddgen.evaluation.chemistry import describe_smiles,rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest


def matrix(bits):
    lengths=[len(v) for v in bits]
    check(min(lengths)>0,'empty fingerprint')
    return csr_matrix((np.ones(sum(lengths),np.float32),np.concatenate(bits).astype('i4'),
                       np.cumsum([0]+lengths)),shape=(len(bits),2048))


def bv(bits):
    v=DataStructs.ExplicitBitVect(2048);v.SetBitsFromList(list(map(int,bits)));return v


def similarities(bits,ref,sizes):
    x=matrix(bits)
    shared=(x@ref).toarray()
    union=(np.diff(x.indptr).astype('f4')[:,None]+sizes[None,:])-shared
    return np.divide(shared,union,out=shared)


def summary_bits(pred,cutoffs):
    return [np.packbits(pred>=np.float32(t),bitorder='little').tobytes().hex() for t in cutoffs]


def sources(out,ref_lock):
    check(file_hash(out/'reference_lock.json')==ref_lock,'wrong reference lock')
    ref=load(out/'reference_lock.json');plan=load(out/'plan.json')
    check(file_hash(out/'references.json')==ref['references'] and file_hash(out/'plan.json')==ref['plan'] and
          file_hash(Path(__file__).with_name('coverage_search.py'))==plan['source'] and
          file_hash(Path(__file__).with_name('coverage_references.py'))==ref['code'] and
          source_hash('evaluation/chemistry.py')==ref['chemistry'] and rdkit_version()==plan['env']['rdkit'],
          'reference, environment or protocol changed')
    data=load(out/'references.json')
    panels=data['panels']; keys=list(panels)
    check(all(digest(v)==ref['sets'][k] for k,v in panels.items()),'reordered reference')
    names=[m for k in keys for m in panels[k]]
    offsets=np.cumsum([0]+[len(panels[k]) for k in keys])
    columns={k:(int(a),int(b)) for k,a,b in zip(keys,offsets,offsets[1:])}
    return plan,columns,[data['identity'][m][0] for m in names]


def logs(out, stages, plan):
    for tag in stages:
        path=out/(tag+'.jsonl.gz'); entry=load(out/(tag+'.json'))
        check(file_hash(path)==entry['hash'],'stale stage: '+tag)
        if tag.startswith('single_'):
            keep=next(k for start,k in plan['cfg']['isolation']['continue_at'] if start==entry['start'])
            ids=[(q,i) for q in range(8) for i in range(keep)]
        else:ids=[(q,s) for s in plan['cfg']['joint']['seeds'] for q in range(8)]
        n=calls=0
        with gzip.open(path,'rt',encoding='utf8') as fh:
            for line in fh:
                q,i,start,leaders,attempts=json.loads(line)
                check((q,i)==ids[n%len(ids)] and start==entry['start']+(n//len(ids))*entry['width']
                      and len(attempts)==entry['width'],'round misalignment')
                n+=1; calls+=sum(t[0]=='ok' for t in attempts)
                yield tag,q,i,start,leaders,attempts
        check(n*entry['width']==entry['draws'] and len(ids)==entry['count'] and calls==entry['calls'],
              'wrong stage totals')


def summarize(out,stages,ref_lock):
    plan,cols,reference=sources(out,ref_lock);cfg=plan['cfg']; cuts=cfg['coverage']['tanimoto']
    refmat=matrix(reference);sizes=np.diff(refmat.indptr).astype('f4');ref=refmat.T.tocsr()
    start=monotonic();sampled=0;matched=0;max_error=0.
    bit_ref=[bv(x) for x in reference]
    for tag in stages:
        meta=load(out/(tag+'.json'));check(not (out/(tag+'.index.json')).exists(),'refuse overwrite')
        target=out/(tag+'.index.gz');batch=[];bs=0;total=Counter();sampled=0;matched=0;max_error=0.
        def flush(handle):
            nonlocal sampled,matched,max_error
            if not batch:return
            flat=[t[1] for rec in batch for t in rec[5]]
            # Some rounds contain no valid parent. Keep their empty bitmap.
            sims=similarities(flat,ref,sizes) if flat else None
            offset=0
            for q,i,first,leaders,counts,events in batch:
                last=offset+len(events)
                best=sims[offset:last].max(0) if last>offset else np.zeros(len(sizes),dtype='f4')
                if offset==0 and last>offset:
                    # Independent binary fingerprint implementation, including threshold ties.
                    check_row=np.array(DataStructs.BulkTanimotoSimilarity(bv(flat[0]),bit_ref))
                    error=float(abs(check_row-sims[0]).max());max_error=max(max_error,error)
                    check(error<1e-7 and all(np.array_equal(check_row>=c,sims[0]>=np.float32(c)) for c in cuts),
                          'inconsistent Tanimoto thresholds')
                    sampled+=1;matched+=len(check_row)
                data=[q,i,first,leaders,counts,events,summary_bits(best,cuts)]
                handle.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
                offset=last
            check(offset==len(flat),'incorrect fingerprint batch')
        with target.open('xb') as f,gzip.open(f,'wt',encoding='utf8',compresslevel=1) as index,rdBase.BlockLogs():
            for _,q,i,first,leaders,attempts in logs(out,[tag],plan):
                events=[];counts=Counter()
                for pos,t in enumerate(attempts):
                    counts[t[0]]+=1
                    if t[0]!='ok':continue
                    _,text,parent,scaffold,score,depth=t
                    info=describe_smiles(text)
                    check(info and info['parent_id']==parent and info['scaffold_id']==scaffold and math.isfinite(score),
                          'first-pass descriptor changed')
                    events.append([first+pos,info['fingerprint'],parent,scaffold,score,depth])
                total.update(counts)
                batch.append([q,i,first,leaders,counts,events]);bs+=len(events)
                if bs>=192 or len(batch)>=128:
                    flush(index);batch=[];bs=0
            flush(index)
        check(total['ok']==meta['calls'] and sum(total.values())==meta['draws'],'incomplete coverage')
        receipt=dict(reference=ref_lock,columns=cols,cuts=cuts,source=meta['hash'],stage=file_hash(out/(tag+'.json')),
                     code=file_hash(__file__),index=file_hash(target),totals=dict(total),
                     independent_rows=sampled,independent_pairs=matched,max_error=max_error)
        save(out/(tag+'.index.json'),receipt)
        print(tag,total['ok'],'scored;',sampled,'reference rows verified, seconds',round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--references',required=True);p.add_argument('--stages',nargs='+',required=True)
    args=p.parse_args();summarize(args.out,args.stages,args.references)
