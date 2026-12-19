"""Frozen retrieval replay: MSE, cosine, two-sided signed rank enrichment.

This is a CMap-style scoring control on predicted profiles, not a run of CLUE.
Only score() is permitted to access the measured candidate responses.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dpb_reference import FROZEN, REPLAY, RUNS, STORE, PUBLISHED, OLD, SELF, locked_data, releases, released_array
from pddgen.benchmarks.drug_blind import cluster_ci
from pddgen.benchmarks.search_reference import query_deltas
from pddgen.data.artifacts import save,file_hash
from pddgen.data.drug_blind import members
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check,digest

OUT=ROOT/'runs/baseline_dpb_retrieval_v1'
DPB=ROOT/'runs/baseline_dpb_v1'
TRANSFER=ROOT/'runs/baseline_transfer_v1'
MODELS=(*SELF,*OLD,'TranSiGen','DeepCE','MultiDCP','StructureTransfer','CIGER')


def profile_order(a):
    check(a.ndim==2 and np.isfinite(a).all(),'invalid profile matrix')
    ids=np.argsort(-a,kind='stable',axis=1)
    values=np.take_along_axis(a,ids,axis=1)
    ends=np.ones_like(ids,dtype=bool);ends[:,:-1]=np.diff(values,axis=1)!=0
    return ids,ends


def signed_enrichment(query,ids,ends,k=100):
    n=len(query)
    check(0<2*k<n and ids.shape[1]==n and ids.shape==ends.shape and np.isfinite(query).all(),'bad coordinates')
    order=np.argsort(query,kind='stable')
    def one(tags):
        hit=np.zeros(n,dtype=np.int32);hit[tags]=1
        walk=n*np.cumsum(hit[ids],axis=1,dtype=np.int32)-k*np.arange(1,n+1,dtype=np.int32)
        walk[~ends]=0
        high=walk.max(1);low=walk.min(1)
        return np.where(high>-low,high,np.where(high<-low,low,0))/(k*(n-k))
    up,down=one(order[-k:]),one(order[:k])
    return np.where(up*down<0,(up-down)/2,0.)


def ordering(q,lib,pred,profile,rank_only):
    ids,ends=profile
    score={'rank_ks':signed_enrichment(q,ids,ends)}
    if not rank_only:
        x=pred[lib].astype('f8');query=q.astype('f8')
        score['mse']=-np.square(x-query).mean(1)
        denom=np.linalg.norm(query)*np.linalg.norm(x,axis=1)
        check(np.all(denom>0),'undefined predicted direction')
        score['cosine']=(x@query)/denom
    out={}
    for name,s in score.items():
        order=np.argsort(-s,kind='stable')
        out[name]=(np.take(lib,order[:5]),int(s[order[4]]==s[order[5]]))
    return out


def load_prediction(name,f,records,hashes,ix,data):
    source=load(DPB/name/f'fold{f}.json')['inputs']
    if name in SELF or name=='StructureTransfer':
        if name in SELF:
            path=RUNS/f'fold{f}'/SELF[name]/'predictions.npz';sha=hashes[path.relative_to(ROOT).as_posix()]
        else:
            path=TRANSFER/f'fold{f}/predictions.npz';sha=load(TRANSFER/'locked.json')['folds'][str(f)]['predictions_sha256']
        check(file_hash(path)==sha==source['submission_sha256'],'prediction lock mismatch')
        with np.load(path,allow_pickle=False) as z:
            check(np.array_equal(z['row'],ix) and np.array_equal(z['ids'],data['ids'][ix]),'different sample order')
            return z['delta'],sha
    rec=records[name,f];sha=rec['predictions']['sha256']
    check(source['prediction_sha256']==sha and source['test_identities']==rec['test_identities']['sha256'],
          'mismatched external run')
    return released_array(rec,'predictions',(len(ix),978),PUBLISHED if name in OLD else STORE),sha


def predict(out):
    data,hashes,_=locked_data();records=releases();out.mkdir(parents=True,exist_ok=False)
    receipt=dict(v1=FROZEN,source=file_hash(__file__),selection='top 5; ties follow fixed hashed library order',
                 rank='100 highest and 100 lowest query genes; signed unweighted KS, complete ties; opposite signs only',
                 candidates='predicted delta or CIGER rank, never measured at decision time',folds=[])
    for f in range(5):
        path=REPLAY/f'eligible_{f}.json';check(file_hash(path)==hashes[path.relative_to(ROOT).as_posix()],'changed queries')
        plan=load(path);ix=members(data['group'],f)[2]
        queries=query_deltas(plan,ix,data['treated'],data['control'],data['drugs'])
        arrays={'queries':np.array([q for q,_ in plan]),'hash_order':np.array([lib[:5] for _,lib in plan])}
        provenance={};ties={}
        for name in MODELS:
            pred,sha=load_prediction(name,f,records,hashes,ix,data);provenance[name]=sha
            profiles={lib:profile_order(pred[list(lib)]) for lib in {tuple(lib) for _,lib in plan}}
            top={}
            for query,(_,lib) in zip(queries,plan,strict=True):
                values=ordering(query,lib,pred,profiles[tuple(lib)],name=='CIGER')
                for metric,(idx,tie) in values.items():
                    key=name+'__'+metric
                    top.setdefault(key,[]).append(idx);ties[key]=ties.get(key,0)+tie
            arrays.update({k:np.asarray(v) for k,v in top.items()})
            del profiles,pred
        with (out/f'choices_{f}.npz').open('xb') as handle:
            np.savez(handle,**arrays)
        receipt['folds'].append(dict(fold=f,sha=file_hash(out/f'choices_{f}.npz'),queries=len(plan),
                                     roles=digest(plan),source_hashes=provenance,cutoff_ties=ties))
    save(out/'locked.json',receipt);print(file_hash(out/'locked.json'))


def score(out,expected):
    locks=load(out/'locked.json')
    check(digest(locks)==expected==file_hash(out/'locked.json') and locks['v1']==FROZEN and
          locks['source']==file_hash(__file__) and len(locks['folds'])==5,'wrong commitment')
    data,hashes,_=locked_data(); folds=[]; contrasts={};ties={}; unique=set()
    for f,receipt in enumerate(locks['folds']):
        path=out/f'choices_{f}.npz';plan=load(REPLAY/f'eligible_{f}.json')
        check(file_hash(path)==receipt['sha'] and receipt['fold']==f and digest(plan)==receipt['roles']==
              hashes[f'runs/drug_blind_v1/matched_replay/eligible_{f}.json'],'changed ranking or library')
        ix=members(data['group'],f)[2];y=(data['treated'][ix]-data['control'][ix]).astype('f8')
        y/=np.linalg.norm(y,axis=1,keepdims=True)
        values={}
        with np.load(path,allow_pickle=False) as a:
            q=a['queries'];check(q.tolist()==[i for i,_ in plan],'changed qid')
            drug=data['drugs'][ix[q]];unique.update(drug.tolist())
            for key in a.files:
                if key=='queries':continue
                chosen=a[key]
                check(chosen.shape==(len(q),5) and all(len(set(t))==5 and set(t)<=set(lib)
                      for t,(_,lib) in zip(chosen.tolist(),plan,strict=True)),'changed choice')
                v=np.einsum('ij,ikj->ik',y[q],y[chosen]).mean(1)
                check(np.isfinite(v).all(),'undefined selected cosine')
                values[key]=v;ties[key]=ties.get(key,0)+receipt['cutoff_ties'].get(key,0)
                if key.endswith('__mse'):
                    with np.load(DPB/key.split('__')[0]/f'fold{f}.npz',allow_pickle=False) as baseline:
                        check(np.allclose(v,baseline['cosine5'],rtol=0,atol=2e-12),'MSE ordering replay failed')
        for k,v in values.items():
            contrasts.setdefault(k,[]).append((drug,values['PDDGen__mse']-v))
        dest=out/f'scored_{f}.npz'
        with dest.open('xb') as fp:np.savez(fp,query=q,drug=drug,**values)
        folds.append(dict(means={k:float(v.mean()) for k,v in values.items()},rows=len(q),hash=file_hash(dest)))
    check(len(unique)==sum(x['rows'] for x in folds)==4058,'missing or duplicated query drugs')
    results={}
    for k,parts in contrasts.items():
        v=[x['means'][k] for x in folds]
        results[k]=dict(cosine5=float(np.mean(v)),sd=float(np.std(v,ddof=1)),cutoff_ties=ties[k],
                        difference=float(np.mean([a.mean() for _,a in parts])),ci95=cluster_ci(parts))
    save(out/'summary.json',dict(methods=results,queries=4058,folds=folds,lock=expected,
            scope='Equal fold means. Paired query-drug bootstrap vs frozen PDDGen MSE. CMap-style is not CLUE.'))
    print([(k,round(v['cosine5'],6),v['cutoff_ties']) for k,v in results.items()])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['predict','score'])
    ap.add_argument('--out',type=Path,default=OUT);ap.add_argument('--expected');args=ap.parse_args()
    if args.stage=='predict':predict(args.out)
    else:score(args.out,args.expected)
