"""Read-only input audit, independent float64 primary scoring and suite receipt.

Writes only a new verification receipt. Fails closed on an incomplete run or
primary discrepancy. Reported secondary differences remain visible by fold.
"""
import argparse
from collections import Counter
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dpb_reference import (BASE, MEAN, OLD, SELF, NORMALIZED, MODELS, STORE, PUBLISHED,
                           FROZEN, locked_data, members, releases, released_array, native_high, npy_digest)
from gps_assets import inventory
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

DPB=ROOT/'runs/baseline_dpb_v1'
RUN_NAMES=('sci','alignment','smilesgen','smilesgen_hcc','transfer','hcc','hcc_fit','gps','search','catalog','dpb_retrieval')


def run_path(name):
    return ROOT/f'runs/baseline_{name}_v1'


def pcc64(y,pred):
    out=[]
    for i in range(0,len(y),256):
        a,b=(m[i:i+256].astype('f8') for m in (y,pred))
        a-=np.mean(a,axis=1,keepdims=True); b-=np.mean(b,axis=1,keepdims=True)
        out.append(np.einsum('ij,ij->i',a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-8))
    return np.concatenate(out)


def direct_kernel(a,b):
    acc=0.
    for z in range(0,len(a),128):
        dist=cdist(a[z:z+128,None],b[:,None],metric='sqeuclidean')
        np.negative(dist,out=dist);acc+=np.exp(dist,out=dist).sum()
    return acc/(len(a)*len(b))


def kernel_crosscheck(y,pred):
    from pddgen.benchmarks.reference_metrics import distribution
    stats=[]
    for i in (0,489,977):
        a,b=y[:,i],pred[:,i]
        direct=direct_kernel(a,a)+direct_kernel(b,b)-2*direct_kernel(a,b)
        estimate=distribution(a[:,None],b[:,None])[1]
        check(abs(estimate-direct)<1e-10,'numerical kernel mismatch')
        stats.append(dict(column=i,observations=len(a),direct=direct,integral=estimate))
    return stats


def check_dpb():
    data,hashes,source=locked_data();records=releases();folds=[];deltas=[];discrepancies=[]
    for path,sha in hashes.items():
        check(file_hash(ROOT/path)==sha,'modified frozen item: '+path)
    models=(*BASE,'StructureTransfer')
    reports={n:load(DPB/n/'summary.json') for n in models}
    transfer=run_path('transfer');locks=load(transfer/'locked.json')
    check(file_hash(transfer/'locked.json')==load(transfer/'summary.json')['lock_sha256'],'transfer lock drift')
    for n,rec in reports.items():
        check(rec['method']==n and rec['v1_index']==FROZEN and rec['rows']==78453 and
              len(rec['native'])==31 and rec['full_five_folds'],'incomplete summary')
        check(all(file_hash(ROOT/p)==s for p,s in rec['source_sha256'].items()),'code changed')
    total=0;seen=np.zeros(len(data['group']),int);mmd=None;counts=Counter()
    for f in range(5):
        ix=members(data['group'],f)[2];seen[ix]+=1
        y=data['treated'][ix]-data['control'][ix]; high=native_high(ix,y)
        ys={npy_digest(t):t for t in (y,high)}
        for n in models:
            root=DPB/n;path=root/f'fold{f}.json';fold=load(path);ref=reports[n]
            check(file_hash(path)==ref['fold_sha256'][f] and fold['fold']==f and fold['rows']==len(ix),'wrong fold')
            inp=fold['inputs'];released=n in MODELS or n in OLD
            if released:
                r=records[n,f]
                check(r['run']==inp['run'] and inp['prediction_sha256']==r['predictions']['sha256'],'wrong release ID')
                pred=released_array(r,'predictions',y.shape,PUBLISHED if n in OLD else STORE)
            elif n in MEAN:
                coeff=root/f'fold{f}_means.npz';check(file_hash(coeff)==inp['fit_sha256'],'wrong means')
                with np.load(coeff,allow_pickle=False) as z:
                    agg,cell=z['grand'],dict(zip(z['line'],z['values'],strict=True))
                pred=np.stack([cell.get(c,agg) for c in data['lines'][ix]])
                check(npy_digest(pred)==inp['prediction_sha256'],'mean reconstruction')
            else:
                path=ROOT/inp['path']
                expected=hashes[inp['path']] if n in SELF else locks['folds'][str(f)]['predictions_sha256']
                check(file_hash(path)==expected==inp['submission_sha256'],'prediction changed')
                with np.load(path,allow_pickle=False) as z:
                    check(np.array_equal(z['ids'],data['ids'][ix]) and np.array_equal(z['row'],ix),'ID mismatch')
                    pred=z['delta']
            truth=released_array(r,'ground_truth',y.shape) if n in NORMALIZED else ys[inp['ground_truth']]
            pcc=pcc64(truth,pred);actual=float(pcc.mean())
            details=root/f'fold{f}.npz';check(file_hash(details)==fold['details_sha256'],'wrong row file')
            with np.load(details,allow_pickle=False) as z:
                check(np.array_equal(z['row'],ix) and np.array_equal(z['drug'],data['drugs'][ix]),'wrong row index')
                check(abs(float(z['pcc_deg'].mean())-actual)<2e-6,'row mean mismatch')
                if 'cosine5' in z:
                    check(len(z['cosine5'])==fold['counts']['queries'] and
                          abs(float(z['cosine5'].mean())-fold['diagnostic']['auxiliary_cosine5'])<1e-12,'retrieval row mismatch')
            check(abs(actual-fold['native']['pcc_deg_mean'])<2e-6,'independent PCC mismatch')
            for group in ('native','diagnostic'):
                for k,v in fold[group].items():
                    entry=ref[group][k]
                    check(entry['folds'][f]==v and len(entry['folds'])==5 and
                          abs(entry['mean']-float(np.mean(entry['folds'])))<1e-12,'fold aggregation mismatch')
            if released:
                published=source['bai'][n]['Full'];delta=abs(published['pcc_deg_mean']['folds'][f]-actual)
                check(delta<2e-6,'published PCC mismatch');deltas.append(delta)
                for k,val in fold['native'].items():
                    old=published[k]['folds'][f];gap=abs(old-val)
                    tol=2e-6 if k=='pcc_deg_mean' else 2e-6*(1+abs(old))
                    check((gap>tol)==(k in fold['discrepancies']),'different discrepancy flag')
                    if gap>tol:
                        discrepancies.append(dict(model=n,fold=f,key=k,published=old,recomputed=val,abs_gap=gap))
                        counts[k]+=1
                    total+=1
            if n=='TranSiGen' and f==0:mmd=kernel_crosscheck(truth,pred)
            folds.append(dict(name=n,fold=f,n=len(ix),pcc64=actual,record_sha256=ref['fold_sha256'][f]))
            del pred,truth
        print('verified reference fold',f,len(ix),flush=True)
    check(np.all(seen==1) and len(deltas)==40 and total==1240 and mmd,'incomplete audit')
    return dict(frozen_files=len(hashes),oof_rows=len(seen),methods=len(models),folds=folds,
                max_abs_pcc_gap=max(deltas),external_fold_pcc=len(deltas),external_metric_cells=total,
                flagged=len(discrepancies),flag_counts=dict(counts),mmd_direct_check=mmd,exceptions=discrepancies)


def suite():
    docs={n:load(run_path(n)/'summary.json') for n in RUN_NAMES}
    for n in ('hcc','hcc_fit','gps'):
        s=docs[n];root=run_path(n)
        check(file_hash(root/'decisions.json')==s.get('decisions_sha256',s.get('decision_sha256')) and
              file_hash(root/'rankings.json')==s['rankings_sha256'],'unbound screen')
        for key,k,t in [('complete',62,16),('unseen',27,7)]:
            screen=s['screening'][key];check((screen['n'],screen['positives'])==(k,t),'altered screen')
    check(digest(inventory())==load(run_path('gps')/'decisions.json')['data'],'different official GPS weights')
    for n in ('sci','alignment'):
        for task,v in docs[n]['tasks'].items():
            expected=(442,28) if task=='perturbation_prediction' else (56,14)
            check((v['queries'],v['groups'])==expected,'wrong development denominators')
            for name,m in v['methods'].items():
                primary=m['metrics'][v['primary']]
                check(primary['eligible_queries']==expected[0] and primary['eligible_groups']==expected[1] and
                      abs(v['pddgen']['estimate']-primary['estimate']-m['pddgen_minus_reference']['estimate'])<1e-12,
                      'development pairing changed: '+name)
    a=docs['search'];c=docs['catalog'];z=a['closed']
    check(z['n']==c['n']==4058 and all(z['means'][k]==c['means'][k] for k in ('independent','islands')),'closed replay')
    for task in ('conditional_generation','population_search'):
        for branch in a[task]['arms'].values():
            t,m=branch['total'],branch['metrics']
            check(t['attempts']==3584 and t['valid']>=t['unique']>=t['selected'] and branch['endpoint'] is None and
                  abs(m['validity']*3584-t['valid'])<1e-8 and abs(m['top_k_fill']*140-t['selected'])<1e-8,'open budget')
    sm=docs['smilesgen'];sh=docs['smilesgen_hcc'];smr=sm['model']['main'];shr=sh['generation']['smilesgen']['totals']
    check(sm['replay']['exact_predictions'] and sm['replay']['exact_tokens'] and sh['replay']['exact_replay'] and
          smr['attempts']==3584 and smr['valid']+sum(smr['failures'].values())==3584 and shr['attempts']==640,
          'generation replay or failures missing')
    for n,sha in [('smilesgen','02f575984c86266511cb5b09e3bcc63d0cb7ce502c8f38f26c1af6ad8a851f2a'),
                  ('smilesgen_hcc','62b385b2c0bb8a69666a278978c21d688b482215a741f70f82b6131115ecf6db')]:
        check(file_hash(run_path(n)/'best.npz')==sha,'changed generator')
    for name in (*SELF,*OLD,'TranSiGen','DeepCE','MultiDCP','StructureTransfer'):
        a=load(DPB/name/'summary.json')['diagnostic']['auxiliary_cosine5']['mean']
        check(abs(a-docs['dpb_retrieval']['methods'][name+'__mse']['cosine5'])<1e-12,'retrieval replay')
    return {name:file_hash(run_path(name)/'summary.json') for name in RUN_NAMES}


def manifest():
    paths=[]
    for n in (*RUN_NAMES,'dpb','assets'):
        paths.extend(p for p in run_path(n).rglob('*') if p.is_file() and 'failed_context_header' not in p.parts)
    for pattern in ('scripts/*reference*.py','scripts/*assets.py','src/pddgen/benchmarks/*reference*.py',
                    'tests/test_*reference*.py','baselines/adapters/smilesgen*/*.py','baselines/adapters/smilesgen*/*.md'):
        paths.extend(ROOT.glob(pattern))
    paths.extend([Path(__file__),STORE/'members.json',STORE/'train_means.json',ROOT/'data/raw/gps_c11668a_quarantine/receipt.json'])
    check(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) for p in paths),'invalid evidence path')
    return {p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(set(paths))}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'reports/baseline_suite_v1_audit.json')
    ap.add_argument('--check',action='store_true',help='verify the previously sealed file hashes only')
    args=ap.parse_args()
    if args.check:
        rec=load(args.out)
        check(file_hash(ROOT/'reports/run_index.json')==FROZEN==rec['v1'] and manifest()==rec['sha256'],'evidence drift')
        print('Verified evidence hashes:',len(rec['sha256']))
    else:
        check(not args.out.exists(),'choose a fresh audit path')
        suites=suite();dpb=check_dpb();files=manifest()
        save(args.out,dict(v1=FROZEN,local_checks='internal reproducibility; not external sign-off',
                           python=platform.python_version(),numpy=np.__version__,summaries=suites,dpb=dpb,sha256=files))
        print('audit',file_hash(args.out),'files',len(files),'flagged',dpb['flagged'],'PCC error',dpb['max_abs_pcc_gap'])
