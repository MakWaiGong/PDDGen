"""Offline, locked five-fold rescore. Does not load third-party model objects."""
import argparse
import csv
import io
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

from dpb_assets import INDEX, MODELS, NORMALIZED, ROOT, STORE, metadata, select
sys.path.insert(0,str(ROOT/'src'))
from pddgen.benchmarks.drug_blind import cluster_ci, row_pcc, within
from pddgen.benchmarks.reference_metrics import compute
from pddgen.data.artifacts import file_hash, save
from pddgen.data.drug_blind import members, read_prepared, verify_splits
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from replay_published import library_plan, npy_digest, retrieve


FROZEN='ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
DATA=ROOT/'data/processed/drug_blind_v1'
RAW=ROOT/'data/raw/zenodo17182939/l1000_sdst_78453.h5ad'
RUNS=ROOT/'runs/drug_blind_v1'
REPLAY=RUNS/'matched_replay'
PUBLISHED=STORE.parent/'published'
OLD={'XPert':'XPert_Full_split131419_seed1729','MLP':'MLP_Basal-only_split131419_seed131419'}
SELF={'PDDGen':'full','NoDrug':'no_action'}
MEAN={'MeanAll':'Mean (all)','MeanCell':'Mean (cell)'}
BASE=(*SELF,*OLD,*MEAN,*MODELS)
SCALES={**{k:'normalized_log_delta' for k in NORMALIZED},'CIGER':'ranking_not_expression'}


def locked_data():
    path=ROOT/'reports/run_index.json'
    check(file_hash(path)==FROZEN,'frozen v1 index changed')
    hashes=load(path)['sha256']
    for key in ('data/processed/drug_blind_v1/receipt.json','reports/dpb_sources.json',
                'data/raw/zenodo22095049/published/index.csv','scripts/replay_published.py',
                'src/pddgen/benchmarks/drug_blind.py','runs/drug_blind_v1/matched_replay/summary.json'):
        check(file_hash(ROOT/key)==hashes[key],'frozen artifact changed: '+key)
    data,receipt=read_prepared(DATA)
    frame=pd.DataFrame(dict(sample_id=data['ids'],drug_id=data['drugs'],cell_id=data['lines']))
    group=verify_splits(STORE.parent,receipt['config'],frame)
    check(np.array_equal(data['group'],group),'wrong prepared groups')
    sources=load(ROOT/'reports/dpb_sources.json')
    check(sources['source_files']['bai_assets']['sha256']==INDEX,'different release')
    check(file_hash(RAW)==receipt['config']['matrix_sha256'],'changed expression matrix')
    return data,hashes,sources


def releases():
    index,_=metadata(False)
    records=select(index)
    rows=list(csv.DictReader(io.StringIO(index.decode('utf8'))))
    for model,prefix in OLD.items():
        for fold in range(5):
            name=prefix+f'_fold{fold}'
            records[model,fold]={'run':name,**{r['role']:r for r in rows if r['run_id']==name}}
    means={r['run_id']:r for r in rows if r['role']=='train_perturbed_mean'}
    for item in records.values():
        item['train_perturbed_mean']=means[item['run']]
    return records


def array(path,sha,shape):
    check(file_hash(path)==sha,'wrong array digest: '+path.name)
    a=np.load(path,allow_pickle=False,mmap_mode='r')
    check(a.shape==shape and a.dtype==np.dtype('float32') and np.isfinite(a).all(),'invalid array: '+path.name)
    return a


def released_array(rec,role,shape,folder=STORE):
    key=rec[role]['sha256']
    return array(folder/(key+'.npy'),key,shape)


def validate_identity(csv_path,sha,data,ix):
    check(file_hash(csv_path)==sha,'changed released identities')
    ids=pd.read_csv(csv_path)
    check((ids.split=='test').all() and len(ids)==len(ix) and ids.sample_id.is_unique and
          all(np.array_equal(ids[name].to_numpy(),data[k][ix]) for name,k in
              [('drug_id','drugs'),('cell_id','lines'),('sample_id','ids')]),'row identity mismatch')


def native_high(ix,canonical):
    # Release-specific convention: subtract before casting. Sequential HDF5 slices
    # avoid reading two complete float64 matrices into RAM at the same time.
    result=np.empty_like(canonical)
    with h5py.File(RAW,'r') as handle:
        for start in range(0,len(handle['X']),2048):
            end=start+2048
            a,b=np.searchsorted(ix,[start,end]); pos=ix[a:b]-start
            result[a:b]=handle['X'][start:end][pos]-handle['obsm/X_ctl'][start:end][pos]
    check(np.max(np.abs(result-canonical))<1e-5,'raw delta not a precision-only difference')
    return result


def fit_mean(train,lines,controls,treated,cellwise):
    # Fit before lookup; a line absent in training falls back to the training grand mean.
    total=np.zeros(controls.shape[1],dtype=np.float64); sums={};counts={}
    for begin in range(0,len(train),1024):
        ix=train[begin:begin+1024]; delta=treated[ix]-controls[ix];total+=delta.sum(0,dtype='f8')
        if cellwise:
            for c in np.unique(lines[ix]):
                group=delta[lines[ix]==c]
                sums[c]=sums.get(c,0)+group.sum(0,dtype='f8');counts[c]=counts.get(c,0)+len(group)
    return (total/len(train)).astype('f4'),{c:(s/counts[c]).astype('f4') for c,s in sums.items()}


def local_array(model,fold,hashes,data,ix,train,out,transfer):
    if model in MEAN:
        global_mean,by_line=fit_mean(train,data['lines'],data['control'],data['treated'],model=='MeanCell')
        pred=np.stack([by_line.get(c,global_mean) for c in data['lines'][ix]])
        path=out/f'fold{fold}_means.npz'
        with path.open('xb') as fp:
            np.savez(fp,grand=global_mean,line=np.array(list(by_line),dtype='i8'),
                     values=np.array(list(by_line.values()),dtype='f4'))
        return pred,dict(type='train_fold_means',fit_sha256=file_hash(path),prediction_sha256=npy_digest(pred))
    if model in SELF:
        path=RUNS/f'fold{fold}'/SELF[model]/'predictions.npz'
        sha=hashes[path.relative_to(ROOT).as_posix()]
    else:
        check(model=='StructureTransfer' and transfer is not None,'unknown local method')
        path=transfer/f'fold{fold}'/'predictions.npz'
        sha=hashes[f'transfer{fold}']
    check(file_hash(path)==sha,'submission digest mismatch')
    with np.load(path,allow_pickle=False) as z:
        check(np.array_equal(z['row'],ix) and np.array_equal(z['ids'],data['ids'][ix]),'misaligned local predictions')
        pred=z['delta']
        check(pred.shape==(len(ix),978) and pred.dtype==np.dtype('float32') and np.isfinite(pred).all(),
              'invalid local predictions')
    return pred,dict(type='local_oof',path=path.relative_to(ROOT).as_posix(),submission_sha256=sha)


def compare_native(metrics,expected,fold):
    # A mismatch of the primary metric is fatal. Keep every secondary discrepancy
    # visible, never copy the paper value back into a recalculated cell.
    check(set(expected)==set(metrics),'missing metric')
    diffs={}
    for key,value in metrics.items():
        source=expected[key]['folds'][fold]
        if value is None or not np.isclose(value,source,atol=2e-6,rtol=0. if key=='pcc_deg_mean' else 2e-6):
            diffs[key]=dict(released=source,computed=value)
    check('pcc_deg_mean' not in diffs,'failed published PCC reproduction: '+str(diffs.get('pcc_deg_mean')))
    return diffs


def score_one(model,fold,data,hashes,records,source,original,out,transfer):
    train,valid,ix=members(data['group'],fold)
    drug=data['drugs'][ix]; lines=data['lines'][ix]; ctrl=data['control'][ix]; y=data['treated'][ix]-ctrl
    check(not np.intersect1d(drug,data['drugs'][np.r_[train,valid]]).size,'held-out drug overlap')
    rec=records.get((model,fold),records['XPert',fold]); identity=rec['test_identities']['sha256']
    validate_identity(PUBLISHED/(identity+'.csv'),identity,data,ix)
    train_mean=released_array(rec,'train_perturbed_mean',(978,))
    if model in NORMALIZED:
        native=released_array(rec,'ground_truth',y.shape); refctrl=released_array(rec,'control',y.shape)
    else:
        local_mean=np.zeros(978)
        for start in range(0,len(train),2048):
            local_mean+=data['treated'][train[start:start+2048]].sum(0,dtype='f8')
        check(np.max(np.abs(train_mean-local_mean/len(train)))<1e-5,'training mean incompatible with split')
        refctrl=ctrl
        check(npy_digest(ctrl)==rec['control']['sha256'],'wrong control matrix')
        native=y if npy_digest(y)==rec['ground_truth']['sha256'] else native_high(ix,y)
        check(npy_digest(native)==rec['ground_truth']['sha256'],'wrong native test truth')
    released=model in MODELS or model in OLD
    if released:
        pred=released_array(rec,'predictions',y.shape,PUBLISHED if model in OLD else STORE)
        evidence=dict(type='released_predictions',run=rec['run'],prediction_sha256=rec['predictions']['sha256'])
    else:
        pred,evidence=local_array(model,fold,hashes,data,ix,train,out,transfer)
    evidence.update({role:rec[role]['sha256'] for role in ('test_identities','ground_truth','control','train_perturbed_mean')})
    metrics,rows,missing=compute(native,pred,refctrl,train_mean,drug)
    diffs=compare_native(metrics,source['bai'][model]['Full'],fold) if released else {}
    if model in MEAN:
        exp=source['bai_mean_baselines'][MEAN[model]]['pcc_deg_mean']['folds'][fold]
        check(abs(metrics['pcc_deg_mean']-exp)<2e-6,'wrong train-only baseline')
    details=dict(row=ix,drug=drug,**rows);diagnostic={};counts={};parts={}
    if model not in SCALES:
        plan,_=library_plan(drug,lines,ctrl,data['clean'][ix])
        check(digest(plan)==original[fold]['roles_sha256'] and len(plan)==original[fold]['queries'],'query set mismatch')
        units,contrast,covered=within(ctrl,drug,y,{'ref':pred})
        pcc=row_pcc(y,pred); ret=retrieve(plan,y,pred); within_score=contrast['ref']
        diagnostic=dict(PCC_DEG=float(pcc.mean()),PCC_within=float(within_score.mean()),
                        RMSE=float(np.sqrt(np.square(y-pred).mean(1)).mean()),auxiliary_cosine5=float(ret.mean()))
        counts=dict(queries=len(plan),control_units=len(units),control_rows=covered,roles_sha256=digest(plan))
        q=np.array([item[0] for item in plan]);details.update(common_pcc=pcc,query=q,cosine5=ret,unit=units,within=within_score)
        pairs=REPLAY/f'comparisons_{fold}.npz'
        check(file_hash(pairs)==hashes[pairs.relative_to(ROOT).as_posix()],'frozen comparison changed')
        with np.load(pairs,allow_pickle=False) as z:
            for key,name,ids,values in [('PCC_DEG','full',drug,pcc),('PCC_within','full_within',units[:,1],within_score),
                                        ('auxiliary_cosine5','full_retrieval',drug[q],ret)]:
                parts[key]=(ids,z[name]-values)
        if model in SELF or model in OLD:
            for key,x in diagnostic.items():
                check(abs(x-original[fold][SELF.get(model,model)][key])<2e-6,'v1 diagnostic mismatch: '+key)
    with (out/f'fold{fold}.npz').open('xb') as fp:
        np.savez(fp,**details)
    result=dict(fold=fold,rows=len(ix),drugs=len(np.unique(drug)),inputs=evidence,diagnostic=diagnostic,
                counts=counts,native=metrics,undefined_rows=missing,discrepancies=diffs,
                details_sha256=file_hash(out/f'fold{fold}.npz'))
    save(out/f'fold{fold}.json',result)
    print(model,fold,len(ix),round(metrics['pcc_deg_mean'],7),list(diffs),flush=True)
    return result,parts


def run(out,models,transfer=None):
    data,hashes,source=locked_data();records=releases();original=load(REPLAY/'summary.json')['folds']
    check(len(set(models))==len(models) and all(not (out/name).exists() for name in models),'use a fresh output path')
    if 'StructureTransfer' in models:
        check(transfer is not None,'supply a locked transfer run')
        for f in range(5):
            hashes[f'transfer{f}']=file_hash(transfer/f'fold{f}'/'predictions.npz')
    scripts=[Path(__file__),ROOT/'scripts/dpb_assets.py',ROOT/'src/pddgen/benchmarks/reference_metrics.py']
    code={p.relative_to(ROOT).as_posix():file_hash(p) for p in scripts}
    for name in models:
        target=out/name;target.mkdir(exist_ok=False,parents=True)
        folds=[];contrasts={}
        for f in range(5):
            row,parts=score_one(name,f,data,hashes,records,source,original,target,transfer)
            folds.append(row)
            for key,pair in parts.items():
                contrasts.setdefault(key,[]).append(pair)
        check(sum(r['rows'] for r in folds)==78453,'incomplete out-of-fold coverage')
        paired={k:dict(estimate=float(np.mean([x.mean() for _,x in parts])),ci95=cluster_ci(parts))
                for k,parts in contrasts.items()}
        summary=dict(method=name,scale=SCALES.get(name,'canonical_delta'),full_five_folds=True,
                     v1_index=FROZEN,source_sha256=code,release_index=INDEX,pddgen_minus_reference=paired,
                     rows=sum(r['rows'] for r in folds),queries=sum(r['counts'].get('queries',0) for r in folds),
                     discrepancy_keys=sorted(set().union(*(r['discrepancies'] for r in folds))),
                     fold_sha256=[file_hash(target/f'fold{f}.json') for f in range(5)])
        for label in ('native','diagnostic'):
            summary[label]={}
            for key in folds[0][label]:
                values=[f[label][key] for f in folds]
                summary[label][key]=dict(folds=values,mean=float(np.mean(values)) if None not in values else None,
                                         sd=float(np.std(values,ddof=1)) if None not in values else None)
        check(not paired or summary['queries']==4058,'incomplete retrieval')
        save(target/'summary.json',summary)
        print('Finished',name,summary['native']['pcc_deg_mean']['mean'],summary['discrepancy_keys'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/baseline_dpb_v1')
    parser.add_argument('--models',nargs='+',choices=(*BASE,'StructureTransfer'),default=BASE)
    parser.add_argument('--transfer',type=Path)
    args=parser.parse_args()
    run(args.out.resolve(),args.models,args.transfer.resolve() if args.transfer else None)
