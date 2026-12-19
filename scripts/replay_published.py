"""Rescore released arrays (not retraining). A separate exploratory retrieval test
uses a fixed library with one shared control distinct from each query's control.
"""
import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.benchmarks.drug_blind import cluster_ci, row_pcc, within
from pddgen.data.artifacts import file_hash, save
from pddgen.data.drug_blind import read_prepared, members
from pddgen.evaluation import digest
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check


def npy_digest(x):
    buf = io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def load_benchmark(directory, rows, data, ix, actual, controls):
    paths = {rec.role:rec.sha256 for rec in rows.itertuples()}
    check(len(rows)==len(paths)==4, 'missing or repeated file')
    check(npy_digest(controls)==paths['control'] and npy_digest(actual)==paths['ground_truth'],
          'published and local test expression differ')
    ids,values = (directory/(paths[role]+suffix) for role,suffix in [('test_identities','.csv'),('predictions','.npy')])
    check(file_hash(ids)==paths['test_identities'] and file_hash(values)==paths['predictions'], 'hash mismatch')
    frame = pd.read_csv(ids)
    check((frame.split=='test').all() and np.array_equal(frame.drug_id.to_numpy(),data['drugs'][ix])
          and np.array_equal(frame.cell_id.to_numpy(),data['lines'][ix])
          and np.array_equal(frame.sample_id.to_numpy(),data['ids'][ix]), 'published test identities differ')
    pred = np.load(values,allow_pickle=False)
    check(pred.shape==actual.shape and np.isfinite(pred).all(), 'invalid released prediction')
    return pred


def library_plan(drugs, lines, controls, clean):
    """One query per compound, disjoint drug roles, no use of treated values.

    Only use a single cell, dose, time and exact candidate baseline per query.
    Do not reuse a control between the target signature and its measurement pool.
    """
    blocks = defaultdict(dict)
    requests = defaultdict(list)
    by_line = defaultdict(list)
    for i in np.flatnonzero(clean):
        drug,line = int(drugs[i]),int(lines[i])
        key = line,hashlib.sha256(controls[i].tobytes()).hexdigest()
        if int(digest(['role',drug])[:8],16)%2:
            requests[drug].append((i,key))
        else:
            blocks[key].setdefault(drug,int(i))
    for key,items in blocks.items():
        if len(items)>=10:
            by_line[key[0]].append(key)
    for choices in by_line.values():
        choices.sort(key=lambda k:(-len(blocks[k]),k[1]))
    plans = []
    for drug in sorted(requests):
        for i,qkey in sorted(requests[drug],key=lambda r:digest(['query',int(r[0])])):
            other = next((key for key in by_line[qkey[0]] if key!=qkey),None)
            if other:
                lib = sorted(blocks[other].items(),key=lambda item:digest(['tie',item[0]]))
                plans.append([int(i), [j for _,j in lib]])
                break
    return plans,len(requests)


def retrieve(plan, y, scores):
    # Each target is a permitted query. No candidate measurement enters the order.
    values = []
    for i,library in plan:
        target = y[i].astype('float64')
        loss = np.square(scores[library].astype('float64') - target).mean(axis=1)
        top = np.asarray(library)[np.argsort(loss,kind='stable')[:5]]
        measured = y[top].astype('float64')
        norms = np.linalg.norm(measured,axis=1)*np.linalg.norm(target)
        check((norms>0).all(),'near-zero signature')
        values.append(float(np.mean((measured @ target)/norms)))
    return np.asarray(values)


def replay(data_dir,runs,archive,external,out,raw):
    check(file_hash(archive/'index.csv')=='780cf56aaaed7d3c290b4471424e2e715ca8e514569bdbc244d7633161cba3bf',
          'wrong released-prediction manifest')
    index = pd.read_csv(archive/'index.csv')
    source = load(external)
    data,receipt = read_prepared(data_dir)
    check(file_hash(raw)==receipt['config']['matrix_sha256'], 'wrong source matrix')
    locks = load(runs/'locked.json')
    plan = load(runs/'plan.json')
    check(digest(plan)==locks['plan_sha256'] and digest(receipt)==plan['dataset_sha256'], 'different cohort')
    names = {'XPert':'XPert_Full_split131419_seed1729','MLP':'MLP_Basal-only_split131419_seed131419'}
    results = []
    contrasts = defaultdict(list)
    out.mkdir(parents=True,exist_ok=False)
    for f in range(5):
        _,_,ix = members(data['group'],f)
        ctrl = data['control'][ix]
        drugs = data['drugs'][ix]
        cases, possible = library_plan(drugs,data['lines'][ix],ctrl,data['clean'][ix])
        save(out/f'eligible_{f}.json', cases)
        actual = data['treated'][ix]-ctrl
        folder = runs/f'fold{f}'
        check(file_hash(folder/'lock.json')==locks['folds'][f'fold{f}'],'wrong lock')
        locked = load(folder/'lock.json')
        preds = {}
        for name in ('full','no_action'):
            model = folder/name/'predictions.npz'
            check(file_hash(model)==locked['artifacts'][name]['predictions'], 'changed submission')
            with np.load(model,allow_pickle=False) as z:
                check(np.array_equal(z['row'],ix),'wrong prediction order')
                preds[name]=z['delta']
        # Published MLP subtracts in float64 *before* converting; XPert casts both
        # operands first. Reconstruct both bit-exact arrays before a common rescore.
        with h5py.File(raw,'r') as original:
            high = (original['X'][:][ix] - original['obsm/X_ctl'][:][ix]).astype('float32')
        precision_gap = float(np.max(abs(high-actual)))
        check(precision_gap<1e-5, 'not a precision-only difference')
        native = {'MLP':high,'XPert':actual}
        for alias,key in names.items():
            rows = index[index.run_id==key+f'_fold{f}']
            preds[alias] = load_benchmark(archive,rows,data,ix,native[alias],ctrl)
        units,contrast,_ = within(ctrl,drugs,actual,preds)
        values, retrieved = {},{}
        record = dict(test_rows=len(ix),queries=len(cases),possible_queries=possible, max_abs_precision_gap=precision_gap,
                      library_size=[min(len(x[1]) for x in cases),max(len(x[1]) for x in cases)],
                      fold=f,roles_sha256=digest(cases))
        for name,pred in preds.items():
            values[name] = row_pcc(actual,pred)
            retrieved[name] = retrieve(cases,actual,pred)
            record[name] = dict(PCC_DEG=values[name].mean(), PCC_within=contrast[name].mean(),
                                RMSE=float(np.sqrt(np.square(actual-pred).mean(1)).mean()),
                                auxiliary_cosine5=retrieved[name].mean())
            if name in names:
                record[name]['native_PCC_DEG'] = row_pcc(native[name],pred).mean()
                check(abs(record[name]['native_PCC_DEG']-source['bai'][name]['Full']['pcc_deg_mean']['folds'][f])<2e-6,
                      'native PCC does not reproduce official fold')
                check(abs(record[name]['PCC_DEG']-source['bai'][name]['Full']['pcc_deg_mean']['folds'][f])<2e-6,
                      'PCC does not reproduce official fold')
            if name!='full':
                contrasts[name+'_PCC_DEG'].append((drugs,values['full']-values[name]))
                contrasts[name+'_PCC_within'].append((units[:,1],contrast['full']-contrast[name]))
                contrasts[name+'_auxiliary_cosine5'].append((drugs[[i for i,_ in cases]], retrieved['full']-retrieved[name]))
        with (out/f'comparisons_{f}.npz').open('xb') as stream:
            np.savez(stream,**values,**{k+'_retrieval':v for k,v in retrieved.items()},
                     **{k+'_within':v for k,v in contrast.items()})
        results.append(record)
    model_means = {arm:{key:float(np.mean([item[arm][key] for item in results]))
                        for key in results[0][arm]} for arm in ('full','no_action','XPert','MLP')}
    report = dict(folds=results, means=model_means, model_minus={key:dict(ci95=cluster_ci(parts),
                  estimate=np.mean([v.mean() for _,v in parts])) for key,parts in contrasts.items()},
                  note='Released predictions rescored; auxiliary retrieval is not the published primary task.',
                  source_sha256=file_hash(Path(__file__)),dataset_sha256=digest(receipt),
                  release_sha256=file_hash(archive/'index.csv'),benchmark_commit=source['bai_commit'])
    save(out/'summary.json',report)
    print(model_means,report['model_minus'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data','runs','archive','external','out','raw'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    replay(a.data,a.runs,a.archive,a.external,a.out,a.raw)
