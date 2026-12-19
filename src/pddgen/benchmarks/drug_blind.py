"""Offline reproduction of the public DPB row Pearson and control-block diagnostic.

No model dependency. The public task and the project macro-estimator are NOT
interchangeable. Never promote this result to a signed PDDGen project run.
"""
import hashlib
import numpy as np

from ..data.artifacts import file_hash, save, source_hash
from ..data.drug_blind import read_prepared, members
from ..evaluation.cli import load
from ..evaluation.validation import check, digest


def row_pcc(actual, predicted, stabilizer=1e-8):
    check(actual.shape==predicted.shape and actual.ndim==2, 'mismatched predictions')
    x = actual - actual.mean(1, keepdims=True)
    y = predicted - predicted.mean(1, keepdims=True)
    length = np.sqrt(np.sum(x*x,axis=1) * np.sum(y*y,axis=1))
    return np.divide(np.sum(x*y,axis=1), length + stabilizer,
                     where=length+stabilizer>0, out=np.zeros(len(x),dtype=np.float64))


def _mean(values, groups):
    count = np.bincount(groups)
    sums = np.zeros((len(count), values.shape[1]), dtype=np.float64)
    np.add.at(sums,groups,values)
    return sums/count[:,None]


def within(controls, drug, y, preds):
    # Plate proxy = identical paired controls, not a claim about physical wells.
    keys = np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in controls])
    plate = np.unique(keys,return_inverse=True)[1]
    units, obs_unit = np.unique(np.column_stack([plate, drug]),axis=0,return_inverse=True)
    obs_unit = obs_unit.ravel()
    keep = np.bincount(units[:,0])[units[:,0]] >= 2
    check(keep.any(),'no control block with two different compounds')
    unit_plate = np.unique(units[keep,0],return_inverse=True)[1]
    def residual(a):
        centers = _mean(a, obs_unit)[keep]
        return centers-_mean(centers,unit_plate)[unit_plate]
    actual = residual(y)
    result = {}
    for arm, matrix in preds.items():
        pred = residual(matrix)
        pred[abs(pred).max(1)<1e-3] = 0
        result[arm] = row_pcc(actual,pred,0.)
    return units[keep], result, int(keep[obs_unit].sum())


def cluster_ci(parts, seed=0, draws=2000):
    """Paired, stratified by fold, resampling compounds (not individual genes/rows)."""
    rng = np.random.default_rng(seed)
    boot = np.zeros(draws)
    for ids,diff in parts:
        group = np.unique(ids,return_inverse=True)[1]
        n, total = np.bincount(group), np.bincount(group,weights=diff)
        for start in range(0,draws,100):
            sampled = rng.integers(0,len(n),size=(min(100,draws-start),len(n)))
            boot[start:start+len(sampled)] += total[sampled].sum(1) / n[sampled].sum(1)
    return np.quantile(boot/len(parts),[.025,.975]).tolist()


def _read_arm(root, hashes, indices, ids, name):
    meta = load(root/'fit.json')
    check(file_hash(root/'fit.json')==hashes['fit'] and meta['no_action']==(name=='no_action'), 'wrong arm')
    check(file_hash(root/'best.pt')==meta['model_sha256'], 'model mismatch')
    check(file_hash(root/'epochs.jsonl')==meta['history_sha256'], 'log mismatch')
    check(file_hash(root/'predictions.npz')==hashes['predictions'], 'changed predictions')
    with np.load(root/'predictions.npz',allow_pickle=False) as z:
        check(np.array_equal(z['row'],indices) and np.array_equal(z['ids'],ids), 'row mismatch')
        y = z['delta']
        check(y.shape==(len(indices),978) and np.isfinite(y).all(), 'invalid delta')
    return y


def score(root, runs, out):
    data,receipt = read_prepared(root)
    config = receipt['config']
    plan = load(runs/'plan.json')
    lock = load(runs/'locked.json')
    check(digest(plan)==lock['plan_sha256'] and plan['dataset_sha256']==digest(receipt)
          and plan['config']==config, 'unbound predictions')
    check(config['folds']==list(range(5)) and config['arms']==['full','no_action'], 'incomplete protocol')
    out.mkdir(parents=True, exist_ok=False)
    metrics, contrasts, block_contrasts = [], [], []
    for f in config['folds']:
        name = f'fold{f}'
        folder = runs/name
        summary = load(folder/'lock.json')
        check(file_hash(folder/'lock.json')==lock['folds'][name] and
              summary['split_ids']==config['fold_ids_sha256'][f], 'wrong split or lock')
        _,_,ix = members(data['group'],f)
        check(len(ix)==config['test_rows'][f], 'incomplete fold')
        predictions = {arm:_read_arm(folder/arm,summary['artifacts'][arm],ix,data['ids'][ix],arm)
                       for arm in config['arms']}
        control = data['control'][ix]
        actual = data['treated'][ix]-control
        drugs = data['drugs'][ix]
        clean = data['clean'][ix]
        units,block,covered = within(control,drugs,actual,predictions)
        row = dict(fold=f, rows=len(ix), drugs=len(set(drugs)), clean_rows=int(sum(clean)),
                   control_block_units=len(units), control_block_rows=covered)
        details = dict(row=ix,unit=units,clean=clean)
        for arm,pred in predictions.items():
            pcc = row_pcc(actual,pred)
            rmse = np.sqrt(np.mean((actual-pred)**2,axis=1))
            row[arm] = dict(PCC_DEG=float(pcc.mean()), delta_RMSE=float(rmse.mean()),
                            PCC_within=float(block[arm].mean()), clean_PCC_DEG=float(pcc[clean].mean()))
            details[arm+'_pcc'],details[arm+'_rmse'],details[arm+'_within'] = pcc,rmse,block[arm]
        contrasts.append((drugs,details['full_pcc']-details['no_action_pcc']))
        block_contrasts.append((units[:,1],block['full']-block['no_action']))
        with (out/(name+'.npz')).open('xb') as handle:
            np.savez(handle,**details)
        row['details_sha256'] = file_hash(out/(name+'.npz'))
        metrics.append(row)
        print(f, row['full'], row['no_action'], flush=True)
    result = dict(track=config['track'], status='public_five_fold_offline', folds=metrics,
                  dataset_sha256=digest(receipt), prediction_lock_sha256=digest(lock),
                  scoring_sha256=source_hash('benchmarks/drug_blind.py'),
                  uncertainty='2000 paired compound resamples within fixed folds; not retraining uncertainty')
    for arm in config['arms']:
        result[arm] = {}
        for key in metrics[0][arm]:
            values = [item[arm][key] for item in metrics]
            result[arm][key] = dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))
    result['paired'] = {key:dict(estimate=result['full'][key]['mean']-result['no_action'][key]['mean'],
                                 ci95=cluster_ci(parts)) for key,parts in [('PCC_DEG',contrasts),('PCC_within',block_contrasts)]}
    save(out/'summary.json',result)
    print(result['full'],result['no_action'],result['paired'])
