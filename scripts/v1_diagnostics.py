"""Post-hoc checks of frozen outputs; no model fitting, sampling or tuning."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval_supplement import (inputs, predictors, prior, ANCHOR, ROOT, file_hash, save, load, check)
from pddgen.evaluation.chemistry import describe_smiles


OUT = ROOT/'runs/v1_output_diagnostics'
ARMS = ('PDDGen', 'NoDrug', 'XPert', 'MLP', 'TranSiGen', 'StructureTransfer')


def split_mse(truth, pred, block):
    """Exact per-row decomposition. Means use all rows, including singleton blocks."""
    check(pred.shape == truth.shape and pred.ndim == 2 and len(block) == len(truth) > 0, 'bad pairing')
    n = np.bincount(block)
    check(np.all(n > 0), 'empty block')
    err = pred.astype('f8') - truth
    total = float(np.mean(err**2))
    means = np.zeros((len(n), truth.shape[1]), dtype='f8')
    np.add.at(means, block, err)
    means /= n[:,None]
    shared = float(np.sum(n[:,None]*means**2) / err.size)
    err -= means[block]
    residual = float(np.mean(err**2))
    check(np.isfinite(total) and abs(total - shared - residual) < 1e-11, 'MSE components do not reconcile')
    return dict(mse=total, block_mean=shared, within=residual)


def response(data, hashes, pinned):
    rows = []; records = prior.releases()
    for f in range(5):
        ix = prior.members(data['group'], f)[2]
        controls = data['control'][ix]
        keys = [hashlib.sha256(row.tobytes()).hexdigest() for row in controls]
        block = np.unique(keys, return_inverse=True)[1].ravel()
        truth = data['treated'][ix]-controls
        n = np.bincount(block)
        denom = split_mse(truth, np.zeros_like(truth), block)['within']
        check(denom > 0, 'empty residual')
        scores = {}
        for arm in ARMS:
            pred, _ = predictors(arm, f, records, hashes, ix, data, pinned)
            r = split_mse(truth, pred, block)
            r['within_gain'] = 1 - r['within']/denom
            scores[arm] = r
            del pred
        rows.append(dict(fold=f, rows=len(ix), blocks=len(n), singletons=int(np.sum(n == 1)),
                         truth_residual_mse=denom, scores=scores))
        print(f, len(ix), scores['PDDGen'], scores['NoDrug'], flush=True)
    check(sum(v['rows'] for v in rows) == 78453, 'missing held-out rows')
    means = {k:{m:float(np.mean([r['scores'][k][m] for r in rows])) for m in rows[0]['scores'][k]} for k in ARMS}
    differences = [{k:r['scores']['PDDGen'][k]-r['scores']['NoDrug'][k] for k in ('mse','block_mean','within')}
                   for r in rows]
    return dict(folds=rows, means=means, full_minus_no_drug=differences,
                description='Match exact raw control per fold. All test rows, row weights, then equal fold means. '
                            'Total MSE = block mean error + within-block error. Singleton residuals are zero. '
                            'within_gain = 1 - within error / observed within variation. Not PCC, RMSE or causal attribution.')


def generation(hashes):
    rel = 'runs/sciplex_v2/predictions/conditional_generation/full.json'
    check(file_hash(ROOT/rel) == hashes[rel], 'changed original ledger')
    run = load(ROOT/rel)
    groups = {key: Counter() for key in ('attempts', 'permuted_attempts')}
    changes = Counter(); observations = []
    def selected(ledger):
        pairs = sorted((a['rank'],describe_smiles(a['raw_output'])['parent_id']) for a in ledger if 'rank' in a)
        check([i for i,_ in pairs] == list(range(1,len(pairs)+1)) and len(pairs) <= 5, 'nonconsecutive ranks')
        result = [s for _,s in pairs]
        check(len(set(result)) == len(pairs), 'repeated selection')
        return result
    for row in run['rows']:
        a, b = row['attempts'], row['permuted_attempts']
        check(row['query_id'] != row['mismatch_id'] and len(a)==len(b)==128, 'bad matched pair')
        for key in groups:
            groups[key].update(t['status'] for t in row[key])
        raw = [i.get('raw_output') != j.get('raw_output') for i,j in zip(a,b,strict=True)]
        check(not any(raw[:32]), 'starting batch changed')
        l, r = selected(a), selected(b)
        changes['changed_later_draws'] += sum(raw)
        changes['changed_raw_queries'] += int(any(raw))
        changes['changed_top5_set'] += int(set(l) != set(r))
        changes['changed_ordered_list'] += int(l != r)
        changes['either_empty'] += int(not l or not r)
        changes['both_empty'] += int(not l and not r)
        observations.append([len(l), len(r), len(set(l)&set(r))])
    check(len(observations)==28 and all(sum(c.values())==3584 for c in groups.values()), 'bad coverage')
    return dict(n=28, later_draws=28*96, counts=groups, changes=changes,
                top5_slot_counts=np.sum(observations,axis=0).tolist(), ledger=hashes[rel],
                scope='Original versus paired target swap. IDs compared after evaluator standardization. '
                      'Two failed decodes both lack output. Change is not biological validation.')


if __name__ == '__main__':
    check(not OUT.exists(), 'use a fresh directory')
    data, hashes, pinned = inputs()
    scores=response(data, hashes, pinned)
    with rdBase.BlockLogs():
        g=generation(hashes)
    out=dict(audit=ANCHOR, code=file_hash(__file__), retrieval_code=file_hash(Path(__file__).with_name('retrieval_supplement.py')),
             response=scores, generation=g)
    save(OUT/'summary.json',out)
    print(scores['means'],g,'sha256',file_hash(OUT/'summary.json'))
