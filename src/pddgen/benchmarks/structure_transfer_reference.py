"""Independent structure-only residual transfer, not an original UnDetect run.

Adapted experimental design: CyclopsRay/UnDetect, MIT, commit below. Use only
the shared + cell-line transfer stage (not its PC interaction); the background
is the locked fold-local PDDGen no-action arm. No upstream code or weights run.
"""
from itertools import product
from pathlib import Path
import platform
import time
from zipfile import ZipFile

import numpy as np
import scipy
from scipy.linalg.lapack import sposv
from scipy.sparse import csr_matrix

from .drug_blind import row_pcc, within
from ..data.artifacts import file_hash, save
from ..data.drug_blind import members, read_prepared
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.cli import load
from ..evaluation.validation import check, digest

METHOD = 'Morgan-Tanimoto residual transfer (PDDGen no-action background; independent adaptation)'
COMMIT = 'c7e835915f1b6390efe82294486e2cd7d2c34d62'
LAMBDAS = (0.1, 0.3, 1., 3., 10., 30., 100.)
SCALES = (0., 0.25, 0.5, 0.75, 1., 1.25, 1.5, 2.)
BLOCK = 256


def chunks(n):
    for first in range(0, n, BLOCK):
        yield slice(first, min(first+BLOCK, n))


def kernel_rows(bits, out):
    """Parameter-free pairwise kernel. No population normalization or learning here."""
    indptr = np.cumsum([0] + [len(x) for x in bits])
    indices = np.asarray([v for row in bits for v in row], dtype=np.int32)
    x = csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(bits), 2048))
    size = np.diff(indptr).astype('f4')
    for s in chunks(len(bits)):
        joint = (x[s] @ x.T).toarray()
        union = size[s, None] + size[None, :] - joint
        out[s] = joint / np.maximum(union, 1)


def features(smiles, kernel_path):
    from rdkit import rdBase
    with rdBase.BlockLogs():
        bits = [(describe_smiles(str(s)) or {}).get('fingerprint', []) for s in smiles]
    n = len(bits)
    check(not kernel_path.exists(), 'kernel already present')
    k = np.lib.format.open_memmap(kernel_path, mode='w+', shape=(n, n), dtype='f4')
    kernel_rows(bits, k)
    k.flush()


def split(data, f):
    tr, va, te = members(data['group'], f)
    train, valid, test = (set(data['drug'][r]) for r in (tr, va, te))
    check(all((train, valid, test)) and not (train & valid or train & test or valid & test),
          'drug overlap or empty split')
    return tr, va, te


def fit_targets(data, bg, rows):
    """Training-only per-compound mean residuals; callers may further restrict to one cell line."""
    basis, inv, counts = np.unique(data['drug'][rows], return_inverse=True, return_counts=True)
    mean = np.zeros((len(basis), bg.shape[1]), dtype=np.float32)
    for s in chunks(len(rows)):
        r = rows[s]
        residual = data['treated'][r] - data['control'][r] - bg[data['context'][r]]
        np.add.at(mean, inv[s], residual)
    mean /= counts[:, None]
    return basis, mean


def ridge(kernel, basis, mean, lam):
    """One float32 train-only Cholesky workspace, never an observation × observation Gram."""
    check(lam > 0 and len(basis) == len(mean) and np.isfinite(mean).all(), 'invalid kernel fit')
    gram = np.empty((len(basis), len(basis)), dtype=np.float32, order='F')
    for s in chunks(len(basis)):
        gram[:, s] = kernel[np.ix_(basis[s], basis)].T
    gram.ravel(order='F')[::len(basis)+1] += lam
    _, coef, status = sposv(gram, mean.copy(order='F'), lower=True, overwrite_a=1, overwrite_b=1)
    check(status == 0 and np.isfinite(coef).all(), 'Cholesky solve failed')
    return coef


def project(kernel, basis, coef, query):
    check(coef.dtype == np.float32 and coef.ndim == 2 and len(coef) == len(basis), 'bad coefficients')
    pred = np.empty((len(query), coef.shape[1]), np.float32)
    for s in chunks(len(query)):
        pred[s] = kernel[np.ix_(query[s], basis)] @ coef
    return pred


def validation_moments(data, bg, va, shared, line=None):
    """Store only 4×4 inner products per row for the validation PCC grid."""
    out = np.empty((len(va), 4, 4), dtype=np.float64)
    for s in chunks(len(va)):
        r = va[s]
        m = np.empty((len(r), 4, bg.shape[1]), dtype=np.float64)
        m[:, 0] = data['treated'][r] - data['control'][r]
        m[:, 1] = bg[data['context'][r]]
        m[:, 2] = shared[data['drug'][r]]
        m[:, 3] = line[s] if line is not None else 0
        m -= m.mean(2, keepdims=True)
        out[s] = m @ m.transpose(0, 2, 1)
    check(np.isfinite(out).all(), 'invalid validation moments')
    return out


def pcc_grid_value(m, g, h):
    x = np.array([0., 1., g, h])
    cross = m @ x
    denom = np.sqrt(np.maximum(m[:, 0, 0] * (cross @ x), 0.)) + 1e-8
    return float((cross[:, 0] / denom).mean())


def store(archive, name, values):
    with archive.open(name+'.npy', 'w') as stream:
        np.save(stream, values, allow_pickle=False)


def by_line(data, rows):
    for cell in np.unique(data['lines'][rows]):
        yield int(cell), np.flatnonzero(data['lines'][rows] == cell)


def shared_predictions(kernel, ref, alpha, targets):
    q = np.unique(targets)
    out = np.zeros((len(kernel), alpha.shape[1]), dtype=np.float32)
    out[q] = project(kernel, ref, alpha, q)
    return out


def fit_transfer(data, bg, kernel, fold, dest, lambdas=LAMBDAS, scales=SCALES):
    """The only label reads are fit_targets(train) and validation_moments(valid)."""
    tr, va, _ = split(data, fold)
    basis, mean = fit_targets(data, bg, tr)
    trial = []
    winner = None
    for lam in lambdas:
        alpha = ridge(kernel, basis, mean, lam)
        shared = shared_predictions(kernel, basis, alpha, data['drug'][va])
        moments = validation_moments(data, bg, va, shared)
        scores = [pcc_grid_value(moments, g, 0.) for g in scales]
        trial.append(scores)
        choice = max((s, lam, g) for s, g in zip(scores, scales))
        if winner is None or choice > winner:
            winner = choice
            chosen = alpha
        del shared, alpha
    del mean
    valid, lam, g0 = winner
    # Save line-specific coefficients as independent NPZ members. Never retain all 164 fits in RAM.
    with ZipFile(dest, 'x') as archive:
        store(archive, 'shared_basis', basis)
        store(archive, 'shared_alpha', chosen)
        for c, loc in by_line(data, tr):
            ref, target = fit_targets(data, bg, tr[loc])
            store(archive, f'line{c}_basis', ref)
            store(archive, f'line{c}_alpha', ridge(kernel, ref, target, lam))
    del chosen
    with np.load(dest, allow_pickle=False) as coeff:
        shared, line = components(data, kernel, tr, va, coeff)
        moments = validation_moments(data, bg, va, shared, line)
    pool = [(pcc_grid_value(moments, g, h), g, h) for g, h in product(scales, repeat=2)]
    best, g, h = max(pool, key=lambda r: r[0])
    return dict(ridge=lam, shared_weight=g, line_weight=h, validation_pcc=best,
                validation_background_pcc=pcc_grid_value(moments, 0., 0.),
                shared_stage_pcc=valid, shared_stage_weight=g0, lambda_scale_grid=trial,
                shared_line_scale_grid=[s for s, _, _ in pool], coefficients_sha256=file_hash(dest))


def components(data, kernel, tr, query, coeff):
    def block(name, train, targets, shared=False):
        ref = coeff[name+'_basis']
        check(np.array_equal(ref, np.unique(data['drug'][train])), 'basis does not match training drugs')
        fn = shared_predictions if shared else project
        return fn(kernel, ref, coeff[name+'_alpha'], data['drug'][targets])
    shared = block('shared', tr, query, True)
    line = np.zeros((len(query), shared.shape[1]), dtype=np.float32)
    for c, loc in by_line(data, query):
        train = tr[data['lines'][tr] == c]
        if len(train):
            line[loc] = block(f'line{c}', train, query[loc])
    return shared, line


def predict(data, bg, kernel, fold, weights, settings):
    tr, _, te = split(data, fold)
    check(file_hash(weights) == settings['coefficients_sha256'], 'changed coefficients')
    with np.load(weights, allow_pickle=False) as coeff:
        shared, delta = components(data, kernel, tr, te, coeff)
    delta *= settings['line_weight']
    for s in chunks(len(te)):
        r = te[s]
        delta[s] += bg[data['context'][r]] + settings['shared_weight'] * shared[data['drug'][r]]
    check(np.isfinite(delta).all(), 'nonfinite predictions')
    unresolved = kernel.diagonal()[data['drug'][te]] == 0
    check(np.array_equal(delta[unresolved], bg[data['context'][te[unresolved]]]), 'fallback changed')
    return delta


def validate_prediction(path, row, ids, genes):
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == {'row','ids','delta'} and z['row'].dtype.kind in 'iu' and
              z['ids'].dtype.kind == 'U' and np.array_equal(z['row'], row) and
              np.array_equal(z['ids'], ids), 'prediction identity mismatch')
        pred = z['delta']
    check(pred.shape == (len(row),genes) and pred.dtype == np.float32 and
          np.isfinite(pred).all(), 'invalid prediction matrix')
    return pred


def metrics(data, bg, te, pred, previous, expected_hash):
    """Evaluate after all five prediction hashes are locked; slice on intact control blocks."""
    check(file_hash(previous) == expected_hash, 'changed baseline prediction')
    raw = validate_prediction(previous, te, data['ids'][te], pred.shape[1])
    error = max(float(np.abs(raw[s]-bg[data['context'][te[s]]]).max()) for s in chunks(len(te)))
    check(error < 1e-4, 'background diverged from frozen no-action predictions')
    del raw
    pcc, rmse, control_pcc = (np.empty(len(te)) for _ in range(3))
    for s in chunks(len(te)):
        r = te[s]
        y = data['treated'][r] - data['control'][r]
        pcc[s] = row_pcc(y, pred[s])
        rmse[s] = np.sqrt(np.square(y-pred[s]).mean(1))
        control_pcc[s] = row_pcc(y, bg[data['context'][r]])
    ctx = data['context'][te]
    keys = np.unique(ctx)
    num_units, covered, total = 0, 0, 0.
    for s in chunks(len(keys)):
        take = np.flatnonzero(np.isin(ctx, keys[s]))
        r = te[take]
        # Skip blocks for which the within-control diagnostic is undefined.
        pairs = np.unique(np.column_stack([ctx[take], data['drug'][r]]), axis=0)
        if len(pairs) == len(keys[s]):
            continue
        x = data['control'][r]
        units, result, count = within(x, data['drugs'][r], data['treated'][r]-x, {'transfer':pred[take]})
        total += result['transfer'].sum()
        num_units += len(units)
        covered += count
    check(num_units > 0, 'no evaluable within-control blocks')
    return dict(PCC_DEG=float(pcc.mean()), delta_RMSE=float(rmse.mean()),
                clean_PCC_DEG=float(pcc[data['clean'][te]].mean()), PCC_within=float(total/num_units),
                background_PCC_DEG=float(control_pcc.mean()), improvement=float((pcc-control_pcc).mean()),
                control_block_units=num_units, control_block_rows=covered, background_replay_max_abs=error)


def protocol(root, out, context, receipt, index_sha, driver_sha):
    ref = root/'.pdd_cache/ud_reference'
    check(file_hash(ref/'LICENSE.txt') == '5fa78f3052309ed657c5d4547066ed6dc31e500a3d10365082e04e5a4f3d7dd2',
          'reference license mismatch')
    paths = [ref/'LICENSE.txt', ref/'run_sdst_hybrid.py.txt', ref/'cache_undetect.py.txt',
             root/'.pdd_cache/dpb_check/ud_README.md.txt', root/'.pdd_cache/dpb_check/ud_sdst_view_ablation.py.txt']
    return dict(method=METHOD, commit=COMMIT, license='MIT (reference only)',
                reference={p.name:file_hash(p) for p in paths}, run_index_sha256=index_sha,
                source_sha256=file_hash(__file__), driver_sha256=driver_sha,
                context_sha256=digest(context), dataset_sha256=digest(receipt),
                environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 rdkit=rdkit_version(), torch=context['torch'], device='cpu', threads=1),
                kernel='Tanimoto on RDKit cleaned single-component binary Morgan-2, 2048 bits; '
                       'unresolved = zero kernel row (background only), preserve all samples',
                variations='Frozen fold-local PDDGen no_action instead of original MLP; strict parent policy; '
                           'float32 direct Cholesky; no external targets/MoA/morphology or PC interaction',
                splits='SDST 131419: test f, validation (f+1)%5, train remaining; drug identity not scaffold',
                fit='Mean training residuals per drug shared and within each line. Unseen line: shared only.',
                selection='Validation mean row delta PCC. Grid1: lambda then shared scale, larger ties; '
                          'Grid2: shared then line scales (flattened row-major), first tie. Test labels post-lock only.',
                lambdas=list(LAMBDAS), scales=list(SCALES), fold_ids=receipt['config']['fold_ids_sha256'],
                control_block='identical raw paired controls (not physical plate)',
                source_status='independent adaptation; not a reproduction of original UnDetect metric')


def run(stage, root, data_root, base, out, index, receipt, index_sha, driver_sha):
    context = load(out/'context.json')
    check(context['index_sha256'] == index_sha and context['driver_sha256'] == driver_sha and
          context['control_index_sha256'] == file_hash(out/'control_index.npy'), 'changed context inputs')
    data, data_receipt = read_prepared(data_root)
    check(receipt == data_receipt and digest(data['ids'].tolist()) == receipt['split_ids_sha256'], 'identity mismatch')
    data['context'] = np.load(out/'control_index.npy', allow_pickle=False)
    drugs, first, inv = np.unique(data['drugs'], return_index=True, return_inverse=True)
    data['drug'] = inv.ravel()
    smiles = data.pop('smiles')[first]
    meta = protocol(root, out, context, receipt, index_sha, driver_sha)
    kpath = out/'structure_kernel.npy'
    if stage == 'fit':
        save(out/'protocol.json', meta)
        features(smiles, kpath)
    else:
        check(load(out/'protocol.json') == meta, 'protocol changed')
    kernel = np.load(kpath, mmap_mode='r', allow_pickle=False)
    check(kernel.shape == (len(drugs), len(drugs)), 'kernel shape')
    lock = dict(protocol_sha256=file_hash(out/'protocol.json'), kernel_sha256=file_hash(kpath), folds={})
    if stage != 'fit':
        sealed = load(out/'locked.json')
        check(all(lock[k] == sealed[k] for k in ('protocol_sha256','kernel_sha256')), 'changed kernel or protocol')
    scores, coverage = [], np.zeros(len(inv), dtype=np.int8)
    for f in range(5):
        start = time.monotonic()
        folder = out/f'fold{f}'
        tr, va, te = split(data, f)
        coverage[te] += 1
        node = context['folds'][f]
        check(node['fold'] == f and node['model_sha256'] == index[f'runs/drug_blind_v1/fold{f}/no_action/best.pt']
              and file_hash(folder/'background.npy') == node['background_sha256'], 'wrong background')
        bg = np.load(folder/'background.npy', mmap_mode='r', allow_pickle=False)
        missing = kernel.diagonal()[data['drug'][te]] == 0
        count = len(np.unique(data['drug'][te[missing]]))
        check(count == receipt['alias_audit'][f]['unresolved'] and len(te) == receipt['config']['test_rows'][f],
              'changed unresolved or testing population')
        stats = dict(fold=f, train_rows=len(tr), valid_rows=len(va), test_rows=len(te),
                     clean_rows=int(data['clean'][te].sum()), unresolved_drugs=count,
                     unresolved_rows=int(missing.sum()), fold_ids_sha256=meta['fold_ids'][f],
                     test_ids_sha256=digest(data['ids'][te].tolist()), background_sha256=node['background_sha256'])
        weights, pred_path, fit = (folder/n for n in ('coefficients.npz','predictions.npz','fit.json'))
        if stage == 'fit':
            settings = fit_transfer(data, bg, kernel, f, weights)
            save(fit, {**stats, **settings})
            pred = predict(data, bg, kernel, f, weights, settings)
            with pred_path.open('xb') as handle:
                np.savez(handle, row=te, ids=data['ids'][te], delta=pred)
            del pred
        lock['folds'][str(f)] = dict(fit_sha256=file_hash(fit), predictions_sha256=file_hash(pred_path))
        if stage != 'fit':
            check(lock['folds'][str(f)] == sealed['folds'][str(f)], 'prediction lock mismatch')
            settings = load(fit)
            check(all(settings[k] == v for k, v in stats.items()), 'fold provenance mismatch')
            pred = validate_prediction(pred_path, te, data['ids'][te], 978)
            replay = predict(data, bg, kernel, f, weights, settings)
            check(np.array_equal(replay, pred), 'coefficient replay mismatch')
            del replay
            previous = base / f'fold{f}/no_action/predictions.npz'
            values = metrics(data, bg, te, pred, previous, index[previous.relative_to(root).as_posix()])
            del pred
            record = dict(**stats, **values, replay_max_abs=0., predictions_sha256=file_hash(pred_path),
                          **{k:settings[k] for k in ('ridge', 'shared_weight', 'line_weight', 'validation_pcc',
                                                    'coefficients_sha256')})
            if stage == 'score':
                save(folder/'summary.json', record)
            else:
                check(record == load(folder/'summary.json'), 'score mismatch')
            scores.append(record)
            print('fold', f, 'metrics', values, flush=True)
        print(stage, f, 'seconds', round(time.monotonic()-start, 2), 'lambda,g,h',
              settings['ridge'], settings['shared_weight'], settings['line_weight'], flush=True)
    check((coverage == 1).all() and len(coverage) == 78453, 'incomplete OOF coverage')
    if stage == 'fit':
        save(out/'locked.json', lock)
        return
    check(sealed == lock, 'fold set mismatch')
    keys = ['PCC_DEG', 'delta_RMSE', 'PCC_within', 'clean_PCC_DEG', 'background_PCC_DEG', 'improvement']
    agg = {k: [r[k] for r in scores] for k in keys}
    summary = dict(method=METHOD, protocol=meta, lock_sha256=file_hash(out/'locked.json'), folds=scores,
                   rows=len(coverage), unresolved_rows=sum(r['unresolved_rows'] for r in scores),
                   unresolved_drugs=sum(r['unresolved_drugs'] for r in scores),
                   means={k:float(np.mean(x)) for k,x in agg.items()},
                   sd={k:float(np.std(x,ddof=1)) for k,x in agg.items()},
                   replay='Stored coefficients and cached frozen backbone: exact float32 agreement; equal-fold means.')
    if stage == 'score':
        save(out/'summary.json', summary)
    else:
        check(summary == load(out/'summary.json'), 'summary mismatch')
    print(stage, summary['means'], flush=True)
