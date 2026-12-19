"""Independent HuH-7 Morgan predictors. Fit, predict, and score in separate processes.

Each phase prints a commitment for the next phase's --expected argument. No PDDGen
weights, PDDGen responses, sensitivity-tuned parameters or new structures are used.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

from hcc_reference import CASE, INDEX, ROOT, evaluate_screen, readouts
from pddgen.data.artifacts import file_hash, save
from pddgen.data.drug_blind import members
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version, tanimoto
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, identifiers

DATA = ROOT / 'data/processed/drug_blind_v1'
SPLIT = ROOT / 'data/raw/zenodo22095049/split131419_fold0.csv'
OUT = ROOT / 'runs/baseline_hcc_fit_v1'
READOUT_SHA = '0269f99fabd6328b6699263663637cb5faac8fe74d77a5b7e24370ea261a7a49'
RIDGE = 1.0
RULES = dict(fold=0, cell='HUH7', training='mean of paired treated-control deltas by resolved parent',
             fingerprint='RDKit standardized single-parent Morgan radius 2, 2048 binary bits',
             nearest='1-NN; equal weight to all exact Tanimoto maximum ties',
             krr='KRR on training-parent centered responses with training mean added back',
             ridge=RIDGE, selection='fixed in advance; no validation or screening-based choice',
             score='negative RMSE on 164 reversed unit signs; secondary unweighted bidirectional KS on a 978-gene background',
             seeds=[], deterministic=True, higher_is_better=True, top_k=5)


def inputs():
    index = ROOT / 'reports/run_index.json'
    check(file_hash(index) == INDEX and file_hash(ROOT / 'scripts/hcc_reference.py') == READOUT_SHA,
          'changed v1 index or readout')
    hashes = load(index)['sha256']
    source = [k for k in hashes if k.startswith('src/pddgen/') and k.endswith('.py')]
    check(all(file_hash(ROOT/k) == hashes[k] for k in source), 'changed v1 code')
    return hashes


def committed(path, sha):
    data = load(path)
    check(file_hash(path) == sha == digest(data) and data['script_sha256'] == file_hash(__file__)
          and data['run_index_sha256'] == INDEX, 'wrong commitment or script')
    return data


def publish(path, **data):
    check('torch' not in sys.modules, 'unexpected model dependency')
    save(path, dict(run_index_sha256=INDEX, script_sha256=file_hash(__file__), readout_sha256=READOUT_SHA, **data))
    print(file_hash(path))


def save_arrays(path, **data):
    with path.open('xb') as stream:
        np.savez(stream, **data)
    return file_hash(path)


def verify_rows(ids, drugs, cells, group, official):
    """Audit identities only across splits, then restrict feature access to training."""
    check(np.isin(group, range(5)).all(), 'unknown fold')
    train, valid, test = members(group, 0)
    tr, va, te = (set(drugs[ix]) for ix in (train, valid, test))
    check(not (tr & va or tr & te or va & te), 'held-out drug in training')
    for i, (sid, drug, cell, fold, row) in enumerate(zip(ids, drugs, cells, group, official, strict=True)):
        role = 'test' if fold == 0 else 'valid' if fold == 1 else 'train'
        check((sid, int(drug), int(cell), role) == (row['sample_id'], int(row['drug_id']), int(row['cell_id']), row['split']),
              f'official identity or split mismatch at {i}')
    selected = train[np.char.startswith(ids[train], 'HUH7:')]
    check(len(selected) > 0 and len(np.unique(cells[selected])) == 1, 'missing or conflicting HuH-7 rows')
    return selected, dict(fold0_train=len(train), fold0_valid=len(valid), fold0_test=len(test),
                          checked_identity_rows=len(ids), train_heldout_drug_intersection=0,
                          huh7_rows=len(selected), huh7_drug_ids=len(set(drugs[selected])))


def selected_strings(path, rows, count):
    # Numpy does not mmap individual NPZ entries. Seek to just the training rows
    # rather than expanding 140 MB of Unicode strings or exposing held-out inputs.
    with ZipFile(path) as archive, archive.open('smiles.npy') as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        check(version in ((1, 0), (2, 0)), 'unsupported NPY header')
        read = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, _, dtype = read(f)
        check(shape == (count,) and dtype.kind == 'U', 'wrong structure dtype or length')
        offset = f.tell()
        result = []
        for i in rows:
            f.seek(offset + int(i) * dtype.itemsize)
            result.append(str(np.frombuffer(f.read(dtype.itemsize), dtype=dtype, count=1)[0]))
        return result


def training_rows():
    hashes = inputs()
    receipt_path = DATA/'receipt.json'
    check(file_hash(receipt_path) == hashes['data/processed/drug_blind_v1/receipt.json'], 'changed receipt')
    receipt = load(receipt_path)
    check(file_hash(SPLIT) == receipt['config']['fold_ids_sha256'][0], 'changed fold-0 identity file')
    for name in ('public.npz', 'controls.npy', 'treated.npy'):
        check(file_hash(DATA/name) == receipt['data_sha256'][name], 'changed L1000 array')
    with np.load(DATA/'public.npz', allow_pickle=False) as z, SPLIT.open(encoding='utf-8', newline='') as stream:
        ids, group = z['ids'], z['group']
        check(digest(ids.tolist()) == receipt['split_ids_sha256'], 'different original sample order')
        rows, audit = verify_rows(ids, z['drugs'], z['lines'], group, csv.DictReader(stream))
        check(len(ids) == 78453 and len(rows) == 26, 'wrong cohort')
    smiles = selected_strings(DATA/'public.npz', rows, len(ids))
    def take(name):
        x = np.load(DATA/name, mmap_mode='r', allow_pickle=False)
        check(x.shape == (len(ids), 978) and x.dtype == np.float32, 'wrong expression coordinates')
        return x[rows]
    control = take('controls.npy')
    delta = take('treated.npy') - control
    check(np.isfinite(delta).all(), 'invalid training observations')
    audit.update(row_index_base=0, groups=group[rows].tolist(), training_rows=rows.tolist(),
                 fit_control_sha256=digest(np.unique(control, axis=0).mean(axis=0).tolist()))
    return rows, smiles, delta, audit, receipt


def aggregate(smiles, delta):
    """Initial order is the first occurrence in the published training rows."""
    from rdkit import rdBase
    parents, bits, assignment = {}, [], []
    with rdBase.BlockLogs():
        for s in smiles:
            d = describe_smiles(s)
            if d is None:
                assignment.append(-1)
                continue
            key = d['parent_id']
            if key not in parents:
                parents[key] = len(parents)
                bits.append(d['fingerprint'])
            assignment.append(parents[key])
    assignment = np.array(assignment, dtype=np.int64)
    check(len(assignment) == len(delta) and len(bits) >= 2, 'insufficient training structures')
    y = np.stack([delta[assignment == i].mean(axis=0, dtype=np.float64) for i in range(len(bits))])
    return list(parents), bits, assignment, y


def kernel(a, b):
    return np.array([[tanimoto(x, y) for y in b] for x in a])


def fit_ridge(gram, y):
    check(gram.shape == (len(y),len(y)) and np.isfinite(y).all() and np.allclose(gram, gram.T), 'invalid training kernel')
    bias = y.mean(axis=0)
    coef = np.linalg.solve(gram + RIDGE*np.eye(len(y)), y - bias)
    return bias, coef


def project(cross, y, bias, coef):
    check(cross.ndim == 2 and cross.shape[1] == len(y) and np.isfinite(cross).all()
          and np.all((cross>=0) & (cross<=1)), 'invalid cross kernel')
    ties = cross == cross.max(axis=1, keepdims=True)
    weights = ties / ties.sum(axis=1, keepdims=True)
    return {'morgan_nn': weights @ y, 'morgan_krr': bias + cross @ coef}, weights


def fit(out):
    check(not out.exists(), 'use a fresh output path')
    rows, smiles, delta, audit, receipt = training_rows()
    parents, bits, assignment, y = aggregate(smiles, delta)
    bias, coef = fit_ridge(kernel(bits, bits), y)
    audit.update(unresolved_rows=int((assignment < 0).sum()), resolved_rows=int((assignment >= 0).sum()),
                 training_parents=len(parents), repeated_resolved_rows=int((assignment >= 0).sum())-len(parents))
    out.mkdir(parents=True, exist_ok=False)
    sha = save_arrays(out/'coefficients.npz', rows=rows, assignment=assignment, y=y, bias=bias, alpha=coef)
    publish(out/'fit.json', audit=audit, protocol=RULES, dataset_sha256=digest(receipt),
            panel_sha256=receipt['panel_sha256'], fold0_sha256=file_hash(SPLIT), parents_sha256=digest(parents),
            coefficients_sha256=sha, chemistry=rdkit_version(), numpy=np.__version__, python=sys.version.split()[0])


def case(hashes):
    check(file_hash(ROOT/(CASE+'manifest.json')) == hashes[CASE+'manifest.json'], 'changed case manifest')
    manifest, public = (load(ROOT/(CASE+name+'.json')) for name in ('manifest', 'public'))
    check(digest(public) == manifest['public'] and public['chemistry'] == rdkit_version(), 'wrong case')
    check(len(identifiers(public['library'])) == 62 and len(set(public['indices'])) == 164
          and len(public['target']) == 164 and public['config']['top_k'] == 5, 'wrong case size')
    return public, manifest


def predict(out, expected):
    fit_info = committed(out/'fit.json', expected)
    check(file_hash(out/'coefficients.npz') == fit_info['coefficients_sha256'], 'wrong fit data')
    rows, smiles, delta, audit, receipt = training_rows()
    parents, bits, assignment, y = aggregate(smiles, delta)
    check(digest(parents) == fit_info['parents_sha256'] and fit_info['protocol'] == RULES, 'changed basis')
    public, manifest = case(inputs())
    check(public['dataset_sha256'] == digest(receipt) == fit_info['dataset_sha256'] and
          digest(public['baseline']) == audit['fit_control_sha256'], 'case and training rows disagree')
    qbits = [describe_smiles(s)['fingerprint'] for s in public['library']]
    cross = kernel(qbits, bits)
    with np.load(out/'coefficients.npz', allow_pickle=False) as z:
        check(all(np.array_equal(value, z[key]) for key, value in [('rows', rows), ('assignment', assignment),
              ('y', y), ('bias', y.mean(0))]), 'training row binding mismatch')
        bias, coef = z['bias'], z['alpha']
    pred, weights = project(cross, y, bias, coef)
    metrics = verify_kernel(bits, qbits, y, bias, coef, cross, pred)
    ix, target = public['indices'], public['target']
    methods = {}
    for name, values in pred.items():
        rmse = -np.sqrt(np.square(values[:, ix] - target).mean(axis=1))
        methods[name] = [dict(seed=None, scores=rmse.tolist())]
        methods[name+'_ks'] = [dict(seed=None, scores=readouts(values, ix, target)['bidirectional_ks'])]
    sha = save_arrays(out/'predictions.npz', **pred, cross_kernel=cross, nn_weights=weights)
    matches = [i for i, item in enumerate(public['library']) if item in parents]
    publish(out/'decisions.json', fit_sha256=expected, public_sha256=manifest['public'], predictions_sha256=sha,
            methods=methods, verification=metrics, fit_overlap_indices=matches,
            order='zero-based original public.library row; no compound names or sensitivity labels')


def verify_kernel(bits, query, y, bias, coef, cross, pred):
    """Second implementation: dense bit products, eigensolve, direct tied-neighbor means."""
    b = np.zeros((len(bits)+len(query), 2048), dtype=np.float64)
    for row, positions in zip(b, bits+query, strict=True):
        row[positions] = 1
    n = len(bits)
    hit = b @ b[:n].T
    counts = b.sum(axis=1)
    k = hit / (counts[:, None] + counts[:n] - hit)
    eig, q = np.linalg.eigh(k[:n])
    ref = q @ ((q.T @ (y-y.mean(axis=0))) / (eig[:, None]+RIDGE))
    near = np.stack([y[s == s.max()].mean(axis=0) for s in k[n:]])
    errs = dict(kernel=float(np.abs(k[n:]-cross).max()), alpha=float(np.abs(coef-ref).max()),
                equation=float(np.abs((k[:n]+RIDGE*np.eye(n))@coef + bias-y).max()),
                nn=float(np.abs(pred['morgan_nn']-near).max()),
                krr=float(np.abs(pred['morgan_krr']-(y.mean(axis=0)+k[n:]@ref)).max()))
    check(all(v < 1e-10 for v in errs.values()), 'independent kernel replay failed')
    return errs


def score(out, expected):
    d = committed(out/'decisions.json', expected)
    f = committed(out/'fit.json', d['fit_sha256'])
    public, manifest = case(inputs())
    check(d['public_sha256'] == manifest['public'] and d['predictions_sha256'] == file_hash(out/'predictions.npz')
          and f['coefficients_sha256'] == file_hash(out/'coefficients.npz'), 'unbound submissions')
    with np.load(out/'predictions.npz', allow_pickle=False) as z:
        for name in ('morgan_nn', 'morgan_krr'):
            pred = z[name]
            check(pred.shape == (62, 978), 'wrong order/shape')
            val = -np.sqrt(np.square(pred[:, public['indices']] - public['target']).mean(1))
            ks = readouts(pred, public['indices'], public['target'])['bidirectional_ks']
            check(np.array_equal(val, d['methods'][name][0]['scores']) and ks == d['methods'][name+'_ks'][0]['scores'],
                  'score replay mismatch')
    private = load(ROOT/(CASE+'private.json'))
    check(digest(private) == manifest['private'], 'wrong private labels')
    screen, ranks = evaluate_screen(public, private, d['methods'])
    unseen = set(ranks['unseen']['morgan_nn'][0]['rank_indices'])
    check(not unseen.intersection(d['fit_overlap_indices']) and all(
        set(r[0]['rank_indices']) == unseen for r in ranks['unseen'].values()), 'fit parent in unseen subset')
    save(out/'rankings.json', dict(decisions_sha256=expected, index_base=0, **ranks))
    publish(out/'summary.json', screening=screen, audit=f['audit'], protocol=RULES, kernel_errors=d['verification'],
            same_fit_parent_counts=dict(complete=len(d['fit_overlap_indices']), unseen=0),
            evidence='One retrospective HCC aggregate. Independent training on HuH-7 only, four readouts from two predictors; not RGES, an external reproduction or prospective validation.',
            decisions_sha256=expected, fit_sha256=d['fit_sha256'], rankings_sha256=file_hash(out/'rankings.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'score'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--expected', help='SHA256 printed by the immediately preceding stage')
    args = parser.parse_args()
    if args.stage == 'fit':
        fit(args.out)
    else:
        check(bool(args.expected), 'missing expected digest')
        (predict if args.stage == 'predict' else score)(args.out, args.expected)
