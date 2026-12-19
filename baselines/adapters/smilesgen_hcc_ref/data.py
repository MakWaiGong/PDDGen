"""Cohort preparation using only fold-0 train and validation rows on the prompt panel."""
from pathlib import Path
import zipfile

import numpy as np

from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'runs/baseline_smilesgen_hcc_v1'
DATA = ROOT / 'data/processed/drug_blind_v1'
VIEW = ROOT / 'data/processed/hcc_external_v1/public.json'
PUBLIC_SHA = '822a27a0df7f806349120170b518d1ac10704a7e653c2d0a30416820b12c5e1d'
RECEIPT_SHA = '06cbe2cb817f6824aac8d7aa34a88f6fd7331553a45eebdb30972d544d9bf13f'
METHOD = 'SmilesGEN / L1000 fold0 HuH-7 sign-164 adaptation v1'
SEEDS = [29, 31, 37, 41, 43]


def public_prompt():
    # Only extract the prompt, not the screening library or activities.
    obj = load(VIEW)
    check(digest(obj) == PUBLIC_SHA and obj['dataset_sha256'] == RECEIPT_SHA, 'case or L1000 source drift')
    cfg = obj['config']
    check(cfg['checkpoint_fold'] == 0 and cfg['seeds'] == SEEDS and cfg['attempts'] == cfg['score_calls'] == 128
          and cfg['top_k'] == 5 and cfg['external_only'] and obj['chemistry'] == rdkit_version(), 'wrong case')
    cols = obj['indices']
    check(cols == sorted(set(cols)) and len(cols) == 164 and min(cols) >= 0 and max(cols) < 978, 'panel mismatch')
    check(len(obj['target']) == 164 and obj['target'].count(-1.) == 107 and obj['target'].count(1.) == 57,
          'wrong target signs')
    return cols, [obj['baseline'][i] for i in cols], obj['target']


def strings_for_rows(path, rows, drugs):
    """Stream unicode strings, retaining one structure for each allowed train/validation drug only."""
    mapping = {}
    with zipfile.ZipFile(path) as z, z.open('smiles.npy') as stream:
        check(np.lib.format.read_magic(stream) == (1, 0), 'unexpected archive header')
        shape, order, dt = np.lib.format.read_array_header_1_0(stream)
        check(shape == drugs.shape and not order and dt.kind == 'U', 'archive shape mismatch')
        for start in range(0, len(drugs), 1024):
            block = np.frombuffer(stream.read(dt.itemsize * 1024), dtype=dt)
            subset = rows[np.searchsorted(rows, start):np.searchsorted(rows, start+len(block))]
            for i in subset:
                value = str(block[i - start])
                check(value and value == mapping.setdefault(int(drugs[i]), value), 'inconsistent drug structure')
    return mapping


def project(control, treated, rows, columns):
    """Do not read test expression or other genes into the training buffers."""
    base = np.empty((len(rows), len(columns)), dtype=np.float32)
    sign = np.empty_like(base, dtype=np.int8)
    for start in range(0, len(rows), 512):
        span = slice(start, start + 512)
        ix = np.ix_(rows[span], columns)
        base[span] = control[ix]
        delta = treated[ix] - base[span]
        check(np.isfinite(delta).all(), 'non-finite training contrast')
        sign[span] = np.sign(delta).astype(np.int8)
    return base, sign


def prepare():
    from rdkit import rdBase
    from pddgen.data.drug_blind import members
    check(not OUT.exists(), 'refusing to overwrite a prior run')
    receipt = load(DATA / 'receipt.json')
    check(digest(receipt) == RECEIPT_SHA and all(file_hash(DATA / f) == h for f,h in receipt['data_sha256'].items()),
          'wrong source arrays')
    cols, expected_base, _ = public_prompt()
    with np.load(DATA / 'public.npz', allow_pickle=False) as panel:
        tr, va, te = members(panel['group'], 0)
        drugs = panel['drugs']
        active = tr[np.char.startswith(panel['ids'][tr], 'HUH7:')]
    check((len(tr), len(va), len(te)) == (46820, 15642, 15991), 'unexpected fold')
    check(not (set(drugs[tr]) & set(drugs[va])) and not (set(drugs[te]) & set(drugs[np.r_[tr,va]])),
          'leaking drug identity')
    mapping = strings_for_rows(DATA / 'public.npz', np.sort(np.r_[tr, va]), drugs)
    train_names, valid_names = (sorted({mapping[int(drugs[i])] for i in subset}) for subset in (tr, va))
    check(not set(train_names).intersection(valid_names), 'training SMILES in validation')
    with rdBase.BlockLogs():
        def canonical(names):
            return {s: (d['parent_id'], d['scaffold_id']) if (d := describe_smiles(s)) else None for s in names}
        train_info, valid_info = canonical(train_names), canonical(valid_names)
    registry = [dict(parent_id=a, scaffold_id=b) for a,b in sorted(set(train_info.values()) - {None})]
    train_set = {r['parent_id'] for r in registry}
    # Do not move any validation rows into the training fold; exclude any exact
    # canonical overlaps only from the validation criterion, before training.
    drop = {s for s, desc in valid_info.items() if desc and desc[0] in train_set}
    val = np.asarray([i for i in va if mapping[int(drugs[i])] not in drop], dtype=np.int64)
    check(len(val) > 0, 'no usable validation fold')
    control, treated = (np.load(DATA / f, allow_pickle=False, mmap_mode='r') for f in ('controls.npy','treated.npy'))
    cells = np.unique(control[np.ix_(active, cols)], axis=0)
    check(len(cells) == 7 and np.allclose(cells.mean(0), expected_base, rtol=1e-6, atol=1e-6),
          'HuH-7 context not supported by training controls')
    arrays, counts = {}, {}
    for label, rows in (('train',tr), ('validation',val)):
        drug, inv = np.unique(drugs[rows], return_inverse=True)
        names = np.array([mapping[int(i)] for i in drug])
        base, sign = project(control, treated, rows, cols)
        arrays.update({label+'_'+key: v for key,v in dict(base=base, sign=sign, texts=names, index=inv).items()})
        counts[label] = dict(records=len(rows), drugs=len(drug), rows_sha256=digest(rows.tolist()),
                             drug_sha256=digest(drug.tolist()), zero_delta_coordinates=int(np.count_nonzero(sign == 0)))
    del control, treated
    OUT.mkdir(exist_ok=False)
    with (OUT / 'cohort.npz').open('xb') as out:
        np.savez(out, **arrays)
    save(OUT / 'registry.json', registry)
    info = dict(method=METHOD, source_sha256=RECEIPT_SHA, public_sha256=PUBLIC_SHA,
                data_code_sha256=file_hash(__file__), cohort_sha256=file_hash(OUT / 'cohort.npz'),
                registry_sha256=digest(registry), registry_size=len(registry), counts=counts, panel=cols,
                gene_names_sha256=digest([receipt['genes'][i] for i in cols]), drug_split=0,
                unresolved_train=sum(v is None for v in train_info.values()),
                unresolved_validation=sum(v is None for v in valid_info.values()),
                validation_overlap_excluded_drugs=len(drop), validation_overlap_excluded_rows=len(va)-len(val),
                huh7_train_rows=len(active), huh7_train_controls=len(cells), test_expression_rows=0)
    save(OUT / 'fold.json', info)
    print('Fold 0 prepared',counts,'canonical validation overlap removed',len(va)-len(val),
          'training registry size',len(registry),'receipt',digest(info),flush=True)
