"""Post-hoc frozen-library retrieval supplement. No fitting or model selection.

Freeze all top-five choices before scoring. Normalized prompts use the published
query row ONLY. The endpoint for every ordering remains the original observed
delta cosine. A common rank diagnostic never treats CIGER logits as magnitudes.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dpb_retrieval_reference as prior
from dpb_reference import MEAN, NORMALIZED, validate_identity, npy_digest
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.benchmarks.drug_blind import cluster_ci

ROOT = prior.ROOT
OUT = ROOT / 'runs/retrieval_supplement_v1'
AUDIT = ROOT / 'reports/baseline_suite_v1_audit.json'
ANCHOR = '03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157'
ALL = (*prior.MODELS, *MEAN, *NORMALIZED)
ORDERINGS = ('mse', 'cosine', 'rank_ks')
PLAN = dict(common='Original query delta; candidate gene order only for rank_ks and rho.',
            native='PRnet and PertDiT normalized_log_expression_delta prompts; not canonical MSE.',
            outcome='Top 5 mean measured cosine on original delta; equal weights for five folds.',
            control='Mean over the entire eligible library = expected uniform sampling without replacement.',
            ties='Stable archived library order. Exact score equality at positions five and six.',
            ci='Method minus expected uniform; 2000 paired within-fold query-drug resamples, seed 0; exploratory.')


def inputs():
    check(file_hash(AUDIT) == ANCHOR, 'changed parent audit')
    frozen = load(AUDIT)['sha256']
    def pinned(path):
        check(file_hash(path) == frozen[path.relative_to(ROOT).as_posix()], f'evidence drift: {path}')
        return path
    for script in (Path(prior.__file__), Path(__file__).with_name('dpb_reference.py'),
                   Path(__file__).with_name('dpb_assets.py'), ROOT/'src/pddgen/benchmarks/search_reference.py'):
        pinned(script)
    data, hashes, _ = prior.locked_data()
    return data, hashes, pinned


def roles(data, hashes, f):
    path = prior.REPLAY / f'eligible_{f}.json'
    check(file_hash(path) == hashes[path.relative_to(ROOT).as_posix()], 'modified query role file')
    plan = load(path)
    ix = prior.members(data['group'], f)[2]
    q = prior.query_deltas(plan, ix, data['treated'], data['control'], data['drugs'])
    check(all(10 <= len(lib) <= 49 for _, lib in plan) and np.isfinite(q).all(), 'bad query library')
    return plan, ix, q


def normalized_queries(records, f, qids, ix, data, pinned):
    a, b = (records[n, f] for n in NORMALIZED)
    for role in ('test_identities', 'ground_truth', 'control'):
        check(a[role]['sha256'] == b[role]['sha256'], 'inconsistent native query release')
    identity = a['test_identities']['sha256']
    check(identity == records['XPert', f]['test_identities']['sha256'], 'different identity manifest')
    validate_identity(prior.PUBLISHED/(identity+'.csv'), identity, data, ix)
    sha = a['ground_truth']['sha256']
    for n in NORMALIZED:
        src = load(pinned(prior.DPB/n/f'fold{f}.json'))['inputs']
        check(src['ground_truth'] == sha and src['test_identities'] == identity, 'native binding mismatch')
    path = prior.STORE / (sha+'.npy')
    check(file_hash(path) == sha, 'bad native archive')
    # Validate the bytes but never expose candidate measurements to an ordering.
    y = np.load(path, mmap_mode='r', allow_pickle=False)
    check(y.shape == (len(ix), 978) and y.dtype == np.float32, 'wrong native layout')
    query = y[qids]
    check(np.isfinite(query).all(), 'non-finite native prompt')
    return query, sha


def predictors(name, f, records, hashes, ix, data, pinned):
    rec = load(pinned(prior.DPB/name/f'fold{f}.json'))['inputs']
    if name not in MEAN:
        if name == 'StructureTransfer':
            pinned(prior.TRANSFER/'locked.json')
        return prior.load_prediction(name, f, records, hashes, ix, data)
    path = pinned(prior.DPB/name/f'fold{f}_means.npz')
    with np.load(path, allow_pickle=False) as s:
        agg = s['grand']
        lines = dict(zip(s['line'], s['values'], strict=True))
    pred = np.stack([lines.get(line, agg) for line in data['lines'][ix]])
    check(npy_digest(pred) == rec['prediction_sha256'], 'wrong fitted mean')
    return pred, rec['prediction_sha256']


def centered_ranks(matrix):
    check(matrix.ndim == 2 and np.isfinite(matrix).all(), 'invalid gene vectors')
    r = rankdata(matrix, method='average', axis=1) - (matrix.shape[1]+1)/2
    norm = np.linalg.norm(r, axis=1, keepdims=True)
    check(np.all(norm > 0), 'undefined rank correlation')
    return r/norm


def top5(lib, scores):
    check(len(lib) == len(scores) >= 6 and np.isfinite(scores).all(), 'bad scores')
    order = np.argsort(-scores, kind='stable')
    return np.take(lib, order[:5]), int(scores[order[4]] == scores[order[5]])


def common_scores(name, lib, predictions, target, target_ranks, ranked, profile):
    out = {'rho': top5(lib, np.einsum('ij,j->i', ranked, target_ranks))}
    if name in MEAN:
        # Each vector is identical within this fixed-control, single-cell-line library.
        # Reduce identical rows identically, even across BLAS block boundaries.
        a = predictions[lib].astype('f8'); q = target.astype('f8')
        check(np.all(a == a[:1]), 'mean prediction not constant within library')
        out['mse'] = top5(lib, -np.square(a-q).mean(1))
        out['cosine'] = top5(lib, (a*q).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(q)))
    if name in MEAN or name in NORMALIZED:
        out['rank_ks'] = prior.ordering(target, lib, predictions, profile, True)['rank_ks']
    return out


def predict(out):
    data, hashes, pinned = inputs()
    records = prior.releases()
    out.mkdir(exist_ok=False, parents=True)
    stamp = dict(plan=PLAN, code=file_hash(__file__), audit=ANCHOR, folds=[])
    for f in range(5):
        plan, ix, q = roles(data, hashes, f)
        qids = np.array([i for i, _ in plan]); qr = centered_ranks(q)
        native, source = normalized_queries(records, f, qids, ix, data, pinned)
        top, tied, provenance = defaultdict(list), defaultdict(int), {}
        for name in ALL:
            pred, provenance[name] = predictors(name, f, records, hashes, ix, data, pinned)
            blocks = {}
            for key in {tuple(lib) for _, lib in plan}:
                block = pred[list(key)]
                rank = prior.profile_order(block) if name in (*MEAN, *NORMALIZED) else None
                blocks[key] = centered_ranks(block), rank
            for j, (_, lib) in enumerate(plan):
                ranks, profile = blocks[tuple(lib)]
                values = common_scores(name, lib, pred, q[j], qr[j], ranks, profile)
                if name in NORMALIZED:
                    native_values = prior.ordering(native[j], lib, pred, profile, False)
                    values.update({'native_'+k: v for k, v in native_values.items()})
                for rule, (indices, tie) in values.items():
                    k = name+'__'+rule
                    top[k].append(indices); tied[k] += tie
            del pred, blocks
        path = out/f'choices_{f}.npz'
        check(len(top) == 27 and all(len(t) == len(q) for t in top.values()), 'missing ordering')
        with path.open('xb') as fp:
            np.savez(fp, queries=qids, **top)
        stamp['folds'].append(dict(fold=f, roles=digest(plan), choices=file_hash(path), n=len(qids),
                                 inputs=provenance, native_source=source, query_digest=npy_digest(native), ties=tied))
        print('locked', f, len(qids), len(top), flush=True)
    save(out/'locked.json', stamp)
    print('commitment', file_hash(out/'locked.json'))


def validate_top(choice, plan):
    check(choice.shape == (len(plan), 5) and choice.dtype.kind in 'iu' and all(
        len(set(c)) == 5 and set(c).issubset(lib) for c, (_, lib) in zip(choice.tolist(), plan, strict=True)),
        'out of library, repeated or missing candidate')


def matched_metric(y, qid, selected):
    # Dot products on the original expression scale, never the prediction scales.
    queries = y[qid]
    rows = y[selected]
    return np.mean(np.sum(queries[:, None, :]*rows, axis=-1) /
                   (np.linalg.norm(queries, axis=1)[:, None]*np.linalg.norm(rows, axis=2)), axis=1)


def score(out, expected):
    lock = load(out/'locked.json')
    check(file_hash(out/'locked.json') == expected == digest(lock) and lock['code'] == file_hash(__file__)
          and lock['audit'] == ANCHOR and lock['plan'] == PLAN and len(lock['folds']) == 5, 'wrong commitment')
    data, hashes, pinned = inputs()
    seen, by_key, ties, records = set(), defaultdict(list), defaultdict(int), []
    for f, stamp in enumerate(lock['folds']):
        plan, ix, _ = roles(data, hashes, f)
        qid = np.array([i for i, _ in plan]); drug = data['drugs'][ix[qid]]
        seen.update(drug.tolist())
        path = out/f'choices_{f}.npz'
        check(stamp['fold'] == f and len(plan) == stamp['n'] and stamp['roles'] == digest(plan)
              and file_hash(path) == stamp['choices'], 'choices changed')
        y = (data['treated'][ix]-data['control'][ix]).astype('f8')
        check(np.isfinite(y).all() and np.all(np.linalg.norm(y, axis=1) > 0), 'undefined endpoint')
        unit = y/np.linalg.norm(y, axis=1, keepdims=True)
        random = np.asarray([np.mean(unit[lib] @ unit[q]) for q, lib in plan])
        vals = {'expected_random': random}
        with np.load(path, allow_pickle=False) as z, np.load(pinned(prior.OUT/f'scored_{f}.npz'), allow_pickle=False) as old:
            check(np.array_equal(z['queries'], qid) and np.array_equal(qid, old['query']) and
                  np.array_equal(old['drug'], drug), 'wrong query ID')
            check(len(z.files) == 28 and set(z.files) == {'queries', *stamp['ties']}, 'unexpected keys')
            for name in ALL:
                k = name+'__rank_ks'
                if k in old.files:
                    vals[k] = old[k]
            for name in ('PDDGen', 'XPert', 'TranSiGen', 'NoDrug', 'StructureTransfer'):
                vals[name+'__mse'] = old[name+'__mse']
            vals['hash_order'] = old['hash_order']
            for k, n in stamp['ties'].items():
                check(k not in vals and 0 <= n <= len(plan), 'duplicate method')
                picks = z[k]; validate_top(picks, plan)
                v = matched_metric(y, qid, picks)
                check(np.isfinite(v).all(), 'non-finite response')
                if k.split('__')[0] in MEAN:
                    check(n == len(plan) and np.array_equal(picks, np.array([lib[:5] for _,lib in plan])) and
                          np.allclose(v, old['hash_order'], rtol=0, atol=2e-12), 'unverified ties')
                vals[k] = v; ties[k] += n
        dest = out/f'scored_{f}.npz'
        with dest.open('xb') as fp:
            np.savez(fp, queries=qid, drug=drug, **vals)
        records.append(dict(fold=f, n=len(plan), scored=file_hash(dest)))
        for k, v in vals.items():
            by_key[k].append((drug, v))
    check(len(seen) == sum(r['n'] for r in records) == 4058, 'missing or repeated query')
    summary = {}
    for k, parts in by_key.items():
        check(len(parts) == 5, 'missing fold')
        raw = [float(v.mean()) for _,v in parts]
        row = dict(folds=raw, mean=float(np.mean(raw)), cutoff_ties=ties.get(k))
        comparisons = ['expected_random']
        if k.endswith('__rank_ks') or k.endswith('__rho'):
            comparisons.append('PDDGen__'+k.split('__')[-1])
        if k.startswith('PRnet__native_'):
            comparisons.append(k.replace('PRnet', 'PertDiT'))
        for other in comparisons:
            if k == other:
                continue
            diffs = [(ids,v-ref) for (ids,v), (_,ref) in zip(parts,by_key[other],strict=True)]
            row['minus_'+other] = dict(estimate=float(np.mean([d.mean() for _,d in diffs])),ci95=cluster_ci(diffs))
        summary[k] = row
    result = dict(lock=expected, n=len(seen), design=PLAN, files=records, results=summary)
    save(out/'summary.json', result)
    print('scored', len(seen), 'queries;',len(summary),'rows including controls;',file_hash(out/'summary.json'))
    for k, row in summary.items():
        if k.startswith(('PRnet','PertDiT','CIGER','Mean','PDDGen','expected')):
            print(k,round(row['mean'],7),row['cutoff_ties'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict','score'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--expected')
    args = parser.parse_args()
    if args.stage == 'predict':
        predict(args.out)
    else:
        score(args.out, args.expected)
