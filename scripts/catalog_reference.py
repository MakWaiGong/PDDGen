"""Retrospective closed-library adaptations. Run `run`, then `score` separately.

Each policy starts from the same three entries and spends its own nine lookups.
Selection never sees a candidate measurement. No generation or model inference.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import platform
import sys

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from search_reference import (COLS, DESIGN, INDEX_SHA, RUN, check_frozen, closed_inputs, seed_for)
from pddgen.benchmarks.drug_blind import _read_arm, cluster_ci
from pddgen.benchmarks.search_reference import query_deltas, score_selected, select_closed
from pddgen.data.artifacts import file_hash, save
from pddgen.data.drug_blind import members
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version, tanimoto
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


OUT = ROOT / 'runs/baseline_catalog_v1'
POLICIES = ('independent', 'vs_maxmin', 'tanimoto_gp_ucb')
ARMS = ('islands', *POLICIES)
NOISE = 0.01
KAPPA = 1.


def design():
    paths = ['scripts/catalog_reference.py', 'scripts/search_reference.py',
             'src/pddgen/benchmarks/search_reference.py', 'scripts/catalog_diagnostic.py',
             'src/pddgen/benchmarks/drug_blind.py', 'src/pddgen/evaluation/chemistry.py']
    return dict(version='catalog-reference-v1', v1_index_sha256=INDEX_SHA,
                code_sha256={p: file_hash(ROOT / p) for p in paths},
                environment=dict(python=platform.python_version(), numpy=np.__version__, rdkit=rdkit_version(),
                                 device='cpu', threads=1),
                scope='Closed-library policy adaptations only, not original-paper reproduction or de novo search.',
                protocol=DESIGN, policies=list(POLICIES), reference='islands: pre-existing v1 locked choices',
                starts='first 3 from v1 seed permutation; ties in acquisition follow remaining permutation order',
                oracle='MSE of a requested frozen v1 full OOF prediction to the query target only; lower is better',
                visible='fold-local library IDs, binary Morgan radius 2 (2048 bits, achiral), scaffold IDs, visited MSEs',
                forbidden='candidate measured outcomes, query structure, latent coordinates, unvisited predictions',
                selection='v1: increasing (MSE, row index); distinct nonempty scaffolds then reserve; take 3',
                independent='permutation without replacement; predicted error used only in final selection',
                vs_maxmin='minimize maximum Tanimoto against visited structures; no scores in acquisition',
                tanimoto_gp_ucb=dict(kernel='binary Tanimoto', diagonal_noise=NOISE, kappa=KAPPA,
                    response='negative MSE standardized over visits so far per query; zero if sd<=1e-12',
                    utility='posterior mean + kappa times latent standard deviation; no hyperparameter tuning'))


def kernel_matrix(library, fingerprints):
    result = np.eye(len(library), dtype=np.float64)
    for j, entry in enumerate(library):
        for i in range(j):
            result[i, j] = result[j, i] = tanimoto(fingerprints[library[i]], fingerprints[entry])
    result.flags.writeable = False
    return result


def acquisition(method, kernel, visited, remaining, losses):
    """Return a position in the still-available, permuted list; no oracle access."""
    check(method in POLICIES and 3 <= len(visited) == len(losses) < 9 and len(remaining), 'bad search state')
    if method == 'independent':
        return 0
    cross = kernel[np.ix_(remaining, visited)]
    if method == 'vs_maxmin':
        return int(cross.max(axis=1).argmin())
    y = -np.asarray(losses, dtype=np.float64)
    sd = y.std()
    y = (y - y.mean()) / sd if sd > 1e-12 else np.zeros_like(y)
    gram = kernel[np.ix_(visited, visited)] + NOISE * np.eye(len(visited))
    # Same solve for the posterior mean and squared-norm correction to k(x,x)=1.
    weights = np.linalg.solve(gram, cross.T).T
    mean = weights @ y
    variance = 1. - np.sum(weights * cross, axis=1)
    check(np.isfinite(mean).all() and (variance >= -1e-10).all(), 'invalid kernel posterior')
    return int(np.argmax(mean + KAPPA * np.sqrt(variance.clip(min=0.))))


def policy(method, library, seed, kernel, scaffold, lookup):
    """A separate permutation, history and bounded oracle for each arm."""
    check(method in POLICIES and len(library) == len(set(library)) >= 9, 'wrong policy or library')
    check(kernel.shape == (len(library),) * 2, 'missing structure kernel')
    remaining = np.random.default_rng(seed).permutation(len(library)).tolist()
    visited, errors = [], {}
    for step in range(9):
        loc = 0 if step < 3 else acquisition(method, kernel, visited, remaining, list(errors.values()))
        pos = remaining.pop(loc)
        item = library[pos]
        check(item not in errors, 'repeated lookup')
        loss = float(lookup(item))
        check(np.isfinite(loss) and loss >= 0., 'invalid oracle result')
        errors[item] = loss
        visited.append(pos)
    return dict(attempts=list(errors), mse=list(errors.values()), selected=select_closed(errors, scaffold, True))


def predict_query(library, seed, kernel, scaffold, query, prediction):
    arms = {}
    for method in POLICIES:
        visits = []

        def oracle(item):
            check(item in library and item not in visits and len(visits) < 9, 'oracle budget or membership breach')
            visits.append(item)
            return float(np.square(prediction(item) - query).mean())

        arms[method] = policy(method, library, seed, kernel, scaffold, oracle)
        check(arms[method]['attempts'] == visits and len(visits) == 9, 'inconsistent call history')
    return arms


def validate(arms, library, seed, kernel, scaffold):
    """Replay using only the sealed visited costs. Never read predictions or measurements."""
    check(set(arms) == set(POLICIES), 'policy missing or added')
    start = np.random.default_rng(seed).permutation(library).tolist()[:3]
    for method, entry in arms.items():
        a, values, top = entry['attempts'], entry['mse'], entry['selected']
        check(len(set(a)) == len(a) == len(values) == 9 and len(set(top)) == len(top) == 3 and
              set(top) <= set(a) <= set(library) and all(type(i) is int for i in a + top), 'budget mismatch')
        check(a[:3] == start, 'unmatched starting pool')
        check(all(type(v) is float and np.isfinite(v) and v >= 0. for v in values), 'invalid recorded cost')
        stream = iter(zip(a, values, strict=True))

        def recorded(item):
            index, value = next(stream)
            check(index == item, 'trajectory cannot be replayed')
            return value

        check(policy(method, library, seed, kernel, scaffold, recorded) == entry, 'selector mismatch')


def fold_views(data, f):
    ix = members(data['group'], f)[2]
    roles = load(RUN / f'matched_replay/eligible_{f}.json')
    ids = {i for _, lib in roles for i in lib}
    desc = {i: describe_smiles(data['smiles'][ix[i]]) for i in ids}
    check(all(desc.values()), 'missing structure; do not drop rows')
    fp = {i: d['fingerprint'] for i, d in desc.items()}
    scaffold = {i: d['scaffold_id'] for i, d in desc.items()}
    kernels = {lib: kernel_matrix(lib, fp) for lib in {tuple(lib) for _, lib in roles}}
    return ix, roles, scaffold, kernels


def run(out):
    check_frozen()
    out.mkdir(parents=True, exist_ok=False)
    plan = design()
    save(out / 'plan.json', plan)
    arrays, _, locks = closed_inputs()
    digests = {}
    for f in range(5):
        root = RUN / f'fold{f}'
        check(file_hash(root / 'lock.json') == locks['folds'][root.name], 'unbound fold')
        fold = load(root / 'lock.json')
        ix, roles, scaffold, kernels = fold_views(arrays, f)
        pred = _read_arm(root / 'full', fold['artifacts']['full'], ix, arrays['ids'][ix], 'full')
        # This gather accepts only targets, never candidates, and rejects overlapping drug identities.
        prompts = query_deltas(roles, ix, arrays['treated'], arrays['control'], arrays['drugs'])
        rows = []
        for (q, lib), prompt in zip(roles, prompts, strict=True):
            arms = predict_query(lib, seed_for(f, q), kernels[tuple(lib)], scaffold, prompt, pred.__getitem__)
            rows.append(dict(q=q, library_sha256=digest(lib), arms=arms))
        del pred, prompts
        save(out / 'decisions' / f'fold{f}.json', rows)
        digests[str(f)] = dict(rows_sha256=digest(rows), count=len(rows), roles_sha256=digest(roles),
                               predictor_sha256=fold['artifacts']['full']['predictions'])
        print('sealed', f, len(rows), 'queries per arm', flush=True)
    save(out / 'locked.json', dict(plan_sha256=digest(plan), folds=digests))


def score(out):
    frozen = check_frozen()
    plan, locks = load(out / 'plan.json'), load(out / 'locked.json')
    check(plan == design() and digest(plan) == locks['plan_sha256'], 'changed protocol')
    arrays, _, _ = closed_inputs()
    scores, groups, files = [], [], {}
    counts = {k: Counter() for k in POLICIES}
    n = 0
    for f in range(5):
        ix, roles, scaffold, kernels = fold_views(arrays, f)
        rows = load(out / 'decisions' / f'fold{f}.json')
        seal = locks['folds'][str(f)]
        check(digest(rows) == seal['rows_sha256'] and digest(roles) == seal['roles_sha256'] and
              len(rows) == seal['count'] == len(roles), 'changed decisions or eligibility')
        old = load(RUN / f'catalog/fold{f}.json')
        for (q, lib), row, ref in zip(roles, rows, old, strict=True):
            check(q == row['q'] == ref['q'] and digest(lib) == row['library_sha256'], 'query drift')
            validate(row['arms'], lib, seed_for(f, q), kernels[tuple(lib)], scaffold)
            baseline, random = ref['arms']
            check(all(row['arms']['independent'][k] == random[k] for k in ('attempts', 'selected')),
                  'random control differs from v1')
            check(baseline['attempts'][:3] == random['attempts'][:3], 'v1 start mismatch')
            for k, arm in row['arms'].items():
                counts[k]['different_trace'] += int(arm['attempts'] != baseline['attempts'])
                counts[k]['different_visit_set'] += int(set(arm['attempts']) != set(baseline['attempts']))
                counts[k]['different_selected_set'] += int(set(arm['selected']) != set(baseline['selected']))
        # Score only after replaying the complete fold, and only for locked choices.
        touched = sorted({i for row, ref in zip(rows, old, strict=True) for i in
                          [row['q'], *ref['arms'][0]['selected'], *(j for a in row['arms'].values() for j in a['selected'])]})
        sub = {i: j for j, i in enumerate(touched)}
        observed = (arrays['treated'][ix[touched]] - arrays['control'][ix[touched]]).astype(float)
        scaf = {sub[i]: s for i, s in scaffold.items() if i in sub}
        units = []
        for row, ref in zip(rows, old, strict=True):
            chosen = {'islands': ref['arms'][0], **row['arms']}
            unit = {k: score_selected(sub[row['q']], [sub[i] for i in arm['selected']], observed, scaf,
                                      DESIGN['cosine_cutoff']) for k, arm in chosen.items()}
            units.append(dict(fold=f, query=row['q'], metrics=unit, observed_per_arm=3))
        del observed
        save(out / 'scored' / f'fold{f}.json', units)
        files[str(f)] = digest(units)
        scores.append(np.array([[u['metrics'][k] for k in ARMS] for u in units]))
        groups.append(arrays['drugs'][ix[[q for q, _ in roles]]])
        n += len(units)
        print('scored', f, len(units), flush=True)
    folds = np.array([s.mean(0) for s in scores])
    prev = 'runs/drug_blind_v1/catalog_scored/summary.json'
    check(file_hash(ROOT / prev) == frozen[prev], 'wrong reference scores')
    original = load(ROOT / prev)
    check(n == original['n'] == 4058 and np.allclose(folds[:, :2], original['folds'], atol=1e-12, rtol=0),
          'reference arm disagreement')
    means = {k: dict(zip(COLS, folds.mean(0)[j].tolist())) for j, k in enumerate(ARMS)}
    comparisons = {}
    for j, k in enumerate(ARMS[1:], 1):
        comparisons[k] = {}
        for c, col in enumerate(COLS):
            diffs = [(ids, values[:, 0, c] - values[:, j, c]) for ids, values in zip(groups, scores, strict=True)]
            comparisons[k][col] = dict(estimate=means['islands'][col] - means[k][col], ci95=cluster_ci(diffs))
    summary = dict(n=n, arms=list(ARMS), metrics=COLS, means=means, full_minus_control=comparisons,
                   counts_vs_islands=counts, folds=folds.tolist(), fold_queries=list(map(len, groups)),
                   per_arm=dict(queries=n, prediction_calls=n*9, planned_measurements=n*3,
                                observed_measurements=n*3, missing=0, coverage=1.),
                   plan=plan, locked_sha256=digest(locks), units_sha256=files,
                   estimator='Five equal folds; paired query-drug resampling within fixed folds (2000, seed 0).',
                   caveat='No multiplicity adjustment. Repeated candidate slots are not independent observations. '
                          'All arms share v1 predictions, not trajectories. No external model or open generation claims.')
    save(out / 'summary.json', summary)
    print(n, means, comparisons, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'score'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    check(out.is_relative_to(OUT.resolve()), 'output outside allowed run directory')
    with rdBase.BlockLogs():
        (run if args.stage == 'run' else score)(out)


if __name__ == '__main__':
    main()
