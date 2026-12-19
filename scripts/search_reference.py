"""Frozen-v1 search controls. Run `closed`, `open`, then `score` in fresh processes.

Only the final stage opens candidate endpoints / private evaluation registries.
All outputs are local experiment artifacts, not recommendations or assay results.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from catalog_diagnostic import DESIGN, decisions
from pddgen.benchmarks.drug_blind import cluster_ci, _read_arm
from pddgen.benchmarks.search_reference import (CLOSED, CONDITIONAL, OPEN, closed_choices, plain_search,
                                                query_deltas, raw_trace, score_selected, validate_closed)
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.data.drug_blind import members, read_prepared
from pddgen.evaluation import evaluate, export
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


DATA = ROOT / 'data/processed/drug_blind_v1'
RUN = ROOT / 'runs/drug_blind_v1'
VIEWS = ROOT / 'data/processed/sciplex_views_v2'
SCI = ROOT / 'runs/sciplex_v2'
OUT = ROOT / 'runs/baseline_search_v1'
INDEX = ROOT / 'reports/run_index.json'
INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
TASKS = {'conditional_generation': CONDITIONAL, 'population_search': OPEN}
COLS = ['measured_hit_scaffolds', 'measured_cosine']


def check_frozen():
    check(file_hash(INDEX) == INDEX_SHA, 'v1 index changed')
    index = load(INDEX)['sha256']
    for rel, expected in index.items():
        if rel.startswith(('src/pddgen/', 'scripts/catalog_diagnostic.py', 'configs/experiments/',
                           'data/processed/drug_blind_v1/receipt', 'data/processed/sciplex_views_v2/manifest',
                           'runs/sciplex_v2/full/', 'runs/sciplex_v2/predictions/locked',
                           'runs/drug_blind_v1/locked', 'runs/drug_blind_v1/plan',
                           'runs/drug_blind_v1/matched_replay/eligible_', 'runs/drug_blind_v1/catalog/')):
            check(file_hash(ROOT / rel) == expected, 'changed frozen input: ' + rel)
    return index


def design():
    return dict(status='development-only; frozen weights, retrospective controls', v1_index_sha256=INDEX_SHA,
                code_sha256=digest([file_hash(Path(__file__)), source_hash('benchmarks/search_reference.py')]),
                original_closed=DESIGN, closed_arms=list(CLOSED), open_arms=list(OPEN),
                conditional_arms=list(CONDITIONAL), single='one shared best leader after the common starting batch',
                closed_no_scaffold='v1 has no dynamic scaffold memory; only the final selector changes',
                open_no_archive='disable scaffold migration and final scaffold preference; retain parent deduplication',
                unconditional='same prior draw stream, no target or scoring, first eligible K; one trace reused for null permutation',
                reverse='negate each supplied prompt including matched permutation; structural diagnostics only',
                frozen_replay='reuse sealed v1 sci-Plex full, matched permutation, prior; replay both closed controls')


def limit_device(device):
    if device == 'cuda':
        import torch
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1., (512 * 2**20) / props.total_memory), 0)


def memory(device):
    if device == 'cuda':
        import torch
        return dict(device=device, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), torch_cap_bytes=512 * 2**20)
    return dict(device=device, peak_allocated_bytes=0, peak_reserved_bytes=0)


def closed_inputs():
    arrays, receipt = read_prepared(DATA)
    plan, locks = load(RUN / 'plan.json'), load(RUN / 'locked.json')
    check(digest(plan) == locks['plan_sha256'] and digest(receipt) == plan['dataset_sha256'] and
          plan['config'] == receipt['config'], 'wrong v1 plan')
    check(load(RUN / 'catalog/plan.json') == dict(**DESIGN, dataset=digest(receipt),
          code=file_hash(ROOT / 'scripts/catalog_diagnostic.py')), 'wrong catalog protocol')
    return arrays, plan['config'], locks


def fold_inputs(arrays, f):
    ix = members(arrays['group'], f)[2]
    roles = load(RUN / f'matched_replay/eligible_{f}.json')
    library_ids = {i for _, lib in roles for i in lib}
    scaffold = {i: describe_smiles(arrays['smiles'][ix[i]])['scaffold_id'] for i in library_ids}
    return ix, roles, scaffold


def seed_for(f, q):
    return int(digest([DESIGN['seed'], f, q])[:15], 16)


def closed(out, device):
    import torch
    from pddgen.training.drug_blind import WideContext, encode, runtime
    arrays, cfg, locks = closed_inputs()
    env = runtime(device, cfg['training_seed'])
    out.mkdir(exist_ok=False, parents=True)
    save(out / 'plan.json', design())
    hashes = {}
    for f in range(5):
        ix, roles, scaffolds = fold_inputs(arrays, f)
        root = RUN / f'fold{f}'
        check(file_hash(root / 'lock.json') == locks['folds'][root.name], 'fold lock changed')
        meta = load(root / 'lock.json')['artifacts']['full']
        pred = _read_arm(root / 'full', meta, ix, arrays['ids'][ix], 'full')
        model = WideContext(cfg)
        model.load_state_dict(torch.load(root / 'full/best.pt', map_location='cpu', weights_only=True))
        z = encode(model.molecule.to(device).eval(), arrays['smiles'][ix], device).cpu().numpy()
        del model
        prompts = query_deltas(roles, ix, arrays['treated'], arrays['control'], arrays['drugs'])
        rows = []
        for (q, lib), target in zip(roles, prompts, strict=True):
            seed = seed_for(f, q)
            arms = closed_choices(target, lib, seed, z, scaffolds, pred.__getitem__, decisions)
            validate_closed(arms, lib, seed)
            rows.append(dict(q=q, arms=arms))
        del pred
        replay = [dict(q=r['q'], arms=[r['arms'][k] for k in CLOSED[:2]]) for r in rows]
        check(digest(replay) == load(RUN / 'catalog/locked.json')[str(f)], 'v1 trajectories not reproduced')
        save(out / 'closed' / f'fold{f}.json', rows)
        hashes[str(f)] = digest(rows)
        print('closed fold', f, len(rows), 'both v1 arms reproduced; all budgets verified', flush=True)
    save(out / 'closed/locked.json', dict(design=digest(design()), hashes=hashes, environment=env, **memory(device)))


def score_closed(out, frozen):
    arrays, _, _ = closed_inputs()
    locked = load(out / 'closed/locked.json')
    check(locked['design'] == digest(design()), 'closed plan changed')
    results, groups, n = [], [], 0
    units_hashes = {}
    for f in range(5):
        ix, roles, scaffolds = fold_inputs(arrays, f)
        rows = load(out / 'closed' / f'fold{f}.json')
        check(digest(rows) == locked['hashes'][str(f)], 'changed decisions')
        for (q, lib), r in zip(roles, rows, strict=True):
            check(r['q'] == q, 'wrong query')
            validate_closed(r['arms'], lib, seed_for(f, q))
        # No predictor, search implementation or reranking is called on these endpoints.
        observed = (arrays['treated'][ix] - arrays['control'][ix]).astype(float)
        units = []
        for r in rows:
            metrics = {name: score_selected(r['q'], r['arms'][name]['selected'], observed, scaffolds,
                                            DESIGN['cosine_cutoff']) for name in CLOSED}
            units.append(dict(fold=f, query=r['q'], metrics=metrics))
        del observed
        scores = np.asarray([[u['metrics'][k] for k in CLOSED] for u in units])
        n += len(units)
        results.append(scores)
        groups.append(arrays['drugs'][ix[[q for q, _ in roles]]])
        save(out / 'closed_scored' / f'fold{f}.json', units)
        units_hashes[str(f)] = digest(units)
    folds = np.array([m.mean(axis=0) for m in results])
    reference = 'runs/drug_blind_v1/catalog_scored/summary.json'
    check(file_hash(ROOT / reference) == frozen[reference], 'modified reference scores')
    original = load(ROOT / reference)
    check(n == original['n'] == 4058 and np.allclose(folds[:, :2], original['folds'], atol=1e-12, rtol=0),
          'closed scoring differs from v1')
    means = folds.mean(axis=0)
    estimates, contrasts = {}, {}
    for j, name in enumerate(CLOSED):
        estimates[name] = dict(zip(COLS, means[j].tolist()))
        if j:
            contrasts[name] = {}
            for c, metric in enumerate(COLS):
                parts = [(g, m[:, 0, c] - m[:, j, c]) for g, m in zip(groups, results, strict=True)]
                contrasts[name][metric] = dict(estimate=float(means[0, c] - means[j, c]), ci95=cluster_ci(parts))
    report = dict(n=n, metrics=COLS, arms=list(CLOSED), folds=folds.tolist(), means=estimates,
                  full_minus_control=contrasts, v1_replayed=True, units_sha256=units_hashes,
                  oracle_calls_per_arm=n * 9, selections_per_arm=n * 3,
                  estimator='five equal folds; paired within-fold query drug bootstrap (2000, seed 0); fixed candidates',
                  caveat='Closed library only; query targets visible. No independent de novo measurements.')
    save(out / 'closed_scored/summary.json', report)
    print('closed', n, estimates, flush=True)
    return report


def read_task(task):
    manifest = load(VIEWS / 'manifest.json')
    lock = load(SCI / 'predictions/locked.json')
    check(digest(manifest) == lock['manifest_sha256'], 'view manifest mismatch')
    record = manifest['tasks'][task]
    public = load(VIEWS / task / 'public.json')
    protocol = public['protocol']
    check(digest(public) == record['public_sha256'] and digest(protocol) == record['protocol_sha256'] and
          protocol['task'] == task and protocol['status'] == 'development', 'wrong public task')
    original = {}
    for name in ('full', 'prior'):
        bundle = load(SCI / 'predictions' / task / (name + '.json'))
        check(digest(bundle) == lock['predictions'][task][name], 'wrong v1 output')
        original[name] = bundle
    return record, public, original


def open_control(model, meta, public, name, device):
    import torch
    from pddgen.training.predict import visible_inputs
    from pddgen.models.search import search
    index, fields = visible_inputs(public, meta)
    p = public['protocol']
    task = p['task']
    check(name in TASKS[task][2:] and not model.no_action, 'wrong method')
    opts = dict(meta['config']['inference']['search'])
    if name.startswith('single'):
        opts['islands'] = 1
    check(opts['round_size'] == 32 and not opts['local_geometry'] and p['seeds'] == [29] and
          p['attempts_per_query'] == p['scoring_calls_per_query'] == 128 and p['unique_top_k'] == 5,
          'unsupported v1 search')
    batch = dict(task=task, run_id=f'{task}-ref-{name}', method='PDDGen/ref/' + name,
                 code_sha256=design()['code_sha256'], model_sha256=meta['model_sha256'],
                 pretraining='none external', environment=json.dumps(dict(meta['environment'], prediction_device=device),
                 sort_keys=True), rows=[], **public['bindings'])
    if name != 'unconditional':
        batch['visible_fields'] = fields
    initial = []
    with torch.no_grad():
        for qid, q in index.items():
            seed = p['seeds'][0]
            local = int(digest([seed, qid])[:15], 16)
            row = dict(query_id=qid, seed=seed, status='ok')
            if name == 'unconditional':
                attempts, start = plain_search(model.molecule, p, opts, local)
                if 'mismatch_id' in q:
                    row.update(mismatch_id=q['mismatch_id'], permuted_attempts=attempts)
            else:
                base = torch.tensor([q['baseline']], device=device, dtype=torch.float32)
                ctx = model.context(base, base.new_tensor([[q['dose_nm'], q['time_h']]]))[1]
                target = base.new_tensor(q['target'])
                if name == 'reverse':
                    attempts, start = search(model, ctx, -target, p, opts, local)
                    if 'mismatch_id' in q:
                        row['mismatch_id'] = q['mismatch_id']
                        other = base.new_tensor(index[q['mismatch_id']]['target'])
                        row['permuted_attempts'], mismatch_start = search(model, ctx, -other, p, opts, local)
                        check(start == mismatch_start, 'permutation start mismatch')
                elif name.endswith('_no_archive'):
                    attempts, start = plain_search(model.molecule, p, opts, local, model=model, context=ctx, target=target)
                else:
                    attempts, start = search(model, ctx, target, p, opts, local)
            row['attempts'] = attempts
            initial.append([qid, seed, start])
            batch['rows'].append(row)
    if task == 'population_search':
        batch.update(start_pool_sha256=digest(initial), predictor_sha256=meta['model_sha256'])
    return batch, digest(initial)


def check_traces(control, originals, name):
    for row, full, prior in zip(control['rows'], originals['full']['rows'], originals['prior']['rows'], strict=True):
        for key in ('query_id', 'seed'):
            check(row[key] == full[key] == prior[key], 'unmatched query')
        for key in ('attempts', 'permuted_attempts'):
            if key not in full:
                check(key not in row, 'unexpected permutation')
                continue
            seq = row[key]
            check(len(seq) == 128 and sum(a['score_calls'] for a in seq) <= 128, 'unmatched attempts')
            check(raw_trace(seq[:32]) == raw_trace(full[key][:32]) == raw_trace(prior[key][:32]),
                  'unmatched first decode batch')
            if name == 'unconditional':
                check(raw_trace(seq) == raw_trace(prior[key]) and not any(a['score_calls'] for a in seq),
                      'null control changed proposal pool or used scores')
                ranks = [(a['attempt_id'], a['rank']) for a in seq if 'rank' in a]
                ok = [a['attempt_id'] for a in seq if a['status'] == 'ok'][:5]
                check(ranks == [(i, n) for n, i in enumerate(ok, 1)], 'null selection was reranked')
    if control['task'] == 'population_search':
        check(control['start_pool_sha256'] == originals['full']['start_pool_sha256'] ==
              originals['prior']['start_pool_sha256'], 'unmatched start pool')


def run_open(out, device):
    from pddgen.training.fit import restore
    check(load(out / 'plan.json') == design(), 'incorrect plan')
    model, meta = restore(SCI / 'full', device)
    locks = {}
    for task, arms in TASKS.items():
        record, public, original = read_task(task)
        check(len(public['queries']) == record['queries'] == 28, 'wrong case count')
        locks[task] = {}
        for name in arms[2:]:
            bundle, start = open_control(model, meta, public, name, device)
            check_traces(bundle, original, name)
            save(out / 'private' / task / (name + '.json'), bundle)
            locks[task][name] = dict(sha256=digest(bundle), start_sha256=start)
            print(task, name, len(bundle['rows']), 'verified matched raw start', flush=True)
            del bundle
        del original
    save(out / 'private/locked.json', dict(design=digest(design()), hashes=locks, **memory(device)))


def score_open(out):
    locked = load(out / 'private/locked.json')
    check(locked['design'] == digest(design()), 'open plan changed')
    results = {}
    for task, arms in TASKS.items():
        record, public, original = read_task(task)
        protocol = public['protocol']
        truth = load(VIEWS / task / 'private/truth.json')
        assess = load(VIEWS / task / 'private/assessments.json')
        check(digest(truth) == record['truth_sha256'] and digest(assess) == record['assessments_sha256'],
              'wrong scoring registry')
        stats = {}
        for name in arms:
            if name in original:
                bundle = original[name]
            else:
                bundle = load(out / 'private' / task / (name + '.json'))
                check(digest(bundle) == locked['hashes'][task][name]['sha256'], 'changed control')
                check_traces(bundle, original, name)
            report, units = evaluate(protocol, truth, bundle, assess)
            export(out / 'scored' / task / name, report, units)
            row = report['results']['model']['strata'][0]['metrics']
            check(len(units) == 28 and all(u['audit']['attempts'] == 128 for u in units), 'incomplete ledger')
            check(row[report['primary_metric']]['estimate'] is None, 'unverified independent endpoint')
            for key, prefix in [('main', ''), ('permuted', 'permuted_')]:
                if prefix and (name != 'full' or task != 'conditional_generation'):
                    continue
                label = name if not prefix else 'mismatch'
                audit = [u['audit'] if not prefix else u['audit'][key] for u in units]
                check(all(a['attempts'] == 128 and a['score_calls'] <= 128 for a in audit), 'bad score ledger')
                metrics = {k[len(prefix):]: v['estimate'] for k, v in row.items()
                           if k.startswith(prefix) and v['evidence_type'] in ('structure', 'accounting', 'independent_measurement')
                           and not (not prefix and k.startswith('permuted_')) and k != 'elapsed_ms'}
                stats[label] = dict(metrics=metrics, total={k: sum(a[k] for a in audit)
                                    for k in ('attempts', 'valid', 'unique', 'selected', 'score_calls')},
                                    endpoint=None, input_sha256=report['input_sha256'])
                print(task, label, stats[label]['total'], flush=True)
            del bundle
        results[task] = dict(n=record['queries'], groups=record['groups'], arms=stats,
                             note='Structure and coverage only. Invalid outputs retained. No independent functional score.')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['closed', 'open', 'score'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    check(out.is_relative_to(OUT.resolve()), 'output must be within baseline_search_v1')
    index = check_frozen()
    with rdBase.BlockLogs():
        if args.stage == 'closed':
            limit_device(args.device)
            closed(out, args.device)
        elif args.stage == 'open':
            limit_device(args.device)
            run_open(out, args.device)
        else:
            check(load(out / 'plan.json') == design(), 'unbound search plan')
            report = dict(plan=design(), closed=score_closed(out, index), **score_open(out))
            report['locks_sha256'] = {k: file_hash(out / k / 'locked.json') for k in ('closed', 'private')}
            check_frozen()
            save(out / 'summary.json', report)


if __name__ == '__main__':
    main()
