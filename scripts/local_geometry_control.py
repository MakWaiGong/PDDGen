"""Observe the existing v1 geometry switch, then independently score structure only."""
import argparse
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rdkit import rdBase
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import evaluate
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


ROOT_OUT = ROOT / 'runs/geometry_control_v1'
BASE = ROOT / 'runs/sciplex_v2'
VIEWS = ROOT / 'data/processed/sciplex_views_v2'
TASK = 'population_search'
INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
SCORED = {'ok', 'score_failed'}


def input_guard(event, args):
    """Process-local read guard for prediction. Scoring is a separate invocation."""
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0]))
    if path.suffix.lower() not in ('.json', '.jsonl', '.npy', '.npz', '.h5ad', '.csv', '.pt'):
        return
    path = path.resolve()
    if path.is_relative_to(ROOT / 'data'):
        check(path in (VIEWS / 'manifest.json', VIEWS / TASK / 'public.json'), 'nonpublic data access')
    if path.is_relative_to(ROOT / 'runs') and not path.is_relative_to(ROOT_OUT):
        check(path in (BASE / 'full/run.json', BASE / 'full/best.pt'), 'unexpected archived result access')


def frozen_inputs():
    index = ROOT / 'reports/run_index.json'
    check(file_hash(index) == INDEX_SHA, 'wrong v1 index')
    hashes = load(index)['sha256']
    for rel, expected in hashes.items():
        if rel.startswith(('src/pddgen/', 'data/processed/sciplex_views_v2/manifest.json',
                           'runs/sciplex_v2/full/run.json', 'runs/sciplex_v2/full/best.pt',
                           'configs/experiments/sciplex_scaffold.json')):
            check(file_hash(ROOT / rel) == expected, 'frozen input drift: ' + rel)
    record = load(VIEWS / 'manifest.json')['tasks'][TASK]
    public = load(VIEWS / TASK / 'public.json')
    meta = load(BASE / 'full/run.json')
    p = public['protocol']
    check(digest(public) == record['public_sha256'] and digest(p) == record['protocol_sha256'] and
          p['task'] == TASK and p['status'] == 'development' and p['seeds'] == [29] and
          p['attempts_per_query'] == p['scoring_calls_per_query'] == 128 and p['unique_top_k'] == 5 and
          p['assay_top_k'] == 3 and len(public['queries']) == record['queries'] == 28, 'wrong development track')
    cfg = meta['config']
    check(cfg == load(ROOT / 'configs/experiments/sciplex_scaffold.json') and
          cfg['inference']['search']['local_geometry'] is False and not meta['params']['no_action'], 'bad baseline')
    plan = dict(task=TASK, split=p['split_id'], code_sha256=file_hash(Path(__file__)), index_sha256=INDEX_SHA,
                settings=cfg['inference']['search'], override={'local_geometry': True}, model_sha256=meta['model_sha256'],
                public_sha256=record['public_sha256'], protocol_sha256=record['protocol_sha256'],
                visible=['baseline', 'dose_nm', 'time_h', 'target'], seed=29, attempts=128, call_cap=128,
                accounting='one per JVP forward and one per decoded scoring row, including any failed evaluations',
                caveat='Equal starting pool, not equal later RNG stream or wall time. No functional endpoint.')
    return plan, public, record, hashes


def certify(attempts, audit, budget, width, islands):
    """Reconcile per-attempt ledger with observed calls, not just the configured ceiling."""
    seen = set()
    for event in audit['events']:
        i = event['attempt_id']
        check(type(i) is int and i not in seen and width < i <= len(attempts) and (i-1) % width < islands,
              'extraneous or duplicate geometry event')
        check(event['jvp'] == event['predictor_rows'] == 2 and event['movement'] > 0., 'unverified local step')
        seen.add(i)
    total = 0
    for i, a in enumerate(attempts, 1):
        expected = int(a['status'] in SCORED) + 2 * int(i in seen)
        check(a['attempt_id'] == i and a['score_calls'] == expected, 'wrong per-attempt charge')
        total += a['score_calls']
    check(audit['jvp'] == audit['jvp_rows'] == 2 * len(seen) and audit['decoded_rows'] ==
          sum(a['status'] in SCORED for a in attempts), 'incorrect predictor count')
    check(total == audit['jvp_rows'] + audit['decoded_rows'] <= budget, 'budget exceeded')
    return total


def observe(model, ctx, target, protocol, options, seed, *, independent=False, mask=None, deadline=float('inf')):
    """All wrappers call their unmodified originals; no changes to model parameters or RNG."""
    import torch
    import pddgen.models.search as search
    check(not independent and mask is None and options['local_geometry'] is False, 'wrong intervention')
    local, jvp, decode = search.local_step, torch.autograd.functional.jvp, model.molecule.generate
    audit = dict(jvp=0, jvp_rows=0, decoded_rows=0, events=[], nonzero_directions=0)
    offset, in_jvp, pending = 0, False, []

    def forward_hook(_module, args):
        audit['jvp_rows' if in_jvp else 'decoded_rows'] += len(args[0])

    def observed_jvp(*args, **kwargs):
        nonlocal in_jvp
        check(not in_jvp, 'nested JVP')
        in_jvp = True
        before = audit['jvp_rows']
        try:
            result = jvp(*args, **kwargs)
        finally:
            in_jvp = False
        check(audit['jvp_rows'] == before + 1, 'JVP forward accounting failed')
        check(torch.isfinite(result[1]).all().item(), 'nonfinite observed JVP')
        audit['nonzero_directions'] += int(torch.count_nonzero(result[1]).item() > 0)
        audit['jvp'] += 1
        return result

    def observed_local(fn, z, goal, noise, radius, tangent):
        before = audit['jvp'], audit['jvp_rows']
        point = local(fn, z, goal, noise, radius, tangent)
        step = float(torch.linalg.vector_norm(point - z).item())
        check(abs(step - radius) < 1e-4, 'geometry did not move by the configured radius')
        pending.append((point, dict(tangent=tangent, movement=step, jvp=audit['jvp'] - before[0],
                                    predictor_rows=audit['jvp_rows'] - before[1])))
        return point

    def observed_decode(z, **kwargs):
        nonlocal offset
        check(monotonic() < deadline, 'GPU wall time limit')
        for point, event in pending:
            positions = torch.nonzero((z == point).all(dim=1)).flatten().tolist()
            check(len(positions) == 1, 'geometry proposal did not reach a unique decode position')
            audit['events'].append(dict(event, attempt_id=offset + positions[0] + 1))
        pending.clear()
        offset += len(z)
        return decode(z, **kwargs)

    with model.predictor.register_forward_pre_hook(forward_hook), \
         patch.object(torch.autograd.functional, 'jvp', observed_jvp), \
         patch.object(search, 'local_step', observed_local), \
         patch.object(model.molecule, 'generate', observed_decode):
        attempts, initial = search.search(model, ctx, target, protocol, dict(options, local_geometry=True), seed)
    check(not pending and offset == len(attempts) == protocol['attempts_per_query'], 'attempt drift')
    audit['total'] = certify(attempts, audit, protocol['scoring_calls_per_query'], options['round_size'], options['islands'])
    return attempts, initial, audit


def run(out):
    import torch
    from pddgen.training import predict as driver
    from pddgen.training.fit import restore
    sys.addaudithook(input_guard)
    plan, public, _, _ = frozen_inputs()
    out.mkdir(exist_ok=False, parents=True)
    save(out / 'plan.json', plan)
    start = monotonic()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 512 * 2**20 / total_memory), 0)
    model, meta = restore(BASE / 'full', 'cuda')
    traces = []

    def switch(*args, **kwargs):
        attempts, initial, audit = observe(*args, **kwargs, deadline=start + 165.)
        traces.append(dict(audit, initial=initial))
        return attempts, initial

    with patch.object(driver, 'search', switch):
        bundle = driver.predict(public, model, meta, 'full', 'cuda')
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    check(elapsed <= 180. and len(traces) == 28 and any(t['jvp'] for t in traces), 'run did not meet contract')
    check(bundle['visible_fields'] == plan['visible'], 'visibility changed')
    bundle.update(method='PDDGen/local_geometry', run_id='population_search-local_geometry', code_sha256=plan['code_sha256'])
    for trace, row in zip(traces, bundle['rows'], strict=True):
        trace['query_id'] = row['query_id']
    save(out / 'ledger.json', bundle)
    save(out / 'traces.json', traces)
    receipt = dict(plan=digest(plan), ledger=digest(bundle), traces=digest(traces), cuda_seconds=elapsed,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   threads=torch.get_num_threads(), prediction_guard='Python open audit: allow public JSON and manifest only for data')
    save(out / 'locked.json', receipt)
    print('sealed queries', len(traces), 'JVPs', sum(t['jvp'] for t in traces), 'CUDA seconds', elapsed, flush=True)


def score(out):
    plan, public, record, hashes = frozen_inputs()
    receipt = load(out / 'locked.json')
    bundle, traces = load(out / 'ledger.json'), load(out / 'traces.json')
    check(plan == load(out / 'plan.json') and digest(plan) == receipt['plan'] and digest(bundle) == receipt['ledger']
          and digest(traces) == receipt['traces'], 'wrong or changed control run')
    frozen = BASE / 'predictions' / TASK / 'full.json'
    check(file_hash(frozen) == hashes[frozen.relative_to(ROOT).as_posix()], 'original predictions changed')
    original = load(frozen)
    starts, charges, changed = [], [], 0
    for trace, row, old in zip(traces, bundle['rows'], original['rows'], strict=True):
        check(trace['query_id'] == row['query_id'] == old['query_id'] and row['seed'] == old['seed'] == 29,
              'query alignment mismatch')
        starts.append([row['query_id'], row['seed'], trace['initial']])
        a, b = ([item.get('raw_output') for item in r['attempts']] for r in (row, old))
        check(a[:32] == b[:32] and len(a) == len(b) == 128, 'changed start batch or budget')
        changed += int(a != b)
        total = certify(row['attempts'], trace, plan['call_cap'], plan['settings']['round_size'], plan['settings']['islands'])
        check(trace['total'] == total, 'changed ledger count')
        charges.append(total)
    check(len(charges) == 28 and digest(starts) == bundle['start_pool_sha256'] == original['start_pool_sha256'] and
          original['model_sha256'] == bundle['model_sha256'] == plan['model_sha256'], 'unmatched model or starting pool')
    truth, assessments = (load(VIEWS / TASK / 'private' / (n + '.json')) for n in ('truth', 'assessments'))
    check(digest(truth) == record['truth_sha256'] and digest(assessments) == record['assessments_sha256'], 'scoring drift')
    report, units = evaluate(public['protocol'], truth, original, assessments, bundle)
    allow = {'validity', 'uniqueness', 'novelty', 'internal_diversity', 'valid_unique_yield', 'top_k_fill',
             'selected_scaffolds', 'selected_novel_scaffolds', 'scaffold_coverage', 'score_calls', 'measured_coverage'}
    results, audit_rows = {}, []
    for role, label in [('model', 'full'), ('reference', 'local_geometry')]:
        run_report = report['results'][role]
        metrics = run_report['strata'][0]['metrics']
        check(metrics[report['primary_metric']]['estimate'] is None, 'functional endpoint not expected')
        arm = [r for r in units if r['run_id'] == run_report['run_id']]
        check(len(arm) == 28, 'missing scored rows')
        for r in arm:
            audit_rows.append(dict(method=label, query_id=r['query_id'], seed=r['seed'], audit=r['audit'],
                                   metrics={k: r['metrics'][k] for k in allow}, reasons=r['reasons']))
        counts = {k: sum(r['audit'][k] for r in arm) for k in
                  ('attempts', 'valid', 'unique', 'selected', 'measured', 'score_calls')}
        counts['planned_measurements'] = len(arm) * public['protocol']['assay_top_k']
        counts['returned_for_measurement'] = sum(min(3, r['audit']['selected']) for r in arm)
        results[label] = dict(metrics={k: metrics[k]['estimate'] for k in allow}, totals=counts,
                              failures=run_report['attempt_failures'], functional_endpoint=None)
    check(results['local_geometry']['totals']['score_calls'] == sum(charges), 'evaluator accounting mismatch')
    jvp = sum(t['jvp'] for t in traces)
    events = [e for t in traces for e in t['events']]
    status = [row['attempts'][e['attempt_id'] - 1]['status'] for row, t in zip(bundle['rows'], traces, strict=True)
              for e in t['events']]
    save(out / 'queries.json', audit_rows)
    summary = dict(plan=plan, receipt=receipt, n=28, groups=record['groups'], arms=results,
                   input_sha256=report['input_sha256'], evaluator_sha256=report['framework_sha256'],
                   queries_sha256=digest(audit_rows), matched_starts=28, changed_raw_queries=changed,
                   billing=dict(queries_triggered=sum(t['jvp'] > 0 for t in traces), steps=len(events),
                                tangent_steps=sum(e['tangent'] for e in events), jvp=jvp,
                                nonzero_jvp=sum(t['nonzero_directions'] for t in traces),
                                decoded_scores=sum(t['decoded_rows'] for t in traces),
                                jvp_on_unscored_attempts=2 * sum(s not in SCORED for s in status),
                                total=sum(charges), minimum=min(charges), maximum=max(charges)))
    save(out / 'summary.json', summary)
    print(summary['billing'], results, 'changed raw queries', changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'score'])
    parser.add_argument('--out', type=Path, default=ROOT_OUT)
    args = parser.parse_args()
    output = args.out.resolve()
    check(output.is_relative_to(ROOT_OUT.resolve()), 'wrong output folder')
    with rdBase.BlockLogs():
        (run if args.stage == 'run' else score)(output)
