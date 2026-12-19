"""Use the original HuH-7 structural ledger only. No private screening data."""
from collections import Counter
import json
from statistics import mean

from rdkit import rdBase

from pddgen.benchmarks.hcc import StructuralLedger
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation import bindings
from pddgen.evaluation.chemistry import rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.metrics import Score
from pddgen.evaluation.validation import check, digest
from .data import METHOD, OUT, PUBLIC_SHA, SEEDS, public_prompt


def summarize(batches, pg, registry, indices):
    check([batch['seed'] for batch in batches] == SEEDS, 'missing, duplicated or reordered seed')
    check(pg == dict(task='disease_generation', unique_top_k=5, attempts_per_query=128,
                     scoring_calls_per_query=128), 'changed budget')
    q = {'query_id':'aggregate'}
    p = dict(pg, chemistry='rdkit', chemistry_version=rdkit_version())
    identity = dict(training=registry, queries=[q], panel=indices, split_id=PUBLIC_SHA)
    keys = bindings(p, identity)
    assessment = dict(task='disease_generation', chemistry_version=p['chemistry_version'], results=[], **keys)
    scorer = StructuralLedger(p, identity, {'aggregate':q}, assessment, keys)
    records, failures = [], Counter()
    with rdBase.BlockLogs():
        for batch in batches:
            metrics = Score()
            scorer.collect(q, batch['attempts'], metrics)
            check(metrics.audit['score_calls'] == 0, 'external scoring forbidden')
            failures.update(metrics.audit['failures'])
            records.append(dict(seed=batch['seed'], metrics=metrics.values, audit=metrics.audit))
    means = {k: mean(r['metrics'][k] for r in records) if all(r['metrics'][k] is not None for r in records)
             else None for k in records[0]['metrics']}
    totals = {k: sum(r['audit'][k] for r in records) for k in ('attempts','valid','unique','selected','score_calls')}
    check(totals['attempts'] == 640 and totals['attempts'] - totals['valid'] ==
          failures['invalid'] + failures['decode_failed'], 'unaccounted outputs')
    return dict(runs=records, means=means, totals=totals, failures=dict(failures), bindings=keys,
                heldout_module_cosine=None)


def score():
    fold, plan, fit, run, lock, replay, registry = (load(OUT / f'{name}.json') for name in
        ('fold','plan','fit','prediction','locked','replay','registry'))
    check(fold['registry_sha256'] == digest(registry) and digest(fold) == plan['fold_sha256']
          and fit['plan_sha256'] == digest(plan) and digest(fit) == lock['fit_sha256']
          and run['model_sha256'] == fit['model_sha256'] == file_hash(OUT / 'best.npz')
          and file_hash(OUT / 'epochs.jsonl') == fit['log_sha256'], 'changed training artifacts')
    hist = [json.loads(row) for row in (OUT / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    complete = [r for r in hist if r['phase'] == 'joint' and not r.get('partial')]
    check(min((r['validation_token_nll'],r['epoch']) for r in complete) ==
          (fit['best_validation_token_nll'],fit['best_epoch']), 'selection criterion not met')
    idx, _, _ = public_prompt()
    check(idx == fold['panel'] and run['public'] == fold['public_sha256'] == lock['public_sha256'] == PUBLIC_SHA
          and digest(run) == lock['prediction_sha256'] and digest(lock) == replay['lock_sha256']
          and replay['exact_replay'] and run['method'] == METHOD, 'unexpected case, model or submission')
    result = summarize(run['batches'], run['protocol'], registry, idx)
    summary = dict(method=METHOD, evidence='one aggregate example, structure only; no efficacy estimates',
                   protocol=run['protocol'], prediction_sha256=digest(run), public_sha256=PUBLIC_SHA,
                   training=fit, completed_joint_epochs=len(complete), fold_sha256=digest(fold),
                   counts=fold['counts'], replay=replay, score_wrapper_sha256=file_hash(__file__),
                   diagnostics=[b['diagnostic'] for b in run['batches']],
                   evaluator_sha256=source_hash('benchmarks/hcc.py','evaluation/generation.py',
                                                'evaluation/chemistry.py','evaluation/metrics.py'),
                   limitation='Different from PDDGen: sign-164 panel for fit and inference; no reranking or search.',
                   generation={'smilesgen':result})
    save(OUT / 'summary.json', summary)
    print('smilesgen', result['totals'], result['failures'], result['means'], 'summary', digest(summary))
