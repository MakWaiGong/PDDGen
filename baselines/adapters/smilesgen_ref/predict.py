"""Public-only generation. Derive draws using the fixed public seed and query key."""
import json
from pathlib import Path

import torch
from rdkit import rdBase

from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.training.predict import visible_inputs
from .core import DoubleVAE, METHOD, PLAN, ROOT, Vocabulary, read_state, verify_source
from .fit import FOLD_SHA, fit_code, setup


VIEW = ROOT / 'data/processed/sciplex_views_v2'
TASK = 'conditional_generation'
MANIFEST_SHA = '17e9649c3c7d289e464227e5b06aea047da3eb45bb5760866bc5b69796907578'


def predict_code():
    return digest([fit_code(), file_hash(__file__), file_hash(ROOT / 'scripts/smilesgen_reference.py'),
                   source_hash('training/predict.py', 'evaluation/validation.py', 'evaluation/chemistry.py')])


def locked_public():
    manifest = load(VIEW / 'manifest.json')
    check(digest(manifest) == MANIFEST_SHA, 'changed public manifest')
    public = load(VIEW / TASK / 'public.json')
    check(digest(public) == manifest['tasks'][TASK]['public_sha256'], 'changed public view')
    cfg = load(ROOT / 'configs/experiments/sciplex_scaffold.json')
    check(digest(cfg) == manifest['config_sha256'], 'unexpected experiment config')
    meta = dict(params=dict(genes=PLAN['genes']), panel_sha256=FOLD_SHA['panel'], config=cfg,
                training_corpus_sha256=FOLD_SHA['train'], environment=dict(rdkit=cfg['rdkit']))
    index, input_fields = visible_inputs(public, meta)
    p = public['protocol']
    check(p['task'] == TASK and p['status'] == 'development' and not p['calibrated']
          and p['attempts_per_query'] == PLAN['attempts'] and p['seeds'] == [PLAN['generation_seed']]
          and p['unique_top_k'] == PLAN['top_k'] and len(index) == 28, 'unexpected protocol')
    check(all(q['dose_nm'] == 1000 and q['time_h'] == 24 for q in index.values()), 'unexpected context')
    return public, index, input_fields


def attempts(vocab, samples, top_k):
    seen, ledger, emitted = set(), [], []
    for i, sequence in enumerate(samples, 1):
        row = dict(attempt_id=i, score_calls=0, status='decode_failed')
        ledger.append(row)
        if 2 not in sequence:
            row['failure_code'] = 'no_eos'
            emitted.append(sequence)
            continue
        seq = sequence[:sequence.index(2) + 1]
        emitted.append(seq)
        row['raw_output'] = vocab.decode(seq[:-1])
        info = describe_smiles(row['raw_output'])
        if info is None:
            row['status'] = 'invalid'
        elif info['parent_id'] in seen:
            row['status'] = 'duplicate'
        else:
            seen.add(info['parent_id'])
            row['status'] = 'ok'
            if len(seen) <= top_k:
                row['rank'] = len(seen)
    return ledger, emitted


def generate(model, public, index, fields, fit, env):
    seed = PLAN['generation_seed']
    run = dict(task=TASK, method=METHOD, run_id='smilesgen-sciplex-adapted-v1', pretraining='none external',
               model_sha256=fit['model_sha256'], code_sha256=predict_code(), visible_fields=fields,
               environment=json.dumps(env, sort_keys=True), rows=[], **public['bindings'])
    traces, paired = [], []
    for qid, q in index.items():
        # ID is an RNG key as in the reference protocol, never an encoder input.
        local_seed = int(digest([seed, qid])[:15], 16)
        def draw(target):
            tokens, first = model.draw(q['baseline'], target, local_seed, PLAN['attempts'], PLAN['max_tokens'])
            ledger, emitted = attempts(model.vocab, tokens, PLAN['top_k'])
            return ledger, emitted, first
        actual, ids, logits = draw(q['target'])
        row = dict(seed=seed, query_id=qid, status='ok', attempts=actual)
        trace = dict(query_id=qid, local_seed=local_seed, raw_tokens=ids)
        if 'mismatch_id' in q:
            other = index[q['mismatch_id']]
            mis, mid, ctrl = draw(other['target'])
            row.update(mismatch_id=q['mismatch_id'], permuted_attempts=mis)
            trace['permuted_tokens'] = mid
            paired.append(dict(query_id=qid, mismatch_id=q['mismatch_id'],
                               max_abs_first_logits=float((logits-ctrl).abs().max()),
                               changed_draws=sum(a != b for a, b in zip(ids, mid))))
        run['rows'].append(row)
        traces.append(trace)
    audit = dict(paired_queries=len(paired), comparison='matched context, same seed, target swapped',
                 changed_queries=sum(p['changed_draws'] > 0 for p in paired),
                 changed_draws=sum(p['changed_draws'] for p in paired),
                 paired_draws=len(paired)*PLAN['attempts'], by_query=paired)
    return run, traces, audit


def predict(out: Path, verify=False):
    env = setup('cuda')
    fit, plan = load(out / 'fit.json'), load(out / 'plan.json')
    check(fit['plan_sha256'] == digest(plan) and plan['training'] == PLAN and plan['input_sha256'] == FOLD_SHA
          and plan['upstream'] == verify_source() and plan['fit_code_sha256'] == fit_code()
          and plan['environment'] == env, 'unexpected model provenance')
    check(file_hash(out / 'epochs.jsonl') == fit['log_sha256'], 'changed training history')
    model = read_state(DoubleVAE(Vocabulary(plan['alphabet'])), out / 'best.npz', fit['model_sha256']).cuda()
    with rdBase.BlockLogs():
        public, index, fields = locked_public()
        run, traces, audit = generate(model, public, index, fields, fit, env)
    items = {'predictions.json': run, 'tokens.json': traces, 'condition_check.json': audit}
    lock = dict(fit_sha256=digest(fit), manifest_sha256=MANIFEST_SHA, public_sha256=digest(public),
                artifacts={k: digest(v) for k, v in items.items()})
    if verify:
        check(load(out / 'locked.json') == lock and all(file_hash(out / k) == v for k, v in lock['artifacts'].items()),
              'replay differs from sealed predictions')
        replay = dict(exact_predictions=True, exact_tokens=True, exact_condition_check=True,
                      queries=len(index), lock_sha256=digest(lock))
        if (out / 'replay.json').exists():
            check(replay == load(out / 'replay.json'), 'different verification receipt')
        else:
            save(out / 'replay.json', replay)
    else:
        for name, value in items.items():
            save(out / name, value)
        save(out / 'locked.json', lock)
    print('Exact checkpoint replay' if verify else 'Predictions sealed', lock, flush=True)
    print({k: v for k, v in audit.items() if k != 'by_query'}, flush=True)
