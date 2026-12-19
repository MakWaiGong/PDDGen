"""Train-only linear generation control for the original sci-Plex development view.

Only the score stage reads the held-out structures. The projection uses the
frozen, jointly trained PDDGen molecular VAE, not an independent chemical prior.
No JEPA predictor, property optimizer, rejection sampling, or activity reranking.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sci_alignment_reference import ALPHA, base, code_hash as ridge_hash, ridge
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation import digest, evaluate, export
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check
from pddgen.models.molecule import MoleculeVAE, _ALPHABET, _BOS, _EOS
from pddgen.training.predict import visible_inputs


TASK = 'conditional_generation'
NAME = 'linear_projection'
RUN = base.ROOT / 'runs/sciplex_v2/full'
INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
VAE_SHA = 'c08ed68c706dcfb7d3d30f450064db0a34d1e56bbd590cfb55fb54102ff0f34a'
POLICY = dict(alpha=ALPHA, fit='parent-balanced ridge, one head per line at 1,000 nM / 24h',
              target='frozen PDDGen v1 molecular VAE posterior mean (jointly trained, validation-selected)',
              conditioning='nearest training control centroid, then linear projection of treated minus baseline',
              sampler='one projected mean repeated 128 times, stochastic frozen VAE decoder, no latent jitter',
              rng='CPU generator seeded by first 15 hex digits of digest([seed, query_id]); reset for mismatch',
              selection='first five distinct canonical eligible parents in emission order; no reranker',
              scope='structure only; no JEPA prediction or external pretraining; no functional evidence')


def code_hash():
    return digest([file_hash(__file__), ridge_hash(), source_hash('models/molecule.py', 'training/predict.py')])


def source():
    index = base.checked(base.ROOT / 'reports/run_index.json', INDEX_SHA)['sha256']
    meta = base.pinned(RUN / 'run.json')
    check(index['runs/sciplex_v2/full/best.pt'] == meta['model_sha256'] == VAE_SHA,
          'not the frozen full sci-Plex checkpoint')
    check(meta['code_sha256'] == source_hash('training/fit.py', 'models/molecule.py', 'models/conditional.py',
                                             'evaluation/chemistry.py'), 'original training code changed')
    check(meta['params']['no_action'] is False and meta['best_epoch'] == 2 and
          meta['config'] == base.pinned(base.ROOT / 'configs/experiments/sciplex_scaffold.json'), 'wrong run')
    check(meta['environment']['torch'] == str(torch.__version__) and meta['environment']['rdkit'] == rdBase.rdkitVersion,
          'original runtime version mismatch')
    manifest = base.pinned(base.VIEWS / 'manifest.json')
    spec = manifest['tasks'][TASK]
    check(manifest['config_sha256'] == digest(meta['config']) and spec['panel_sha256'] == meta['panel_sha256'],
          'different data panel or experiment')
    return meta, spec


def verified_state(raw):
    # Load exactly the verified bytes. Never unpickle a user-supplied checkpoint.
    check(hashlib.sha256(raw).hexdigest() == VAE_SHA, 'unrecognized model bytes')
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)


def molecular_weights(meta):
    state = verified_state((RUN / 'best.pt').read_bytes())
    m = MoleculeVAE(**{k: meta['params'][k] for k in ('latent_dim', 'hidden_dim', 'max_length')})
    frozen = {k.removeprefix('molecule.'): v for k, v in state.items() if k.startswith('molecule.')}
    expected = m.state_dict()
    check(frozen.keys() == expected.keys() and all(t.shape == expected[k].shape and t.dtype == expected[k].dtype
          and torch.isfinite(t).all() for k, t in frozen.items()), 'invalid molecular parameters')
    m.load_state_dict(frozen, strict=True)
    return m.eval().requires_grad_(False)


def affine(x, mu):
    """Collapse the train-only ridge dual factors to a single affine map."""
    trained = ridge(x, mu)
    weight = trained['z'].T @ trained['dual'] / trained['scale']
    return weight, trained['ymean'] - trained['center'] @ weight


@torch.inference_mode()
def train(m, original, spec):
    audit = base.pinned(base.FIT.parent / 'audit.json')
    sha = audit['train']['records_sha256']
    check(sha == original['training_corpus_sha256'], 'wrong VAE training fold')
    dose = original['config']['inference']['generation_dose']
    rows = [r for r in base.checked(base.FIT / 'train.json', sha) if r['dose_nm'] == dose and r['time_h'] == 24]
    atlas = base.Atlas(rows, original['params']['genes'])
    parents = sorted({r['parent_id'] for r in rows})
    mu = m.encode(m.tokenize(parents))[0].double().numpy()
    check(np.isfinite(mu).all(), 'nonfinite frozen posterior')
    target = dict(zip(parents, mu))
    params = dict(centroids=np.stack(list(atlas.centers.values())))
    contexts = []
    for i, (key, (names, x)) in enumerate(sorted(atlas.contexts.items())):
        contexts.append(dict(key=list(key), parents=len(names), parent_order_sha256=digest(names)))
        params[f'w{i}'], params[f'b{i}'] = affine(x, np.stack([target[name] for name in names]))
    environment = dict(base.environment(), torch=str(torch.__version__), torch_cpu_threads=torch.get_num_threads())
    plan = dict(method=NAME, policy=POLICY, code_sha256=code_hash(), environment=environment,
                split_seed=original['config']['split_seed'], inference=original['config']['inference'],
                source='sci-Plex 3 / Zenodo 24660655 and GEO GSM4150378', train_sha256=sha,
                training_path='data/processed/sciplex_v1/fit/train.json', train_rows=len(rows),
                parents=len(parents), scaffolds=len(atlas.scaffolds), lines=list(atlas.centers), contexts=contexts,
                panel_sha256=spec['panel_sha256'], public_sha256=spec['public_sha256'],
                posterior_sha256=digest(mu.tolist()), reused_checkpoint_sha256=VAE_SHA,
                reused_checkpoint='runs/sciplex_v2/full/best.pt', reused_epoch=original['best_epoch'])
    return params, plan


def fit(out):
    check(not out.exists(), 'select a fresh directory')
    original, spec = source()
    params, plan = train(molecular_weights(original), original, spec)
    out.mkdir(exist_ok=False, parents=True)
    with (out / 'ridge.npz').open('xb') as f:
        np.savez(f, **params)
    save(out / 'fit.json', dict(plan, ridge_sha256=file_hash(out/'ridge.npz')))
    print('training records', plan['train_rows'], 'parents', plan['parents'], 'heads', len(plan['contexts']))


def restore(out, original, spec):
    plan = load(out / 'fit.json')
    check(plan['code_sha256'] == code_hash() and plan['policy'] == POLICY and plan['reused_checkpoint_sha256'] == VAE_SHA
          and plan['train_sha256'] == original['training_corpus_sha256'] and plan['public_sha256'] == spec['public_sha256']
          and plan['inference'] == original['config']['inference'], 'projection binding changed')
    raw = (out / 'ridge.npz').read_bytes()
    check(hashlib.sha256(raw).hexdigest() == plan['ridge_sha256'], 'projection changed')
    n, d = original['params']['genes'], original['params']['latent_dim']
    shapes = {'centroids': (len(plan['lines']), n)}
    for i in range(len(plan['contexts'])):
        shapes[f'w{i}'], shapes[f'b{i}'] = (n, d), (d,)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        check(sorted(f.files) == sorted(shapes), 'missing or unexpected projection array')
        params = {k: f[k] for k in shapes}
    check(all(v.dtype == np.float64 and v.shape == shapes[k] and np.isfinite(v).all()
              for k, v in params.items()), 'invalid projection arrays')
    return params, plan


def projected(q, target, params, plan):
    line = plan['lines'][np.argmin(np.square(params['centroids'] - q['baseline']).sum(axis=1))]
    key = [line, q['dose_nm'], q['time_h']]
    keys = [item['key'] for item in plan['contexts']]
    check(key in keys, 'no training context for the requested dose / time')
    i = keys.index(key)
    z = np.asarray(target) @ params[f'w{i}'] + params[f'b{i}']
    check(np.isfinite(z).all(), 'nonfinite projected latent')
    return z, key


def ledger(raw, k, max_length, failed):
    """Charge no predictor calls; canonicalize all attempts before selecting first K."""
    seen, attempts, selected = set(), [], 0
    for idx, smiles in enumerate(raw, 1):
        item = dict(attempt_id=idx, status='decode_failed', score_calls=0)
        attempts.append(item)
        if smiles is None:
            item['failure_code'] = failed[idx]['reason']
            continue
        item['raw_output'] = smiles
        desc = describe_smiles(smiles)
        if desc is None:
            item['status'] = 'invalid'
            continue
        mol = desc['parent_id']
        if mol in seen:
            item['status'] = 'duplicate'
            continue
        seen.add(mol)
        if len(mol) > max_length:
            item.update(status='filtered', failure_code='length')
            continue
        item['status'] = 'ok'
        if selected < k:
            selected += 1
            item['rank'] = selected
    return attempts


@torch.inference_mode()
def decode(m, latent, p, temperature, seed):
    """Capture failed prefixes without changing the original VAE sampling code."""
    n = p['attempts_per_query']
    z = torch.tensor(latent, dtype=torch.float32).repeat(n, 1)
    check(torch.isfinite(z).all(), 'nonfinite decoder input')
    tokens, bad = [], torch.zeros(n, dtype=torch.bool)
    def capture_input(module, args):
        tokens.append(args[0][:, 0].clone())
    def capture_nonfinite(module, args, logits):
        bad.logical_or_(~torch.isfinite(logits).all(dim=(1, 2)))
    prefix = m.embedding.register_forward_pre_hook(capture_input)
    finite = m.readout.register_forward_hook(capture_nonfinite)
    try:
        raw = m.generate(z, temperature=temperature, generator=torch.Generator(device='cpu').manual_seed(seed))
    finally:
        prefix.remove()
        finite.remove()
    check(len(raw) == n and tokens and tokens[0].eq(_BOS).all(), 'unexpected decoder batch')
    failed = {}
    for index, row in enumerate(torch.stack(tokens, dim=1).tolist(), 1):
        if raw[index-1] is not None:
            continue
        chars = ''.join(_ALPHABET[t-_EOS-1] for t in row[1:] if t > _EOS)
        if bad[index-1]:
            reason = 'nonfinite'
        elif not chars:
            reason = 'empty'
        else:
            check(len(chars) == m.max_length and _EOS not in row, 'unclassified missing decode')
            reason = 'unterminated'
        failed[index] = dict(reason=reason, emitted_prefix=chars)
    return ledger(raw, p['unique_top_k'], m.max_length, failed), {str(i): v for i,v in failed.items()}


def generate(m, params, plan, original, spec):
    public = base.checked(base.VIEWS / TASK / 'public.json', spec['public_sha256'])
    queries, visible = visible_inputs(public, original)
    p = public['protocol']
    check(p['task'] == TASK and not p['calibrated'] and p['status'] == 'development'
          and p['seeds'] == [29] and p['attempts_per_query'] == 128 and p['unique_top_k'] == 5
          and len(queries) == spec['queries'] == 28, 'wrong development protocol')
    check(all(spec[k] == v for k, v in public['bindings'].items()), 'wrong split bindings')
    bundle = dict(task=TASK, run_id='sci-linear-generation-v1', method='Linear ridge -> frozen PDDGen v1 molecular VAE',
                  code_sha256=plan['code_sha256'], model_sha256=digest(plan), visible_fields=visible,
                  pretraining='none external', environment=json.dumps(plan['environment'], sort_keys=True),
                  rows=[], **public['bindings'])
    trace = []
    temp = plan['inference']['search']['temperature']
    for qid, q in queries.items():
        for seed in p['seeds']:
            local_seed = int(digest([seed, qid])[:15], 16)
            row = dict(query_id=qid, seed=seed, status='ok')
            info = dict(query_id=qid, seed=seed, decoder_seed=local_seed)
            targets = {'attempts': q['target']}
            if 'mismatch_id' in q:
                row['mismatch_id'] = q['mismatch_id']
                targets['permuted_attempts'] = queries[q['mismatch_id']]['target']
            for key, target in targets.items():
                z, context = projected(q, target, params, plan)
                row[key], failures = decode(m, z, p, temp, local_seed)
                info[key] = dict(context=context, latent=z.tolist(), failed_decodes=failures,
                                 status_counts=dict(Counter(x['status'] for x in row[key])))
            trace.append(info)
            bundle['rows'].append(row)
    return bundle, trace


def run(out, replay=False):
    original, spec = source()
    params, plan = restore(out, original, spec)
    m = molecular_weights(original)
    if replay:
        rebuilt, fit_meta = train(m, original, spec)
        check(dict(fit_meta, ridge_sha256=plan['ridge_sha256']) == plan and rebuilt.keys() == params.keys()
              and all(np.array_equal(rebuilt[k], params[k]) for k in params), 'refit mismatch')
    with rdBase.BlockLogs():
        bundle, trace = generate(m, params, plan, original, spec)
    stamp = dict(fit_sha256=digest(plan), predictions_sha256=digest(bundle), trace_sha256=digest(trace))
    if not replay:
        save(out/'predictions.json', bundle)
        save(out/'trace.json', trace)
        save(out/'locked.json', stamp)
        print('locked', len(trace), 'queries; mismatches', sum('permuted_attempts' in item for item in trace))
        return
    check(stamp == load(out/'locked.json'), 'replay or trace mismatch')
    base.checked(out/'predictions.json', stamp['predictions_sha256'])
    base.checked(out/'trace.json', stamp['trace_sha256'])
    receipt = dict(lock_sha256=digest(stamp), refit_exact=True, replay_exact=True,
                   attempts=sum(len(r[k]) for r in bundle['rows'] for k in ('attempts','permuted_attempts') if k in r))
    if (out/'replay.json').exists():
        check(receipt == load(out/'replay.json'), 'replay receipt mismatch')
    else:
        save(out/'replay.json', receipt)
    print('replayed', receipt)


def score(out):
    _, spec = source()
    replay = load(out/'replay.json')
    lock = base.checked(out/'locked.json', replay['lock_sha256'])
    fit_meta = base.checked(out/'fit.json', lock['fit_sha256'])
    check(replay['refit_exact'] and replay['replay_exact'] and fit_meta['code_sha256'] == code_hash()
          and file_hash(out/'ridge.npz') == fit_meta['ridge_sha256'], 'replay or model mismatch')
    run = base.checked(out/'predictions.json', lock['predictions_sha256'])
    base.checked(out/'trace.json', lock['trace_sha256'])
    check(run['model_sha256'] == digest(fit_meta), 'wrong submission')
    root = base.VIEWS / TASK
    p = base.checked(root / 'protocol.json', spec['protocol_sha256'])
    truth = base.checked(root / 'private/truth.json', spec['truth_sha256'])
    assess = base.checked(root / 'private/assessments.json', spec['assessments_sha256'])
    full = base.pinned(base.ORIGINAL / TASK / 'full.json')
    old = base.pinned(base.ROOT / 'runs/sciplex_v2/evaluation/conditional_generation/prior/summary.json')
    with rdBase.BlockLogs():
        report, details = evaluate(p, truth, full, assess, run)
    check(old['framework_sha256'] == report['framework_sha256'] and old['results']['model'] == report['results']['model'],
          'PDDGen or scorer drift')
    metrics = report['results']['reference']['strata'][0]['metrics']
    check(metrics['conditional_gain']['estimate'] is None and metrics['score_calls']['estimate'] == 0,
          'unexpected functional score or predictor charge')
    export(out/'evaluation', report, details)
    records = [r['audit'] for r in details if r['run_id'] == run['run_id']]
    totals = {}
    for name, audits in [('true', records), ('mismatch', [r['permuted'] for r in records if 'permuted' in r])]:
        total = {k: sum(a[k] for a in audits) for k in ('attempts','valid','unique','selected','score_calls')}
        total['failures'] = dict(sum((Counter(a['failures']) for a in audits), Counter()))
        totals[name] = dict(total, queries=len(audits))
    save(out/'summary.json', dict(status='development', task=TASK, method=NAME, scope=POLICY['scope'],
          fit=fit_meta, replay=replay, totals=totals, metrics=metrics, queries=spec['queries'], groups=spec['groups'],
          input_sha256=report['input_sha256'], framework_sha256=report['framework_sha256'],
          prediction_sha256=lock['predictions_sha256'], protocol=p))
    print(totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit','predict','replay','score'])
    parser.add_argument('--out', type=Path, default=base.ROOT/'runs/linear_generation_v1')
    args = parser.parse_args()
    check(set(base.environment()['threads'].values()) == {'1'}, 'single-thread CPU environment required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == 'fit':
        fit(args.out)
    elif args.stage == 'score':
        score(args.out)
    else:
        run(args.out, args.stage == 'replay')
