"""Local supervised delta-expression -> Morgan ridge retrieval, not a RIGID reproduction.

CPU-only independent stages: fit, predict, replay, score. Only score opens test
measurements or frozen PDDGen outputs. All specifications are fixed before fit.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sci_reference as base
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import digest, evaluate, export
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import (BINDINGS, check, fields, identifiers, number, sequence,
                                         text, validate_protocol, vector)


TASK = base.RETR
ALPHA = 1.0
SHUFFLE_SEED = 29
METHODS = {'inverse_ridge': 'Local supervised delta -> Morgan2048 ridge',
           'shuffled_ridge': 'Negative control: parent labels permuted before ridge fit'}
SPEC = dict(alpha=ALPHA, bits=2048, fingerprint='achiral Morgan radius 2',
            method='per-context linear ridge with intercept, sum of squared errors, dual solve',
            input='subtract training mean, divide by training RMS centered profile norm',
            rank='cosine of predicted and candidate fingerprint residuals from training mean',
            labels='equal weight per parent, average replicates; only retrieval doses',
            selection='fixed a priori; no validation/test selection',
            negative_control='cycle training parents within equal context availability, shared across contexts',
            shuffle_seed=SHUFFLE_SEED)


def code_hash():
    return digest([file_hash(__file__), base.code_hash()])


def bits(names):
    y = np.zeros((len(names), SPEC['bits']), dtype=np.float64)
    for i, name in enumerate(names):
        y[i, sorted(base.chemistry(name)[1])] = 1
    return y


def permute(contexts):
    """Derange within availability masks to preserve even incomplete strata."""
    masks = defaultdict(list)
    for key, (names, _) in sorted(contexts.items()):
        for name in names:
            masks[name].append(key)
    by_mask = defaultdict(list)
    for name, mask in masks.items():
        by_mask[tuple(mask)].append(name)
    mapping = {}
    for group in by_mask.values():
        check(len(group) >= 2, 'singleton availability group: cannot derange labels')
        ordered = sorted(group, key=lambda m: digest([SHUFFLE_SEED, m]))
        mapping.update(zip(ordered, ordered[1:] + ordered[:1]))
    return mapping


def ridge(x, labels):
    """One n-by-n solve per head (n <= 103); the intercept is unpenalized."""
    check(x.ndim == labels.ndim == 2 and len(x) == len(labels) > 1, 'incompatible training matrices')
    center = x.mean(axis=0)
    z = x - center
    scale = np.sqrt(np.square(z).sum(axis=1).mean())
    check(np.isfinite(scale) and scale > 1e-12, 'degenerate training responses')
    z /= scale
    ymean = labels.mean(axis=0)
    gram = z @ z.T + ALPHA * np.eye(len(z))
    dual = np.linalg.solve(gram, labels - ymean)
    check(np.max(np.abs(gram @ dual - (labels - ymean))) < 1e-10, 'ridge residual too large')
    return dict(center=center, scale=np.asarray(scale), z=z, ymean=ymean, dual=dual)


def train_model(atlas):
    mapping = permute(atlas.contexts)
    params = {'centroids': np.stack(list(atlas.centers.values()))}
    contexts = []
    for i, (key, (names, x)) in enumerate(sorted(atlas.contexts.items())):
        contexts.append(dict(key=list(key), n=len(names), parents_sha256=digest(names)))
        normal = ridge(x, bits(names))
        shuffled = ridge(x, bits([mapping[m] for m in names]))
        check(np.array_equal(normal['ymean'], shuffled['ymean']), 'unbalanced control')
        for name in ('center', 'scale', 'z', 'ymean'):
            params[f'{i}_{name}'] = normal[name]
        params[f'{i}_inverse_ridge'] = normal['dual']
        params[f'{i}_shuffled_ridge'] = shuffled['dual']
    info = dict(lines=list(atlas.centers), genes=atlas.genes, scaffolds=sorted(atlas.scaffolds),
                contexts=contexts, assignments=mapping, rows=atlas.info['rows'],
                parents=len(mapping), profiles=sum(c['n'] for c in contexts))
    return params, info


def fit_data():
    manifest = base.pinned(base.VIEWS / 'manifest.json')
    audit = base.pinned(base.FIT.parent / 'audit.json')
    config = base.pinned(base.ROOT / 'configs/experiments/sciplex_scaffold.json')
    panel = base.checked(base.FIT / 'panel.json', manifest['tasks'][TASK]['panel_sha256'])
    env = base.environment()
    check(digest(config) == manifest['config_sha256'] and env['rdkit'] == config['rdkit'], 'configuration drift')
    doses = config['inference']['retrieval_doses']
    sha = audit['train']['records_sha256']
    train = [r for r in base.checked(base.FIT / 'train.json', sha) if r['dose_nm'] in doses]
    params, info = train_model(base.Atlas(train, len(identifiers(panel))))
    return params, dict(training=info, spec=SPEC, methods=METHODS, environment=env, code_sha256=code_hash(),
                        panel_sha256=digest(panel), config_sha256=digest(config), manifest_sha256=digest(manifest),
                        train_sha256=sha, split_seed=config['split_seed'], inference_seeds=config['inference']['seeds'],
                        train_source=(base.FIT / 'train.json').relative_to(base.ROOT).as_posix(),
                        source='sci-Plex 3 / Zenodo 24660655; GEO GSM4150378', doses_nm=doses)


def fit(out):
    check(not out.exists(), 'choose a fresh output directory')
    params, meta = fit_data()
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'model.npz'
    with path.open('xb') as f:
        np.savez(f, **params)
    save(out / 'fit.json', dict(meta, checkpoint_sha256=file_hash(path)))
    print('train rows, parent-contexts, heads:', meta['training']['rows'], meta['training']['profiles'],
          len(meta['training']['contexts']), 'checkpoint', file_hash(path), flush=True)


def restore(out):
    meta = load(out / 'fit.json')
    check(meta['code_sha256'] == code_hash() and meta['spec'] == SPEC and meta['methods'] == METHODS,
          'fit implementation changed')
    check(meta['environment'] == base.environment(), 'environment changed')
    path = out / 'model.npz'
    check(file_hash(path) == meta['checkpoint_sha256'], 'model replaced')
    with np.load(path, allow_pickle=False) as archive:
        params = {k: archive[k] for k in archive.files}
    check(all(arr.dtype == np.float64 and np.isfinite(arr).all() for arr in params.values()), 'bad checkpoint')
    return params, meta


def rank(params, info, q):
    """Never use query ID as a feature, a tiebreaker, or a random seed."""
    fields(q, 'query_id ' + base.VISIBLE[TASK])
    target = np.asarray(vector(q['target'], info['genes']))
    background = np.asarray(vector(q['baseline'], info['genes']))
    library = sorted(identifiers(q['library']))
    check(all(base.chemistry(m)[0] not in info['scaffolds'] for m in library), 'training scaffold overlap')
    line = info['lines'][np.argmin(np.square(params['centroids'] - background).sum(axis=1))]
    key = [line, number(q['dose_nm']), number(q['time_h'])]
    heads = [c['key'] for c in info['contexts']]
    trace = dict(inferred_context=key, library_size=len(library))
    if key not in heads or np.linalg.norm(target) <= 1e-12:
        return {}, dict(trace, abstain='missing_context_or_target')
    i = heads.index(key)
    z = (target - params[f'{i}_center']) / params[f'{i}_scale']
    kernel = params[f'{i}_z'] @ z
    candidates = bits(library) - params[f'{i}_ymean']
    norms = np.linalg.norm(candidates, axis=1)
    scores = {}
    for method in METHODS:
        predicted = kernel @ params[f'{i}_{method}']
        norm = float(np.linalg.norm(predicted))
        trace[method] = dict(residual_norm=norm)
        if norm <= 1e-12 or np.any(norms <= 1e-12):
            trace['abstain'] = 'undefined_centered_cosine'
            continue
        value = (candidates @ predicted) / (norms * norm)
        check(np.isfinite(value).all(), 'non-finite candidate score')
        scores[method] = dict(zip(library, value.tolist()))
    return scores, trace


def public_runs(params, meta):
    manifest = base.pinned(base.VIEWS / 'manifest.json')
    spec = manifest['tasks'][TASK]
    public = base.checked(base.VIEWS / TASK / 'public.json', spec['public_sha256'])
    fields(public, 'protocol bindings queries fit_sha256 config_sha256 model_panel_sha256')
    p, tokens = public['protocol'], public['bindings']
    validate_protocol(p, meta['training']['genes'])
    fields(tokens, BINDINGS)
    check(p['task'] == TASK and p['status'] == 'development' and p['split_kind'] == 'unseen_scaffold'
          and p['retrieval_mode'] == 'discovery' and p['score_direction'] == 'higher', 'wrong retrieval task')
    check(digest(manifest) == meta['manifest_sha256'] and digest(p) == tokens['protocol_sha256']
          and all(spec[k] == tokens[k] for k in tokens) and p['seeds'] == meta['inference_seeds']
          and public['fit_sha256'] == meta['train_sha256'] and public['config_sha256'] == meta['config_sha256']
          and public['model_panel_sha256'] == meta['panel_sha256'] == tokens['panel_sha256'], 'input mismatch')
    runs = {m: dict(task=TASK, run_id=TASK+'-'+m, method=label, rows=[], code_sha256=meta['code_sha256'],
                    model_sha256=digest([meta, m]), visible_fields=base.VISIBLE[TASK].split(),
                    environment=json.dumps(meta['environment'], sort_keys=True), pretraining='none external', **tokens)
            for m, label in METHODS.items()}
    traces = []
    identifiers([q['query_id'] for q in sequence(public['queries'])])
    for q in public['queries']:
        scores, trace = rank(params, meta['training'], q)
        qid = text(q['query_id'])
        for seed in p['seeds']:
            for m, run in runs.items():
                row = dict(seed=seed, query_id=qid, status='ok')
                if m in scores:
                    row['scores'] = scores[m]
                    trace[m]['top_k'] = sorted(scores[m], key=lambda x: (-scores[m][x], x))[:p['unique_top_k']]
                else:
                    row.update(status='abstain', failure_code=trace['abstain'])
                run['rows'].append(row)
            traces.append(dict(trace, query_id=qid, seed=seed))
    return dict(runs, trace=traces)


def predict(out):
    params, meta = restore(out)
    outputs = public_runs(params, meta)
    for name, data in outputs.items():
        save(out / 'predictions' / (name + '.json'), data)
    save(out / 'locked.json', dict(fit_sha256=digest(meta), outputs={k: digest(v) for k,v in outputs.items()}))
    print('locked query-seeds per method:', len(outputs['trace']), flush=True)


def replay(out):
    params, meta = restore(out)
    lock = load(out / 'locked.json')
    check(lock['fit_sha256'] == digest(meta), 'fit changed after prediction')
    fitted, rebuilt = fit_data()
    check(dict(rebuilt, checkpoint_sha256=meta['checkpoint_sha256']) == meta, 'training metadata mismatch')
    check(params.keys() == fitted.keys() and all(np.array_equal(params[k], fitted[k]) for k in params),
          'saved model differs from independent training-fold refit')
    rerun = public_runs(fitted, meta)
    check({k: digest(v) for k,v in rerun.items()} == lock['outputs'], 'replay mismatch')
    for name, sha in lock['outputs'].items():
        base.checked(out / 'predictions' / (name+'.json'), sha)
    counts = {m: sum(len(row.get('scores', {})) for row in rerun[m]['rows']) for m in METHODS}
    report = dict(lock_sha256=digest(lock), checkpoint_sha256=meta['checkpoint_sha256'],
                  refit_exact=True, output_digests_exact=True, scores_replayed=counts)
    if (out / 'replay.json').exists():
        check(load(out / 'replay.json') == report, 'existing replay receipt differs')
    else:
        save(out / 'replay.json', report)
    print('refit exact; replayed score counts', counts, flush=True)


def score(out):
    lock = load(out / 'locked.json')
    receipt = load(out / 'replay.json')
    check(receipt['lock_sha256'] == digest(lock) and receipt['refit_exact'] and receipt['output_digests_exact'],
          'missing matching replay')
    meta = base.checked(out / 'fit.json', lock['fit_sha256'])
    check(meta['code_sha256'] == code_hash() and file_hash(out/'model.npz') == meta['checkpoint_sha256']
          == receipt['checkpoint_sha256'], 'model or code changed')
    manifest = base.pinned(base.VIEWS / 'manifest.json')
    original = base.pinned(base.ORIGINAL / 'locked.json')
    check(digest(manifest) == meta['manifest_sha256'] == original['manifest_sha256'], 'wrong views')
    spec = manifest['tasks'][TASK]
    runs = {name: base.checked(out/'predictions'/(name+'.json'), sha) for name, sha in lock['outputs'].items()}
    p = base.checked(base.VIEWS/TASK/'protocol.json', spec['protocol_sha256'])
    truth = base.checked(base.VIEWS/TASK/'private/truth.json', spec['truth_sha256'])
    full = base.checked(base.ORIGINAL/TASK/'full.json', original['predictions'][TASK]['full'])
    data = dict(methods={}, protocol=p, queries=spec['queries'], groups=spec['groups'],
                public_sha256=spec['public_sha256'], truth_sha256=spec['truth_sha256'], **base.audit_library(truth))
    for name in METHODS:
        rep, details = evaluate(p, truth, full, reference=runs[name])
        primary = data['primary'] = rep['primary_metric']
        export(out/'evaluation'/TASK/name, rep, details)
        model, ref, contrast = [rep['results'][key]['strata'][0]['metrics']
                                for key in ('model', 'reference', 'model_minus_reference')]
        check(ref[primary]['total_queries'] == spec['queries'] and ref[primary]['total_groups'] == spec['groups'],
              'wrong denominators')
        data['pddgen'] = model[primary]
        data['methods'][name] = dict(label=METHODS[name], metrics=ref, pddgen_minus_reference=contrast[primary],
                                     input_sha256=rep['input_sha256'], framework_sha256=rep['framework_sha256'],
                                     prediction_sha256=rep['artifact_sha256']['reference'])
        print(name, primary, ref[primary]['estimate'], 'PDDGen minus reference:', contrast[primary]['interval'])
    paired, details = evaluate(p, truth, runs['inverse_ridge'], reference=runs['shuffled_ridge'])
    export(out/'evaluation'/TASK/'paired_labels', paired, details)
    data['aligned_minus_shuffled'] = paired['results']['model_minus_reference']['strata'][0]['metrics'][primary]
    save(out / 'summary.json', dict(status='development', fit=meta, replay=receipt, tasks={TASK: data}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = dict(fit=fit, predict=predict, replay=replay, score=score)
    parser.add_argument('stage', choices=list(stages))
    parser.add_argument('--out', type=Path, default=base.ROOT/'runs/baseline_alignment_v1')
    args = parser.parse_args()
    check(set(base.environment()['threads'].values()) == {'1'}, 'use one thread per OMP/MKL/OpenBLAS')
    stages[args.stage](args.out)
