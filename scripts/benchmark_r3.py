"""Run the new search on the original development views, at their original budgets.

Do not weaken or replace earlier source locks. The prediction command only consumes
public views, model artifacts and metadata; private scoring is a separate command.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch
from rdkit import rdBase

from search_r3 import (CONFIG, ROOT, Fork, State, check, digest, file_hash, load,
                       provenance, runtime, save, validate)
from coverage_search import R1, decode
from pddgen.benchmarks import hcc
from pddgen.data.artifacts import source_hash
from pddgen.evaluation import evaluate, export
from pddgen.evaluation.chemistry import rdkit_version
from pddgen.models.response_prior import ResponsePrior
from pddgen.models.search import Elite, distance, select
from pddgen.training.drug_blind import WideContext
from pddgen.training.predict import visible_inputs
from pddgen.training.response_function import locked, reload_arm
from pddgen.training.response_generation import classify, generation_code


VIEWS = ROOT/'data/processed/sciplex_views_v2'
CASE = ROOT/'data/processed/hcc_external_v1'
DRUG = ROOT/'runs/drug_blind_v1'
TASKS = ('perturbation_prediction', 'phenotype_retrieval', 'conditional_generation', 'population_search')
CONTROL = ('no_action', 'ridge')


def pinned():
    cfg = load(CONFIG)
    validate(cfg)
    d = cfg['original_protocol']
    check(digest(d) == digest(dict(attempts=128, initial=32, width=32, rounds=3,
        arms=dict(prior=[0,False,1], four=[4,True,1], wide=[16,True,1], local=[16,False,1]))),
        'unregistered original-budget design')
    ix = ROOT/'reports/run_index.json'
    check(file_hash(ix) == cfg['v1_index'], 'v1 index changed')
    hashes = load(ix)['sha256']
    for name, sha in hashes.items():
        if name.startswith('src/') or name in {'data/processed/sciplex_views_v2/manifest.json',
                'data/processed/hcc_external_v1/manifest.json', 'runs/sciplex_v2/full/run.json',
                'runs/drug_blind_v1/fold0/full/fit.json', 'runs/drug_blind_v1/plan.json'}:
            check(file_hash(ROOT/name) == sha, 'historical source or metadata changed: '+name)
    code = digest([file_hash(__file__), file_hash(Path(__file__).with_name('search_r3.py')),
                   generation_code(), cfg['v1_index'], provenance(cfg)['source'], file_hash(CONFIG)])
    return d, hashes, code


def load_panel(device):
    """Load the preselected weights without opening training, validation or withheld rows."""
    cfg = provenance(load(CONFIG))['cfg']
    base, fit = locked(R1, cfg['base'])
    folder = R1/'generation'
    check(file_hash(folder/'locked.json') == cfg['generation'], 'changed generator lock')
    gen = load(folder/'locked.json')
    plan = load(folder/'plan.json')
    g = plan['cfg']
    meta = load(ROOT/'runs/sciplex_v2/full/run.json')
    check(file_hash(folder/'plan.json') == gen['plan'] and plan['base'] == cfg['base'] and
          plan['code'] == generation_code() and g == base['config']['generation'] and
          meta['config'] == base['old_config'] and plan['env']['torch'] == str(torch.__version__) and
          plan['env']['rdkit'] == rdkit_version() and file_hash(folder/'prior.pt') == gen['prior'],
          'unmatched panel, prior or environment')
    for key, field in [('train','training_corpus_sha256'), ('validation','validation_sha256'),
                       ('panel','panel_sha256')]:
        check(base['config']['fold_sha256'][key] == meta[field], 'different fold or panel')
    net = reload_arm(R1, base, fit, g['source'], g['source_seed'], device)
    prior = ResponsePrior(net.head.genes, net.head.contexts, net.molecule.latent_dim, g['prior_width'])
    prior.load_state_dict(torch.load(folder/'prior.pt', weights_only=True, map_location='cpu'))
    model_id = fit['results'][f"{g['source']}_{g['source_seed']}"]['model']
    check(net.head.genes == meta['params']['genes'], 'panel size')
    return net, prior.eval().to(device), meta, g, model_id, gen['prior']


def schedule(p, design):
    check(p['attempts_per_query'] == p['scoring_calls_per_query'] == design['attempts'] == 128 and
          p['unique_top_k'] == 5 and design['initial']+design['width']*design['rounds'] == 128,
          'incompatible fixed protocol')
    return [design['initial']] + [design['width']]*design['rounds']


@torch.no_grad()
def generate(net, params, protocol, design, options, seed, tag, mask=None):
    """Use the R3 allocator with the legacy ledger: full predictions, ranks and all failures."""
    ctx, target, mu, sd = params
    count = len(ctx)
    check(count == len(target) == len(mu) == len(sd) and count > 0 and not net.training,
          'mismatched public queries or unfrozen model')
    check((mask is not None) == (protocol['task'] == 'disease_generation'), 'mask mismatch')
    if mask is not None:
        check(len(set(mask)) == len(mask) == target.shape[1] and
              all(type(i) is int and 0 <= i < net.center.numel() for i in mask), 'invalid disease panel')
    widths = schedule(protocol, design)
    states = [State(i, seed, 0) for i in range(count)]
    initial = [[] for _ in states]
    def step(rows, logs, width):
        offset = rows[0].attempts
        raw = decode(net, params, rows, width, ['R3-128',tag,seed,offset], options, 1024)
        pending = []
        fresh = [[] for _ in rows]
        for k, text in enumerate(raw):
            i, pos = divmod(k, width)
            s = rows[i]
            item = dict(attempt_id=offset+pos+1, status='decode_failed', score_calls=0)
            logs[i].append(item)
            if text is None:
                continue
            item['raw_output'] = text
            _, parent, scaffold = classify(text)
            if parent is None:
                item['status'] = 'invalid'
            elif parent in s.visited:
                item['status'] = 'duplicate'
            else:
                s.visited.add(parent)
                if len(parent) > net.molecule.max_length:
                    item.update(status='filtered', failure_code='length')
                else:
                    pending.append((i, pos, parent, scaffold, item))
        for start in range(0, len(pending), 256):
            batch = pending[start:start+256]
            ids = [x[0] for x in batch]
            actions = net.encode_parents([x[2] for x in batch])
            pred = net.response(ctx[ids], actions)
            losses, hits = distance(pred if mask is None else pred[:,mask], target[ids], protocol)
            check(torch.isfinite(losses).all(), 'nonfinite candidate score')
            for j, ((i,pos,_,scaffold,item), loss, hit) in enumerate(zip(batch, losses.tolist(), hits.tolist(), strict=True)):
                item.update(status='ok', score_calls=1)
                if protocol['task'] == 'population_search':
                    item['prediction'] = pred[j].tolist()
                fresh[i].append(Elite(actions[j].clone(), loss, scaffold, offset+pos, hit))
        for state, events in zip(rows, fresh, strict=True):
            state.archive.extend(events)
            # Registered hit threshold is a monotone cutoff on RMSE, no extra tolerance constraints.
            state.reselect(events)
            state.attempts += width
    if protocol['task'] == 'population_search':
        check(all(v is None for v in protocol['tolerances']) and len(set(protocol['weights'])) == 1 and
              len(set(protocol['scales'])) == 1, 'nonmonotone success rule not supported')
    step(states, initial, widths[0])
    first = digest([[x.get('raw_output') for x in ledger] for ledger in initial])
    result = {}
    for name, spec in design['arms'].items():
        forked = [Fork(s, *spec) for s in states]
        logs = [[x.copy() for x in ledger] for ledger in initial]
        for width in widths[1:]:
            step(forked, logs, width)
        for s, ledger in zip(forked, logs, strict=True):
            check(len(ledger) == s.attempts == protocol['attempts_per_query'] and
                  len(s.archive) == sum(a['score_calls'] for a in ledger) <= protocol['scoring_calls_per_query'],
                  'invalid attempt or charge count')
            for rank, elite in enumerate(select(s.archive, protocol['unique_top_k']), 1):
                ledger[elite.index]['rank'] = rank
        result[name] = logs
    return result, first


def params_for(net, prior, queries, device):
    x = torch.tensor([q['baseline'] for q in queries], device=device, dtype=torch.float32)
    dt = x.new_tensor([[q['dose_nm'], q['time_h']] for q in queries])
    ctx = net.context(x, dt)
    if 'target' not in queries[0]:
        return x, ctx
    t = x.new_tensor([q['target'] for q in queries])
    if 'library' in queries[0]:
        return ctx, t
    mu, lv = prior(ctx[:,None], t[:,None]/net.scale, torch.ones_like(t[:,None],dtype=torch.bool),
                   torch.ones_like(t[:,:1]))
    return ctx, t, mu, (0.5*lv).exp()


def predict_sci(out, design, code, device):
    net, prior, meta, opts, model_id, prior_id = load_panel(device)
    manifest = load(VIEWS/'manifest.json')
    check(manifest['code_sha256'] == source_hash('data/sciplex.py','data/views.py') and
          manifest['config_sha256'] == digest(meta['config']), 'different public view')
    receipt = {}
    for task in TASKS:
        public = load(VIEWS/task/'public.json')
        check(manifest['tasks'][task]['public_sha256'] == digest(public), 'changed query bundle')
        idx, fields = visible_inputs(public, meta)
        p, rows = public['protocol'], list(idx.values())
        check(p['task'] == task and p['seeds'] == [29] and len(rows) == manifest['tasks'][task]['queries'],
              'different protocol or queries')
        seed = p['seeds'][0]
        params = params_for(net, prior, rows, device)
        header = dict(task=task, model_sha256=model_id, code_sha256=code, visible_fields=fields,
                      pretraining='none external', **public['bindings'])
        def output(arm):
            return dict(**header, run_id=task+'-r3-'+arm, method='PDDGen/R3-'+arm,
                        rows=[dict(seed=seed,query_id=q,status='ok') for q in idx])
        if task == 'perturbation_prediction':
            bundle = output('M5')
            x, ctx = params
            pred = x+net.response(ctx, net.encode_parents([q['smiles'] for q in rows]))
            for row, response in zip(bundle['rows'], pred.tolist(), strict=True):
                row['response'] = response
            arms = {'M5':bundle}
        elif task == 'phenotype_retrieval':
            check(p['score_direction'] == 'higher', 'ranking orientation')
            bundle = output('M5')
            ctx, target = params
            for i, (q, row) in enumerate(zip(rows, bundle['rows'], strict=True)):
                names = q['library']
                y = net.response(ctx[i:i+1], net.encode_parents(names))
                row['scores'] = dict(zip(names, (-distance(y, target[i], p)[0]).tolist(), strict=True))
            arms = {'M5':bundle}
        else:
            ledgers, start = generate(net, params, p, design, opts, seed, task)
            if task == 'conditional_generation':
                other = [idx[q['mismatch_id']] for q in rows]
                # Matched noise, not identical latent draws: the prior itself is conditional.
                swapped, _ = generate(net, params_for(net, prior, other, device), p, design, opts, seed, task)
            arms = {}
            for arm, logs in ledgers.items():
                bundle = output(arm)
                bundle['model_sha256'] = digest([model_id, prior_id])
                if task == 'population_search':
                    bundle.update(start_pool_sha256=start, predictor_sha256=model_id)
                for i, row in enumerate(bundle['rows']):
                    row['attempts'] = logs[i]
                    if task == 'conditional_generation':
                        row.update(mismatch_id=rows[i]['mismatch_id'], permuted_attempts=swapped[arm][i])
                arms[arm] = bundle
        for arm, bundle in arms.items():
            target = out/task/(arm+'.json')
            save(target, bundle)
            receipt[target.relative_to(out).as_posix()] = file_hash(target)
        print('locked rows', task, len(rows), list(arms), flush=True)
    return receipt


def predict_hcc(out, design, code, device):
    pub = load(CASE/'public.json')
    manifest = load(CASE/'manifest.json')
    cfg = pub['config']
    plan = load(DRUG/'plan.json')
    root = DRUG/'fold0/full'
    meta = load(root/'fit.json')
    check(digest(pub) == manifest['public'] and manifest['code'] == source_hash('benchmarks/hcc.py') and
          pub['dataset_sha256'] == plan['dataset_sha256'] and pub['chemistry'] == rdkit_version() and
          cfg['checkpoint_fold'] == 0 and not meta['no_action'] and file_hash(root/'best.pt') == meta['model_sha256'],
          'unmatched HCC inputs')
    model = WideContext(plan['config'])
    model.load_state_dict(torch.load(root/'best.pt', map_location='cpu', weights_only=True))
    model.eval().to(device)
    base = torch.tensor([pub['baseline']], device=device, dtype=torch.float32)
    ctx = model.context(base, base.new_tensor([[10000,24]]))[1]
    mask = pub['indices']
    target = base.new_tensor([pub['target']])
    # A separate 978-gene model. Do not insert a 977-gene sci-Plex prior here.
    mu = base.new_zeros((1,model.molecule.latent_dim))
    params = ctx, target, mu, torch.ones_like(mu)
    p = dict(task='disease_generation', unique_top_k=cfg['top_k'], attempts_per_query=cfg['attempts'],
             scoring_calls_per_query=cfg['score_calls'])
    y = model.response(ctx, model.encode_parents(pub['library']))[:,mask]
    scores = dict(zip(pub['library'],(-distance(y, target, p)[0]).tolist(), strict=True))
    random_scores, attempts, starts = [], {}, {}
    for seed in cfg['seeds']:
        rng = random.Random(seed)
        random_scores.append({name:rng.random() for name in pub['library']})
        logs, first = generate(model, params, p, design, cfg['search'], seed, 'hcc', mask)
        attempts[str(seed)] = {name:v[0] for name,v in logs.items()}
        starts[str(seed)] = first
    save(out/'hcc.json', dict(public=manifest['public'], model_sha256=meta['model_sha256'], code=code,
         protocol=p, attempts=attempts, random=random_scores, scores=scores, starts=starts))
    print('locked HCC', len(scores), len(attempts), flush=True)
    return {'hcc.json':file_hash(out/'hcc.json')}


@torch.no_grad()
def predict(out, device):
    design, _, code = pinned()
    env = runtime(device, 29)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'plan.json', dict(cfg=load(CONFIG), code=code, env=env, tasks=TASKS,
         note='Development; new forward and retrieval M5 predictions, original query counts. HCC fold0 frozen.'))
    with rdBase.BlockLogs():
        receipt = predict_sci(out, design, code, device)
        receipt.update(predict_hcc(out, design, code, device))
    check(code == pinned()[2], 'source drift')
    save(out/'locked.json', dict(plan=file_hash(out/'plan.json'), files=receipt))
    print('prediction lock', file_hash(out/'locked.json'))


def score(out, expected):
    design, hashes, code = pinned()
    check(file_hash(out/'locked.json') == expected, 'untrusted predictions')
    lock = load(out/'locked.json')
    plan = load(out/'plan.json')
    required = {task+'/'+arm+'.json' for task in TASKS for arm in
                (['M5'] if task in TASKS[:2] else design['arms'])} | {'hcc.json'}
    check(lock['plan'] == file_hash(out/'plan.json') and code == plan['code'] and plan['cfg'] == load(CONFIG)
          and lock['files'].keys() == required and all(file_hash(out/k) == v for k,v in lock['files'].items()),
          'incomplete or changed prediction set')
    dest = out/'scores'
    dest.mkdir(exist_ok=False)
    manifest = load(VIEWS/'manifest.json')
    results = {}
    for i,task in enumerate(TASKS):
        src = VIEWS/task
        rec = manifest['tasks'][task]
        p = load(src/'protocol.json')
        truth = load(src/'private/truth.json')
        a = load(src/'private/assessments.json') if rec['assessments_sha256'] else None
        check(p['status'] == 'development' and digest(p) == rec['protocol_sha256'] and
              digest(truth) == rec['truth_sha256'] and (a is None or digest(a) == rec['assessments_sha256']),
              'truth or protocol drift')
        if i < 2:
            path = f'runs/sciplex_v2/predictions/{task}/{CONTROL[i]}.json'
            check(file_hash(ROOT/path) == hashes[path], 'old control changed')
            baseline = load(ROOT/path)
            names = ['M5']
        else:
            baseline = load(out/task/'prior.json')
            names = [k for k in design['arms'] if k != 'prior']
        for name in names:
            with rdBase.BlockLogs():
                report, units = evaluate(p, truth, load(out/task/(name+'.json')), a, baseline)
            export(dest/task/name, report, units)
            metrics = report['results']['model']['strata'][0]['metrics']
            results[task+'/'+name] = {k:m['estimate'] for k,m in metrics.items()}
            print('score',task,name,results[task+'/'+name].get(report['primary_metric']),
                  results[task+'/'+name].get('validity'),flush=True)
    pred = load(out/'hcc.json')
    for name in design['arms']:
        if name == 'prior':
            continue
        paired = dict(pred, attempts={seed:[m[name],m['prior']] for seed,m in pred['attempts'].items()})
        pair = dest/(name+'_predictions.json')
        save(pair, paired)
        path = dest/(name+'_hcc.json')
        hcc.score(CASE, pair, path)
        results['hcc/'+name] = load(path)
    save(dest/'summary.json', dict(lock=expected, results=results, code=code))
    print('scored', file_hash(dest/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['predict','score'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--expected')
    args = parser.parse_args()
    if args.stage == 'predict':
        predict(args.out, args.device)
    else:
        score(args.out, args.expected)
