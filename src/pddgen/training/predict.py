"""Prediction boundary: a checkpoint and a strictly allowlisted public view only."""
import json
import random
from time import monotonic

from rdkit import rdBase
import torch

from ..data.artifacts import save, source_hash
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.cli import load
from ..evaluation.validation import (BINDINGS, GENERATION, RANKING, check, digest, fields,
                                     identifiers, number, sequence, sha, text, validate_protocol, vector)
from ..models.search import distance, search
from .fit import restore


def visible_inputs(public, meta):
    fields(public, 'protocol bindings queries fit_sha256 config_sha256 model_panel_sha256')
    p, tokens = public['protocol'], public['bindings']
    task, genes = p['task'], meta['params']['genes']
    validate_protocol(p, genes)
    fields(tokens, BINDINGS)
    for item in tokens.values():
        sha(item)
    check(tokens['protocol_sha256'] == digest(p), 'unbound protocol')
    check(public['config_sha256'] == digest(meta['config']) and
          public['fit_sha256'] == meta['training_corpus_sha256'] and
          public['model_panel_sha256'] == meta['panel_sha256'], 'wrong model data or experiment')
    if not task.startswith('disease_'):
        check(tokens['panel_sha256'] == meta['panel_sha256'], 'wrong response panel')
    check(meta['environment']['rdkit'] == rdkit_version(), 'chemistry version drift')
    if task in GENERATION:
        check(p['chemistry'] == 'rdkit' and p['chemistry_version'] == rdkit_version(), 'wrong chemistry policy')
    if task == 'perturbation_prediction':
        check(p['representation'] == 'paired_expression', 'model requires paired expression')
    inputs = 'baseline dose_nm time_h'
    inputs += ' smiles' if task == 'perturbation_prediction' else ' target'
    if task in RANKING:
        inputs += ' library'
    if task.startswith('disease_'):
        inputs += ' prompt_indices'
    index = {}
    for q in sequence(public['queries']):
        fields(q, 'query_id ' + inputs, 'mismatch_id' if task == 'conditional_generation' else '')
        check(text(q['query_id']) not in index, 'duplicate query')
        index[q['query_id']] = q
        vector(q['baseline'], genes)
        check(number(q['dose_nm']) > 0 and number(q['time_h']) > 0, 'invalid dose or time')
        if 'target' in q:
            size = genes
            if 'prompt_indices' in q:
                ix = sequence(q['prompt_indices'])
                check(all(type(i) is int and 0 <= i < genes for i in ix) and len(ix) == len(set(ix)),
                      'invalid visible prompt indices')
                size = len(ix)
            vector(q['target'], size)
        library = identifiers(q['library']) if 'library' in q else ([q['smiles']] if 'smiles' in q else [])
        for mol in library:
            check((describe_smiles(mol) or {}).get('parent_id') == mol, 'input is not a canonical parent')
    for q in index.values():
        if 'mismatch_id' in q:
            other = index.get(q['mismatch_id'])
            check(other and q is not other and all(q[k] == other[k] for k in ('baseline', 'dose_nm', 'time_h')),
                  'mismatch must use the same public context')
    return index, inputs.split()


@torch.no_grad()
def predict(public, model, meta, method, device):
    index, inputs = visible_inputs(public, meta)
    p = public['protocol']
    task = p['task']
    check(method in ('full', 'no_action', 'random', 'prior'), 'unknown method')
    check((method == 'no_action') == model.no_action, 'incorrect checkpoint for arm')
    check(method != 'random' or task in RANKING, 'random ranking only')
    check(method != 'prior' or task in GENERATION, 'prior control only for generation')
    options = meta['config']['inference']['search']
    code = source_hash('training/predict.py', 'models/search.py', 'models/conditional.py', 'models/molecule.py')
    run = dict(task=task, run_id=f'{task}-{method}', method='PDDGen/' + method,
               model_sha256=meta['model_sha256'] if method != 'random' else digest(['random', code]),
               code_sha256=code, visible_fields=inputs, pretraining='none external',
               environment=json.dumps(dict(meta['environment'], prediction_device=device), sort_keys=True),
               rows=[], **public['bindings'])
    initial = []
    for seed in p['seeds']:
        for qid, q in index.items():
            start = monotonic()
            local_seed = int(digest([seed, qid])[:15], 16)
            row = dict(seed=seed, query_id=qid, status='ok')
            x = torch.tensor([q['baseline']], device=device, dtype=torch.float32)
            dt = torch.tensor([[q['dose_nm'], q['time_h']]], device=device, dtype=torch.float32)
            ctx = model.context(x, dt)[1]
            mask = q.get('prompt_indices')
            if task == 'perturbation_prediction':
                row['response'] = (x + model.response(ctx, model.encode_parents([q['smiles']])))[0].tolist()
            elif task in RANKING:
                if method == 'random':
                    rng = random.Random(local_seed)
                    row['scores'] = {m: rng.random() for m in q['library']}
                else:
                    scores = {}
                    target = x.new_tensor(q['target'])
                    for off in range(0, len(q['library']), 256):
                        names = q['library'][off:off+256]
                        pred = model.response(ctx, model.encode_parents(names))
                        d, _ = distance(pred if mask is None else pred[:, mask], target, p)
                        scores.update(zip(names, (-d if p['score_direction'] == 'higher' else d).tolist()))
                    row['scores'] = scores
            else:
                def propose(target):
                    return search(model, ctx, x.new_tensor(target), p, options, local_seed,
                                  independent=(method == 'prior'), mask=mask)
                row['attempts'], first = propose(q['target'])
                initial.append([qid, seed, first])
                if 'mismatch_id' in q:
                    row['mismatch_id'] = q['mismatch_id']
                    row['permuted_attempts'], other = propose(index[q['mismatch_id']]['target'])
                    check(other == first, 'unmatched starting proposals')
            row['elapsed_ms'] = (monotonic()-start)*1000
            run['rows'].append(row)
    if task == 'population_search':
        run.update(start_pool_sha256=digest(initial), predictor_sha256=meta['model_sha256'])
    return run


def submit(view, checkpoint, method, device, out):
    public = load(view)
    model, meta = restore(checkpoint, device)
    with rdBase.BlockLogs():
        result = predict(public, model, meta, method, device)
    save(out, result)
    print(method, result['task'], len(result['rows']), digest(result), flush=True)
