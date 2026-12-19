"""Only read the checked train/validation package, never evaluation views."""
import copy
import json
import math
import time
from pathlib import Path

import torch

from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, identifiers
from pddgen.training.fit import audit_folds, runtime
from .core import DoubleVAE, METHOD, PLAN, ROOT, Vocabulary, verify_source, write_state


FOLD_SHA = {
    'train': '57d1f041729aa8f81e9d790e14e525c8dffc985a35beb820f850bb06ca01ac85',
    'validation': 'ab4114371ccf8347065bd5fca22336155af22152fa90756c95b6150141a93862',
    'panel': '73e6abdad479ec571d5740965ee65aa073c20b854dcf6ce24004a2b932b9ab8d',
}


def fit_code():
    return digest([file_hash(Path(__file__).with_name('core.py')), file_hash(__file__),
                   source_hash('training/fit.py', 'data/artifacts.py', 'evaluation/chemistry.py')])


def setup(device):
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1., 2 * 1024 ** 3 / torch.cuda.mem_get_info()[1]))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return runtime(device, PLAN['seed'])


def folds():
    directory = ROOT / 'data/processed/sciplex_v1/fit'
    items = {}
    for name, expected in FOLD_SHA.items():
        items[name] = load(directory / (name + '.json'))
        check(digest(items[name]) == expected, f'altered {name}')
    check(len(identifiers(items.pop('panel'))) == PLAN['genes'], 'unexpected panel size')
    audit_folds(items)
    return items


def tensorize(rows, vocab, device):
    tokens = vocab.batch([x['parent_id'] for x in rows], device)
    def matrix(name):
        a = torch.tensor([x[name] for x in rows], device=device, dtype=torch.float32)
        check(a.shape == (len(rows), PLAN['genes']) and torch.isfinite(a).all(), 'bad expression data')
        return a
    return tokens, matrix('observed'), matrix('baseline')


def fit(out, device):
    check(not out.exists(), 'run already exists; refusing to overwrite')
    cfg = PLAN
    provenance = verify_source()
    env = setup(device)
    data = folds()
    parents = sorted({x['parent_id'] for x in data['train']})
    vocab = Vocabulary.fit(parents)
    pre = vocab.batch(parents, device)
    train, valid = (tensorize(data[k], vocab, device) for k in ('train', 'validation'))
    check(not (pre == 3).any() and pre.shape[1] - 1 <= cfg['max_tokens'], 'training tokens out of range')
    model = DoubleVAE(vocab).to(device)
    model.fit_scaler(*train[1:])
    counts = {k: dict(rows=len(rows), parents=len({r['parent_id'] for r in rows}),
                      scaffolds=len({r['scaffold_id'] for r in rows})) for k, rows in data.items()}
    plan = dict(method=METHOD, training=cfg, upstream=provenance, fit_code_sha256=fit_code(),
                environment=env, input_sha256=FOLD_SHA, counts=counts, alphabet=vocab.alphabet,
                validation_unknowns=int((valid[0] == 3).sum()), parameters=sum(p.numel() for p in model.parameters()))
    out.mkdir(exist_ok=False, parents=True)
    save(out / 'plan.json', plan)
    print('Locked:', digest(plan), counts, provenance, flush=True)
    start, best, best_epoch = time.monotonic(), math.inf, None
    with (out / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for phase, batch in [('warm', (pre,)), ('joint', train)]:
            params = model.smiles.parameters() if phase == 'warm' else model.parameters()
            opt = torch.optim.Adam(params, lr=cfg[phase + '_lr'])
            epochs = cfg[phase + '_epochs']
            ramp = int(epochs * (.8 if phase == 'warm' else .5))
            for epoch in range(1, epochs + 1):
                check(time.monotonic() - start < 885, 'training time limit')
                alpha = max(.5, .99 - .49 * (epoch - 1) / (ramp - 1))
                model.train()
                n = len(batch[0])
                summed = torch.zeros(4, device=device)
                for which in torch.randperm(n, device=device).split(cfg['batch']):
                    seq, *expr = (x[which] for x in batch)
                    seq = seq[:, :int(seq.ne(0).sum(1).max())]
                    opt.zero_grad(set_to_none=True)
                    objective, stats = model.loss(seq, alpha, *expr)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'], error_if_nonfinite=True)
                    opt.step()
                    summed += stats * len(which)
                record = dict(zip(('loss', 'token_nll', 'gene_mse_sum', 'kl'), (summed / n).tolist()),
                              phase=phase, epoch=epoch, rows=n, alpha=alpha)
                if phase == 'joint':
                    score = model.validation(valid[0], valid[1], cfg['batch'])
                    check(math.isfinite(score), 'bad validation objective')
                    record['validation_token_nll'] = score
                    if score < best:
                        best, best_epoch = score, epoch
                        best_state = copy.deepcopy(model.state_dict())
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                if epoch in (1, epochs) or epoch % 20 == 0:
                    print(record, flush=True)
    model.load_state_dict(best_state)
    check(model.validation(valid[0], valid[1], cfg['batch']) == best, 'selected state mismatch')
    write_state(model, out / 'best.npz')
    result = dict(best_epoch=best_epoch, best_validation_token_nll=best, plan_sha256=digest(plan),
                  model_sha256=file_hash(out / 'best.npz'), log_sha256=file_hash(out / 'epochs.jsonl'),
                  elapsed_s=time.monotonic() - start,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20 if device == 'cuda' else 0)
    save(out / 'fit.json', result)
    print('Fit complete:', result, flush=True)
