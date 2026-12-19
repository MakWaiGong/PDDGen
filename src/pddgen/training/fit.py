"""Train with two explicit folds. This module has no access path to test labels."""
import json
import os
import platform
import time
from pathlib import Path

import torch

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.cli import load
from ..evaluation.validation import check, digest, identifiers, sequence
from ..models.conditional import ConditionalJEPA


def runtime(device, seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'rdkit': rdkit_version(),
            'device': str(device), 'gpu': torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None}


def training_code():
    return source_hash('training/fit.py', 'models/molecule.py', 'models/conditional.py', 'evaluation/chemistry.py')


def audit_folds(folds):
    """Check actual structures and disjoint scaffold, parent, intervention and cell pools."""
    seen, normalized = {}, {}
    for side, rows in folds.items():
        for r in sequence(rows):
            parent = r['parent_id']
            if parent not in normalized:
                normalized[parent] = describe_smiles(parent)
            info = normalized[parent]
            check(info and info['parent_id'] == parent and info['scaffold_id'] == r['scaffold_id']
                  and r['scaffold_id'] is not None, 'invalid or mismatched parent/scaffold')
            for k in ('parent_id', 'scaffold_id', 'replicate_group', 'treatment_ids_sha256'):
                check(seen.setdefault((k, r[k]), side) == side, f'{k} leakage between partitions')
            check(seen.setdefault(('controls', digest(r['baseline'])), side) == side, 'shared control vector')


def tensors(rows, model, lines, device):
    x = torch.tensor([r['baseline'] for r in rows], dtype=torch.float32, device=device)
    y = torch.tensor([r['observed'] for r in rows], dtype=torch.float32, device=device)
    dt = torch.tensor([[r['dose_nm'], r['time_h']] for r in rows], dtype=torch.float32, device=device)
    labels = torch.tensor([lines.index(r['cell_id']) for r in rows], device=device)
    tokens = model.molecule.tokenize([r['parent_id'] for r in rows])
    check(x.shape == y.shape and x.shape[1:] == model.center.shape and torch.isfinite(x).all()
          and torch.isfinite(y).all() and torch.isfinite(dt).all() and (dt > 0).all(), 'bad training matrix')
    return tokens, x, y, dt, labels


@torch.no_grad()
def validate(model, data, batch):
    model.eval()
    errors = []
    for start in range(0, len(data[0]), batch):
        tok, x, y, dt, _ = (a[start:start+batch] for a in data)
        _, ctx = model.context(x, dt)
        pred = model.response(ctx, model.molecule.encode(tok)[0])
        errors.append((pred - (y-x)).square().mean(-1))
    return torch.cat(errors).mean().item()


def fit(directory: Path, config, out: Path, device='cpu', no_action=False):
    cfg = config['fit']
    check(cfg['selection'] == 'minimum_validation_delta_mse', 'unknown checkpoint rule')
    check(config['rdkit'] == rdkit_version(), 'RDKit mismatch')
    panel = identifiers(load(directory / 'panel.json'))
    train, valid = (load(directory / (k + '.json')) for k in ('train', 'validation'))
    audit_folds({'train': train, 'validation': valid})
    lines = sorted({r['cell_id'] for r in train})
    check(len(lines) >= 2 and all(len({digest(r['baseline']) for r in train if r['cell_id'] == line}) >= 2
                                  for line in lines), 'need two or more lines with distinct control groups')
    environment = runtime(device, cfg['seed'])
    params = {k: cfg[k] for k in ('latent_dim', 'hidden_dim', 'max_length')}
    params.update(genes=len(panel), no_action=no_action)
    model = ConditionalJEPA(**params).to(device)
    data = tensors(train, model, lines, device)
    val = tensors(valid, model, lines, device)
    model.fit_coordinates(*data[1:4])
    batch, epochs = cfg['batch_size'], cfg['epochs']
    check(epochs >= 1 and batch > 1, 'invalid run length')
    out.mkdir(exist_ok=False, parents=True)
    meta = dict(params=params, config=config, environment=environment, code_sha256=training_code(),
                training_corpus_sha256=digest(train), validation_sha256=digest(valid),
                panel_sha256=digest(panel), train_rows=len(train), validation_rows=len(valid))
    save(out / 'plan.json', meta)
    start = time.monotonic()
    warmup = cfg.get('vae_warmup_steps', 0)
    if warmup:
        tokens = model.molecule.tokenize(sorted({r['parent_id'] for r in train}))
        warm_opt = torch.optim.AdamW(model.molecule.parameters(), lr=cfg['lr'])
        with (out / 'warmup.jsonl').open('x', encoding='utf-8') as log:
            for step in range(1, warmup+1):
                tok = tokens[torch.randperm(len(tokens), device=device)[:batch]]
                rec, kl = model.molecule.loss(tok, *model.molecule.encode(tok))
                warm_opt.zero_grad(set_to_none=True)
                (rec + cfg['beta'] * kl).backward()
                torch.nn.utils.clip_grad_norm_(model.molecule.parameters(), 5., error_if_nonfinite=True)
                warm_opt.step()
                if step == 1 or step % 100 == 0 or step == warmup:
                    print(json.dumps(dict(step=step, rec=rec.item(), kl=kl.item())), file=log, flush=True)
                    print('train-only VAE', step, 'of', warmup, 'rec', rec.item(), flush=True)
        meta['warmup_sha256'] = file_hash(out / 'warmup.jsonl')
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    best = float('inf')
    with (out / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for epoch in range(1, epochs+1):
            model.train()
            sums = {}
            for idx in torch.randperm(len(train), device=device).split(batch):
                losses = model.objective(*(a[idx] for a in data), cfg['beta'], cfg['line_weight'])
                opt.zero_grad(set_to_none=True)
                losses['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                for key, value in losses.items():
                    sums[key] = sums.get(key, 0) + value.detach() * len(idx)
            score = validate(model, val, batch)
            if score < best:
                best, best_epoch = score, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            record = dict(epoch=epoch, val_delta_mse=score, elapsed_s=time.monotonic()-start,
                          **{k: v.item()/len(train) for k, v in sums.items()})
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            if epoch == 1 or epoch % 8 == 0 or epoch == epochs:
                print(epoch, 'of', epochs, 'val_delta_mse', score, 'rec', record['reconstruction'], flush=True)
    with (out / 'best.pt').open('xb') as stream:
        torch.save(state, stream)
    meta.update(best_epoch=best_epoch, val_delta_mse=best, model_sha256=file_hash(out / 'best.pt'),
                elapsed_s=time.monotonic()-start, history_sha256=file_hash(out / 'epochs.jsonl'))
    save(out / 'run.json', meta)
    print('complete:', out, best_epoch, best, meta['model_sha256'])
    return meta


def restore(directory, device):
    meta = load(directory / 'run.json')
    check(meta['code_sha256'] == training_code(), 'model code differs from training')
    check(meta['model_sha256'] == file_hash(directory / 'best.pt'), 'corrupt checkpoint')
    runtime(device, meta['config']['fit']['seed'])
    model = ConditionalJEPA(**meta['params'])
    model.load_state_dict(torch.load(directory / 'best.pt', map_location='cpu', weights_only=True))
    return model.eval().to(device), meta
