"""Paired L1000 track. Separate, fold-local VAE warmup and fixed action encoder.

The trainer receives only train/validation treatments. Test predictions consume
public controls and molecular structures; scoring is a separate process.
"""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.artifacts import file_hash, save, source_hash
from ..data.drug_blind import members, read_prepared
from ..evaluation.validation import digest, check
from ..models.conditional import ConditionalJEPA, same_line_loss
from .fit import runtime, training_code


class WideContext(ConditionalJEPA):
    """Same state target and conditional action, with a wider L1000 prediction head."""
    def __init__(self, config, no_action=False):
        super().__init__(**config['model'], no_action=no_action)
        p = config['model']
        w = config['context_width']

        def layer(d):
            return [nn.Linear(d, w), nn.BatchNorm1d(w), nn.ReLU(), nn.Dropout(.1)]

        self.state = nn.Sequential(*layer(p['genes']))
        self.predictor = nn.Sequential(*layer(w+p['latent_dim']+p['hidden_dim']+2),
                                       *layer(w), nn.Linear(w,p['genes']))


def _batches(lengths, batch_size, rng, shuffle):
    # Coarse length buckets keep the 450+ character outliers without padding all rows to 512.
    batches = []
    bins = lengths // 32
    for b in np.unique(bins):
        ix = np.flatnonzero(bins == b)
        if shuffle:
            rng.shuffle(ix)
        for i in range(0,len(ix),batch_size):
            batches.append(ix[i:i+batch_size])
    if shuffle:
        rng.shuffle(batches)
    return batches


def warmup(smiles, cfg, device, out):
    model = WideContext(cfg).molecule.to(device)
    optim = torch.optim.AdamW(model.parameters(),lr=cfg['vae_lr'])
    rng = np.random.default_rng(cfg['training_seed'])
    names = np.unique(smiles)
    lengths = np.char.str_len(names)
    with (out/'vae.jsonl').open('x',encoding='utf-8') as stream:
        for epoch in range(cfg['vae_epochs']):
            total = 0.
            for ids in _batches(lengths, 192, rng, True):
                tokens = model.tokenize(names[ids].tolist())
                rec,kl = model.loss(tokens,*model.encode(tokens))
                optim.zero_grad(set_to_none=True)
                (rec+cfg['beta']*kl).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optim.step()
                total += rec.detach()*len(ids)
            print(json.dumps(dict(epoch=epoch+1, reconstruction=total.item()/len(names)),allow_nan=False),
                  file=stream, flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(model, smiles, device):
    names, inverse = np.unique(smiles, return_inverse=True)
    values = torch.empty(len(names),model.latent_dim,device=device)
    for ids in _batches(np.char.str_len(names), 256, None, False):
        values[torch.as_tensor(ids,device=device)] = model.encode(model.tokenize(names[ids].tolist()))[0]
    return values[torch.as_tensor(inverse,device=device)]


def _pack(x, y, z, line, device):
    control = torch.as_tensor(x,device=device)
    dt = control.new_tensor([10000.,24.]).expand(len(control),-1)
    return control,torch.as_tensor(y,device=device),z,torch.as_tensor(line,device=device),dt


def _pearson(pred, target):
    return F.cosine_similarity(pred-pred.mean(1,keepdim=True),target-target.mean(1,keepdim=True),dim=1)


@torch.no_grad()
def response(model, controls, z, dt, batch=1024):
    model.eval()
    return torch.cat([model.response(model.context(x, time_cov)[1], a)
                      for x,a,time_cov in zip(controls.split(batch), z.split(batch), dt.split(batch))])


def train_head(train, valid, vae, cfg, out, device, no_action):
    runtime(device, cfg['training_seed'])
    model = WideContext(cfg,no_action).to(device)
    model.molecule = vae
    model.fit_coordinates(train[0],train[1],train[-1])
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'])
    best, best_epoch = -float('inf'), 0
    batch = cfg['batch']
    out.mkdir(exist_ok=False)
    with (out/'epochs.jsonl').open('x',encoding='utf-8') as stream:
        for epoch in range(1,cfg['max_epochs']+1):
            model.train()
            model.molecule.eval()
            total = 0.
            ix = torch.randperm(len(train[0]),device=device)
            for indices in torch.tensor_split(ix, (len(ix)+batch-1)//batch):
                x,y,z,labels,dt = (a[indices] for a in train)
                b,ctx = model.context(x,dt)
                pred = model.response(ctx,z) / model.delta_scale
                target = ((y-x)/model.delta_scale).detach()
                loss = .5*(F.mse_loss(pred,target) + 1-_pearson(pred,target).mean())
                loss = loss + cfg['line_weight']*same_line_loss(b,labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += loss.detach()*len(indices)
            yhat = response(model, valid[0],valid[2],valid[-1])
            score = _pearson(yhat,valid[1]-valid[0]).mean().item()
            if score > best:
                best, best_epoch = score,epoch
                state = {k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
            row = dict(epoch=epoch,loss=total.item()/len(ix),valid_delta_pcc=score,best_epoch=best_epoch)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            if epoch==1 or epoch%10==0:
                print(out,epoch,'val',score,flush=True)
            if epoch-best_epoch >= cfg['patience']:
                break
    check(best_epoch>0, 'validation failed')
    with (out/'best.pt').open('xb') as f:
        torch.save(state, f)
    model.load_state_dict(state)
    save(out/'fit.json',dict(no_action=no_action,best_epoch=best_epoch, epochs=epoch, validation=best,
                             model_sha256=file_hash(out/'best.pt'),history_sha256=file_hash(out/'epochs.jsonl')))
    return model.eval()


def fit_all(root, config, out, device):
    arrays,receipt = read_prepared(root)
    check(config == receipt['config'] and receipt['adapter_sha256']==source_hash('data/drug_blind.py'),
          'data or protocol changed')
    environment = runtime(device,config['training_seed'])
    out.mkdir(exist_ok=False,parents=True)
    plan = dict(environment=environment, config=config, dataset_sha256=digest(receipt),
                training_sha256=training_code(), driver_sha256=source_hash('training/drug_blind.py'))
    save(out/'plan.json',plan)
    locks = {}
    for f in config['folds']:
        then = time.monotonic()
        runtime(device, config['training_seed'])
        fold = out / f'fold{f}'
        fold.mkdir()
        tr,va,te = members(arrays['group'],f)
        print('fold', f, len(tr), len(va), len(te), flush=True)
        vae = warmup(arrays['smiles'][tr], config, device, fold)
        def labeled(ix):
            return _pack(arrays['control'][ix], arrays['treated'][ix], encode(vae,arrays['smiles'][ix],device),
                         arrays['lines'][ix],device)
        train,valid = labeled(tr),labeled(va)
        fold_result = {}
        for arm in config['arms']:
            model = train_head(train,valid,vae,config,fold/arm,device,arm=='no_action')
            # Test action coordinates are not materialized before validation-based selection.
            x = torch.as_tensor(arrays['control'][te],device=device)
            actions = encode(vae,arrays['smiles'][te],device)
            prediction = response(model,x,actions,x.new_tensor([10000.,24.]).expand(len(te),-1))
            check(torch.isfinite(prediction).all(), 'invalid predictions')
            target = fold/arm/'predictions.npz'
            with target.open('xb') as file:
                np.savez(file, row=te, ids=arrays['ids'][te], delta=prediction.cpu().numpy())
            fold_result[arm] = dict(predictions=file_hash(target),fit=file_hash(fold/arm/'fit.json'))
            del model, prediction, x, actions
        del train, valid, vae
        save(fold/'lock.json',dict(artifacts=fold_result,vae_history=file_hash(fold/'vae.jsonl'),
                                   split_ids=config['fold_ids_sha256'][f],elapsed_s=time.monotonic()-then))
        locks[f'fold{f}'] = file_hash(fold/'lock.json')
        print('locked',f,time.monotonic()-then,flush=True)
    save(out/'locked.json',dict(plan_sha256=digest(plan),folds=locks))
