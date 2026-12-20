"""Paired M5 fits on the existing development split. No generation or test views."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from ..data.artifacts import file_hash, save, source_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, digest, fields, integer, number, sha
from ..models.molecule import MoleculeVAE
from ..models.response_function import PanelModel, ResponseHead
from .fit import runtime
from .relative_ranking import TrainingPairs
from .response_function import (ROOT, Design, code_id, function_objective, head_config,
                                inputs, locked, publish_prediction, reload_arm, save_state)


CONFIG = ROOT / 'configs/experiments/ranking_r4.json'
R1 = ROOT / 'runs/response_sciplex_r1'
ARMS = ('control', 'rank')


def settings():
    cfg = load(CONFIG)
    fields(cfg, 'track training_seed warmup_run_sha256 weight temperature min_cosine_gap')
    check(cfg['track'] == 'sciplex3-m5-relative-ranking-development-v1', 'unexpected experiment')
    check(integer(cfg['training_seed']) == 29, 'use the registered R3 training seed')
    sha(cfg['warmup_run_sha256'])
    check(number(cfg['weight']) >= 0 and number(cfg['temperature']) > 0 and
          0 <= number(cfg['min_cosine_gap']) < 2, 'invalid ranking settings')
    return cfg


def training_id():
    return digest([code_id(), source_hash('training/relative_ranking.py',
                                         'training/ranking_experiment.py')])


def initial_model(base, old, lock, train, seed, device):
    path = R1 / 'warmup.pt'
    check(file_hash(path) == lock['warmup'], 'wrong training-only VAE warmup')
    vae = MoleculeVAE(**{k: old['fit'][k] for k in ('latent_dim', 'hidden_dim', 'max_length')})
    vae.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    oof, ref = train.background()
    torch.manual_seed(seed)
    head = ResponseHead(**head_config(base, old, 'M5'))
    return PanelModel(vae, head, *ref).to(device), oof


def fit_variant(initial, train, valid, oof, pairs, plan, arm, folder):
    """One training loop, optimizer and selection rule for both arms."""
    cfg, old, rank = plan['config'], plan['old_config'], plan['ranking']
    seed = rank['training_seed']
    weight = rank['weight'] if arm == 'rank' else 0.
    model = deepcopy(initial).requires_grad_(True)
    head, vae = model.head, model.molecule
    opt = torch.optim.AdamW([dict(params=head.parameters(), lr=cfg['lr']),
                             dict(params=vae.parameters(), lr=cfg['vae_lr'])])
    tokens, val_tokens = (vae.tokenize(d.names) for d in (train, valid))
    ctx = model.context(valid.x, valid.dt)
    check(torch.equal(ctx.argmax(1), valid.c) and
          torch.equal(model.context(train.x, train.dt).argmax(1), train.c), 'context mismatch')
    history, updates = [], []
    best = float('inf')
    for step in range(cfg['steps'] + 1):
        if step:
            model.train()
            opt.zero_grad(set_to_none=True)
            z, lv = vae.encode(tokens)
            response = function_objective(model, train, z, oof, cfg)
            rec, kl = vae.loss(tokens, z, lv)
            base_loss = response + cfg['rec_weight'] * (rec + old['fit']['beta'] * kl)
            loss, raw = base_loss, None
            if weight:
                # bind() is a no-grad validation snapshot. Never use that stale
                # offset for the training objective: center the live panel instead.
                panel = model.background + model.scale * head.training_panel(z)
                raw = pairs.loss(panel, model.scale, rank['temperature'])
                loss = base_loss + weight * raw
            check(torch.isfinite(loss), 'nonfinite objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            updates.append(dict(step=step, base=base_loss.item(), total=loss.item(),
                                ranking=None if raw is None else raw.item()))
        with torch.no_grad():
            model.eval()
            head.bind(vae.encode(tokens)[0])
            prediction = model.response(ctx, vae.encode(val_tokens)[0][valid.i])
            mse = (prediction - valid.delta).square().mean()
            check(torch.isfinite(mse), 'nonfinite validation error')
            value = mse.item()
            history.append(value)
            if value < best:
                best, selected = value, step
                state = deepcopy(model.state_dict())
                selected_prediction = prediction.detach().clone()
    model.load_state_dict(state, strict=True)
    folder.mkdir(exist_ok=False)
    name = f'M5_{seed}'
    entry = dict(arm='M5', seed=seed, variant=arm, weight=weight, history=history,
                 updates=updates, step=selected, val_mse=best,
                 model=save_state(folder / (name + '.pt'), model),
                 prediction=publish_prediction(folder, name, selected_prediction))
    restored = reload_arm(folder, plan, {'results': {name: entry}}, 'M5', seed, train.delta.device)
    restored_state = restored.state_dict()
    check(all(torch.equal(t, restored_state[k]) for k, t in state.items()),
          'selected checkpoint changed on disk')
    replay = restored.response(ctx, restored.encode_parents(valid.names)[valid.i])
    check(torch.equal(replay, selected_prediction), 'validation prediction replay mismatch')
    return entry


def fit(out: Path, device: str):
    rank = settings()
    base, old, train_rows, valid_rows, _ = inputs()
    previous, lock = locked(R1, rank['warmup_run_sha256'])
    check(previous['old_config'] == old and base['steps'] == 120, 'wrong M5 configuration')
    env = runtime(device, rank['training_seed'])
    check(env['rdkit'] == old['rdkit'], 'chemistry version mismatch')
    train, valid = (Design(rows, device) for rows in (train_rows, valid_rows))
    check(train.strata == valid.strata and train.keys == valid.keys == previous['contexts'] and
          (len(train.pairs), len(valid.pairs)) == (771, 179), 'unexpected development partition')
    pairs = TrainingPairs(train, rank['min_cosine_gap']) if rank['weight'] else None
    initial, oof = initial_model(base, old, lock, train, rank['training_seed'], device)
    # Both fits start with identical weights and identical VAE noise/dropout streams.
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if device == 'cuda' else None
    plan = dict(config=base, old_config=old, ranking=rank, code=training_id(), env=env,
                warmup=lock['warmup'], pairs=pairs.summary if pairs else None,
                selection='earliest minimum validation row delta MSE, step 0 included')
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'plan.json', plan)
    results = {}
    for arm in ARMS:
        torch.set_rng_state(cpu_rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng, device)
        entry = fit_variant(initial, train, valid, oof, pairs, plan, arm, out / arm)
        results[arm] = entry
        print(arm, 'selected step', entry['step'], 'validation MSE', entry['val_mse'], flush=True)
    a, b = (results[k] for k in ARMS)
    check(a['history'][0] == b['history'][0], 'unequal starting predictions')
    if not rank['weight']:
        check(a['history'] == b['history'] and a['updates'] == b['updates'], 'zero-weight control drift')
    check(training_id() == plan['code'] and settings() == rank and digest(load(out / 'plan.json')) == digest(plan),
          'experiment changed during training')
    save(out / 'locked.json', dict(plan=file_hash(out / 'plan.json'), results=results))
    print('fit lock', file_hash(out / 'locked.json'), flush=True)


def fitted(out: Path, expected: str):
    check(file_hash(out / 'locked.json') == sha(expected), 'unexpected R4 fit lock')
    lock, plan = load(out / 'locked.json'), load(out / 'plan.json')
    check(lock['plan'] == file_hash(out / 'plan.json') and plan['code'] == training_id() and
          plan['ranking'] == settings() and set(lock['results']) == set(ARMS), 'stale or incomplete fit')
    seed = plan['ranking']['training_seed']
    for arm in ARMS:
        e = lock['results'][arm]
        check(e['variant'] == arm and e['arm'] == 'M5' and e['seed'] == seed and
              e['weight'] == (plan['ranking']['weight'] if arm == 'rank' else 0.) and
              len(e['history']) == plan['config']['steps'] + 1 == len(e['updates']) + 1 and
              e['step'] == e['history'].index(min(e['history'])) and e['val_mse'] == min(e['history']) and
              file_hash(out / arm / f'M5_{seed}.pt') == e['model'] and
              file_hash(out / arm / f'M5_{seed}.npz') == e['prediction'], 'invalid arm: ' + arm)
    return plan, lock['results']
