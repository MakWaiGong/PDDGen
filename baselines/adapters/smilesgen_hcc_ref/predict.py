"""Exactly five fixed batches; training and test matrices are inaccessible here."""
import torch
from rdkit import rdBase

from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from smilesgen_ref.core import DoubleVAE, Vocabulary, read_state, verify_source
from smilesgen_ref.predict import attempts
from .data import METHOD, OUT, PUBLIC_SHA, ROOT, SEEDS, public_prompt
from .train import CFG, code, cuda


def condition_gradient(model, base, target, seed, first_logits, n):
    """Differentiate one logit margin at the actual public condition, no other query or draw."""
    device = model.center.device
    gen = torch.Generator(device=device).manual_seed(seed)
    signal = torch.tensor(target, device=device, dtype=torch.float32, requires_grad=True)
    x = torch.as_tensor(base, device=device, dtype=torch.float32) + signal
    mu, lv = model.gene.encoder(model.normalize(x[None]))
    encoded = mu + torch.randn(mu.shape, generator=gen, device=device) * (lv/2).exp()
    noise = torch.randn((n, model.latent), generator=gen, device=device)
    pair = torch.cat([noise, encoded.expand(n, -1)], -1)
    dec = model.smiles.decoder
    hidden = dec.i2h(pair)[None].repeat(dec.num_layers,1,1)
    token = torch.ones(n, device=device, dtype=torch.long)
    # cuDNN needs a reserve buffer for backward. Enable it only on the decoder's
    # dropout-free GRU, then require bit-for-bit equality to the evaluation step.
    check(dec.gru.dropout == 0 and not dec.gru.training, 'unexpected decoder GRU state')
    try:
        dec.gru.train()
        logits, _ = dec.step(pair, token, hidden)
        diff = float((first_logits - logits[:,4:].detach().cpu()).abs().max())
        check(diff == 0., 'first-step diagnostic does not replay model output')
        grad, = torch.autograd.grad(logits[0,4] - logits[0,5], signal)
    finally:
        dec.gru.eval()
    check(torch.isfinite(grad).all(), 'non-finite local sensitivity')
    return dict(first_step_max_abs_error=diff, margin_gradient_l2=float(grad.norm()),
                nonzero_prompt_derivatives=int(grad.ne(0).sum()))


def predict(verify=False):
    env = cuda()
    fold, plan, fit = (load(OUT / f'{k}.json') for k in ('fold','plan','fit'))
    check(plan['upstream'] == verify_source() and plan['code_sha256'] == code() and plan['config'] == CFG
          and plan['environment'] == env and digest(plan) == fit['plan_sha256']
          and digest(fold) == plan['fold_sha256'], 'configuration drift')
    indices, base, target = public_prompt()
    check(indices == fold['panel'] and PUBLIC_SHA == fold['public_sha256'], 'different prompt')
    model = DoubleVAE(Vocabulary(plan['alphabet']), CFG)
    model = read_state(model, OUT / 'best.npz', fit['model_sha256']).cuda().requires_grad_(False)
    prediction = dict(method=METHOD, public=PUBLIC_SHA, model_sha256=fit['model_sha256'],
                      code_sha256=digest([file_hash(__file__), code(), source_hash('evaluation/chemistry.py'),
                                          file_hash(ROOT / 'baselines/adapters/smilesgen_ref/predict.py')]),
                      visible_fields=['baseline_projected_164', 'target_signs_164'],
                      protocol=dict(task='disease_generation', unique_top_k=5, attempts_per_query=128,
                                    scoring_calls_per_query=128), seeds=SEEDS, batches=[])
    with rdBase.BlockLogs():
        for seed in SEEDS:
            tokens, first = model.draw(base, target, seed, CFG['attempts'], CFG['max_tokens'])
            ledger, raw_tokens = attempts(model.vocab, tokens, CFG['top_k'])
            probe = condition_gradient(model, base, target, seed, first, CFG['attempts'])
            prediction['batches'].append(dict(seed=seed, attempts=ledger, raw_tokens=raw_tokens, diagnostic=probe))
    lock = dict(fit_sha256=digest(fit), prediction_sha256=digest(prediction), public_sha256=PUBLIC_SHA)
    if not verify:
        save(OUT / 'prediction.json', prediction)
        save(OUT / 'locked.json', lock)
    else:
        check(digest(load(OUT / 'prediction.json')) == lock['prediction_sha256']
              and load(OUT / 'locked.json') == lock, 'sealed output altered or replay mismatch')
        receipt = dict(exact_replay=True, seeds=SEEDS, attempts=640, lock_sha256=digest(lock))
        if (OUT / 'replay.json').exists():
            check(load(OUT / 'replay.json') == receipt, 'changed replay receipt')
        else:
            save(OUT / 'replay.json', receipt)
    print('replay' if verify else 'prediction', lock, [x['diagnostic'] for x in prediction['batches']])
