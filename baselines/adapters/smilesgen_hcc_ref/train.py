"""Fold-0 adaptation. Training sees a sealed development panel only, not the case prompt."""
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest
from pddgen.training.fit import runtime
from smilesgen_ref.core import DoubleVAE, PLAN, Vocabulary, verify_source, write_state
from .data import METHOD, OUT, ROOT, SEEDS

CFG = dict(PLAN, genes=164, seed=1729, warm_epochs=8, joint_epochs=6, max_seconds=665,
           batch=96, max_batch_tokens=6144, max_tokens=512, generation_seed=SEEDS,
           input='on fixed 164 columns: matched control + sign(treated - control)',
           budget='five fixed seeds; independent 128 attempts per seed, no extra candidates',
           stop='clock limit: retain best completed joint epoch only, never a partial epoch',
           scaler='fit training control and control + sign(delta) only; shared mean/std, floor 1e-5')


def code():
    return digest([file_hash(__file__), file_hash(Path(__file__).with_name('data.py')),
                   file_hash(ROOT / 'baselines/adapters/smilesgen_ref/core.py'),
                   file_hash(ROOT / 'scripts/smilesgen_hcc_reference.py')])


def cuda():
    torch.cuda.set_per_process_memory_fraction(min(1., 1536 * 1024**2 / torch.cuda.mem_get_info()[1]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    return runtime('cuda', CFG['seed'])


def chunks(lengths, rng=None):
    """Batch by length without dropping examples; bound peak recurrent activations."""
    batches = []
    low = 0
    for high in (32, 48, 64, 96, 128, 192, 256, 384, 512):
        rows = np.flatnonzero((lengths > low) & (lengths <= high))
        if rng is not None:
            rng.shuffle(rows)
        n = min(CFG['batch'], CFG['max_batch_tokens'] // high)
        batches.extend((rows[i:i+n], high) for i in range(0, len(rows), n))
        low = high
    check(sum(len(x) for x, _ in batches) == len(lengths), 'token length outside planned bounds')
    if rng is not None:
        rng.shuffle(batches)
    return batches


class Examples:
    def __init__(self, source, phase, vocab):
        names = source[phase + '_texts'].tolist()
        self.tokens = vocab.batch(names, 'cuda')
        self.drug_length = self.tokens.ne(0).sum(1).cpu().numpy()
        self.index = source[phase + '_index']
        self.lengths = self.drug_length[self.index]
        self.base = torch.from_numpy(source[phase + '_base']).cuda()
        self.x = self.base + torch.from_numpy(source[phase + '_sign']).cuda().float()
        check(len(self.index) == len(self.base) and self.x.shape[1] == CFG['genes'], 'bad rows')

    def iterate(self, rng=None, pretrain=False):
        for ids, width in chunks(self.drug_length if pretrain else self.lengths, rng):
            selected = torch.as_tensor(ids if pretrain else self.index[ids], device='cuda')
            tok = self.tokens[selected, :width]
            if pretrain:
                yield (tok,)
            else:
                ix = torch.as_tensor(ids, device='cuda')
                yield tok, self.x[ix], self.base[ix]


@torch.no_grad()
def validation(model, rows):
    model.eval()
    total = torch.zeros((), device='cuda')
    for tok, x, _ in rows.iterate():
        latent = model.gene.encoder(model.normalize(x))[0]
        logits = model.teacher(tok, torch.zeros_like(latent), latent)
        total += F.cross_entropy(logits.flatten(0,1), tok[:,1:].flatten(), ignore_index=0, reduction='sum')
    return float(total / int((rows.lengths - 1).sum()))


def train():
    fold = load(OUT / 'fold.json')
    check(digest(fold) == '07339417d85b3d2cfc1ce235f56d80fa3ad756a681ec5ad13c2b3b601069832d',
          'fold-0 preparation receipt does not match the reviewed cohort')
    check(not (OUT / 'plan.json').exists(), 'training plan already exists')
    check(fold['cohort_sha256'] == file_hash(OUT / 'cohort.npz') and
          fold['data_code_sha256'] == file_hash(Path(__file__).with_name('data.py')), 'wrong prepared fold')
    provenance, env = verify_source(), cuda()
    with np.load(OUT / 'cohort.npz', allow_pickle=False) as z:
        vocab = Vocabulary.fit(z['train_texts'].tolist())
        tr, val = (Examples(z, part, vocab) for part in ('train','validation'))
    check(not (tr.tokens == 3).any(), 'unknown token in training corpus')
    model = DoubleVAE(vocab, CFG).cuda()
    model.fit_scaler(tr.x, tr.base)
    plan = dict(method=METHOD, config=CFG, fold_sha256=digest(fold), code_sha256=code(), environment=env,
                upstream=provenance, alphabet=vocab.alphabet, parameters=sum(p.numel() for p in model.parameters()),
                validation_unk_tokens_per_distinct_drug_total=int((val.tokens == 3).sum()))
    save(OUT / 'plan.json', plan)
    print('Locked', digest(plan), fold['counts'], flush=True)
    rng = np.random.default_rng(CFG['seed'])
    start, best, best_epoch, stop = time.monotonic(), math.inf, None, False
    with (OUT / 'epochs.jsonl').open('x', encoding='utf-8') as log:
        for phase in ('warm','joint'):
            warm = phase == 'warm'
            opt = torch.optim.Adam(model.smiles.parameters() if warm else model.parameters(), lr=CFG[phase + '_lr'])
            epochs = CFG[phase + '_epochs']
            ramp = int(epochs * (.8 if warm else .5))
            for epoch in range(1, epochs+1):
                alpha = max(.5, .99 - .49*(epoch - 1)/(ramp - 1))
                model.train()
                sums = torch.zeros(4, device='cuda')
                seen = 0
                for batch in tr.iterate(rng, pretrain=warm):
                    if time.monotonic() - start > CFG['max_seconds']:
                        stop = True
                        break
                    opt.zero_grad(set_to_none=True)
                    loss, stats = model.loss(batch[0], alpha, *batch[1:])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG['clip'], error_if_nonfinite=True)
                    opt.step()
                    seen += len(batch[0])
                    sums += stats * len(batch[0])
                if stop:
                    print(json.dumps(dict(phase=phase, epoch=epoch, partial=True, rows=seen)), file=log, flush=True)
                    break
                check(seen == (len(tr.drug_length) if warm else len(tr.index)), 'lost training example')
                record = dict(zip(('loss','token_nll','gene_mse_sum','kl'), (sums/seen).tolist()),
                              phase=phase, epoch=epoch, rows=seen, alpha=alpha)
                if not warm:
                    score = validation(model, val)
                    check(math.isfinite(score), 'nonfinite validation')
                    record['validation_token_nll'] = score
                    if score < best:
                        best, best_epoch, selected = score, epoch, copy.deepcopy(model.state_dict())
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                print(phase, epoch, 'token NLL', record['token_nll'], 'best val', best_epoch,
                      'elapsed', round(time.monotonic()-start, 1), flush=True)
            if stop:
                break
    check(best_epoch is not None, 'no complete validation epoch within the resource bound')
    model.load_state_dict(selected)
    check(validation(model, val) == best, 'selected state does not match validation')
    write_state(model, OUT / 'best.npz')
    result = dict(plan_sha256=digest(plan), log_sha256=file_hash(OUT / 'epochs.jsonl'),
                  model_sha256=file_hash(OUT / 'best.npz'), best_epoch=best_epoch,
                  best_validation_token_nll=best, hit_time_limit=stop,
                  pytorch_reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                  elapsed_s=time.monotonic()-start)
    save(OUT / 'fit.json', result)
    print(result, flush=True)
