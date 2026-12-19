"""SmilesGEN sci-Plex adapter. GPL-3.0 upstream is local, pinned and unmodified.

Only the two reviewed NN definition modules are imported. No upstream entry
point, data loader, file reader, optimizer script or checkpoint loader is used.
"""
import hashlib
import importlib.util
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pddgen.data.artifacts import file_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check


ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'baselines/manifests/SmilesGEN.json'
SOURCE = ROOT / 'baselines/upstream/SmilesGEN'
MANIFEST_SHA = '1d026bf99ce245d433f77321941f61a7ca40bfcc7dac089dbe618f3bf681a5e8'
METHOD = 'SmilesGEN / sci-Plex adaptation v1'
PLAN = dict(seed=20261219, batch=64, workers=0, warm_epochs=100, joint_epochs=64,
            warm_lr=0.0005, joint_lr=0.0001, clip=5., emb=128, hidden=256, layers=3,
            latent=64, gene_widths=[512, 256, 192], gene_dropout=0.2, genes=977,
            selection='lowest validation token NLL, z_smiles=0 and z_gene=mean, earliest tie',
            lr_schedule='constant Adam; reset on joint fit', max_tokens=192,
            generation_seed=29, attempts=128, top_k=5, temperature=1.,
            ordering='first distinct valid parents in draw order; no activity scorer',
            input='observed=public baseline + target; time and dose are fixed eligibility fields',
            budget='128 per query, paired mismatch only where required by protocol; never retry',
            warmup='train unique parents only; duplicate latent, token CE + mean KL',
            joint='token CE + annealed paired gene reconstructions and gene KL; normalized losses',
            scaler='per-gene shared train mean and std over observed and controls, floor 1e-5')


def verify_source():
    check(file_hash(MANIFEST) == MANIFEST_SHA, 'wrong SmilesGEN manifest')
    meta = load(MANIFEST)
    check(meta['kind'] == 'source-only' and len(meta['files']) == 15, 'not the pinned snapshot')
    for row in meta['files']:
        path = SOURCE / row['path']
        check(path.is_file() and path.stat().st_size == row['size'] and file_hash(path) == row['sha256'],
              'invalid upstream file: ' + row['path'])
    return dict(revision=meta['revision'], source=meta['source'], license='GPL-3.0',
                files_verified=len(meta['files']), manifest_sha256=MANIFEST_SHA)


def kld(mu, logvar, weight=1.):
    return (mu.square() + logvar.exp() - 1 - logvar).sum() * (0.5 * weight)


@lru_cache(maxsize=1)
def definitions():
    verify_source()
    # Upstream GeneVAE imports a top-level utils which otherwise imports a GPU
    # selector and plotting stack. Supply the lone numeric function in isolation.
    shim = ModuleType('utils')
    shim.kld_loss = kld
    modules = []
    for stem in ('RNN', 'GeneVAE'):
        path = SOURCE / 'model' / (stem + '.py')
        spec = importlib.util.spec_from_file_location('_smilesgen_' + stem, path)
        module = importlib.util.module_from_spec(spec)
        # Never read a stale/unverified pyc or launch an upstream main script.
        source = path.read_bytes()
        expected = next(r for r in load(MANIFEST)['files'] if r['path'] == 'model/' + path.name)
        check(hashlib.sha256(source).hexdigest() == expected['sha256'], 'changed module bytes')
        with patch.dict(sys.modules, {'utils': shim}):
            exec(compile(source, str(path), 'exec'), module.__dict__)
        modules.append(module)
    return tuple(modules)


class Vocabulary:
    pad, start, end, unknown = '<pad>', '<bos>', '<eos>', '<unk>'
    pattern = re.compile(r'Si|Cl|Br|Pt|Se|se|Li|As|Hg|H2|H3|.')

    def __init__(self, alphabet):
        check(alphabet == sorted(set(alphabet)) and alphabet, 'invalid alphabet')
        self.alphabet = alphabet
        self.tokens = [self.pad, self.start, self.end, self.unknown] + alphabet
        self.char_to_int = {v: i for i, v in enumerate(self.tokens)}
        self.n_tokens = len(self.tokens)

    @classmethod
    def fit(cls, parents):
        return cls(sorted({tok for s in parents for tok in cls.pattern.findall(s)}))

    def encode(self, s):
        tokens = self.pattern.findall(s)
        check(''.join(tokens) == s, 'tokenization not lossless')
        return [1] + [self.char_to_int.get(t, 3) for t in tokens] + [2]

    def decode(self, tokens):
        return ''.join(self.tokens[t] for t in tokens)

    def batch(self, parents, device):
        values = [torch.as_tensor(self.encode(s)) for s in parents]
        return nn.utils.rnn.pad_sequence(values, batch_first=True).to(device)


class DoubleVAE(nn.Module):
    def __init__(self, vocab, cfg=PLAN):
        super().__init__()
        rnn, gene = definitions()
        args = [cfg[k] for k in ('emb', 'hidden', 'layers', 'latent')]
        self.smiles = rnn.RNNSmilesVAE(rnn.EncoderRNN(*args, True, vocab), rnn.DecoderRNN(*args, vocab))
        self.gene = gene.GeneVAE(cfg['genes'], cfg['gene_widths'], cfg['latent'], cfg['genes'],
                                 nn.ReLU(), cfg['gene_dropout'])
        self.register_buffer('center', torch.zeros(cfg['genes']))
        self.register_buffer('scale', torch.ones(cfg['genes']))
        self.latent = cfg['latent']
        self.vocab = vocab

    @torch.no_grad()
    def fit_scaler(self, observed, controls):
        x = torch.cat([observed, controls], 0)
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))

    def normalize(self, x):
        return (x - self.center) / self.scale

    def teacher(self, tokens, smi_z, gene_z):
        # Exact batched form of DecoderRNN.step at teacher forcing = 1. Input
        # already begins with BOS; the loss targets the next token, never PAD.
        dec = self.smiles.decoder
        pair = torch.cat((smi_z, gene_z), -1)
        h0 = dec.i2h(pair).unsqueeze(0).repeat(dec.num_layers, 1, 1)
        context = pair[:, None, :].expand(-1, tokens.shape[1] - 1, -1)
        inputs = torch.cat((dec.embedding(tokens[:, :-1]), context), -1)
        output, _ = dec.gru(inputs, h0)
        return dec.out(torch.cat((output, context), -1))

    def loss(self, tokens, alpha, observed=None, controls=None):
        z, mu, lv = self.smiles.encode(tokens)
        if observed is None:
            estimate = self.teacher(tokens, z, z)
            penalty = kld(mu, lv) / mu.numel()
            rec = penalty.new_zeros(())
        else:
            x = self.normalize(observed)
            gene_z = self.gene.encode(x)
            predicted = self.gene.decode(gene_z)
            # Original SmilesGEN paired latent subtraction with summed variances.
            base_z = self.gene.encode(x, mu, lv)
            base = self.gene.decode(base_z)
            rec = F.mse_loss(predicted, x) + F.mse_loss(base, self.normalize(controls))
            penalty = 2 * kld(self.gene.mu, self.gene.logvar) / self.gene.mu.numel()
            estimate = self.teacher(tokens, z, gene_z)
        nll = F.cross_entropy(estimate.flatten(0, 1), tokens[:, 1:].flatten(), ignore_index=0)
        loss = (alpha if observed is None else 1.) * nll + alpha * rec + (1 - alpha) * penalty
        return loss, torch.stack((loss.detach(), nll.detach(), rec.detach(), penalty.detach()))

    @torch.no_grad()
    def validation(self, tokens, observed, batch):
        self.eval()
        total = observed.new_zeros(())
        for v, x in zip(tokens.split(batch), observed.split(batch)):
            latent = self.gene.encoder(self.normalize(x))[0]
            logits = self.teacher(v, torch.zeros_like(latent), latent)
            total += F.cross_entropy(logits.flatten(0, 1), v[:, 1:].flatten(), ignore_index=0, reduction='sum')
        return float(total / tokens[:, 1:].ne(0).sum())

    @torch.no_grad()
    def draw(self, baseline, target, seed, n, steps):
        """One posterior condition per prompt plus n independent molecular priors."""
        check(not self.training and n >= 2 and steps > 0, 'invalid generation mode')
        device = self.center.device
        profile = torch.as_tensor(baseline, dtype=torch.float32, device=device) + torch.as_tensor(
            target, dtype=torch.float32, device=device)
        check(profile.shape == self.center.shape and torch.isfinite(profile).all(), 'invalid profile')
        generator = torch.Generator(device=device).manual_seed(seed)
        mu, lv = self.gene.encoder(self.normalize(profile[None, :]))
        gene_z = mu + torch.randn(mu.shape, generator=generator, device=device) * (lv / 2).exp()
        noise = torch.randn((n, self.latent), generator=generator, device=device)
        pair = torch.cat((noise, gene_z.expand(n, -1)), dim=-1)
        dec = self.smiles.decoder
        state = dec.i2h(pair).unsqueeze(0).repeat(dec.num_layers, 1, 1)
        token = torch.full((n,), 1, dtype=torch.long, device=device)
        samples = []
        for step in range(steps):
            logits, state = dec.step(pair, token, state)
            logits[:, (0, 1, 3)] = -torch.inf  # no PAD/BOS/UNK as emitted structure tokens
            if step == 0:
                first = logits[:, 4:].clone()
            token = torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(1)
            samples.append(token)
        return torch.stack(samples, 1).cpu().tolist(), first.cpu()


def write_state(model, file):
    with file.open('xb') as out:
        np.savez(out, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def read_state(model, file, expected):
    check(file_hash(file) == expected, 'checkpoint hash mismatch')
    with np.load(file, allow_pickle=False) as data:
        state = {k: torch.from_numpy(data[k]) for k in data.files}
    check(all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values()),
          'invalid model tensor')
    model.load_state_dict(state, strict=True)
    return model.eval()
