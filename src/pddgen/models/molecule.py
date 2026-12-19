"""A character VAE for canonical SMILES; chemistry and scoring live outside it."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# All non-space printable ASCII, including uncommon elements, isotope digits,
# stereochemistry and ring syntax. No corpus fitting or lossy UNK token.
_ALPHABET = "".join(chr(i) for i in range(33, 127))
_PAD, _BOS, _EOS = 0, 1, 2
_CHAR_ID = {ch: i for i, ch in enumerate(_ALPHABET, start=_EOS + 1)}


class MoleculeVAE(nn.Module):
    """Batch-first SMILES VAE. ``max_length`` counts characters, not BOS/EOS.

    Use ``mu, logvar = model.encode(tokens)`` for deterministic features and
    ``rec, kl = model.loss(tokens, mu, logvar)`` for joint training. The caller
    weights the KL term. A decoded string is a raw attempt, not a validity claim.
    """

    def __init__(self, latent_dim: int, hidden_dim: int, max_length: int):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (latent_dim, hidden_dim, max_length)):
            raise ValueError("latent_dim, hidden_dim and max_length must be positive integers")
        self.max_length = max_length
        self.latent_dim = latent_dim
        width = min(hidden_dim, 64)
        self.embedding = nn.Embedding(len(_ALPHABET) + 3, width, padding_idx=_PAD)
        self.encoder = nn.GRU(width, hidden_dim, batch_first=True)
        self.posterior = nn.Linear(2 * hidden_dim, 2 * latent_dim)
        self.condition = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.GRU(width + hidden_dim, hidden_dim, batch_first=True)
        # Predict EOS and characters only. Class zero corresponds to token _EOS.
        self.readout = nn.Linear(hidden_dim, len(_ALPHABET) + 1)

    def tokenize(self, smiles: list[str]) -> Tensor:
        """Right-pad to the batch maximum; never truncate or replace input."""
        if not smiles or isinstance(smiles, str):
            raise ValueError("expected a nonempty batch of SMILES")
        rows = []
        for i, text in enumerate(smiles):
            if not isinstance(text, str) or not text:
                raise ValueError(f"SMILES at index {i} must be a nonempty string")
            if len(text) > self.max_length:
                raise ValueError(f"SMILES at index {i} exceeds max_length={self.max_length}")
            try:
                rows.append([_BOS, *map(_CHAR_ID.__getitem__, text), _EOS])
            except KeyError as exc:
                raise ValueError(f"unsupported SMILES character at index {i}: {exc}") from exc
        length = max(map(len, rows))
        for row in rows:
            row.extend([_PAD] * (length - len(row)))
        return torch.tensor(rows, dtype=torch.long, device=self.embedding.weight.device)

    def encode(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Return posterior parameters without drawing noise, even in train mode."""
        states, _ = self.encoder(self.embedding(tokens))
        # Unidirectional states before padding are independent of the suffix.
        # Pool as well as reading EOS so that long common suffixes retain context.
        mask = tokens.ne(_PAD)
        lengths = mask.sum(dim=1)
        last = states[torch.arange(len(tokens), device=tokens.device), lengths - 1]
        pooled = (states * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        mu, logvar = self.posterior(torch.cat((last, pooled), dim=-1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-12.0, 8.0)

    def _decode(self, prefix: Tensor, context: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        # The same batched GRU handles both shifted training prefixes and single
        # generation steps. The latent code is injected at every position.
        inputs = torch.cat((self.embedding(prefix), context.expand(-1, prefix.size(1), -1)), dim=-1)
        states, state = self.decoder(inputs, state)
        return self.readout(states), state

    def loss(self, tokens: Tensor, mu: Tensor, logvar: Tensor) -> tuple[Tensor, Tensor]:
        """Mean per-molecule token NLL (including EOS) and summed-dimension KL."""
        if mu.shape != (len(tokens), self.latent_dim) or logvar.shape != mu.shape:
            raise ValueError("posterior parameters must both have shape [batch, latent_dim]")
        z = mu
        prefix = tokens[:, :-1]
        if self.training:
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            # Hide part of the teacher-forced history, never the BOS. A dropped
            # character has the zero embedding; the reconstruction target stays intact.
            drop = torch.rand(prefix.shape, device=prefix.device) < 0.25
            prefix = prefix.masked_fill(drop & prefix.gt(_EOS), _PAD)
        context = self.condition(z).tanh().unsqueeze(1)
        logits, _ = self._decode(prefix, context, context.transpose(0, 1))
        target = tokens[:, 1:]
        nll = F.cross_entropy(logits.float().transpose(1, 2), target - _EOS,
                              ignore_index=_PAD - _EOS, reduction="none")
        rec = (nll.sum(dim=1) / target.ne(_PAD).sum(dim=1)).mean()
        # Accumulate in FP32 under mixed precision. expm1 is accurate near zero.
        lv = logvar.float()
        kl = 0.5 * (mu.float().square() + (lv.expm1() - lv)).sum(dim=-1).mean()
        return rec, kl

    @torch.no_grad()
    def generate(self, z: Tensor, *, temperature: float, generator: torch.Generator) -> list[str | None]:
        """Decode once per row, preserving order, duplicates and malformed SMILES.

        Zero temperature is greedy. For sampling prefer a generator on ``z.device``.
        Empty, nonfinite or unterminated attempts yield None; there are no retries.
        """
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if z.ndim != 2 or z.size(1) != self.latent_dim:
            raise ValueError("z must have shape [batch, latent_dim]")
        if not len(z):
            return []
        context = self.condition(z).tanh().unsqueeze(1)
        state = context.transpose(0, 1)
        prefix = torch.full((len(z), 1), _BOS, device=z.device, dtype=torch.long)
        done = ~torch.isfinite(z).all(dim=1)
        emitted = []
        for step in range(self.max_length + 1):  # room for EOS at the length boundary
            logits, state = self._decode(prefix, context, state)
            scores = logits[:, 0].float()
            done |= ~torch.isfinite(scores).all(dim=1)
            if temperature > 0:
                # Gumbel-max draws from softmax(scores / T) without a per-step
                # multinomial validity check synchronizing the GPU to the host.
                noise = torch.empty_like(scores, device=generator.device).exponential_(generator=generator)
                centered = scores - scores.amax(dim=1, keepdim=True)
                scores = centered / max(temperature, torch.finfo(scores.dtype).tiny) - noise.log_().to(z.device)
            token = (scores.argmax(dim=1) + _EOS).masked_fill(done, _PAD)
            emitted.append(token)
            done |= token.eq(_EOS)
            prefix = token.unsqueeze(1)
            if (not z.is_cuda or (step + 1) % 16 == 0) and done.all():
                break

        outputs = []
        for row in torch.stack(emitted, dim=1).tolist():
            if _EOS not in row or row[0] == _EOS:
                outputs.append(None)
            else:
                outputs.append("".join(_ALPHABET[t - _EOS - 1] for t in row[:row.index(_EOS)]))
        return outputs
