"""A set-conditioned latent prior and a loss on explicitly requested responses."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _work_dtype(*values: Tensor) -> torch.dtype:
    """Accumulate in at least FP32, retaining double precision when requested."""
    if any(x.is_complex() or x.device != values[0].device for x in values):
        raise ValueError("expected real tensors on the same device")
    return torch.float64 if any(x.dtype == torch.float64 for x in values) else torch.float32


def _observed(x: Tensor, visible: Tensor, name: str) -> Tensor:
    # Mask *before* any arithmetic: zero times NaN is still NaN in backward.
    clean = x.masked_fill(~visible, 0)
    if not torch.isfinite(clean).all():
        raise ValueError(f"{name} must be finite at all observed positions")
    return clean


def _query(target: Tensor, mask: Tensor, weight: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if target.ndim != 3 or not target.numel():
        raise ValueError("target must have nonempty shape [batch, K, genes]")
    if mask.dtype != torch.bool or mask.shape != target.shape:
        raise ValueError("mask must be boolean with the same shape as target")
    if weight.shape != target.shape[:2]:
        raise ValueError("weight must have shape [batch, K]")
    weight = weight.to(_work_dtype(target, mask, weight))
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("weight must be finite and nonnegative")
    active = weight > 0
    if not active.any(dim=1).all():
        raise ValueError("each sample must have positive total weight")
    visible = mask & active.unsqueeze(-1)
    count = visible.sum(dim=-1)
    if (active & count.eq(0)).any():
        raise ValueError("each positive-weight condition needs a visible coordinate")
    # Rescale first so even a sum of very large finite weights cannot overflow.
    weight = weight.masked_fill(~active, 0) / weight.amax(dim=1, keepdim=True)
    weight = weight / weight.sum(dim=1, keepdim=True)
    return _observed(target, visible, "target"), visible, count.clamp_min(1), weight


class ResponsePrior(nn.Module):
    """Encode only the query set, never the answer molecule or its posterior."""

    def __init__(self, genes: int, context_dim: int, latent_dim: int, hidden_dim: int):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (genes, context_dim, latent_dim, hidden_dim)):
            raise ValueError("all prior dimensions must be positive integers")
        self.genes = genes
        self.context_dim = context_dim
        self.latent_dim = latent_dim
        self.phi = nn.Sequential(nn.Linear(context_dim + 2 * genes, hidden_dim), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, 2 * latent_dim))

    def forward(self, context: Tensor, target: Tensor, mask: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Return [batch, latent_dim] mean and log variance for scaled targets."""
        target, visible, count, weight = _query(target, mask, weight)
        if target.size(-1) != self.genes or context.shape != (*target.shape[:2], self.context_dim):
            raise ValueError("expected matching [batch, K, context_dim] and [batch, K, genes]")
        dtype = _work_dtype(context, target, self.phi[0].weight)
        context = _observed(context, visible.any(dim=-1, keepdim=True), "context")
        # Balance the three blocks by their widths, not by target norm: a
        # doubled response retains twice the amplitude even for one gene.
        scale = (self.genes / count.to(dtype)).sqrt().unsqueeze(-1)
        features = torch.cat((context * math.sqrt(self.genes / self.context_dim),
                              target * scale, visible * scale), dim=-1)
        items = self.phi(features.to(self.phi[0].weight.dtype))
        pooled = (items * weight.unsqueeze(-1)).sum(dim=1)
        mu, logvar = self.rho(pooled.to(self.rho[0].weight.dtype)).chunk(2, dim=-1)
        return mu, logvar.clamp(-12.0, 8.0)


def posterior_kl(mu_q: Tensor, logvar_q: Tensor, mu_p: Tensor, logvar_p: Tensor) -> Tensor:
    """Per-sample KL(q || p), summed over independent latent coordinates."""
    params = (mu_q, logvar_q, mu_p, logvar_p)
    if mu_q.ndim != 2 or not mu_q.numel() or any(x.shape != mu_q.shape for x in params):
        raise ValueError("all Gaussian parameters must have the same nonempty [batch, latent_dim] shape")
    dtype = _work_dtype(*params)
    if not all(torch.isfinite(x).all() for x in params):
        raise ValueError("Gaussian parameters must be finite")
    mu_q, logvar_q, mu_p, logvar_p = (x.to(dtype) for x in params)
    delta = logvar_q - logvar_p
    shift = (mu_q - mu_p) * (-0.5 * logvar_p).exp()
    return 0.5 * (shift.square() + (delta.expm1() - delta)).sum(dim=-1)


def functional_loss(pred: Tensor, target: Tensor, mask: Tensor, weight: Tensor) -> Tensor:
    """Per-sample weighted mean of condition-wise visible-coordinate MSEs."""
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape [batch, K, genes]")
    target, visible, count, weight = _query(target, mask, weight)
    dtype = _work_dtype(pred, target, weight)
    residual = _observed(pred, visible, "pred").to(dtype) - target.to(dtype)
    mse = residual.square().sum(dim=-1) / count
    return (mse * weight).sum(dim=1)
