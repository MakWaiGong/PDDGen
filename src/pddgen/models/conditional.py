"""A single molecular coordinate system, with cell-conditional response distances."""
import torch
from torch import nn
from torch.nn import functional as F

from .molecule import MoleculeVAE


def same_line_loss(background, labels, temperature=0.15):
    """Supervised contrast on the background only. Never turn singletons into positives."""
    n = len(background)
    other = ~torch.eye(n, dtype=torch.bool, device=background.device)
    positives = (labels[:, None] == labels[None, :]) & other
    usable = positives.any(1) & (other & ~positives).any(1)
    b = F.normalize(background, dim=-1)
    logits = (b @ b.T) / temperature
    logits = logits.masked_fill(~other, torch.finfo(logits.dtype).min)
    logp = F.log_softmax(logits, dim=-1).masked_fill(~positives, 0)
    loss = -logp.sum(1) / positives.sum(1).clamp_min(1)
    return (loss * usable).sum() / usable.sum().clamp_min(1)


class ConditionalJEPA(nn.Module):
    """Frozen, invertible state coordinates; a learned background; residual predictor.

    The input is the permutation-invariant mean of a population, never a fabricated
    single-cell pair. Only the training partition determines the fixed target map.
    """

    def __init__(self, genes, latent_dim, hidden_dim, max_length, no_action=False):
        super().__init__()
        self.molecule = MoleculeVAE(latent_dim, hidden_dim, max_length)
        self.no_action = no_action
        self.register_buffer('center', torch.zeros(genes))
        self.register_buffer('scale', torch.ones(genes))
        self.register_buffer('delta_scale', torch.ones(()))
        self.register_buffer('condition_center', torch.zeros(2))
        self.register_buffer('condition_scale', torch.ones(2))
        self.background = nn.Sequential(nn.Linear(genes, hidden_dim), nn.LayerNorm(hidden_dim),
                                        nn.SiLU(), nn.Linear(hidden_dim, latent_dim))
        self.state = nn.Sequential(nn.Linear(genes, hidden_dim), nn.SiLU())
        self.action = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden_dim), nn.SiLU())
        self.predictor = nn.Sequential(nn.Linear(2 * hidden_dim + latent_dim + 2, hidden_dim),
                                       nn.SiLU(), nn.Linear(hidden_dim, genes))

    @torch.no_grad()
    def fit_coordinates(self, control, treated, conditions):
        self.center.copy_(control.mean(0))
        self.scale.copy_(control.std(0, unbiased=False).clamp_min(0.05))
        self.delta_scale.copy_((treated - control).square().mean().sqrt().clamp_min(1e-5))
        cov = conditions.log1p()
        self.condition_center.copy_(cov.mean(0))
        self.condition_scale.copy_(cov.std(0, unbiased=False).clamp_min(0.1))

    def context(self, control, conditions):
        s0 = (control - self.center) / self.scale
        b = self.background(s0)
        dt = (conditions.log1p() - self.condition_center) / self.condition_scale
        return b, torch.cat((self.state(s0), b, dt), dim=-1)

    def response(self, context, action):
        # The no-action control is retrained, not merely masked at test time.
        z = torch.zeros_like(action) if self.no_action else action
        h = torch.cat((context.expand(len(z), -1), self.action(z)), dim=-1)
        return self.predictor(h) * self.delta_scale

    def objective(self, tokens, control, treated, conditions, labels, beta, line_weight):
        mu, logvar = self.molecule.encode(tokens)
        rec, kl = self.molecule.loss(tokens, mu, logvar)
        background, ctx = self.context(control, conditions)
        line = same_line_loss(background, labels)
        # Matching fixed state coordinates for the endpoint is equivalent to
        # matching the change, because both endpoints share the same control.
        target = ((treated - control) / self.delta_scale).detach()
        pred = self.response(ctx, mu) / self.delta_scale
        jepa = F.mse_loss(pred, target)
        return {'loss': rec + beta * kl + jepa + line_weight * line,
                'reconstruction': rec, 'kl': kl, 'jepa': jepa, 'same_line': line}

    def encode_parents(self, canonical):
        return self.molecule.encode(self.molecule.tokenize(canonical))[0]


def local_step(fn, z, target, noise, radius, tangent):
    """Optional latent proposal, never a substitute for re-scoring a decoded molecule.

    Use the pullback restricted to a random 2-plane. Two JVPs and a tiny symmetric
    eigensolve avoid forming a genes-by-latents Jacobian. The caller charges both
    evaluations. A zero gradient falls back to the sampled direction.
    """
    with torch.enable_grad():
        basis = torch.linalg.qr(noise.T, mode='reduced').Q.T
        y, v = torch.autograd.functional.jvp(fn, z, basis[0])
        _, w = torch.autograd.functional.jvp(fn, z, basis[1])
        j = torch.stack((v, w), dim=1).double()
        if tangent:
            _, vectors = torch.linalg.eigh(j.T @ j)
            coeff = vectors[:, 0]
        else:
            coeff = -j.T @ (y - target).double()
        direction = coeff.to(z) @ basis
        if direction.norm() < 1e-10:
            direction = basis[0]
        return (z + radius * F.normalize(direction, dim=0)).detach()
