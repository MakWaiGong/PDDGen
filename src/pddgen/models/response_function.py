"""Low-rank response functions on a *fixed* panel, with training-only centering."""
from __future__ import annotations

from math import sqrt

import torch
from torch import nn

from ..evaluation.validation import check


def interaction_basis(parent, condition):
    """Orthonormal basis of the observed additive design, even if disconnected."""
    check(parent.ndim == condition.ndim == 1 and parent.shape == condition.shape and parent.numel(),
          'empty or unaligned observed design')
    x = torch.cat([nn.functional.one_hot(torch.unique(v, return_inverse=True)[1])
                   for v in (parent.cpu(), condition.cpu())], dim=1).double()
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    rank = int((s > s[0] * max(x.shape) * torch.finfo(s.dtype).eps).sum())
    check(rank < len(x), 'no interaction degrees of freedom')
    return u[:, :rank].contiguous().to(parent.device)


def residual(q, y):
    check(q.ndim == y.ndim == 2 and len(q) == len(y), 'bad projection dimensions')
    return y - q @ (q.T @ y)


def interaction_gain(q, observed, predicted):
    """Score only. Never pass this projection, target, or fitted offset to a predictor."""
    check(observed.shape == predicted.shape, 'prediction shape differs')
    h, f = residual(q, observed), residual(q, predicted)
    return (2*h*f - f.square()).mean()


class ResponseHead(nn.Module):
    """Uniform finite panel. Evaluation always subtracts the saved training mean.

    `scale` allows a positive context-dependent multiplier but no direction change
    in the molecular component. `concat` is a parameter-matched nonlinear control.
    """
    def __init__(self, dim, genes, contexts, width, rank, arm):
        super().__init__()
        check(arm in ('M2', 'scale', 'concat', 'M3', 'M4', 'M5'), 'unknown head')
        check(all(type(n) is int and n > 0 for n in (dim, genes, contexts, width, rank)) and contexts >= 2,
              'invalid head dimensions')
        self.arm, self.genes, self.contexts = arm, genes, contexts
        self.register_buffer('offset', torch.zeros(contexts, genes))
        self.register_buffer('fitted', torch.tensor(False))
        if arm == 'concat':
            # Closest whole hidden width to the low-rank model (without dummy parameters).
            target = (dim+1)*width + width*genes + (width+contexts+genes)*rank
            wide = max(1, round(target/(dim+contexts+1+genes)))
            self.mlp = nn.LayerNorm(dim)
            self.concat = nn.Sequential(nn.Linear(dim+contexts, wide), nn.SiLU(),
                                        nn.Linear(wide, genes, bias=False))
            nn.init.zeros_(self.concat[-1].weight)
            return
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.SiLU())
        self.main = nn.Linear(width, genes, bias=False)
        nn.init.zeros_(self.main.weight)
        if arm == 'scale':
            self.gain = nn.Parameter(torch.zeros(contexts))
        elif arm != 'M2':
            self.coeff = nn.Linear(width, rank, bias=False)
            self.condition = nn.Parameter(torch.randn(contexts, rank))
            self.output = nn.Linear(rank, genes, bias=False)
            nn.init.zeros_(self.output.weight)

    def basis(self):
        q = self.condition - self.condition.mean(0)
        return q[:, None, :] * self.output.weight[None, :, :]

    def raw(self, z):
        h = self.mlp(z)
        if self.arm == 'concat':
            c = torch.eye(self.contexts, device=z.device, dtype=z.dtype)
            return self.concat(torch.cat((h[:, None].expand(-1,self.contexts,-1),
                                          c[None].expand(len(z),-1,-1)), dim=2))
        u = self.main(h)[:, None, :]
        if self.arm == 'M2':
            return u.expand(-1, self.contexts, -1)
        if self.arm == 'scale':
            return u * (self.contexts * self.gain.softmax(0))[None,:,None]
        q = self.condition - self.condition.mean(0)
        return u + self.output(self.coeff(h)[:,None,:] * q[None,:,:])

    def training_panel(self, all_train_z):
        """Only call on the complete training parent set, one copy per parent."""
        y = self.raw(all_train_z)
        return y - y.mean(0, keepdim=True)

    @torch.no_grad()
    def bind(self, all_train_z):
        check(all_train_z.ndim == 2 and len(all_train_z) > 0, 'empty reference')
        offset = self.raw(all_train_z).mean(0)
        check(torch.isfinite(offset).all(), 'nonfinite reference')
        self.offset.copy_(offset)
        self.fitted.fill_(True)

    def forward(self, z):
        check(bool(self.fitted), 'bind training reference before prediction')
        return self.raw(z) - self.offset

    @torch.no_grad()
    def coordinates(self, z, scale, structural_weight=0.):
        """Euclidean pair distances equal uniform functional RMS (+ optional structural term).

        A common translation, including the parent offset or shared background,
        cancels. Not for queries reweighting the reference panel.
        """
        check(bool(self.fitted) and structural_weight >= 0 and float(scale) > 0, 'invalid coordinate settings')
        if self.arm in ('M3', 'M4', 'M5'):
            h = self.mlp(z)
            b = self.basis().double().flatten(0,1)
            # Thin QR is stable even if the Gram matrix is singular: G=R^T R/(Kp).
            r = torch.linalg.qr(b, mode='reduced').R
            value = torch.cat((self.main(h).double()/sqrt(self.genes),
                               self.coeff(h).double()@r.T/sqrt(len(b))), dim=1)
        else:
            value = self(z).double().flatten(1) / sqrt(self.contexts*self.genes)
        if structural_weight:
            structure = nn.functional.normalize(z.double(), dim=1) * sqrt(structural_weight)
            return torch.cat((structure, scale*value), dim=1)
        return scale*value


class PanelModel(nn.Module):
    """Use ONLY baseline and exact time/dose to identify a training condition."""
    def __init__(self, molecule, head, controls, dt, background, scale):
        super().__init__()
        self.molecule, self.head = molecule, head
        check(controls.shape == background.shape == (head.contexts, head.genes)
              and dt.shape == (head.contexts,2) and float(scale)>0, 'bad training panel')
        for key, v in [('controls', controls), ('dt', dt), ('background', background), ('scale', scale)]:
            check(torch.isfinite(v).all(), 'invalid training panel')
            self.register_buffer(key, v.detach().clone())

    def context(self, baseline, dt):
        check(baseline.ndim == 2 and baseline.shape[1] == self.head.genes and dt.shape == (len(baseline),2),
              'invalid query dimensions')
        valid = (dt[:,None,:] == self.dt[None,:,:]).all(-1)
        check(valid.any(-1).all() and torch.isfinite(baseline).all(), 'unsupported or nonfinite query')
        distance = (baseline[:,None,:]-self.controls[None,:,:]).square().mean(-1).masked_fill(~valid, torch.inf)
        first, second = distance.topk(2, largest=False).values.unbind(1)
        check((first < second).all(), 'ambiguous reference assignment')
        return nn.functional.one_hot(distance.argmin(-1), self.head.contexts).to(baseline)

    def encode_parents(self, parents):
        return self.molecule.encode(self.molecule.tokenize(parents))[0]

    def response(self, context, action):
        check(context.ndim == 2 and context.shape[1] == self.head.contexts and len(context) in (1,len(action))
              and ((context == 0) | (context == 1)).all() and (context.sum(1) == 1).all(), 'bad query context')
        y = self.background + self.head(action)*self.scale
        return (context[:, :, None]*y).sum(1)
