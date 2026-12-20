"""Same-condition rep1 queries vs measured rep2 candidates, training partition only."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..evaluation.validation import check, number
from .response_function import Design


class TrainingPairs:
    """Precompute strict preferences once, not during every optimizer step.

    Axes are [condition, query parent, unordered candidate pair]. A zero sign
    means absent, ineligible or tied, never a negative example. Only the small
    fixed development panel is intended here, not an all-pairs library index.
    """

    @torch.no_grad()
    def __init__(self, train: Design, min_cosine_gap: float):
        check(0 <= number(min_cosine_gap) < 2, 'invalid cosine gap')
        n, c = len(train.names), len(train.keys)
        check(2 <= n <= 128 and 1 <= c <= 8, 'expected a small training panel')
        y = train.delta.detach().to(device='cpu', dtype=torch.float64)
        check(y.ndim == 2 and y.shape[1] and torch.isfinite(y).all(), 'bad training responses')
        # A parent with only one replicate may still participate in that role.
        # Do not infer missing observations from the other replicate.
        values = torch.zeros((2, c, n, y.shape[1]), dtype=y.dtype)
        present = torch.zeros((2, c, n), dtype=torch.bool)
        for (parent, condition), reps in train.replicates.items():
            for role, label in enumerate(('rep1', 'rep2')):
                if label in reps:
                    values[role, condition, parent] = y[reps[label]]
                    present[role, condition, parent] = True
        lengths = torch.linalg.vector_norm(values, dim=-1)
        valid = present & (lengths > 1e-12)
        unit = values / lengths.clamp_min(1e-12).unsqueeze(-1)
        utility = torch.bmm(unit[0], unit[1].transpose(1, 2)).clamp(-1, 1)
        check(len(train.scaffolds) == n and all(train.scaffolds), 'missing training scaffold')
        different = torch.tensor([[a != b for b in train.scaffolds] for a in train.scaffolds])
        eligible = valid[0, :, :, None] & valid[1, :, None, :] & different
        left, right = torch.triu_indices(n, n, offset=1)
        gap = utility.index_select(2, left) - utility.index_select(2, right)
        keep = eligible.index_select(2, left) & eligible.index_select(2, right)
        keep &= gap.abs() > min_cosine_gap
        counts = keep.sum(2)
        usable = int((counts > 0).sum())
        check(usable > 0, 'no training queries with a strict, eligible preference')
        self.summary = dict(queries=int(present[0].sum()), usable_queries=usable,
                            measured_candidates=int(present[1].sum()),
                            zero_norm_rows=int((present & ~valid).sum()),
                            comparisons=int(counts.sum()), by_condition=counts.sum(1).tolist())
        device = train.delta.device
        self.target = values[0].to(device=device, dtype=train.delta.dtype, copy=True)
        self.left, self.right = left.to(device), right.to(device)
        self.sign = (gap.sign() * keep).to(device=device, dtype=torch.int8)
        self.counts = counts.clamp_min(1).to(device)
        self.usable = usable

    def loss(self, predicted: torch.Tensor, scale: torch.Tensor, temperature: float) -> torch.Tensor:
        """Predicted deltas [parent, condition, gene] in the original units.

        The score is -MSE / scale**2, up to a query-only constant. It is
        monotone in the existing retrieval score (-RMSE). No per-pair gene
        tensors, sampling, test queries or gradient through the labels.
        """
        check(number(temperature) > 0, 'temperature must be positive')
        check(predicted.ndim == 3 and predicted.transpose(0, 1).shape == self.target.shape
              and predicted.device == self.target.device and predicted.dtype == self.target.dtype,
              'training prediction panel mismatch')
        check(scale.ndim == 0 and torch.isfinite(scale) and scale > 0, 'invalid response scale')
        pred = predicted.transpose(0, 1) / scale.detach()
        query = self.target / scale.detach()
        dot = torch.bmm(query, pred.transpose(1, 2))
        score = (2 * dot - pred.square().sum(-1).unsqueeze(1)) / pred.size(-1)
        difference = score.index_select(2, self.left) - score.index_select(2, self.right)
        loss = F.softplus(-self.sign * difference / temperature)
        # Normalize inside each query BEFORE averaging over usable queries.
        # Absent/tied pairs would otherwise contribute a spurious log(2).
        per_query = loss.masked_fill(self.sign == 0, 0).sum(2) / self.counts
        result = per_query.sum() / self.usable
        check(torch.isfinite(result), 'nonfinite relative ranking loss')
        return result
