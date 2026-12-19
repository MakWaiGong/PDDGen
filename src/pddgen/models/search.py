"""Equal-attempt island search. Predictions are made from decoded parents, never proposals."""
from dataclasses import dataclass
from math import isfinite

import torch

from ..evaluation.chemistry import describe_smiles
from ..evaluation.validation import check, digest
from .conditional import local_step


@dataclass
class Elite:
    action: torch.Tensor
    loss: float
    scaffold: str | None
    index: int
    hit: bool


def distance(pred, target, protocol):
    """The input target may mask unprompted genes in the disease track."""
    delta = pred - target
    if protocol['task'] == 'population_search':
        weight = pred.new_tensor(protocol['weights']).sqrt() / pred.new_tensor(protocol['scales'])
        tolerance = pred.new_tensor([float('inf') if x is None else x for x in protocol['tolerances']])
        dist = torch.linalg.vector_norm(delta * weight, dim=-1)
        return dist, (dist <= protocol['epsilon']) & (delta.abs() <= tolerance).all(-1)
    dist = delta.square().mean(-1).sqrt()
    return dist, torch.zeros_like(dist, dtype=torch.bool)


def select(elites, k):
    """Prioritize hits. Give each distinct nonempty scaffold a turn within its tier."""
    ranked = []
    for hit in (True, False):
        seen, second = set(), []
        for e in sorted((e for e in elites if e.hit == hit), key=lambda e: (e.loss, e.index)):
            if e.scaffold and e.scaffold not in seen:
                ranked.append(e)
                seen.add(e.scaffold)
            else:
                second.append(e)
        ranked.extend(second)
    return ranked[:k]


@torch.no_grad()
def search(model, context, target, protocol, options, seed, *, independent=False, mask=None):
    """A fixed prior pool followed by per-island exploration and one-way elite migration.

    The independent control takes fresh prior samples without adaptation. Both arms
    use the same start, decoder, scoring rule, raw attempts and call ceiling.
    """
    n, k, budget = (protocol[key] for key in ('attempts_per_query', 'unique_top_k', 'scoring_calls_per_query'))
    islands, width = options['islands'], options['round_size']
    radius = options['radius']
    check(0 < islands <= width and 0 < k <= n and budget >= k and radius > 0, 'invalid search budget')
    generator = torch.Generator(device=target.device).manual_seed(seed)
    dim = model.molecule.latent_dim
    check(not options['local_geometry'] or dim >= 2, 'local geometry needs at least two dimensions')
    costs, ledger, visited, archive = 0, [], set(), []
    leaders = [None] * islands
    for start in range(0, n, width):
        count = min(width, n - start)
        proposals = torch.randn((count, dim), generator=generator, device=target.device)
        if not start:
            initial = digest(proposals.cpu().tolist())
        charges = [0] * count
        remaining = budget - costs
        if start and not independent:
            for i in range(count):
                lead = leaders[i % islands]
                if lead is None:
                    continue
                # Keep ordinary mutations even when the optional local model is active.
                if options['local_geometry'] and i < islands and remaining >= count + 2:
                    def fn(z):
                        out = model.response(context, z[None])[0]
                        return out if mask is None else out[mask]
                    noise = torch.randn((2, dim), device=target.device, generator=generator)
                    proposals[i] = local_step(fn, lead.action, target, noise, radius, lead.hit)
                    charges[i] = 2
                    remaining -= 2
                else:
                    proposals[i] = lead.action + radius * proposals[i]
        raw = model.molecule.generate(proposals, temperature=options['temperature'], generator=generator)
        check(len(raw) == count, 'decoder changed attempt budget')
        pending = []
        for i, smiles in enumerate(raw):
            a = dict(attempt_id=len(ledger)+1, score_calls=charges[i], status='decode_failed')
            ledger.append(a)
            if smiles is None:
                continue
            a['raw_output'] = smiles
            desc = describe_smiles(smiles)
            if desc is None:
                a['status'] = 'invalid'
                continue
            parent = desc['parent_id']
            if parent in visited:
                a['status'] = 'duplicate'
                continue
            visited.add(parent)
            if not remaining or len(parent) > model.molecule.max_length:
                a.update(status='filtered', failure_code='budget' if not remaining else 'length')
                continue
            remaining -= 1
            a['score_calls'] += 1
            pending.append((i, desc, a))
        costs = budget - remaining
        if pending:
            # No latent shortcut: canonicalization and encoding happen before every prediction.
            actions = model.encode_parents([d['parent_id'] for _, d, _ in pending])
            responses = model.response(context, actions)
            values = responses if mask is None else responses[:, mask]
            losses, hits = distance(values, target, protocol)
            for j, ((i, desc, a), loss, hit) in enumerate(zip(pending, losses.tolist(), hits.tolist())):
                if not isfinite(loss):
                    a.update(status='score_failed', failure_code='nonfinite')
                    continue
                a['status'] = 'ok'
                if protocol['task'] == 'population_search':
                    a['prediction'] = responses[j].tolist()
                e = Elite(actions[j].clone(), loss, desc['scaffold_id'], start+i, hit)
                archive.append(e)
                leader = leaders[i % islands]
                if leader is None or (not hit, loss) < (not leader.hit, leader.loss):
                    leaders[i % islands] = e
        if archive and not independent:
            # Replace duplicate-scaffold leaders with other high-quality lineages.
            migrants = select(archive, islands)
            present = set()
            for i, lead in enumerate(leaders):
                if lead is None or lead.scaffold in present:
                    leaders[i] = next((e for e in migrants if e.scaffold not in present), lead)
                if leaders[i]:
                    present.add(leaders[i].scaffold)
    for rank, e in enumerate(select(archive, k), 1):
        ledger[e.index]['rank'] = rank
    check(sum(a['score_calls'] for a in ledger) == costs <= budget, 'incorrect call accounting')
    return ledger, initial
