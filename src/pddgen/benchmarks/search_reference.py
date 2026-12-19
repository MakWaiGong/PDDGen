"""Fixed-budget controls for the v1 development experiments. No fitting or I/O."""
import numpy as np

from ..evaluation.validation import check, digest


CLOSED = ('islands', 'independent', 'single', 'single_no_scaffold', 'islands_no_scaffold')
OPEN = ('full', 'prior', 'single', 'single_no_archive', 'islands_no_archive')
CONDITIONAL = ('full', 'prior', 'unconditional', 'reverse')


def query_deltas(roles, ix, treated, controls, drugs):
    """Only index query observations, after checking global role disjointness."""
    qids = [q for q, _ in roles]
    pool = {i for _, lib in roles for i in lib}
    check(len(set(qids)) == len(qids) and all(len(set(lib)) == len(lib) >= 9 for _, lib in roles),
          'invalid query or library multiplicity')
    check(all(type(i) is int and 0 <= i < len(ix) for i in [*qids, *pool]), 'bad role index')
    check(not set(drugs[ix[qids]]).intersection(drugs[ix[list(pool)]]), 'overlapping query and candidate drugs')
    return treated[ix[qids]] - controls[ix[qids]]


def _single(query, library, seed, z, lookup):
    """One shared leader. Initial three, perturbation stream and radius match v1."""
    rng = np.random.default_rng(seed)
    pool = rng.permutation(library).tolist()
    leader = None
    for t in range(9):
        idx = 0
        if t >= 3:
            center = z[leader[1]]
            point = center + .3 * rng.standard_normal(len(center))
            idx = int(np.square(z[pool] - point).sum(1).argmin())
        i = pool.pop(idx)
        loss = float(np.square(lookup(i) - query).mean())
        if leader is None or loss < leader[0]:
            leader = loss, i


def select_closed(errors, scaffold, prioritize):
    order = sorted(errors, key=lambda i: (errors[i], i))
    if not prioritize:
        return order[:3]
    first = {}
    for i in order:
        if scaffold[i]:
            first.setdefault(scaffold[i], i)
    return list(dict.fromkeys([*first.values(), *order]))[:3]


def closed_choices(query, library, seed, z, scaffold, prediction, original):
    """Same-score selectors share a nine-lookup trace, never receiving measured outcomes."""
    check(len(library) == len(set(library)) >= 9, 'nine distinct choices required')
    choices = {}
    for name in ('islands', 'independent', 'single'):
        errors = {}

        def lookup(i):
            check(i in library and i not in errors and len(errors) < 9, 'invalid prediction access')
            value = prediction(i)
            errors[i] = float(np.square(value - query).mean())
            check(np.isfinite(errors[i]), 'nonfinite predicted error')
            return value

        if name == 'single':
            _single(query, library, seed, z, lookup)
        else:
            ref = original(query, library, seed, z, scaffold, lookup, name == 'islands')
        check(len(errors) == 9, 'incomplete lookup sequence')
        choices[name] = dict(attempts=list(errors), selected=select_closed(errors, scaffold, True))
        if name != 'single':
            check(choices[name] == ref, 'v1 selector mismatch')
        if name != 'independent':
            choices[name + '_no_scaffold'] = dict(attempts=list(errors), selected=select_closed(errors, scaffold, False))
    return choices


def validate_closed(choices, library, seed):
    check(set(choices) == set(CLOSED), 'incomplete arm set')
    first = np.random.default_rng(seed).permutation(library).tolist()[:3]
    for name, item in choices.items():
        a, top = item['attempts'], item['selected']
        check(all(type(i) is int for i in a + top) and len(set(a)) == len(a) == 9 and
              len(set(top)) == len(top) == 3 and set(top) <= set(a) <= set(library), 'wrong closed budget')
        check(a[:3] == first, 'unmatched closed starts')
        if name.endswith('_no_scaffold'):
            check(a == choices[name.removesuffix('_no_scaffold')]['attempts'], 'not a selection-only control')


def score_selected(q, top, responses, scaffold, cutoff):
    """Lookup only a sealed selection; no model scores available here."""
    target = responses[q]
    selected = responses[top]
    norm = np.linalg.norm(selected, axis=1) * np.linalg.norm(target)
    check(np.isfinite(norm).all() and (norm > 1e-12).all(), 'missing response direction')
    cosine = (selected @ target) / norm
    hits = {scaffold[i] for i, c in zip(top, cosine) if c >= cutoff and scaffold[i]}
    return [len(hits), float(cosine.mean())]


def raw_trace(attempts):
    """No raw chemical identifiers in audit comparisons."""
    return digest([[a['attempt_id'], a.get('raw_output')] for a in attempts])


def plain_search(molecule, protocol, options, seed, *, model=None, context=None, target=None):
    """Ablate scaffold migration and ranking, or decode prior draws with no predictor.

    The frozen search has no archive switch. Keep its decoder and random stream,
    restrict this control to the actual non-geometric, N == call-ceiling protocol.
    No-target case returns the first eligible unique parents in generation order.
    """
    import torch
    from ..evaluation.chemistry import describe_smiles
    from ..models.search import distance

    adaptive = protocol['task'] == 'population_search'
    check(adaptive or protocol['task'] == 'conditional_generation', 'unknown control task')
    check(all((item is not None) == adaptive for item in (model, target, context)), 'unexpected predictor or target')
    n, k = protocol['attempts_per_query'], protocol['unique_top_k']
    islands, width = options['islands'], options['round_size']
    check(not options['local_geometry'] and n == protocol['scoring_calls_per_query'] and
          0 < k <= n and 0 < islands <= width and options['radius'] > 0, 'unsupported control budget')
    device = next(molecule.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    ledger, visited, ranking = [], set(), []
    leaders = [None] * islands
    for start in range(0, n, width):
        count = min(width, n - start)
        z = torch.randn((count, molecule.latent_dim), generator=rng, device=device)
        if start == 0:
            initial = digest(z.cpu().tolist())
        if adaptive and start:
            for i in range(count):
                lead = leaders[i % islands]
                if lead is not None:
                    z[i] = lead[1] + options['radius'] * z[i]
        raw = molecule.generate(z, temperature=options['temperature'], generator=rng)
        check(len(raw) == count, 'changed number of attempts')
        batch = []
        for i, text in enumerate(raw):
            item = dict(attempt_id=start + i + 1, score_calls=0, status='decode_failed')
            ledger.append(item)
            if text is None:
                continue
            item['raw_output'] = text
            info = describe_smiles(text)
            if info is None:
                item['status'] = 'invalid'
                continue
            parent = info['parent_id']
            if parent in visited:
                item['status'] = 'duplicate'
                continue
            visited.add(parent)
            if len(parent) > molecule.max_length:
                item.update(status='filtered', failure_code='length')
                continue
            item['status'] = 'ok'
            if adaptive:
                item['score_calls'] = 1
                batch.append((i, parent))
            else:
                ranking.append((False, 0., start + i))
        if batch:
            actions = model.encode_parents([parent for _, parent in batch])
            responses = model.response(context, actions)
            losses, hits = distance(responses, target, protocol)
            for j, ((i, _), error, hit) in enumerate(zip(batch, losses.tolist(), hits.tolist(), strict=True)):
                item = ledger[start + i]
                if not np.isfinite(error):
                    item.update(status='score_failed', failure_code='nonfinite')
                    continue
                item['prediction'] = responses[j].tolist()
                priority = (not hit, error)
                ranking.append((*priority, start + i))
                leader = leaders[i % islands]
                if leader is None or priority < leader[0]:
                    leaders[i % islands] = (priority, actions[j].clone())
    for rank, (_, _, position) in enumerate(sorted(ranking)[:k], 1):
        ledger[position]['rank'] = rank
    check(len(ledger) == n and sum(a['score_calls'] for a in ledger) <= n, 'open search budget')
    return ledger, initial
