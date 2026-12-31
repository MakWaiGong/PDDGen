"""T1 chemical project scores. No model, table lookup or author-supplied gene list."""
import math

from pddgen.contracts.chemical_response import (
    BASE, METRIC_SHA256, METRIC_VERSION, SPLIT_SOURCE, SPLIT_VERSION, VERSION,
    matrix, matrix_id, validate_request,
)
from pddgen.evaluation.metrics import mse, pearson, subtract
from pddgen.evaluation.validation import check, digest, fields, integer, number, text


METRICS = ('mse', 'delta_pcc', 'energy_l2', 'kl_sym_log2', 'w1_unregularized', 'common_degs_rebuilt')


def _sample_indices(sizes, cap=2000):
    # Always sample observations and controls BEFORE predictions. Different prediction
    # lengths must not change the reference sample. Do not mutate global RNG state.
    import numpy as np
    rng = np.random.RandomState(42)
    return [np.arange(n) if n <= cap else rng.choice(n, cap, replace=False) for n in sizes]


def energy(x, y):
    """Euclidean empirical energy distance, V-statistic (including diagonal zeros)."""
    from scipy.spatial.distance import cdist
    def dist(a, b):
        sums = (float(cdist(a[i:i+256], b, metric='euclidean').sum()) for i in range(0, len(a), 256))
        return math.fsum(sums) / (len(a) * len(b))
    return 2 * dist(x, y) - dist(x, x) - dist(y, y)


def symkl(x, y):
    """Mean sum of both directed normal KLs. Epsilon is applied to std, not variance."""
    import numpy as np
    a, b = x.std(0) + 1e-8, y.std(0) + 1e-8
    d = x.mean(0) - y.mean(0)
    return float(np.mean(0.5 * ((a/b - b/a)**2 + d*d * (a**-2 + b**-2))))


def w1_paper(x, y):
    """Uniform empirical W1, not the author's OTT regularized cost."""
    if len(x) == len(y):
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        cost = cdist(x, y)
        r, c = linear_sum_assignment(cost)
        return float(cost[r, c].mean())
    if len(x) * len(y) > 16384:
        return None
    from scipy.stats import wasserstein_distance_nd
    return float(wasserstein_distance_nd(x, y))


def welch_order(treated, control):
    import numpy as np
    check(min(len(treated), len(control)) >= 2, 'at least two cells per group for DE')
    diff = treated.mean(0) - control.mean(0)
    se = np.sqrt(treated.var(0, ddof=1) / len(treated) + control.var(0, ddof=1) / len(control))
    with np.errstate(divide='ignore', invalid='ignore'):
        stats = np.abs(diff / se)
    stats[np.isnan(stats)] = 0
    return np.argsort(-stats, kind='stable'), stats


def _axis(treated, control, top, notes, label):
    order, stats = welch_order(treated, control)
    if len(order) > top and stats[order[top-1]] == stats[order[top]]:
        notes.append(label + '_tie_at_cutoff')
    return order[:top]


def validate_answer(q, pred, binding):
    fields(pred, BASE, 'representation values elapsed_ms reason')
    check(text(pred['query_id']) == q['query_id'] and integer(pred['seed']) == q['seed'] and
          pred['request_sha256'] == binding, 'stale/mismatched response')
    if 'elapsed_ms' in pred:
        check(number(pred['elapsed_ms']) >= 0, 'negative elapsed')
    if pred['status'] == 'ok':
        fields(pred, BASE + ' representation values', 'elapsed_ms')
        check(pred['representation'] in ('mean', 'delta', 'cells'), 'expected mean, delta or cells')
        # plan() must reject malformed payloads before the custodian opens any private rows.
        values = pred['values']
        return matrix(values if pred['representation'] == 'cells' else [values], len(q['genes']))
    else:
        fields(pred, BASE + ' reason', 'elapsed_ms')
        check(pred['status'] in ('failed', 'oom', 'unsupported', 'missing'), 'unknown status')
        text(pred['reason'])


def score(q, control, truth, pred, *, budget_id='test', top=100):
    """Score one raw response. Only the custodian may supply observed expression."""
    import numpy as np
    binding = validate_request(q)
    values = validate_answer(q, pred, binding)
    fields(truth, 'request_sha256 observed')
    check(binding == truth['request_sha256'], 'unbound truth')
    genes = q['genes']
    n = len(genes)
    check(type(top) is int and top == 100 and n >= top, 'project version requires Top100')
    c, y = matrix(control, n), matrix(truth['observed'], n)
    check(matrix_id(c) == q['control_sha256'], 'control mismatch')
    notes = []
    result = dict(protocol=VERSION, metric_version=METRIC_VERSION, metric_sha256=METRIC_SHA256,
                  metric_source='project', budget_id=text(budget_id), split_source=SPLIT_SOURCE,
                  split_version=SPLIT_VERSION, query_id=q['query_id'], dataset=q['dataset'],
                  split_seed=q['split_seed'], seed=q['seed'], request_sha256=binding,
                  truth_sha256=matrix_id(y), submission_sha256=digest(pred), level=top, de='welch',
                  status=pred['status'], official=False, metrics={}, notes=notes)
    if pred['status'] != 'ok':
        notes.append(pred['reason'])
        return result
    mode = pred['representation']
    if mode == 'cells':
        x = values
        mu = x.mean(0)
    else:
        x = None
        mu = values[0]
        if mode == 'delta':
            mu = mu + c.mean(0)
    check(np.isfinite(mu).all(), 'nonfinite prediction mean')
    metrics = dict.fromkeys(METRICS)
    result.update(representation=mode, ranking='reconstructed_abs_welch', metrics=metrics,
                  n_observed=len(y), n_control=len(c), n_predicted=len(x) if x is not None else None)
    if min(len(y), len(c)) < 2:
        result.update(effective_genes=0, rank_axis_sha256=None)
        notes.append('insufficient_private_welch_support')
        return result
    idx = _axis(y, c, top, notes, 'truth')
    result.update(effective_genes=len(idx), rank_axis_sha256=digest([genes[i] for i in idx]))
    observed, predicted, baseline = (v[idx].tolist() for v in (y.mean(0), mu, c.mean(0)))
    p = pearson(subtract(observed, baseline), subtract(predicted, baseline))
    if p is None:
        notes.append('constant_delta')
    metrics.update(delta_pcc=p, mse=mse(observed, predicted))
    if x is None:
        notes.append('no_cell_samples')
    else:
        iy, ic, ix = _sample_indices((len(y), len(c), len(x)))
        xs, ys = x[np.ix_(ix, idx)], y[np.ix_(iy, idx)]
        result.update(sample_n=[len(ix), len(iy), len(ic)], observed_sample_sha256=matrix_id(ys))
        metrics.update(energy_l2=energy(xs, ys), kl_sym_log2=math.log2(1 + float(np.round(symkl(xs, ys), 4))),
                       w1_unregularized=w1_paper(xs, ys))
        if metrics['w1_unregularized'] is None:
            notes.append('W1_size_limit_no_approximation')
        if len(x) >= 2:
            predicted_idx = _axis(x, c, top, notes, 'prediction')
            metrics['common_degs_rebuilt'] = len(set(idx) & set(predicted_idx)) / top
        else:
            notes.append('DE_insufficient_support')
    check(all(v is None or math.isfinite(v) for v in metrics.values()), 'nonfinite score')
    return result


def plan(requests, answers):
    """Reject foreign and repeated rows before requesting private data."""
    def by_key(items):
        out = {}
        for row in items:
            check(isinstance(row, dict), 'expected row')
            key = (text(row.get('query_id')), integer(row.get('seed')))
            check(key not in out, 'duplicate query/seed')
            out[key] = row
        return out
    qmap, amap = by_key(requests), by_key(answers)
    check(qmap and amap.keys() <= qmap.keys(), 'empty requests or unexpected predictions')
    pairs = []
    for key, q in qmap.items():
        h = validate_request(q)
        pred = amap.get(key, dict(query_id=key[0], seed=key[1], request_sha256=h,
                                  status='missing', reason='no_return'))
        validate_answer(q, pred, h)
        pairs.append((q, pred))
    return pairs


def summarize(units, returned):
    check(units and 0 <= returned <= len(units), 'invalid denominator')
    coverage, estimates = {}, {}
    for key in METRICS:
        values = [u['metrics'].get(key) for u in units]
        coverage[key] = sum(v is not None for v in values)
        estimates[key] = math.fsum(values) / len(values) if coverage[key] == len(values) else None
    return dict(expected=len(units), returned=returned, ok=sum(u['status'] == 'ok' for u in units),
                evaluable_delta_pcc=coverage['delta_pcc'], evaluable=coverage, estimates=estimates)


def batch(requests, controls, truths, answers, *, budget_id='test', top=100):
    """Plans may span datasets. Never pool incomparable datasets in a numeric estimate."""
    pairs = plan(requests, answers)
    check(set(truths) == {validate_request(q) for q, _ in pairs}, 'truth key set mismatch')
    units = [score(q, controls[q['control_sha256']], truths[p['request_sha256']], p,
                   budget_id=budget_id, top=top) for q, p in pairs]
    stats = summarize(units, len(answers))
    if len({(q['dataset'], q['data_sha256'], q['split_sha256'], q['seed']) for q, _ in pairs}) > 1:
        del stats['estimates']
    return dict(units=units, **stats)
