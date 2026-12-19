"""Offline readouts of one locked HuH-7 case. No training, sampling or drug proposals.

Run ``predict`` (public inputs only), then ``score --expected <printed sha256>``.
Only zero-based positions in the original library and attempt numbers leave the replay.
"""
import argparse
import hashlib
import io
import random
import sys
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.benchmarks.hcc import StructuralLedger
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation import bindings, digest
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version, tanimoto
from pddgen.evaluation.cli import load
from pddgen.evaluation.disease_screening import DiseaseScreening
from pddgen.evaluation.metrics import Score, cosine, pearson, spearman
from pddgen.evaluation.validation import check, identifiers, vector

INDEX = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'
CASE = 'data/processed/hcc_external_v1/'
OLD = 'runs/hcc_external_v1/'
TRAIN = 'runs/drug_blind_v1/'
WEIGHT = TRAIN + 'fold0/full/best.pt'
DEST = ROOT / 'runs/baseline_hcc_v1'
KEYS = ('enrichment_at_k', 'hit_rate_at_k', 'sensitivity_auroc', 'selectivity_spearman')
SPEC = {
    'model': 'Frozen fold-0 PDDGen negative RMSE on 164 signed genes; reference only.',
    'reverse_pearson': 'Pearson with reversed unit signs on the 164 shared genes only.',
    'reverse_spearman': 'Midrank Spearman on the same 164 signed genes.',
    'reverse_cosine': 'Cosine on the same 164 signed genes.',
    'bidirectional_ks': 'Unweighted signed KS on all 978 predicted genes: half (ES for positive target minus ES for negative target); equal signs give zero. Not original RGES/GPS.',
    'random_gene_list': 'Uniform 164 distinct positions out of 978, keeping 107 negative and 57 positive signs; negative RMSE. Size/sign matched only, not expression matched.',
    'structure_centrality': 'Mean Morgan radius-2, 2048-bit Tanimoto to the other 61 public members. Fixed scores before exclusion; no response input.',
    'random': 'Original seeded random scores, checked by regeneration in frozen library order.',
}


def locked_inputs():
    index = ROOT / 'reports/run_index.json'
    check(file_hash(index) == INDEX, 'unrecognized v1 run index')
    hashes = load(index)['sha256']
    paths = [CASE+'manifest.json', OLD+'predictions.json', TRAIN+'plan.json',
             TRAIN+'fold0/full/fit.json', 'configs/experiments/hcc_external.json']
    paths.extend(k for k in hashes if k.startswith('src/pddgen/') and k.endswith('.py'))
    check(all(file_hash(ROOT / k) == hashes[k] for k in paths), 'changed v1 input or source')
    public, manifest, pred = (load(ROOT / name) for name in (CASE+'public.json', *paths[:2]))
    check(digest(public) == manifest['public'] == pred['public'], 'wrong public case')
    cfg = public['config']
    check(cfg == load(ROOT / 'configs/experiments/hcc_external.json') and cfg['checkpoint_fold'] == 0,
          'protocol mismatch')
    check(rdkit_version() == public['chemistry'], 'different chemistry')
    check(len(identifiers(public['library'])) == 62 and set(public['library']) == pred['scores'].keys(),
          'incomplete library')
    check(len(public['baseline']) == 978 and len(set(public['indices'])) == len(public['indices']) == 164
          and public['target'].count(-1.) == 107 and public['target'].count(1.) == 57, 'wrong panel')
    check(pred['protocol'] == dict(task='disease_generation', unique_top_k=cfg['top_k'],
                                  attempts_per_query=cfg['attempts'], scoring_calls_per_query=cfg['score_calls']),
          'wrong generation budget')
    check(pred['attempts'].keys() == set(map(str, cfg['seeds'])), 'wrong seed set')
    return hashes, public, manifest, pred


def response(public, pred, hashes):
    """Recover only the shared response tensor from the hash-pinned local checkpoint."""
    import torch
    from pddgen.training.drug_blind import WideContext, runtime

    plan, meta = (load(ROOT / (TRAIN+k)) for k in ('plan.json', 'fold0/full/fit.json'))
    check(plan['dataset_sha256'] == public['dataset_sha256'] and not meta['no_action'], 'wrong arm')
    blob = (ROOT / WEIGHT).read_bytes()
    check(hashlib.sha256(blob).hexdigest() == hashes[WEIGHT] == pred['model_sha256'] == meta['model_sha256'],
          'untrusted checkpoint')
    torch.set_num_threads(1)
    env = runtime('cpu', plan['config']['training_seed'])
    env.update(threads=torch.get_num_threads(), numpy=np.__version__)
    net = WideContext(plan['config'])
    net.load_state_dict(torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True))
    net.eval()
    with torch.no_grad():
        baseline = torch.tensor([public['baseline']], dtype=torch.float32)
        context = net.context(baseline, baseline.new_tensor([[10000, 24]]))[1]
        delta = net.response(context, net.encode_parents(public['library']))
        signal = delta[:, public['indices']]
        score = -np.sqrt((signal - baseline.new_tensor(public['target'])).square().mean(1).numpy())
    # The original inference was GPU float32. Do not reuse reconstructed signals after drift.
    original = np.array([pred['scores'][k] for k in public['library']])
    check(delta.shape == (62, 978) and torch.isfinite(delta).all().item(), 'invalid replay tensor')
    error = float(np.max(np.abs(score - original)))
    check(error <= 1e-5, 'negative RMSE replay mismatch')
    changed = np.count_nonzero(np.argsort(-score, kind='stable') != np.argsort(-original, kind='stable'))
    return delta.numpy().astype(np.float64), dict(environment=env, max_abs_score_error=error,
                                                  rank_positions_changed=int(changed), tolerance=1e-5,
                                                  weights_only=True, n=62)


def signed_ks(signal, members):
    """Signed hit-minus-miss CDF extremum, evaluated only after complete tie blocks."""
    n, size = len(signal), len(members)
    check(0 < size < n and len(set(members)) == size and min(members) >= 0 and max(members) < n,
          'invalid KS set')
    order = np.argsort(-signal, kind='stable')
    hit = np.zeros(n, dtype=np.int64)
    hit[members] = 1
    # Integer numerators avoid tiny spurious extrema for a flat profile.
    walk = n * np.cumsum(hit[order]) - size * np.arange(1, n+1)
    ends = np.r_[np.diff(signal[order]) != 0, True]
    hi, lo = int(walk[ends].max()), int(walk[ends].min())
    return (hi if hi > -lo else lo if hi < -lo else 0) / (size * (n-size))


def readouts(delta, indices, target):
    """No sensitivity, training-membership flags or observed effective drugs as inputs."""
    signs = np.asarray(target)
    check(delta.ndim == 2 and np.isfinite(delta).all() and len(indices) == len(target) == len(set(indices))
          and set(target) == {-1, 1} and min(indices) >= 0 and max(indices) < delta.shape[1], 'bad panel')
    pos, neg = (np.asarray(indices)[signs == s] for s in (1, -1))
    scores = {k: [] for k in ('reverse_pearson','reverse_spearman','reverse_cosine','bidirectional_ks')}
    for row in delta:
        masked = row[indices].tolist()
        for name, func in [('reverse_pearson', pearson), ('reverse_spearman', spearman), ('reverse_cosine', cosine)]:
            value = func(masked, target)
            check(value is not None, 'undefined correlation; do not backfill')
            scores[name].append(float(value))
        a, b = signed_ks(row, pos), signed_ks(row, neg)
        scores['bidirectional_ks'].append((a-b)/2 if a*b < 0 else 0.)
    return scores


def order_only(attempts, k):
    """The prior ledger has no adaptive proposals. Discard its target-based ranks."""
    result, count = [], 0
    for i, original in enumerate(attempts, 1):
        check(original['attempt_id'] == i and original['status'] in ('ok','invalid','decode_failed','duplicate'),
              'ambiguous prior order or score-dependent filtering')
        item = dict(original, score_calls=0)
        item.pop('rank', None)
        if item['status'] == 'ok' and count < k:
            count += 1
            item['rank'] = count
        result.append(item)
    return result


def predict(out):
    hashes, public, manifest, pred = locked_inputs()
    cfg, names = public['config'], public['library']
    delta, replay = response(public, pred, hashes)
    scores = readouts(delta, public['indices'], public['target'])
    scores['model'] = [pred['scores'][key] for key in names]
    fps = [describe_smiles(key)['fingerprint'] for key in names]
    scores['structure_centrality'] = [mean(tanimoto(x, y) for j, y in enumerate(fps) if i != j)
                                      for i, x in enumerate(fps)]
    methods = {key: [dict(seed=None, scores=vals)] for key, vals in scores.items()}
    methods.update(random=[], random_gene_list=[])
    choices = []
    for seed, old in zip(cfg['seeds'], pred['random'], strict=True):
        rng = random.Random(seed)
        check(old == {x: rng.random() for x in names}, 'mismatched random seed')
        methods['random'].append(dict(seed=seed, scores=[old[x] for x in names]))
        ix = np.random.default_rng(seed).choice(delta.shape[1], size=len(public['indices']), replace=False)
        value = -np.sqrt(np.square(delta[:, ix] - public['target']).mean(axis=1))
        methods['random_gene_list'].append(dict(seed=seed, scores=value.tolist(), indices=ix.tolist()))
        attempts = order_only(pred['attempts'][str(seed)][1], cfg['top_k'])
        choices.append(dict(seed=seed, attempt_ids=[x['attempt_id'] for x in attempts if 'rank' in x]))
    check(methods.keys() == SPEC.keys(), 'method set changed')
    payload = dict(index_sha256=INDEX, script_sha256=file_hash(__file__), public=manifest['public'],
                   predictions_sha256=hashes[OLD+'predictions.json'], checkpoint_sha256=hashes[WEIGHT],
                   replay=replay, methods=methods, method_notes=SPEC, unconditional=choices,
                   order='scores follow public.library; attempts are one-based',
                   budget=dict(seeds=cfg['seeds'], top_k=cfg['top_k'], attempts_per_seed=cfg['attempts'],
                               score_call_limit=cfg['score_calls'], screening_n=62))
    save(out/'decisions.json', payload)
    print(file_hash(out/'decisions.json'))


def evaluate_screen(public, private, methods):
    cfg, names = public['config'], public['library']
    check([x['parent_id'] for x in private['library']] == names, 'case library order mismatch')
    p = dict(task='disease_screening', unique_top_k=cfg['top_k'], score_direction='higher',
             sensitivity_threshold=cfg['threshold_log10'], minimum_coverage=cfg['min_coverage'])
    seen = set(private['validation_parents']) | {r['parent_id'] for r in private['training']}
    summary, rankings = {}, {}
    positions = {name: i for i, name in enumerate(names)}
    for part, n in [('complete', 62), ('unseen', 27)]:
        lib = [x for x in private['library'] if part == 'complete' or x['parent_id'] not in seen]
        check(len(lib) == n, 'library denominator changed')
        q = dict(query_id='aggregate', context_id='HuH-7', evidence_type='independent_sensitivity',
                 endpoint_source=cfg['source'], library=lib)
        evaluator = DiseaseScreening(p, {'panel':public['indices']}, {'aggregate':q})
        results, order = {}, {}
        for method, specs in methods.items():
            rows = []
            for spec in specs:
                values = vector(spec['scores'], len(names))
                row = dict(query_id='aggregate', seed=spec['seed'] or 0, status='ok',
                           scores={r['parent_id']:values[positions[r['parent_id']]] for r in lib})
                result = evaluator.score(q, row)
                ranked = evaluator.ranked(q, row, Score())
                ids = [positions[r['parent_id']] for r, _ in ranked]
                check(len(set(ids)) == n and result.values['label_coverage'] == 1., 'missing scores or truth')
                rows.append(dict(seed=spec['seed'], rank_indices=ids, metrics=result.values,
                                 hit_counts=result.fractions['hit_rate_at_k'], audit=result.audit))
            order[method] = rows
            results[method] = {key:mean(r['metrics'][key] for r in rows) for key in KEYS}
        rankings[part] = order
        summary[part] = dict(n=n, positives=sum(r['selectivity'] >= p['sensitivity_threshold'] for r in lib),
                             **results)
    return summary, rankings


def structural(public, private, pred, choices):
    from rdkit import rdBase
    cfg = public['config']
    p = dict(pred['protocol'], chemistry='rdkit', chemistry_version=public['chemistry'])
    q = {'query_id':'aggregate'}
    identity = dict(training=private['training'], queries=[q], panel=public['indices'], split_id=digest(public))
    tokens = bindings(p, identity)
    assessments = dict(task='disease_generation', chemistry_version=public['chemistry'], results=[], **tokens)
    collector = StructuralLedger(p, identity, {'aggregate':q}, assessments, tokens)
    runs = []
    with rdBase.BlockLogs():
        for seed, decision in zip(cfg['seeds'], choices, strict=True):
            prior = pred['attempts'][str(seed)][1]
            source = Score()
            collector.collect(q, prior, source)
            attempts = order_only(prior, cfg['top_k'])
            s = Score()
            top, _ = collector.collect(q, attempts, s)
            check(seed == decision['seed'] and [x.attempt['attempt_id'] for x in top] == decision['attempt_ids'],
                  'unconditional ranks changed')
            check(s.audit['valid'] == source.audit['valid'] and s.audit['unique'] == source.audit['unique'],
                  'changed prior sample')
            runs.append(dict(seed=seed, metrics=s.values, audit=s.audit, reasons=s.reasons,
                             original_calls=source.audit['score_calls'], selected_attempts=decision['attempt_ids']))
    means = {key:mean(r['metrics'][key] for r in runs) if all(r['metrics'][key] is not None for r in runs)
             else None for key in runs[0]['metrics']}
    totals = {key:sum(r['audit'][key] for r in runs) for key in ('attempts','valid','unique','selected','score_calls')}
    return dict(runs=runs, means=means, heldout_module_cosine=None, totals=totals,
                note='Existing independent prior draws; first eligible unique parents in attempt order. No new calls or sampling. Original calls reported separately; structure only.')


def score(out, expected):
    hashes, public, manifest, pred = locked_inputs()
    decisions = out/'decisions.json'
    payload = load(decisions)
    check(digest(payload) == expected == file_hash(decisions), 'changed decisions')
    check(payload['public'] == manifest['public'] and payload['script_sha256'] == file_hash(__file__)
          and payload['index_sha256'] == INDEX and payload['methods'].keys() == SPEC.keys(), 'wrong decision binding')
    # Sensitivity is first read here, in a separate process after the score commitment.
    private = load(ROOT / (CASE+'private.json'))
    check(digest(private) == manifest['private'], 'wrong private case')
    check(file_hash(ROOT / (OLD+'summary.json')) == hashes[OLD+'summary.json'], 'wrong original result')
    old = load(ROOT / (OLD+'summary.json'))
    screen, ranks = evaluate_screen(public, private, payload['methods'])
    for part, result in screen.items():
        original = old['screening'][part]
        check(result['positives'] == original['positives'] and result['n'] == original['n'] and
              all(result[m][k] == original[m][k] for m in ('model','random') for k in KEYS), 'v1 score drift')
    generation = structural(public, private, pred, payload['unconditional'])
    save(out/'rankings.json', dict(decisions_sha256=expected, index_base=0, **ranks))
    summary = dict(evidence='One retrospective aggregate HuH-7 case; shared readouts, not external model reproductions or evidence of disease reversal.',
                   screening=screen, generation={'unconditional_order':generation},
                   replay=payload['replay'], method_notes=SPEC, budget=payload['budget'],
                   original_screen_and_random_verified=True, decisions_sha256=expected,
                   rankings_sha256=file_hash(out/'rankings.json'), run_index_sha256=INDEX,
                   sources={k:hashes[k] for k in (WEIGHT, CASE+'manifest.json', OLD+'predictions.json', OLD+'summary.json',
                                                 TRAIN+'plan.json', 'configs/experiments/hcc_external.json')},
                   unavailable=['No continuous whole disease spectrum or stable, stress-adjusted modules.',
                                'No independent generated-compound response, viability or stress endpoint.'])
    save(out/'summary.json', summary)
    print('Scored', len(SPEC), 'readouts on 62/27; prior attempts:', sum(r['audit']['attempts'] for r in generation['runs']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'score'))
    parser.add_argument('--out', type=Path, default=DEST)
    parser.add_argument('--expected', help='SHA256 returned by predict; mandatory for score')
    args = parser.parse_args()
    if args.stage == 'predict':
        check(not args.out.exists(), 'use a fresh directory')
        predict(args.out)
    else:
        check(bool(args.expected), 'expected decision hash required')
        score(args.out, args.expected)
