"""Post-hoc paired contrasts to the same frozen context-only arm, not a new fit."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.benchmarks.drug_blind import cluster_ci
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check

AUDIT = ROOT / 'reports/baseline_suite_v1_audit.json'
SOURCE = '03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157'
TARGET = ROOT / 'reports/baseline_suite_v1_contrasts.json'
DPB = ROOT / 'runs/baseline_dpb_v1'
FIELDS = {'PCC_DEG': 'common_pcc', 'PCC_within': 'within', 'auxiliary_cosine5': 'cosine5'}
METHODS = ('PDDGen', 'NoDrug', 'StructureTransfer', 'XPert', 'MLP', 'TranSiGen',
           'DeepCE', 'MultiDCP', 'MeanAll', 'MeanCell')


def compute():
    check(file_hash(AUDIT) == SOURCE, 'wrong audit; this report is for the original sealed run only')
    audit = load(AUDIT)

    def verified(path):
        check(file_hash(path) == audit['sha256'][path.relative_to(ROOT).as_posix()], 'changed evidence')
        return path

    def fold(name, f):
        with np.load(verified(DPB / name / f'fold{f}.npz'), allow_pickle=False) as z:
            return {k: z[k] for k in ('row', 'drug', 'unit', 'query', *FIELDS.values())}

    ref = [fold('NoDrug', f) for f in range(5)]
    ids = np.concatenate([v['drug'] for v in ref])
    check(len(ids) == 78453 and len(np.unique(ids)) == sum(len(np.unique(v['drug'])) for v in ref) == 8276,
          'bad drug clusters or fold overlap')
    check(sum(len(v['query']) for v in ref) == 4058, 'bad retrieval denominator')
    results = {}
    for name in METHODS:
        s = load(verified(DPB / name / 'summary.json'))
        check(s['scale'] == 'canonical_delta', 'non-comparable scale')
        parts = {metric: [] for metric in FIELDS}
        for f, control in enumerate(ref):
            model = fold(name, f)
            check(all(np.array_equal(model[k], control[k]) for k in ('row', 'drug', 'unit', 'query')),
                  f'bad pairing: {name}, fold {f}')
            clusters = {'PCC_DEG': control['drug'], 'PCC_within': control['unit'][:, 1],
                        'auxiliary_cosine5': control['drug'][control['query']]}
            for metric, field in FIELDS.items():
                delta = model[field].astype('f8') - control[field]
                check(delta.shape == clusters[metric].shape and np.isfinite(delta).all(), 'unpaired rows')
                check(abs(model[field].mean() - s['diagnostic'][metric]['folds'][f]) < 1e-12,
                      'per-fold score mismatch')
                parts[metric].append((clusters[metric], delta))
        results[name] = {}
        for metric, samples in parts.items():
            diffs = [float(v.mean()) for _, v in samples]
            results[name][metric] = dict(folds=diffs, estimate=float(np.mean(diffs)),
                                         ci95=cluster_ci(samples, seed=0, draws=2000))
            # The archived contrast is PDDGen minus the named method; only NoDrug
            # has the same orientation and the same anchoring arm as the first row.
            if name == 'PDDGen':
                previous = load(verified(DPB / 'NoDrug/summary.json'))['pddgen_minus_reference'][metric]
                check(all(np.allclose(previous[k], results[name][metric][k], rtol=0., atol=1e-12)
                          for k in ('estimate', 'ci95')), 'reference CI mismatch')
    return dict(source_audit=SOURCE, design='post hoc; method minus NoDrug; fixed five-fold drug clusters',
                seed=0, draws=2000, retraining_uncertainty=False, paired=results)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if not args.check:
        check(not TARGET.exists(), 'refuse to replace a previous comparison')
    result = compute()
    if args.check:
        check(load(TARGET) == result, 'contrast replay mismatch')
    else:
        save(TARGET, result)
    print('verified', len(result['paired']), 'methods; artifact:', file_hash(TARGET))
    print('StructureTransfer - NoDrug', result['paired']['StructureTransfer'])
