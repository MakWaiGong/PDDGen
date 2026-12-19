"""Train-only classical controls on the existing sci-Plex 3 development split.

Run `predict` and `score` in separate processes. Only the second command opens
test measurements or PDDGen predictions. No model checkpoint is deserialized.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
import platform
import random
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.data.artifacts import file_hash, save, source_hash
from pddgen.evaluation import digest, evaluate, export
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version, tanimoto
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import (BINDINGS, check, fields, identifiers, number,
                                         sequence, text, validate_protocol, vector)

FIT = ROOT / 'data/processed/sciplex_v1/fit'
VIEWS = ROOT / 'data/processed/sciplex_views_v2'
ORIGINAL = ROOT / 'runs/sciplex_v2/predictions'
PRED = 'perturbation_prediction'
RETR = 'phenotype_retrieval'
METHODS = {
    PRED: {'structure_1nn': 'Training structure 1NN',
           'structure_5nn': 'Training structure 5NN (uniform)',
           'context_mean': 'Training context mean (parent-balanced)'},
    RETR: {'expression_bridge': 'Training response cosine 1NN -> Tanimoto ranking',
           'structure_cosine': 'Candidate structure 1NN -> predicted response cosine',
           'property_random': 'Random within MW/logP strata matched to expression_bridge'},
}
VISIBLE = {PRED: 'baseline dose_nm time_h smiles', RETR: 'baseline dose_nm time_h target library'}


@lru_cache(maxsize=512)
def chemistry(parent):
    info = describe_smiles(parent)
    check(info and info['parent_id'] == parent and info['scaffold_id'], 'invalid ring parent')
    mol = Chem.MolFromSmiles(parent)
    props = rdMolDescriptors.CalcExactMolWt(mol), rdMolDescriptors.CalcCrippenDescriptors(mol)[0]
    return info['scaffold_id'], set(info['fingerprint']), props


def matched_random(order, strata, seed, qid):
    """Permute identities within each stratum; conserve the bin of every rank.

    The RNG is keyed by the public query ID, as in the existing random control.
    This matches the bridge's selected properties, not the hidden query drug.
    """
    rng = random.Random(int(digest(['stratified', seed, qid])[:16], 16))
    groups = defaultdict(list)
    for name in sorted(order):
        groups[strata[name]].append(name)
    for group in groups.values():
        rng.shuffle(group)
    return [groups[strata[name]].pop() for name in order]


class Atlas:
    """Index train-only parent means for exact dose, time and inferred cell line."""

    def __init__(self, train, genes):
        self.genes = genes
        centers, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
        self.scaffolds = set()
        parents = set()
        for r in sequence(train):
            mol, line = r['parent_id'], r['cell_id']
            scaffold = chemistry(mol)[0]
            check(scaffold == r['scaffold_id'], 'training scaffold mismatch')
            self.scaffolds.add(scaffold)
            parents.add(mol)
            baseline = np.asarray(vector(r['baseline'], genes), dtype=float)
            centers[line].append(baseline)
            key = (line, r['dose_nm'], r['time_h'])
            groups[key][mol].append(np.asarray(vector(r['observed'], genes)) - baseline)
        self.centers = {line: np.mean(centers[line], axis=0) for line in sorted(centers)}
        self.contexts = {}
        for key, samples in groups.items():
            names = sorted(samples)
            delta = np.stack([np.mean(samples[m], axis=0) for m in names])
            self.contexts[key] = names, delta
        self.cuts = np.median([chemistry(m)[2] for m in sorted(parents)], axis=0)
        self.info = dict(rows=len(train), parents=len(parents), scaffolds=len(self.scaffolds),
                         genes=genes, line_centroids=list(self.centers),
                         context_parents=[[*k, len(v[0])] for k, v in sorted(self.contexts.items())],
                         train_parent_medians_monoisotopic_mass_logp=self.cuts.tolist(),
                         properties='Two binary bins each: exact mass and Crippen logP >= training medians',
                         index='Nearest train control centroid by squared L2, exact dose/time; '
                               'average replicate deltas per parent, then equal parent weights',
                         chemistry='Morgan r=2, 2048 achiral bits; Tanimoto; ties by canonical parent',
                         random_control='Shuffle bridge order within property bins; one RNG per protocol seed and query ID')

    def stratum(self, mol):
        return tuple((np.asarray(chemistry(mol)[2]) >= self.cuts).astype(int).tolist())

    @staticmethod
    @lru_cache(maxsize=32768)
    def similarity(a, b):
        return tanimoto(chemistry(a)[1], chemistry(b)[1])

    def predict_one(self, task, q, seed, k=None):
        # The common torch prediction module is deliberately not imported here.
        fields(q, 'query_id ' + VISIBLE[task])
        qid = text(q['query_id'])
        x = np.asarray(vector(q['baseline'], self.genes))
        dose, time = number(q['dose_nm']), number(q['time_h'])
        check(dose > 0 and time > 0, 'invalid query dose or time')
        if task == PRED:
            candidates = [text(q['smiles'])]
        else:
            candidates = sorted(identifiers(q['library']))
            target = np.asarray(vector(q['target'], self.genes))
        for mol in candidates:
            check(chemistry(mol)[0] not in self.scaffolds, 'training scaffold overlap')
        line = min(self.centers, key=lambda c: np.square(x - self.centers[c]).sum())
        key = (line, dose, time)
        trace = dict(query_id=qid, seed=seed, inferred_context=list(key))
        if key not in self.contexts:
            return {}, dict(trace, abstain='missing_training_context')
        names, delta = self.contexts[key]
        sims = np.array([[self.similarity(c, m) for m in names] for c in candidates])
        if task == PRED:
            nearest = np.argsort(-sims[0], kind='stable')[:5]
            trace['nearest'] = [[names[i], float(sims[0, i])] for i in nearest]
            result = {'context_mean': (x + delta.mean(axis=0)).tolist(),
                      'structure_1nn': (x + delta[nearest[0]]).tolist()}
            if len(nearest) == 5:
                result['structure_5nn'] = (x + delta[nearest].mean(axis=0)).tolist()
            else:
                trace['abstain'] = 'insufficient_training_parents'
            return result, trace

        # Real candidate responses are unavailable. Rank *only* public candidates:
        # map target -> train response -> structure, or candidate -> train structure -> response.
        norms, target_norm = np.linalg.norm(delta, axis=1), np.linalg.norm(target)
        if target_norm <= 1e-12 or not np.any(norms > 1e-12):
            return {}, dict(trace, abstain='undefined_cosine')
        cos = np.divide(delta @ target, norms * target_norm, out=np.full(len(names), -np.inf),
                        where=norms > 1e-12)
        anchor = int(cos.argmax())
        bridge = dict(zip(candidates, sims[:, anchor].tolist()))
        order = sorted(candidates, key=lambda m: (-bridge[m], m))
        strata = {m: self.stratum(m) for m in candidates}
        shuffled = matched_random(order, strata, seed, qid)
        scores = {'expression_bridge': bridge,
                  'property_random': {m: -rank for rank, m in enumerate(shuffled)}}
        neighbors = sims.argmax(axis=1)
        if np.isfinite(cos[neighbors]).all():
            scores['structure_cosine'] = dict(zip(candidates, cos[neighbors].tolist()))
        else:
            trace['abstain'] = 'undefined_neighbor_cosine'
        trace.update(anchor=names[anchor], anchor_cosine=float(cos[anchor]),
                     nearest={c: names[i] for c, i in zip(candidates, neighbors)},
                     library_size=len(order), strata=strata, top_k_bridge=order[:k],
                     top_k_random=shuffled[:k], shared_top_k=len(set(order[:k]) & set(shuffled[:k])))
        return scores, trace


def checked(path, expected):
    check(file_hash(path) == expected, f'unexpected artifact: {path.name}')
    return load(path)


def pinned(path):
    index = load(ROOT / 'reports/run_index.json')['sha256']
    return checked(path, index[path.relative_to(ROOT).as_posix()])


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, rdkit=rdkit_version(),
                device='cpu', threads={k: os.environ.get(k) for k in
                                       ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})


def code_hash():
    return digest([file_hash(__file__), source_hash('evaluation/chemistry.py', 'evaluation/validation.py',
                                                    'evaluation/cli.py', 'data/artifacts.py')])


def submit(atlas, public, task, meta):
    fields(public, 'protocol bindings queries fit_sha256 config_sha256 model_panel_sha256')
    p = public['protocol']
    validate_protocol(p, atlas.genes)
    fields(public['bindings'], BINDINGS)
    check(p['task'] == task and p['status'] == 'development' and p['split_kind'] == 'unseen_scaffold'
          and p['group_by'] == 'scaffold_id', 'unexpected track')
    if task == RETR:
        check(p['retrieval_mode'] == 'discovery' and p['score_direction'] == 'higher', 'wrong ranking mode')
    else:
        check(p['representation'] == 'paired_expression', 'wrong representation')
    check(public['fit_sha256'] == meta['train_sha256'] and public['model_panel_sha256'] == meta['panel_sha256']
          and public['bindings']['panel_sha256'] == meta['panel_sha256']
          and public['bindings']['protocol_sha256'] == digest(p)
          and public['config_sha256'] == meta['config_sha256'], 'unbound input')
    bundles = {}
    for method, label in METHODS[task].items():
        bundles[method] = dict(task=task, run_id=f'{task}-{method}', method=label, rows=[],
                               model_sha256=digest([meta, method]), code_sha256=meta['code_sha256'],
                               visible_fields=VISIBLE[task].split(), pretraining='none external',
                               environment=str(meta['environment']), **public['bindings'])
    traces = []
    identifiers([q['query_id'] for q in sequence(public['queries'])])
    for q in public['queries']:
        for seed in p['seeds']:
            results, trace = atlas.predict_one(task, q, seed, p.get('unique_top_k'))
            traces.append(trace)
            for method, bundle in bundles.items():
                row = dict(seed=seed, query_id=q['query_id'], status='ok')
                if method not in results:
                    row.update(status='abstain', failure_code=trace['abstain'])
                else:
                    row['response' if task == PRED else 'scores'] = results[method]
                bundle['rows'].append(row)
    return bundles, traces


def predict(out):
    out.mkdir(exist_ok=False, parents=True)
    manifest = pinned(VIEWS / 'manifest.json')
    audit = pinned(FIT.parent / 'audit.json')
    config = pinned(ROOT / 'configs/experiments/sciplex_scaffold.json')
    check(digest(config) == manifest['config_sha256'] and rdkit_version() == config['rdkit'], 'wrong environment')
    genes = identifiers(load(FIT / 'panel.json'))
    atlas = Atlas(checked(FIT / 'train.json', audit['train']['records_sha256']), len(genes))
    meta = dict(train_sha256=audit['train']['records_sha256'], panel_sha256=digest(genes),
                train_source=str(FIT.relative_to(ROOT).as_posix()) + '/train.json', training=atlas.info,
                config_sha256=digest(config), manifest_sha256=digest(manifest), environment=environment(),
                code_sha256=code_hash(), source='sci-Plex 3 / Zenodo 24660655, GEO GSM4150378',
                methods=METHODS, split_seed=config['split_seed'], inference_seeds=config['inference']['seeds'])
    save(out / 'fit.json', meta)
    stamps = {}
    for task in METHODS:
        record = manifest['tasks'][task]
        public = checked(VIEWS / task / 'public.json', record['public_sha256'])
        check(all(public['bindings'][k] == record[k] for k in BINDINGS.split()), 'wrong task bindings')
        submissions, traces = submit(atlas, public, task, meta)
        for method, bundle in {**submissions, 'trace': traces}.items():
            key = f'predictions/{task}/{method}.json'
            save(out / key, bundle)
            stamps[key] = file_hash(out / key)
        print(task, 'submissions', len(submissions), 'query-seeds per method', len(traces), flush=True)
        del submissions, traces, public, bundle
    save(out / 'locked.json', dict(fit_sha256=digest(meta), files=stamps))


def audit_library(truth):
    """Scoring-side only: confirm that no query or fitting compound can be selected."""
    queries = truth['queries']
    unavailable = truth['training'] + truth.get('validation', []) + queries
    forbidden_scaffolds = {r['scaffold_id'] for r in unavailable}
    forbidden_replicates = {r['replicate_group'] for r in unavailable}
    parents, scaffolds = set(), set()
    for q in queries:
        for item in q['library']:
            mol = item['parent_id']
            scaf = chemistry(mol)[0]
            check(scaf not in forbidden_scaffolds and item['replicate_group'] not in forbidden_replicates,
                  'candidate role overlap')
            parents.add(mol)
            scaffolds.add(scaf)
    return dict(disjoint_candidate_scaffolds=len(scaffolds), distinct_candidates=len(parents),
                library_size_counts=dict(Counter(len(q['library']) for q in queries)))


def score(out):
    manifest = pinned(VIEWS / 'manifest.json')
    original = pinned(ORIGINAL / 'locked.json')
    lock = load(out / 'locked.json')
    meta = checked(out / 'fit.json', lock['fit_sha256'])
    check(digest(manifest) == original['manifest_sha256'] == meta['manifest_sha256'], 'wrong frozen views')
    check(meta['code_sha256'] == code_hash() and meta['methods'] == METHODS, 'implementation changed')
    check(not (out / 'summary.json').exists(), 'results already published')
    result = dict(status='development', scope='sci-Plex 3 unseen scaffold; no external pretraining',
                  fit=meta, lock_sha256=digest(lock), tasks={})
    for task in METHODS:
        spec = manifest['tasks'][task]
        p = checked(VIEWS / task / 'protocol.json', spec['protocol_sha256'])
        truth = checked(VIEWS / task / 'private/truth.json', spec['truth_sha256'])
        full = checked(ORIGINAL / task / 'full.json', original['predictions'][task]['full'])
        def artifact(name):
            key = f'predictions/{task}/{name}.json'
            return checked(out / key, lock['files'][key])
        traces = artifact('trace')
        entry = dict(protocol=p, queries=spec['queries'], groups=spec['groups'], methods={},
                     truth_sha256=spec['truth_sha256'], public_sha256=spec['public_sha256'])
        if task == RETR:
            entry.update(audit_library(truth))
            entry['matched_random_top_k_changes'] = sum('shared_top_k' in r and r['shared_top_k'] < p['unique_top_k']
                                                        for r in traces)
        for method in METHODS[task]:
            reference = artifact(method)
            report, details = evaluate(p, truth, full, reference=reference)
            export(out / 'evaluation' / task / method, report, details)
            primary = entry['primary'] = report['primary_metric']
            model, ref, contrast = [report['results'][label]['strata'][0]['metrics']
                                    for label in ('model', 'reference', 'model_minus_reference')]
            check(ref[primary]['total_queries'] == spec['queries'] and ref[primary]['total_groups'] == spec['groups'],
                  'changed denominators')
            entry['pddgen'] = model[primary]
            entry['methods'][method] = dict(label=reference['method'], metrics=ref,
                    pddgen_minus_reference=contrast[primary], input_sha256=report['input_sha256'],
                    framework_sha256=report['framework_sha256'], prediction_sha256=report['artifact_sha256']['reference'])
            print(task, method, primary, ref[primary]['estimate'], 'n=', ref[primary]['eligible_queries'], flush=True)
            del reference, report, details
        result['tasks'][task] = entry
        del truth, full
    save(out / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict', 'score'])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/baseline_sci_v1')
    args = parser.parse_args()
    check(set(environment()['threads'].values()) == {'1'}, 'use one thread per OMP / MKL / OpenBLAS')
    (predict if args.stage == 'predict' else score)(args.out)
