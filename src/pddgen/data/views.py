"""Evaluation-side split preparation. Only public.json goes to the predictor.

The private test record for each treated population is never opened by the
training or prediction commands. Targets and candidates use distinct replicates.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .artifacts import save, source_hash
from ..evaluation import digest
from ..evaluation.cli import load
from ..evaluation.validation import GENERATION, check, validate_inputs
from ..training.fit import audit_folds


def delta(r):
    return (np.asarray(r['observed']) - r['baseline']).tolist()


def member(r):
    return {**{k: r[k] for k in ('scaffold_id', 'parent_id', 'replicate_group', 'cell_id', 'context_id')},
            'record_sha256': digest(r)}


def make_views(cohort: Path, config, out: Path):
    audit = load(cohort / 'audit.json')
    creation = load(cohort / 'config.json')
    check(all(creation[k] == v for k, v in config.items() if k not in ('fit', 'version')),
          'data or inference contract changed')
    panel = load(cohort / 'fit/panel.json')
    folds = {key: load(cohort / f'{side}/{key}.json') for key, side in (
        ('train', 'fit'), ('validation', 'fit'), ('test', 'private'))}
    for k, rows in folds.items():
        check(digest(rows) == audit[k]['records_sha256'], 'cohort digest mismatch')
    audit_folds(folds)
    train, val, test = folds['train'], folds['validation'], folds['test']
    check(config['status'] == 'development', 'this adapter cannot approve formal protocols')
    infer = config['inference']
    version = config['version']
    out.mkdir(exist_ok=False, parents=True)
    # Stable partitions for role separation, not a choice by activity or label availability.
    ordered = sorted({r['scaffold_id'] for r in test}, key=lambda x: digest(['roles', x]))
    reference_scaffolds = set(ordered[::2])
    library = defaultdict(list)
    bins = defaultdict(list)
    for r in train:
        bins[r['context_id']].append(np.linalg.norm(delta(r)))
    for r in test:
        if r['replicate'] == 'rep2' and r['scaffold_id'] in reference_scaffolds:
            library[r['context_id']].append(r)
    src = 'sci-Plex 3 (chemCPA Zenodo 24660655), GEO GSM4150378, independent rep2'
    header = dict(split_id=version, panel=panel, source='sci-Plex 3 / Zenodo 24660655',
                  training=[member(r) for r in train], validation=[member(r) for r in val])
    results = {}
    for task in ('perturbation_prediction', 'phenotype_retrieval', 'conditional_generation', 'population_search'):
        prot = dict(task=task, status='development', protocol_version=version, split_id=version,
                    split_kind='unseen_scaffold', group_by='scaffold_id', seeds=infer['seeds'],
                    minimum_coverage=infer['minimum_coverage'])
        if task == 'perturbation_prediction':
            prot.update(representation='paired_expression')
        elif task == 'phenotype_retrieval':
            prot.update(unique_top_k=infer['retrieval_top_k'], score_direction='higher', retrieval_mode='discovery')
        else:
            prot.update(unique_top_k=infer['top_k'], attempts_per_query=infer['attempts'],
                        scoring_calls_per_query=infer['calls'], chemistry='rdkit', chemistry_version=config['rdkit'])
            if task == 'conditional_generation':
                prot.update(calibrated=False, evaluator_sha256=digest('no calibrated evaluator'))
            else:
                prot.update(assay_top_k=infer['assay_top_k'], weights=[1/len(panel)]*len(panel),
                            scales=[1]*len(panel), tolerances=[None]*len(panel), epsilon=infer['epsilon_rmse'])
        private, views, assessments = [], [], []
        matched = defaultdict(list)
        for r in test:
            if task != 'perturbation_prediction':
                if r['replicate'] != 'rep1' or r['scaffold_id'] in reference_scaffolds:
                    continue
                doses = infer['retrieval_doses'] if task == 'phenotype_retrieval' else [infer['generation_dose']]
                if r['dose_nm'] not in doses:
                    continue
            qid = digest(['record', task, r['treatment_ids_sha256']])[:24]
            ctx = r['context_id']
            q = dict(query_id=qid, **member(r))
            vis = dict(query_id=qid, baseline=r['baseline'], dose_nm=r['dose_nm'], time_h=r['time_h'])
            if task == 'perturbation_prediction':
                q.update(baseline=r['baseline'], observed=r['observed'])
                vis.update(smiles=r['parent_id'])
            else:
                q['target'] = vis['target'] = delta(r)
                if task == 'phenotype_retrieval':
                    q['library'] = [dict(context_id=ctx, parent_id=c['parent_id'], replicate_group=c['replicate_group'],
                                         endpoint_source=src, evidence_type='independent_measurement', response=delta(c))
                                    for c in library[ctx]]
                    vis['library'] = sorted(c['parent_id'] for c in library[ctx])
                elif task == 'conditional_generation':
                    q['signal_bin'] = 'high' if np.linalg.norm(q['target']) >= np.median(bins[ctx]) else 'low'
                    matched[ctx, q['signal_bin']].append((q, vis))
                else:
                    assessments.extend(dict(query_id=qid, parent_id=c['parent_id'], measured=delta(c))
                                       for c in library[ctx])
            private.append(q)
            views.append(vis)
        for pairs in matched.values():
            if len(pairs) > 1:
                for (q, vis), (other, _) in zip(pairs, pairs[1:] + pairs[:1]):
                    q['mismatch_id'] = vis['mismatch_id'] = other['query_id']
        truth = dict(task=task, queries=private, **header)
        _, tokens = validate_inputs(prot, truth)
        public = dict(protocol=prot, bindings=tokens, queries=views, fit_sha256=digest(train),
                      model_panel_sha256=digest(panel), config_sha256=digest(config))
        root = out / task
        save(root / 'public.json', public)
        save(root / 'private/truth.json', truth)
        save(root / 'protocol.json', prot)
        if task in GENERATION:
            assess = dict(task=task, chemistry_version=config['rdkit'], results=assessments, **tokens)
            if task == 'population_search':
                assess['measurement_source'] = src
            else:
                assess['evaluator_sha256'] = prot['evaluator_sha256']
            save(root / 'private/assessments.json', assess)
        results[task] = dict(queries=len(views), groups=len({q['scaffold_id'] for q in private}),
                             public_sha256=digest(public), truth_sha256=digest(truth),
                             assessments_sha256=digest(assess) if task in GENERATION else None,
                             **tokens)
        print(task, results[task]['queries'], results[task]['groups'])
    save(out / 'manifest.json', dict(code_sha256=source_hash('data/sciplex.py','data/views.py'),
                                     config_sha256=digest(config), tasks=results))
