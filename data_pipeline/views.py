"""Custodian-only sci-Plex v2 view construction. The v1 driver stays byte-frozen.

The migration gate compares **every** output with the archived task commitments.
New builds have their own code identity; they never replace the archived manifest.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.sciplex import TASKS, protocol
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import GENERATION, check, digest, validate_inputs
from .sciplex import DevelopmentViews
from .splits import checked_folds

SOURCE = 'sci-Plex 3 (chemCPA Zenodo 24660655), GEO GSM4150378, independent rep2'


def _delta(row):
    return (np.asarray(row['observed']) - row['baseline']).tolist()


def _member(row):
    keys = ('scaffold_id', 'parent_id', 'replicate_group', 'cell_id', 'context_id')
    return dict({key: row[key] for key in keys}, record_sha256=digest(row))


def _roles(folds):
    # Freeze membership by scaffold, never by an observed score.
    ordered = sorted({r['scaffold_id'] for r in folds['test']}, key=lambda key: digest(['roles', key]))
    references = set(ordered[::2])
    library, bins = defaultdict(list), defaultdict(list)
    for row in folds['train']:
        bins[row['context_id']].append(np.linalg.norm(_delta(row)))
    for row in folds['test']:
        if row['replicate'] == 'rep2' and row['scaffold_id'] in references:
            library[row['context_id']].append(row)
    return references, library, bins


def _rows(task, test, infer, roles):
    references, library, bins = roles
    private, public, assessments = [], [], []
    matched = defaultdict(list)
    forward = task == 'perturbation_prediction'
    doses = infer['retrieval_doses'] if task == 'phenotype_retrieval' else [infer['generation_dose']]
    for row in test:
        if not forward and (row['replicate'] != 'rep1' or row['scaffold_id'] in references
                            or row['dose_nm'] not in doses):
            continue
        uid = digest(['record', task, row['treatment_ids_sha256']])[:24]
        ctx = row['context_id']
        truth = dict(query_id=uid, **_member(row))
        view = dict(query_id=uid, baseline=row['baseline'], dose_nm=row['dose_nm'], time_h=row['time_h'])
        if forward:
            truth.update(baseline=row['baseline'], observed=row['observed'])
            view['smiles'] = row['parent_id']
        else:
            truth['target'] = view['target'] = _delta(row)
            if task == 'phenotype_retrieval':
                truth['library'] = [dict(context_id=ctx, parent_id=c['parent_id'], replicate_group=c['replicate_group'],
                                         endpoint_source=SOURCE, evidence_type='independent_measurement',
                                         response=_delta(c)) for c in library[ctx]]
                view['library'] = sorted(c['parent_id'] for c in library[ctx])
            elif task == 'conditional_generation':
                truth['signal_bin'] = 'high' if np.linalg.norm(truth['target']) >= np.median(bins[ctx]) else 'low'
                matched[ctx, truth['signal_bin']].append((truth, view))
            else:
                assessments.extend(dict(query_id=uid, parent_id=c['parent_id'], measured=_delta(c))
                                   for c in library[ctx])
        private.append(truth)
        public.append(view)
    for pairs in matched.values():
        if len(pairs) > 1:
            for (truth, view), (other, _) in zip(pairs, pairs[1:] + pairs[:1]):
                truth['mismatch_id'] = view['mismatch_id'] = other['query_id']
    return private, public, assessments


def _task_files(task, config, folds, roles, header):
    panel = header['panel']
    rule = protocol(config, task, len(panel))
    private, views, results = _rows(task, folds['test'], config['inference'], roles)
    truth = dict(task=task, queries=private, **header)
    _, tokens = validate_inputs(rule, truth)
    public = dict(protocol=rule, bindings=tokens, queries=views, fit_sha256=digest(folds['train']),
                  model_panel_sha256=digest(panel), config_sha256=digest(config))
    files = {'public.json': public, 'private/truth.json': truth, 'protocol.json': rule}
    if task in GENERATION:
        assess = dict(task=task, chemistry_version=config['rdkit'], results=results, **tokens)
        if task == 'population_search':
            assess['measurement_source'] = SOURCE
        else:
            assess['evaluator_sha256'] = rule['evaluator_sha256']
        files['private/assessments.json'] = assess
    record = dict(queries=len(views), groups=len({q['scaffold_id'] for q in private}),
                  public_sha256=digest(public), truth_sha256=digest(truth),
                  assessments_sha256=digest(assess) if task in GENERATION else None, **tokens)
    return files, record


def rebuild(lab, out=None):
    """No writes by default. Explicit output must be a new, separate directory."""
    archived = DevelopmentViews(lab.paths.root())
    cohort = lab.data.resolve('sciplex_v1')
    config = load(lab.paths.resolve('configs/experiments/sciplex_scaffold.json'))
    check(digest(config) == archived.manifest['config_sha256'], 'wrong view configuration')
    creation = load(cohort / 'config.json')
    check(all(creation[k] == v for k, v in config.items() if k not in ('fit', 'version')),
          'data or inference contract changed')
    if out is not None:
        out = Path(out).resolve()
        check(not out.is_relative_to(cohort) and not out.is_relative_to(archived.directory),
              'do not write into the frozen inputs')
        if out.exists():
            raise FileExistsError(out)
    folds, _ = checked_folds(cohort, lab.data.describe('sciplex_v1')['sha256'], include_test=True)
    roles = _roles(folds)
    header = dict(split_id=config['version'], panel=load(cohort / 'fit/panel.json'),
                  source='sci-Plex 3 / Zenodo 24660655', training=list(map(_member, folds['train'])),
                  validation=list(map(_member, folds['validation'])))
    records, pending = {}, {}
    for task in TASKS:
        files, record = _task_files(task, config, folds, roles, header)
        check(record == archived.manifest['tasks'][task], f'view contract drift: {task}')
        for name, payload in files.items():
            check(digest(payload) == file_hash(archived.directory / task / name), f'view drift: {task}/{name}')
            if out is not None:
                pending[out / task / name] = payload
        records[task] = record
    check(records == archived.manifest['tasks'], 'unexpected archived tasks')
    if out is not None:
        sources = ('data_pipeline/views.py', 'data_pipeline/splits.py', 'data_pipeline/sciplex.py',
                   'benchmarks/sciplex.py', 'src/pddgen/evaluation/validation.py',
                   'src/pddgen/evaluation/chemistry.py', 'src/pddgen/data/artifacts.py')
        identity = digest({path: file_hash(lab.paths.resolve(path)) for path in sources})
        # Validate the complete view set before publishing even the first private file.
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for path, payload in pending.items():
            save(path, payload)
        save(out / 'manifest.json', dict(code_sha256=identity, config_sha256=digest(config), tasks=records))
    return {task: entry['queries'] for task, entry in records.items()}
