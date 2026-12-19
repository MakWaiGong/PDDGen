"""Pinned sci-Plex 3 cohort, NOT the LINCS, chemCPA OOD or clinical protocol.

Keep the treatment and control cells separate. No DEGs, pathway annotations,
provided OOD targets, post-treatment QC covariates or inferred genes as features.
"""
from collections import Counter, defaultdict
import json

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..evaluation import digest
from ..evaluation.chemistry import describe_smiles, rdkit_version
from ..evaluation.validation import check
from .artifacts import file_hash, save


def scaffold_split(scaffolds, seed):
    """Prespecified hash permutation, 20% test, 15% validation; never inspect responses."""
    keys = sorted(set(scaffolds), key=lambda s: digest([seed, s]))
    check(None not in keys and len(keys) >= 10, 'missing or too few distinct ring scaffolds')
    n = round(0.20 * len(keys))
    m = n + round(0.15 * len(keys))
    return {s: 'test' if i < n else 'validation' if i < m else 'train' for i, s in enumerate(keys)}


def _crosswalk(obs, design):
    reference = defaultdict(set)
    for item in design.loc[~design.vehicle].drop_duplicates('catalog_number').itertuples():
        # The official table appends optional CX annotations after a space.
        desc = describe_smiles(item.SMILES.split(' ')[0])
        if desc:
            reference[desc['parent_id']].add(item.catalog_number)
    names = obs.loc[obs.control == 0, ['condition', 'SMILES']].drop_duplicates()
    check(names.condition.is_unique and names.SMILES.is_unique, 'ambiguous compound label')
    good, excluded = {}, {}
    for name, smiles in names.itertuples(index=False):
        desc = describe_smiles(smiles)
        if name == 'ENMD-2076':
            excluded[name] = 'merged products'
        elif not desc:
            excluded[name] = 'invalid or multicomponent'
        elif len(reference[desc['parent_id']]) != 1:
            excluded[name] = 'no unique corresponding GEO parent'
        elif desc['scaffold_id'] is None:
            excluded[name] = 'acyclic outside ring-scaffold cohort'
        else:
            good[name] = {k: desc[k] for k in ('parent_id', 'scaffold_id')}
            good[name]['catalog'] = next(iter(reference[desc['parent_id']]))
    check(len({x['parent_id'] for x in good.values()}) == len(good), 'parent collision')
    return good, excluded


def _read(path):
    with h5py.File(path, 'r') as f:
        obs, x = f['obs'], f['X']
        check(x.attrs['encoding-type'] == 'csr_matrix', 'not CSR')
        meta = {}
        for k in 'cell_type batch replicate dose control vehicle condition SMILES'.split():
            a = obs[k][:]
            if k in obs['__categories']:
                check(a.min() >= 0, f'null category: {k}')
                a = obs['__categories'][k].asstr()[:][a]
            meta[k] = a
        ids = obs['index'].asstr()[:]
        records = pd.DataFrame(meta)
        check(len(set(ids)) == len(records), 'duplicate cell ID')
        check(np.array_equal(records.control, records.vehicle) and
              np.array_equal(records.control, (records.dose == 0).astype(int)), 'vehicle mismatch')
        mask = f['var/in_lincs'][:]
        panel = list(f['var/gene_id'].asstr()[:][mask])
        check(len(set(panel)) == len(panel) == 977, 'unexpected intersection panel')
        mat = csr_matrix((x['data'][:], x['indices'][:], x['indptr'][:]), shape=x.attrs['shape'])
        check(mat.shape[0] == len(records) and np.isfinite(mat.data).all(), 'invalid matrix')
        return records, ids, mat[:, mask], panel


def prepare(config, matrix, annotation, out):
    check(config['status'] == 'development' and config['panel'] == 'published_in_lincs', 'wrong track')
    check(rdkit_version() == config['rdkit'], 'chemistry standardization version mismatch')
    for key, path in [('matrix', matrix), ('design', annotation)]:
        check(file_hash(path) == config[key]['sha256'], f'{key} checksum mismatch')
    design = pd.read_csv(annotation, sep='\t')
    obs, ids, mat, panel = _read(matrix)
    parents, excluded = _crosswalk(obs, design)
    seed = config['split_seed']
    split = scaffold_split([x['scaffold_id'] for x in parents.values()], seed)
    part = {name: split[item['scaffold_id']] for name, item in parents.items()}
    folds = {key: [] for key in ('train', 'validation', 'test')}
    census = dict(total_cells=len(obs), panel_size=len(panel), screened_products=len(parents)+len(excluded),
                  rejected=excluded, reasons=dict(Counter(excluded.values())), eligible=len(parents),
                  scaffolds=dict(Counter(split.values())), controls=[], low_count=[], batches=config['batches'])
    # Shared baseline within a fold and experimental stratum, but no shared cells
    # across training/validation/test; controls ordered by a stable ID hash.
    def average(ix):
        return np.asarray(mat[ix].mean(0, dtype=np.float64)).ravel().astype(np.float32).tolist()

    for line, batch in sorted(config['batches'].items()):
        schedule = design.loc[design.cell_type == line]
        check(set(schedule.time_point) == {24}, 'ambiguous treatment time for selected line')
        for rep in ('rep1', 'rep2'):
            subset = obs[(obs.cell_type == line) & (obs.batch == batch) & (obs.replicate == rep)]
            wells = schedule[schedule.replicate == rep]
            check(wells.vehicle.any(), 'no reference controls')
            design_keys = set(zip(wells.catalog_number, wells.dose))
            ctrl = sorted(subset.index[subset.control == 1], key=lambda i: digest([seed, ids[i]]))
            check(len(ctrl) >= 120, 'insufficient vehicle controls')
            pools = dict(zip(folds, np.split(np.asarray(ctrl), [len(ctrl)//2, 3*len(ctrl)//4])))
            base = {key: average(ix) for key, ix in pools.items()}
            for key, ix in pools.items():
                census['controls'].append(dict(line=line, batch=batch, replicate=rep, fold=key,
                                                count=len(ix), ids_sha256=digest(ids[ix].tolist())))
            groups = subset[subset.condition.isin(parents)].groupby(['condition', 'dose'])
            for (name, dose), group in groups:
                info, key = parents[name], part[name]
                check((info['catalog'], dose) in design_keys, 'unmatched design stratum')
                if len(group) < config['minimum_cells']:
                    census['low_count'].append([line, batch, rep, name, int(dose), len(group)])
                    continue
                context = f'{line}:{batch}:24h:{int(dose)}nM'
                rep_group = digest([info['parent_id'], line, dose, 24])
                folds[key].append(dict(**info, cell_id=line, batch=batch, replicate=rep,
                                       context_id=context, replicate_group=rep_group, n_cells=len(group),
                                       treatment_ids_sha256=digest(ids[group.index].tolist()),
                                       dose_nm=float(dose), time_h=24., baseline=base[key],
                                       observed=average(group.index.to_numpy())))
    out.mkdir(parents=True, exist_ok=False)
    for key, rows in folds.items():
        census[key] = dict(rows=len(rows), treated_cells=sum(r['n_cells'] for r in rows),
                           parents=len({r['parent_id'] for r in rows}),
                           scaffolds=len({r['scaffold_id'] for r in rows}), records_sha256=digest(rows))
        side = 'private' if key == 'test' else 'fit'
        save(out / side / (key + '.json'), rows)
    save(out / 'fit/panel.json', panel)
    save(out / 'config.json', config)
    save(out / 'audit.json', census)
    print(json.dumps({k: v for k, v in census.items() if k not in ('controls', 'low_count', 'rejected')}))
