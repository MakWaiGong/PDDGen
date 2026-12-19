"""Reconstruct a published five-fold split AND require exact official identity matches."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .artifacts import file_hash, save, source_hash
from ..evaluation.chemistry import describe_smiles
from ..evaluation.cli import load
from ..evaluation.validation import check, digest


def fold_roles(drugs, seed):
    unique = pd.unique(drugs).copy()
    np.random.RandomState(seed).shuffle(unique)
    table = {d: i for i, part in enumerate(np.array_split(unique, 5)) for d in part}
    return np.array([table[d] for d in drugs], dtype=np.int8)


def members(side, fold):
    test, valid = side == fold, side == (fold+1) % 5
    return tuple(np.flatnonzero(x) for x in (~(test | valid), valid, test))


def read_column(group, key):
    item = group[key]
    if isinstance(item, h5py.Group):
        code = item['codes'][:]
        check(code.min() >= 0, 'missing categorical ID')
        return item['categories'][:].astype(str)[code]
    return item[:].astype(str)


def verify_splits(official, config, obs):
    check(len(obs) == obs.sample_id.nunique() == 78453 and obs.drug_id.nunique()==8276 and
          obs.cell_id.nunique()==164, 'unexpected identities')
    group = fold_roles(obs.drug_id.to_numpy(), config['split_seed'])
    check(len(config['fold_ids_sha256']) == 5 and config['folds']==list(range(5)), 'need five folds')
    for f, sha in enumerate(config['fold_ids_sha256']):
        path = official / f'split131419_fold{f}.csv'
        check(file_hash(path)==sha, f'wrong identity file: {f}')
        frame = pd.read_csv(path)
        check(frame[list(obs)].equals(obs), f'changed row order or IDs: {f}')
        expected = np.where(group == f, 'test', np.where(group == (f+1)%5, 'valid', 'train'))
        check(np.array_equal(frame.split.to_numpy(), expected), f'split mismatch: {f}')
        check(int((group==f).sum()) == config['test_rows'][f], 'fold size mismatch')
    genes = official / 'gene_order.csv'
    check(file_hash(genes) == config['gene_order_sha256'], 'wrong gene order file')
    gene_columns = pd.read_csv(genes)
    check(np.array_equal(gene_columns.to_numpy(), np.column_stack([np.arange(978)]*2)), 'bad gene index')
    return group


def _matrix_to_disk(source, path):
    check(source.shape==(78453,978), 'unexpected public matrix dimensions')
    with path.open('xb') as f:
        np.lib.format.write_array_header_2_0(f, dict(descr='<f4', fortran_order=False, shape=source.shape))
        for pos in range(0,len(source),2048):
            block = np.asarray(source[pos:pos+2048], dtype='<f4')
            check(np.isfinite(block).all(), 'missing assay value')
            f.write(block.tobytes())


def _aliases(standard, drugs, group):
    from rdkit import rdBase
    with rdBase.BlockLogs():
        info = {key: describe_smiles(standard[key]) for key in set(drugs)}
    parents = {key: (row['parent_id'] if row else None) for key,row in info.items()}
    side = dict(zip(drugs, group))
    clean = np.zeros(len(drugs), dtype=bool)
    audit = []
    for f in range(5):
        prior = {p for key,p in parents.items() if side[key]!=f and p is not None}
        assessed = [d for d in parents if side[d]==f]
        keep = {d for d in assessed if parents[d] is not None and parents[d] not in prior}
        clean |= (group==f) & np.isin(drugs,list(keep))
        audit.append(dict(fold=f, drugs=len(assessed), unresolved=sum(parents[d] is None for d in assessed),
                          parent_overlap=sum(parents[d] in prior for d in assessed), clean_drugs=len(keep)))
    return clean, audit


def prepare(raw: Path, official: Path, config, out: Path):
    meta = load(raw / 'source.json')
    check(meta['md5']==config['release_md5'], 'wrong public archive')
    h5, table = 'l1000_sdst_78453.h5ad', 'l1000_sdst_drugs_info_8432.csv'
    for name,key in ((h5,'matrix_sha256'), (table,'structures_sha256')):
        check(file_hash(raw/name)==meta['files'][name]==config[key], 'raw data mismatch')
    mapping = pd.read_csv(raw/table,keep_default_na=False,usecols=['pert_id','standard_smiles','drug_node_idx'])
    node = mapping.drop_duplicates(['pert_id','drug_node_idx'])
    check(node.pert_id.is_unique, 'conflicting drug ID mapping')
    structure = mapping.drop_duplicates(['drug_node_idx','standard_smiles'])
    check(structure.drug_node_idx.is_unique and structure.standard_smiles.is_unique, 'ambiguous structures')
    strings = structure.set_index('drug_node_idx').standard_smiles.to_dict()
    with h5py.File(raw/h5, 'r') as file:
        rows = file['obs']
        for key, value in dict(pert_dose='10.0', pert_dose_unit='uM', pert_time='24.0',
                               pert_time_unit='h', pert_type='trt_cp').items():
            check((read_column(rows, key) == value).all(), 'not the fixed-dose, fixed-time protocol')
        drugs = rows['pert_idx'][:].astype(np.int64)
        lines = read_column(rows,'cell_idx').astype(np.int64)
        ids = read_column(rows,rows.attrs['_index'])
        pert = read_column(rows,'pert_id')
        cell = read_column(rows,'cell_iname')
        check(all(s==f'{c}:{p}:24 h:10.0' for s,c,p in zip(ids,cell,pert)), 'dose/time or IDs differ')
        check(np.array_equal(node.set_index('pert_id').drug_node_idx.reindex(pert).to_numpy(),drugs), 'mismatched structure')
        obs = pd.DataFrame(dict(sample_id=ids,drug_id=drugs,cell_id=lines))
        group = verify_splits(official, config, obs)
        genes = read_column(file['var'],'gene_symbol').tolist()
        check(len(genes)==978, 'panel size')
        smiles = np.asarray([strings[d] for d in drugs])
        check(all(0<len(s)<=config['model']['max_length'] and s.isascii() and ' ' not in s for s in set(smiles)),
              'unencodable structure')
        clean, audit = _aliases(strings,drugs,group)
        out.mkdir(exist_ok=False, parents=True)
        _matrix_to_disk(file['obsm/X_ctl'], out/'controls.npy')
        _matrix_to_disk(file['X'], out/'treated.npy')
    with (out/'public.npz').open('xb') as f:
        np.savez(f, drugs=drugs, lines=lines, group=group, ids=ids, smiles=smiles, clean=clean)
    hashes = {name:file_hash(out/name) for name in ('controls.npy','treated.npy','public.npz')}
    receipt = dict(config=config, source=meta, genes=genes, panel_sha256=digest(genes),
                   data_sha256=hashes, alias_audit=audit, split_ids_sha256=digest(ids.tolist()),
                   adapter_sha256=source_hash('data/drug_blind.py'))
    save(out/'receipt.json',receipt)
    print('All published identities matched:',len(ids), 'audit:',audit,flush=True)


def read_prepared(root):
    receipt = load(root / 'receipt.json')
    for key in ('controls.npy','treated.npy','public.npz'):
        check(file_hash(root/key) == receipt['data_sha256'][key], 'changed array: '+key)
    with np.load(root/'public.npz',allow_pickle=False) as z:
        arrays = {key:z[key] for key in z.files}
    arrays['control'] = np.load(root/'controls.npy',mmap_mode='r',allow_pickle=False)
    arrays['treated'] = np.load(root/'treated.npy',mmap_mode='r',allow_pickle=False)
    return arrays,receipt
