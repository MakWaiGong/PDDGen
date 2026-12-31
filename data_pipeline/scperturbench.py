"""Custodian-only importer for the four approved scPerturBench chemical release files.

The product indexes the original, checksummed release. It is not a new train/test split.
Do not give either the source files or a complete index to a prediction process.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import shutil
import tempfile

from pddgen.contracts.chemical_response import (
    DATASETS, PRODUCT, SPLIT_SOURCE, SPLIT_VERSION, VERSION, matrix_id, split_column, validate_request,
)
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.chemistry import describe_smiles, rdkit_version
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, identifiers, integer
from pddgen.lab.paths import Paths, inside, verified


SOURCE = 'scperturbench/zenodo_14638780'
SPECS = 'benchmarks/splits/chemical_generalization_v1/' + SPLIT_VERSION


def _rows(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def sources(paths):
    """Verify the archive itself separately from the derived split index."""
    root = paths.resolve('benchmarks/manifests/' + SOURCE)
    inventory = _rows(root / 'inventory.csv')
    release = _rows(root / 'release.csv')
    records = {r['dataset']: r for r in inventory}
    claims = {r['file']: r for r in release}
    check(len(inventory) == len(release) == len(claims) == 4 and set(records) == set(DATASETS),
          'unexpected source scope')
    for name, entry in records.items():
        filename = name + '.h5ad.gz'
        check(entry['file'] == filename and claims[filename]['md5'] == entry['md5'], 'release identity')
        receipt = load(root / 'receipts' / (filename + '.json'))
        check(receipt['sha256'] == entry['sha256'] and receipt['md5'] == entry['md5'], 'receipt mismatch')
        path = paths.resolve('data/raw/' + SOURCE + '/' + filename)
        check(path.stat().st_size == int(entry['bytes']) == int(claims[filename]['bytes']) == receipt['bytes'],
              'release size')
        verified(path, entry['sha256'])
    return records


@contextmanager
def _backed(paths, entry, scratch=None):
    import anndata as ad
    path = paths.resolve('data/raw/' + SOURCE + '/' + entry['file'])
    with tempfile.TemporaryDirectory(dir=scratch, prefix='chemical-') as tmp:
        file = Path(tmp) / 'source.h5ad'
        with gzip.open(path, 'rb') as src, file.open('xb') as dest:
            shutil.copyfileobj(src, dest, 2 ** 20)
        check(file.stat().st_size == int(entry['uncompressed_bytes']), 'invalid uncompressed size')
        data = ad.read_h5ad(file, backed='r')
        try:
            check(data.shape == (int(entry['n_obs']), int(entry['n_vars'])) and
                  data.var_names.is_unique and data.obs_names.is_unique, 'invalid axes')
            yield data
        finally:
            data.file.close()


@lru_cache(maxsize=2048)
def _identity(smiles):
    desc = describe_smiles(smiles)
    return (desc['parent_id'], desc['scaffold_id']) if desc else (None, None)


def _condition(row, combo):
    if combo:
        # The release's perturbation field is NOT a drug identifier. Keep its log-dose token.
        members = str(row['condition_ID']).split('+')
        smiles = str(row['smiles_rdkit']).split('..')
        dose = 'log_dose=' + str(row['log_dose']) + ';unit=unspecified'
    else:
        members = [str(row['condition'])]
        smiles = [str(row['SMILES'])]
        dose = str(row['dose_value']) + ' ' + str(row['dose_unit'])
    identifiers(members)
    check(len(smiles) == len(members) <= 2 and all(smiles), 'ambiguous component mapping')
    identities = [_identity(sm) for sm in smiles]
    return dict(condition_id=str(row['cov_drug_dose_name']), context_id=str(row['cell_line']),
                members=members, dose=dose, smiles=smiles, parent_ids=[x[0] for x in identities],
                scaffold_ids=[x[1] for x in identities])


def _group_rows(names, positions):
    result = defaultdict(list)
    for i in positions:
        result[str(names[i])].append(int(i))
    return dict(result)


def _identity_audit(conditions, selected):
    parents, scaffolds, tuples = set(), set(), set()
    unknown = 0
    for name in selected:
        c = conditions[name]
        parents.update(x for x in c['parent_ids'] if x)
        scaffolds.update(x for x in c['scaffold_ids'] if x)
        if all(c['parent_ids']):
            tuples.add(tuple(sorted(c['parent_ids'])))
        else:
            unknown += 1
    return parents, scaffolds, tuples, unknown


def _claims(paths):
    policy = load(paths.resolve(SPECS + '/policy.json'))
    check(policy['source'] == SPLIT_SOURCE and policy['version'] == SPLIT_VERSION and
          policy['key_evidence'] == 'chemical_splits.csv' and not policy['repartitioned'], 'split policy')
    claims = _rows(paths.resolve(SPECS + '/chemical_splits.csv'))
    lookup = {(r['dataset'], int(r['matching_result_seed'])): r for r in claims}
    check(len(claims) == len(lookup) == 12, 'missing split claim')
    for name in DATASETS:
        spec = policy['combo' if name == DATASETS[-1] else 'single']
        for fold in (1, 2, 3):
            row = lookup[name, fold]
            column, role = split_column(name, fold)
            check(name in spec['datasets'] and role == spec['evaluation_role'] == row['test_label'] and
                  column == 'split_ood_multi_task' + str(spec['columns'][fold-1]) == row['source_column'] and
                  spec['keys_per_dataset'][fold-1] == int(row['reported_keys']),
                  'split evidence differs from policy')
    return lookup


def _write_fold(out, name, fold, data, entry, conditions, names, ctrl, expected):
    import numpy as np
    column, test_role = split_column(name, fold)
    roles = data.obs[column].astype(str).to_numpy()
    aux = 'val' if test_role == 'test' else 'test'
    check(set(roles) == {'train', aux, test_role}, 'unknown role')
    groups = {r: _group_rows(names, np.flatnonzero((roles == r) & ~ctrl))
              for r in ('train', aux, test_role)}
    train, other, test = (groups[r] for r in ('train', aux, test_role))
    controls = np.flatnonzero(ctrl & (roles == 'train')).tolist()
    excluded = np.flatnonzero(ctrl & (roles != 'train')).tolist()
    check(len(controls) >= 2 and not (set(test) & (set(train) | set(other))), 'split key leakage')
    check(expected['source_column'] == column and expected['test_label'] == test_role and
          digest(sorted(test)) == expected['test_names_sha256'] and
          len(test) == int(expected['reported_keys']) == int(expected['overlap_with_report']) and
          [int((roles == role).sum()) for role in ('train', aux, test_role)] ==
          [int(expected[k]) for k in ('n_train', 'n_other', 'n_evaluation')], 'unexpected split')
    fit = dict(train=train, auxiliary=other, source_auxiliary_role=aux, train_controls=controls,
               conditions={k: conditions[k] for k in sorted(set(train) | set(other))})
    private = dict(observed_rows=test, withheld_controls=excluded)
    split_hash = digest(dict(source=entry['sha256'], column=column, fit=fit, private=private))
    ctrl_hash = matrix_id(data.X[controls, :].toarray())
    public = dict(dataset=name, data_sha256=entry['sha256'], split_id=column, split_sha256=split_hash,
                  split_seed=fold, scale='release_X_as_stored', genes=data.var_names.tolist(),
                  control_sha256=ctrl_hash, queries=[conditions[k] for k in sorted(test)])
    file = f'{name}_{fold}.json'
    for folder, payload in [('fit', fit), ('private', private), ('public', public)]:
        save(out / folder / file, payload)
    ap, asc, tuples, au = _identity_audit(conditions, train)
    bp, bsc, btuples, bu = _identity_audit(conditions, test)
    return dict(dataset=name, fold=fold, split_id=column, release_test_role=test_role,
                split_sha256=split_hash, test_keys=len(test), test_rows=sum(map(len, test.values())),
                controls_train=len(controls), controls_withheld=len(excluded),
                train_aux_condition_overlap=len(train.keys() & other.keys()), train_test_key_overlap=0,
                train_test_parent_overlap=len(ap & bp), train_test_scaffold_overlap=len(asc & bsc),
                train_test_parent_tuple_overlap=len(tuples & btuples),
                unresolved_train_keys=au, unresolved_test_keys=bu,
                test_single_keys=sum(len(conditions[k]['members']) == 1 for k in test))


def build(root, out, scratch=None):
    """Rebuild into an empty, unregistered destination; never edit the platform registries."""
    import numpy as np
    paths = Paths(root)
    entries = sources(paths)
    lookup = _claims(paths)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    summary = []
    for name in DATASETS:
        entry = entries[name]
        with _backed(paths, entry, scratch) as adata:
            obs = adata.obs
            ctrl = obs['control'].to_numpy() == 1
            check(int(ctrl.sum()) == int(entry['n_control']) and
                  np.array_equal(ctrl, (obs.perturbation.astype(str) == 'control').to_numpy()), 'control tag')
            names = obs.cov_drug_dose_name.astype(str).to_numpy()
            cols = (['condition_ID', 'log_dose', 'smiles_rdkit'] if name == DATASETS[-1]
                    else ['condition', 'SMILES', 'dose_unit', 'dose_value'])
            unique = obs.loc[~ctrl, ['cov_drug_dose_name', 'cell_line', *cols]].drop_duplicates()
            check(not unique.isnull().any().any() and unique.cov_drug_dose_name.is_unique,
                  'multiple identities or missing labels for a condition')
            conditions = {str(r['cov_drug_dose_name']): _condition(r, name == DATASETS[-1])
                          for r in unique.to_dict('records')}
            for fold in (1, 2, 3):
                summary.append(_write_fold(out, name, fold, adata, entry, conditions, names, ctrl,
                                           lookup[name, fold]))
    check(sum(x['test_keys'] for x in summary) == 1067, 'wrong query coverage')
    files = {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob('*.json'))}
    check(len(files) == 36, 'invalid product size')
    receipt = dict(product=PRODUCT, kind='release_index', split_source=SPLIT_SOURCE,
                   split_version=SPLIT_VERSION, rdkit=rdkit_version(), blind_claim=False,
                   author_run_membership_proven=False, source_expression='X',
                   raw={v['file']: v['sha256'] for v in entries.values()}, folds=summary, files=files)
    save(out / 'receipt.json', receipt)
    return receipt


def verify(root, product, expected):
    """Checks closed index, source bytes, row disjointness, effective counts and original roles."""
    from pddgen.lab.assets import verify_tree
    root = Paths(root)
    product = Path(product).resolve()
    receipt = load(verified(inside(product, 'receipt.json'), expected))
    verify_tree(product, {'receipt.json': expected, **receipt['files']})
    meta = sources(root)
    claims = _claims(root)
    check(receipt['raw'] == {v['file']: v['sha256'] for v in meta.values()} and
          receipt['product'] == PRODUCT and receipt['split_version'] == SPLIT_VERSION and
          receipt['split_source'] == SPLIT_SOURCE and not receipt['blind_claim'], 'wrong product')
    expected_folds = {(d, f) for d in DATASETS for f in (1, 2, 3)}
    for row in receipt['folds']:
        name, fold = row['dataset'], row['fold']
        check((name, fold) in expected_folds, 'unexpected or duplicate fold')
        expected_folds.remove((name, fold))
        file = f'{name}_{fold}.json'
        fit, public, private = (load(inside(product, d + '/' + file)) for d in ('fit', 'public', 'private'))
        test = private['observed_rows']
        allrows = fit['train_controls'] + private['withheld_controls']
        for g in (fit['train'], fit['auxiliary'], test):
            for values in g.values():
                allrows.extend(values)
        check(sorted(allrows) == list(range(int(meta[name]['n_obs']))), 'missing or repeated row')
        check(not (set(test) & (set(fit['train']) | set(fit['auxiliary']))) and
              sorted(test) == [q['condition_id'] for q in public['queries']] and
              len(test) == row['test_keys'], 'condition mismatch')
        claim = claims[name, fold]
        check(public['dataset'] == name and public['split_seed'] == fold and
              public['data_sha256'] == meta[name]['sha256'] and
              digest(sorted(test)) == claim['test_names_sha256'] and
              len(test) == int(claim['reported_keys']) and
              public['split_id'] == row['split_id'] == claim['source_column'] and
              row['release_test_role'] == claim['test_label'] and
              row['split_sha256'] == public['split_sha256'] == digest(dict(
                  source=meta[name]['sha256'], column=public['split_id'], fit=fit, private=private)),
              'split content mismatch')
    check(not expected_folds and sum(r['test_keys'] for r in receipt['folds']) == 1067, 'scope mismatch')
    return receipt


def queries(public, seed):
    """Expand public metadata to the wire format without requiring the private row map."""
    integer(seed)
    common = {k: v for k, v in public.items() if k != 'queries'}
    for item in public['queries']:
        qid = f"{public['dataset']}:{public['split_seed']}:{item['condition_id']}"
        q = dict(common, protocol=VERSION, query_id=qid, seed=seed,
                 **{k: item[k] for k in ('context_id', 'condition_id', 'members', 'dose')})
        validate_request(q)
        yield q


@contextmanager
def open_fold(root, product, expected, dataset, fold, scratch=None):
    """Trusted custodian only. Select train/aux, permitted controls and private slices by role."""
    split_column(dataset, fold)
    paths = Paths(root)
    product = Path(product).resolve()
    receipt = load(verified(inside(product, 'receipt.json'), expected))
    name = f'{dataset}_{fold}.json'
    def part(role):
        rel = role + '/' + name
        return load(verified(inside(product, rel), receipt['files'][rel]))
    fit, public, private = map(part, ('fit', 'public', 'private'))
    entry = next(r for r in _rows(paths.resolve('benchmarks/manifests/' + SOURCE + '/inventory.csv'))
                 if r['dataset'] == dataset)
    check(receipt['product'] == PRODUCT and entry['file'] == dataset + '.h5ad.gz' and
          entry['sha256'] == receipt['raw'][entry['file']] == public['data_sha256'], 'raw binding')
    verified(paths.resolve('data/raw/' + SOURCE + '/' + entry['file']), entry['sha256'])
    with _backed(paths, entry, scratch) as adata:
        check(adata.var_names.tolist() == public['genes'], 'gene order mismatch')
        ref = adata.X[fit['train_controls'], :].toarray()
        check(matrix_id(ref) == public['control_sha256'], 'control binding')
        def read(role, condition):
            check(role in ('train', 'auxiliary', 'observed'), 'unknown role')
            rows = private['observed_rows'] if role == 'observed' else fit[role]
            return adata.X[rows[condition], :].toarray()
        yield public, fit['conditions'], ref, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--build', type=Path, help='new, empty private output directory')
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    if args.build:
        receipt = build(args.root, args.build, args.scratch)
        dst = args.build
    else:
        from pddgen.lab import Lab
        lab = Lab(args.root)
        lab.data.verify(PRODUCT)
        dst = lab.data.resolve(PRODUCT)
        receipt = verify(args.root, dst, lab.data.describe(PRODUCT)['sha256'])
    print(json.dumps(dict(product=PRODUCT, scope='index_and_raw', datasets=len(receipt['raw']),
                          folds=len(receipt['folds']), queries=sum(r['test_keys'] for r in receipt['folds']),
                          receipt_sha256=file_hash(dst / 'receipt.json'), blind_claim=False)))


if __name__ == '__main__':
    main()
