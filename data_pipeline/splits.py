"""Dataset-side audit of prepared splits. Never import a trainer to check a fold."""
from pddgen.data.artifacts import file_hash
from pddgen.evaluation.chemistry import describe_smiles
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest, sequence


def audit_folds(folds):
    """Keep the v1 identity rules; report counts, never a row or an observation."""
    owners, canonical, counts = {}, {}, {}
    check(set(folds) in ({'train', 'validation'}, {'train', 'validation', 'test'}), 'wrong fold set')
    for side, rows in folds.items():
        parents, scaffolds = set(), set()
        for row in sequence(rows):
            parent = row['parent_id']
            if parent not in canonical:
                canonical[parent] = describe_smiles(parent)
            info = canonical[parent]
            check(info and info['parent_id'] == parent and info['scaffold_id'] is not None
                  and info['scaffold_id'] == row['scaffold_id'], 'invalid or mismatched parent/scaffold')
            parents.add(parent)
            scaffolds.add(row['scaffold_id'])
            identities = {k: row[k] for k in ('parent_id', 'scaffold_id', 'replicate_group', 'treatment_ids_sha256')}
            identities['controls'] = digest(row['baseline'])
            for name, value in identities.items():
                check(owners.setdefault((name, value), side) == side, f'{name} leakage between partitions')
        counts[side] = dict(rows=len(rows), parents=len(parents), scaffolds=len(scaffolds),
                            records_sha256=digest(rows))
    return counts


def checked_folds(directory, expected, *, include_test=False):
    """Default scope is train + validation. Test is for the data custodian only."""
    path = directory / 'audit.json'
    check(file_hash(path) == expected, 'changed cohort audit')
    audit = load(path)
    folds = {key: load(directory / 'fit' / (key + '.json')) for key in ('train', 'validation')}
    if include_test:
        folds['test'] = load(directory / 'private/test.json')
    counts = audit_folds(folds)
    for key, actual in counts.items():
        check(all(audit[key][k] == v for k, v in actual.items()), f'changed {key} split')
    return folds, counts


def verify(directory, expected, *, include_test=False):
    return checked_folds(directory, expected, include_test=include_test)[1]
