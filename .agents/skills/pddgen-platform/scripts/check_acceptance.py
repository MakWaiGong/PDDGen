"""Check review evidence and proposed file routes without moving files or granting approval."""
import argparse
import csv
import json
from pathlib import PurePosixPath
import sys

from check_layout import ROOT, require

sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from pddgen.data.artifacts import file_hash
from pddgen.lab.paths import Paths, identifier, inside, verified


GATES = ('scope', 'data', 'split', 'source', 'metrics', 'figures', 'api', 'docs', 'rehearsal')
TABLES = {'gates.tsv': ['gate', 'status', 'evidence', 'sha256', 'note'],
          'migration.tsv': ['source', 'target', 'action', 'sha256', 'prior_sha256']}
DESTINATIONS = {'api', 'benchmarks', 'data_pipeline', 'evaluation', 'analysis', 'methods', 'third_party',
                'experiments', 'docs', 'tests', 'src', 'weights', 'configs', 'data'}


def ordinary(path):
    require(path.is_file() and path.stat().st_size > 0, f'missing or empty file: {path.name}')
    return path


def rows(package, table):
    with ordinary(inside(package, table)).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, delimiter='\t', strict=True)
        require(next(reader, None) == TABLES[table], f'wrong header: {table}')
        for row in reader:
            require(len(row) == len(TABLES[table]) and all(v == v.strip() and not any(
                c in v for c in '\t\r\n\0') for v in row), f'malformed row: {table}:{reader.line_num}')
            yield row


def verify_file(path, expected):
    require(path.is_file(), f'not a regular file: {path.name}')
    verified(path, expected)


def safe_name(name):
    require(name and not set('*?[]').intersection(name) and
            not any(p.startswith('.') for p in PurePosixPath(name).parts), f'unsupported path: {name}')


def check_evidence(package):
    report = ordinary(inside(package, 'acceptance.md')).read_text(encoding='utf-8-sig')
    require(report.strip() and '【包标识】' not in report and '待填写' not in report, 'incomplete acceptance.md')
    states = {}
    for gate, state, evidence, digest, note in rows(package, 'gates.tsv'):
        require(gate in GATES and gate not in states, f'unknown or duplicate gate: {gate}')
        require(state in ('PASS', 'PARTIAL', 'BLOCKED') and note, f'missing status or note: {gate}')
        if state == 'PASS' or evidence or digest:
            safe_name(evidence)
            require(evidence not in TABLES and evidence != 'acceptance.md', f'need supporting evidence: {gate}')
            verified(ordinary(inside(package, evidence)), digest)
        states[gate] = state
    require(states.keys() == set(GATES), 'missing mandatory gates')
    return states


def destination(paths, target):
    safe_name(target)
    parts = PurePosixPath(target).parts
    require(len(parts) >= 2 and parts[0] in DESTINATIONS and '.local.' not in target.casefold(),
            f'unsupported destination: {target}')
    if parts[0] == 'data':
        require(len(parts) >= 3 and parts[1] in ('raw', 'processed', 'splits', 'manifests', 'interim'),
                f'not a formal data destination: {target}')
    path = paths.resolve(target)
    require(all(not d.exists() or d.is_dir() for d in path.parents), f'blocked parent: {target}')
    return path


def check_routes(package, paths):
    sources, targets, parents = set(), set(), set()
    for source, target, action, digest, previous in rows(package, 'migration.tsv'):
        safe_name(source)
        require(source not in TABLES and source != 'acceptance.md' and source not in sources,
                f'duplicate or administrative source: {source}')
        sources.add(source)
        verify_file(inside(package, source), digest)
        if action == 'hold':
            require(target == previous == '-', 'hold must not set a target or prior digest')
            continue
        require(action in ('copy', 'replace', 'reuse'), f'invalid action: {action}')
        path = destination(paths, target)
        key = PurePosixPath(target.casefold())
        require(key not in targets and key not in parents and targets.isdisjoint(key.parents),
                f'conflicting targets: {target}')
        targets.add(key)
        parents.update(key.parents)
        if action == 'copy':
            require(previous == '-' and not path.exists(), f'target exists or prior digest set: {target}')
        else:
            verify_file(path, previous)
            if action == 'reuse':
                require(digest == previous, f'reuse requires identical content: {target}')
            else:
                require(not target.startswith('data/raw/') and digest != previous,
                        f'cannot replace original or unchanged file: {target}')
    require(targets, 'no proposed targets')
    stage = inside(package, 'staging')
    if stage.exists():
        require(stage.is_dir(), 'staging must be a directory')
        for path in stage.rglob('*'):
            require(not path.is_symlink() and (path.is_dir() or path.relative_to(package).as_posix() in sources),
                    f'unlisted or linked staged asset: {path.name}')
    return {'sources': len(sources), 'targets': len(targets)}


def review(root, package_id):
    paths = Paths(root)
    package = paths.resolve('data/incoming/' + identifier(package_id))
    require(package.is_dir(), 'unknown review package')
    gates = check_evidence(package)
    state = next((v for v in ('BLOCKED', 'PARTIAL') if v in gates.values()), 'READY_FOR_REVIEW')
    return dict(package=package_id, state=state, approved=False, gates=gates,
                migration_sha256=file_hash(ordinary(inside(package, 'migration.tsv'))), **check_routes(package, paths))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package_id', help='one directory name under data/incoming, not a path')
    try:
        require(not (ROOT / '.remote-ssh.json').exists(), 'use the remote checkout, not the mirror')
        result = review(ROOT, parser.parse_args().package_id)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(json.dumps(dict(state='INVALID', approved=False, error=str(exc))))
        sys.exit(2)
    print(json.dumps(result))
    sys.exit(0 if result['state'] == 'READY_FOR_REVIEW' else 1)
