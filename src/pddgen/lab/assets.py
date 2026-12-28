"""Explicit asset identities. Presence, receipt integrity and score validity are distinct."""
from ..evaluation.cli import load
from ..evaluation.validation import check, fields
from .paths import identifier, inside, verified


def verify_files(directory, files):
    check(isinstance(files, dict) and files, 'missing file digests')
    for name, expected in files.items():
        verified(inside(directory, name), expected)
    return len(files)


class Weights:
    def __init__(self, paths):
        self.paths = paths

    def list(self):
        base = self.paths.resolve('weights')
        return sorted((p.parent.parent.name, p.parent.name) for p in base.glob('*/*/manifest.json')
                      if p.is_file() and p.resolve() == p)

    def resolve(self, method, version):
        identifier(method)
        identifier(version)
        check(method in self.paths.registry('methods/registry.json'), 'unknown method')
        directory = self.paths.resolve(f'weights/{method}/{version}')
        meta = load(inside(directory, 'manifest.json'))
        check(meta['method'] == method and meta['version'] == version and meta['status'] == 'approved',
              'weight identity or approval mismatch')
        return verified(inside(directory, meta['file']), meta['sha256'])


class Runs:
    def __init__(self, paths):
        self.paths = paths

    def list(self):
        return sorted(p.name for p in self.paths.resolve('runs').glob('*')
                      if p.is_dir() and not p.name.startswith('.') and p.resolve() == p)

    def describe(self, name):
        root = self.paths.resolve('runs/' + identifier(name))
        record = self.paths.registry('history/runs.json').get(name)
        if record:
            return dict(record, kind='archived', present=inside(root, record['receipt']).is_file())
        if not root.is_dir():
            raise FileNotFoundError(name)
        manifest = inside(root, 'manifest.json')
        if not manifest.is_file():
            return dict(kind='unregistered', present=True)
        meta = load(manifest)
        check(meta['run_id'] == name, 'run id mismatch')
        return dict(kind='manifest', present=True, receipt='manifest.json')

    def verify(self, name, *, expected=None):
        item = self.describe(name)
        check(item['kind'] != 'unregistered', 'no registered receipt for this directory')
        directory = self.paths.resolve('runs/' + name)
        path = inside(directory, item['receipt'])
        if item['kind'] == 'archived':
            check(expected is None or expected == item['sha256'], 'wrong archived digest')
            verified(path, item['sha256'])
            if item.get('format') != 'plan_and_files':
                return dict(run=name, scope='receipt_only', checked=1)
            lock = load(path)
            fields(lock, 'plan files')
            verified(inside(directory, 'plan.json'), lock['plan'])
            total = 2 + verify_files(directory, lock['files'])
            return dict(run=name, scope='receipt_plan_predictions', checked=total)
        check(expected is not None, 'supply an independently recorded manifest SHA-256')
        meta = load(verified(path, expected))
        check(meta['run_id'] == name, 'run id mismatch')
        total = 1 + verify_files(directory, meta['files'])
        return dict(run=name, scope='manifest_and_declared_files', checked=total)


def verify_history(paths):
    """Validate the original bytes, not a replacement checksum from the new layout."""
    specs = load(paths.resolve('history/migration.json'))['evidence']
    results = {}
    for key, spec in specs.items():
        index = load(verified(paths.resolve(spec['path']), spec['sha256']))
        entries = index[spec['field']]
        check(len(entries) == spec['count'], f'wrong {key} denominator')
        results[key] = verify_files(paths.root(), entries)
    return results
