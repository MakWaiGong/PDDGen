"""Explicit asset identities. Presence, receipt integrity and score validity are distinct."""
from ..data.artifacts import file_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, fields
from . import hub
from .paths import identifier, inside, verified


def verify_files(directory, files):
    check(isinstance(files, dict) and files, 'missing file digests')
    for name, expected in files.items():
        verified(inside(directory, name), expected)
    return len(files)


def verify_tree(directory, files):
    """A product or model version, unlike a run, is a closed set of declared files."""
    count = verify_files(directory, files)
    for path in directory.rglob('*'):
        rel = path.relative_to(directory).as_posix()
        inside(directory, rel)
        check(path.is_dir() or rel in files, 'undeclared file: ' + rel)
    return count


class Weights:
    def __init__(self, paths):
        self.paths = paths

    def releases(self):
        """Return the validated, source-controlled release index without contacting the Hub."""
        index = self.paths.resolve('methods/weights.json')
        records = load(index) if index.exists() else {}
        check(isinstance(records, dict), 'invalid weight registry')
        methods = self.paths.registry('methods/registry.json')
        for method, versions in records.items():
            check(identifier(method) in methods and isinstance(versions, dict), 'invalid weight method')
            for version, record in versions.items():
                hub.release(self.paths, record, 'models', method + '/' + identifier(version))
        return records

    def list(self, method=None):
        """No argument: existing local pairs. With a method: indexed releases, even if absent."""
        if method is not None:
            check(identifier(method) in self.paths.registry('methods/registry.json'), 'unknown method')
            return sorted(self.releases().get(method, {}))
        base = self.paths.resolve('weights')
        return sorted((p.parent.parent.name, p.parent.name) for p in base.glob('*/*/manifest.json')
                      if p.is_file() and p.resolve() == p)

    def _entry(self, method, version):
        check(identifier(method) in self.paths.registry('methods/registry.json'), 'unknown method')
        directory = self.paths.resolve(f'weights/{method}/{identifier(version)}')
        return directory, self.releases().get(method, {}).get(version)

    @staticmethod
    def _manifest(directory, method, version, record):
        path = inside(directory, 'manifest.json')
        if record is not None:
            verified(path, record['manifest_sha256'])
        meta = load(path)
        check(isinstance(meta, dict) and meta.get('method') == method and meta.get('version') == version
              and meta.get('status') == 'approved' and isinstance(meta.get('file'), str) and 'sha256' in meta,
              'weight identity or approval mismatch')
        return meta

    def describe(self, method, version):
        directory, record = self._entry(method, version)
        return dict(method=method, version=version, remote=record,
                    available=inside(directory, 'manifest.json').is_file())

    def _files(self, directory, method, version, record):
        meta = self._manifest(directory, method, version, record)
        auxiliary = meta.get('files', {})
        check(isinstance(auxiliary, dict) and meta['file'] not in auxiliary, 'invalid auxiliary weight files')
        payloads = {meta['file']: meta['sha256'], **auxiliary}
        expected = record['manifest_sha256'] if record else file_hash(directory / 'manifest.json')
        return meta['file'], hub.file_map('manifest.json', expected, payloads)

    def status(self, method, version):
        directory, record = self._entry(method, version)
        files = ['manifest.json']
        if inside(directory, 'manifest.json').is_file():
            _, files = self._files(directory, method, version, record)
        return dict(method=method, version=version, **hub.presence(directory, files, record is not None))

    def verify(self, method, version):
        directory, record = self._entry(method, version)
        _, files = self._files(directory, method, version, record)
        return dict(method=method, version=version, checked=verify_tree(directory, files),
                    scope='pinned_release' if record else 'local_manifest')

    def resolve(self, method, version):
        directory, record = self._entry(method, version)
        meta = self._manifest(directory, method, version, record)
        return verified(inside(directory, meta['file']), meta['sha256'])

    def download(self, method, version):
        directory, record = self._entry(method, version)
        source = hub.release(self.paths, record, 'models', f'{method}/{version}')
        if directory.exists():
            primary, files = self._files(directory, method, version, record)
            verify_tree(directory, files)
        else:
            with hub.staging(directory) as stage:
                hub.fetch(source, 'manifest.json', stage, record['manifest_sha256'])
                primary, files = self._files(stage, method, version, record)
                for name, expected in files.items():
                    if name != 'manifest.json':
                        hub.fetch(source, name, stage, expected)
        return inside(directory, primary)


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
