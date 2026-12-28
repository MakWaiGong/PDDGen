"""Local navigation and explicit product installation. No model or training runtime."""
from ..evaluation import TASKS
from ..evaluation.cli import load
from ..evaluation.validation import check, digest
from . import hub
from .assets import verify_tree
from .paths import identifier, inside, verified


class Registry:
    def __init__(self, paths):
        self.paths = paths

    def records(self):
        return self.paths.registry(self.index)

    def list(self):
        return sorted(self.records())

    def describe(self, name):
        return self.records()[identifier(name)]


class Data(Registry):
    index = 'data_pipeline/registry.json'

    def _directory(self, name):
        return self.paths.resolve('data/processed/' + identifier(name))

    def describe(self, name):
        item = super().describe(name)
        directory = self._directory(name)
        return dict(item, available=inside(directory, item['receipt']).is_file())

    def resolve(self, name):
        """Resolve a known product after checking its receipt, not individual observations."""
        item = self.describe(name)
        directory = self._directory(name)
        verified(inside(directory, item['receipt']), item['sha256'])
        return directory

    def _product(self, name):
        item = super().describe(name)
        files = hub.file_map(item['receipt'], item['sha256'], item.get('files'))
        source = None
        if 'remote' in item:
            source = hub.release(self.paths, item['remote'], 'datasets', 'processed/' + name)
        return self._directory(name), files, source

    def status(self, name):
        directory, files, source = self._product(name)
        return dict(name=name, **hub.presence(directory, files, source is not None))

    def verify(self, name):
        directory, files, _ = self._product(name)
        return dict(name=name, scope='product', checked=verify_tree(directory, files))

    def download(self, name):
        directory, files, source = self._product(name)
        check(source is not None, 'no published release registered for ' + name)
        if directory.exists():
            verify_tree(directory, files)
            return directory
        with hub.staging(directory) as stage:
            for filename, expected in files.items():
                hub.fetch(source, filename, stage, expected)
        return directory


class Methods(Registry):
    index = 'methods/registry.json'

    def describe(self, name):
        method = super().describe(name)
        if method['kind'] == 'external':
            source = identifier(method['source'])
            entry = load(self.paths.resolve(f'baselines/manifests/{source}.json'))
            check(entry['name'] == source and entry['kind'] == 'source-only', 'source identity mismatch')
            method.update(revision=entry['revision'],
                          snapshot_present=self.paths.resolve(f'baselines/upstream/{source}').is_dir())
        return method


class Tasks(Registry):
    index = 'benchmarks/registry.json'

    def records(self):
        records = super().records()
        check(records.keys() == TASKS.keys(), 'task registry differs from evaluator')
        check(len({entry['id'] for entry in records.values()}) == len(records), 'repeated task id')
        return {key: dict(value, title=TASKS[key]) for key, value in records.items()}


class Experiments(Registry):
    index = 'experiments/registry.json'

    def preview(self, name):
        item = self.describe(name)
        for field, registry in [('methods', Methods), ('tasks', Tasks), ('data', Data)]:
            values = item[field]
            check(isinstance(values, list) and len(values) == len(set(values)) and
                  set(values) <= set(registry(self.paths).list()), f'invalid {field} in {name}')
        config = self.paths.resolve('configs/experiments/' + identifier(item['config']))
        check(self.paths.resolve(item['entry']).is_file(), f'missing entry for {name}')
        inputs = {key: Data(self.paths).describe(key)['available'] for key in item['data']}
        dependencies = item.get('requires_runs', [])
        known = self.paths.registry('history/runs.json')
        check(set(dependencies + item['runs']) <= known.keys(), 'unknown run reference')
        receipts = {key: inside(self.paths.resolve('runs/' + key), known[key]['receipt']).is_file()
                    for key in dependencies}
        return dict(item, config_sha256=digest(load(config)), data_receipts_present=inputs,
                    required_receipts_present=receipts, preview_only=True)
