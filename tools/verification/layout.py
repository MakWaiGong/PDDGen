"""Validate source layout and registry references even on an asset-free checkout."""
import ast
import csv

from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check
from pddgen.lab import hub
from pddgen.lab.paths import verified


def check_migration(paths):
    spec = load(paths.resolve('history/migration.json'))
    with paths.resolve('history/paths.tsv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    originals = {row['original'] for row in rows}
    check(rows and len(originals) == len(rows), 'empty or duplicate migration rows')
    split = set()
    for row in rows:
        path = paths.resolve(row['original'])
        check(path.is_file() and paths.resolve(row['owner']).exists(), 'missing path or owner: ' + row['original'])
        if row['disposition'] == 'in_place':
            verified(path, row['before_sha256'])
        else:
            item = spec['changes'][row['original']]
            check(row['disposition'] == 'split' and row['before_sha256'] == item['before'], 'bad split record')
            split.add(row['original'])
    check(split == {k for k in spec['changes'] if k.endswith('.py')}, 'incomplete split mapping')
    scripts = {name for name in originals if name.startswith('scripts/')}
    # Some checkouts already have an independent offline audit. It is not R4 evidence.
    extensions = {name: owner for name, owner in spec.get('optional_scripts', {}).items()
                  if paths.resolve(name).is_file()}
    for name, owner in extensions.items():
        check(paths.resolve(owner).is_file(), 'missing extension owner: ' + name)
    check(scripts | extensions.keys() == {'scripts/' + p.name for p in paths.resolve('scripts').glob('*.py')},
          'unmapped legacy script; put new entries in the owning module')
    return dict(paths=len(rows), in_place=len(rows) - len(split), split=len(split), scripts=len(scripts),
                optional_scripts=sorted(extensions))


def check_dependencies(paths):
    legacy = {p.stem for p in paths.resolve('scripts').glob('*.py')} - {'pddgen'}
    count = 0
    for layer in ('api', 'benchmarks', 'data_pipeline', 'methods', 'experiments', 'evaluation', 'analysis',
                  'src/pddgen/contracts', 'src/pddgen/lab', 'tools/verification'):
        banned = {'scripts', 'third_party', 'baselines.upstream'} | legacy
        if layer not in ('experiments', 'methods'):
            banned |= {'torch', 'pddgen.training', 'pddgen.models', 'methods', 'training', 'models'}
        for path in paths.resolve(layer).rglob('*.py'):
            count += 1
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ''
                    names = [base] + [f'{base}.{x.name}'.strip('.') for x in node.names]
                else:
                    continue
                for name in names:
                    check(not any(name == mod or name.startswith(mod + '.') for mod in banned),
                          f'{path.name}:{node.lineno}: prohibited dependency {name}')
    return count


def check_layout(lab):
    paths = lab.paths
    result = check_migration(paths)
    result['modules_checked'] = check_dependencies(paths)
    hub.repositories(paths)
    result['published_products'] = sum(lab.data.status(name)['published'] for name in lab.data.list())
    result['published_weights'] = sum(len(v) for v in lab.weights.releases().values())
    sources = set()
    for name in lab.methods.list():
        method = lab.methods.describe(name)
        for path in method.get('kernels', []) + method.get('adapters', []):
            check(paths.resolve(path).exists(), f'missing method component: {path}')
        if method['kind'] == 'external':
            sources.add(method['source'])
            sources.update(method.get('requires', []))
        else:
            check(paths.resolve(method['path']).exists(), f'missing local method: {name}')
    check(sources == {p.stem for p in paths.resolve('baselines/manifests').glob('*.json')},
          'external source names differ from provenance manifests')
    runs, configs = set(), set()
    for name in lab.experiments.list():
        item = lab.experiments.preview(name)
        configs.add(item['config'])
        runs.update(item['runs'])
        if 'replay' in item:
            replay = load(paths.resolve(item['replay']))
            check(replay['experiment'] == name and replay['task'] in item['tasks'] and
                  replay['run'] in item['runs'], 'replay not bound to experiment')
    check(configs == {p.name for p in paths.resolve('configs/experiments').glob('*.json')},
          'experiment configurations differ from registry')
    check(runs == paths.registry('history/runs.json').keys(), 'run registry not covered by experiments')
    return dict(result, methods=len(lab.methods.list()), sources=len(sources), tasks=len(lab.tasks.list()),
                experiments=len(lab.experiments.list()), configs=len(configs), indexed_runs=len(runs))
