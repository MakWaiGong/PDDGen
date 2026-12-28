"""Read the archived development inputs by identity, not by importing a driver."""
from pathlib import Path

from pddgen.data.artifacts import file_hash, source_hash
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check, digest


INDEX_SHA = 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c'


class DevelopmentViews:
    """Expose only public observations to predictors; scoring opens its own files."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.directory = self.root / 'data/processed/sciplex_views_v2'
        index = self.root / 'reports/run_index.json'
        check(file_hash(index) == INDEX_SHA, 'wrong archived development index')
        self._pins = load(index)['sha256']
        self.manifest = self._pinned(self.directory / 'manifest.json')
        check(self.manifest['code_sha256'] == source_hash('data/sciplex.py', 'data/views.py'),
              'changed development view builder')

    def _pinned(self, path):
        rel = path.relative_to(self.root).as_posix()
        check(file_hash(path) == self._pins[rel], 'changed ' + rel)
        return load(path)

    def public(self, task):
        rec = self.manifest['tasks'][task]
        public = load(self.directory / task / 'public.json')
        check(digest(public) == rec['public_sha256'] and len(public['queries']) == rec['queries'],
              'changed public view: ' + task)
        check(public['protocol']['task'] == task and public['protocol']['status'] == 'development',
              'unexpected development task')
        return public

    def ridge(self, task):
        check(task in self.manifest['tasks'], 'unregistered task')
        return self._pinned(self.root / 'runs/sciplex_v2/predictions' / task / 'ridge.json')
