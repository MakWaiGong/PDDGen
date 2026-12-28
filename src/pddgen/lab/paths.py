"""One project root, with POSIX paths in all portable manifests."""
from pathlib import Path, PurePosixPath
import re

from ..data.artifacts import file_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, sha


def identifier(name):
    check(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)
          and not name.endswith('.'), 'invalid identifier')
    return name


def inside(directory, relative):
    check(isinstance(relative, str) and relative and not any(c in relative for c in ('\\', ':', '\0')),
          'expected a relative POSIX path')
    rel = PurePosixPath(relative)
    check(rel.parts and not rel.is_absolute() and '..' not in rel.parts and rel.as_posix() == relative,
          'noncanonical or escaping path')
    candidate = directory / rel
    check(candidate.resolve() == candidate and not candidate.is_symlink(), f'linked path: {relative}')
    return candidate


def verified(path, expected):
    check(file_hash(path) == sha(expected), f'digest mismatch: {path.name}')
    return path


class Paths:
    def __init__(self, root=None):
        if root is None:
            source = Path(__file__).resolve().parents[3]
            root = source if (source / 'experiments/registry.json').is_file() else Path.cwd()
        self._root = Path(root).resolve()

    def root(self):
        return self._root

    def _data_root(self):
        """Only a locally pinned, direct directory link can relocate the data root."""
        config = inside(self._root, 'configs/data.local.json')
        if not config.exists():
            return inside(self._root, 'data')
        settings = load(config)
        check(isinstance(settings, dict) and isinstance(settings.get('root'), str), 'invalid data root config')
        target = Path(settings['root'])
        link = self._root / 'data'
        check(target.is_absolute() and target != target.parent and link.is_symlink()
              and link.readlink() == target and link.resolve() == target and target.is_dir(),
              'data root link missing or different from configured target')
        return target

    def resolve(self, relative):
        if relative == 'data':
            return self._data_root()
        if isinstance(relative, str) and relative.startswith('data/'):
            return inside(self._data_root(), relative.removeprefix('data/'))
        return inside(self._root, relative)

    def registry(self, relative):
        records = load(self.resolve(relative))
        check(isinstance(records, dict) and records, f'empty registry: {relative}')
        for name, record in records.items():
            identifier(name)
            check(isinstance(record, dict), f'invalid entry: {name}')
        return records
