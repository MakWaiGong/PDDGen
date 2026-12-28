"""Offline release validation and explicit, anonymous, pinned Hub downloads."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory

from ..evaluation.cli import load
from ..evaluation.validation import check, fields, sha
from .paths import identifier, inside, verified


def repositories(paths):
    config = load(paths.resolve('configs/hub.json'))
    fields(config, 'datasets models')
    for key, kind in [('datasets', 'dataset'), ('models', 'model')]:
        record = config[key]
        fields(record, 'provider repo_type repo_id')
        check(record['provider'] == 'huggingface' and record['repo_type'] == kind,
              f'wrong Hub configuration for {key}')
        repo = record['repo_id']
        check(isinstance(repo, str) and repo.count('/') == 1, 'expected owner/repository')
        for part in repo.split('/'):
            identifier(part)
    return config


def release(paths, record, repository, prefix):
    """Resolve a published asset from the local index, never from a moving branch."""
    check(record is not None, f'no published release registered for {prefix}')
    extra = ' manifest_sha256' if repository == 'models' else ''
    fields(record, 'repository path revision' + extra)
    if extra:
        sha(record['manifest_sha256'])
    check(record['repository'] == repository and record['path'] == prefix, 'wrong release namespace')
    revision = record['revision']
    check(isinstance(revision, str) and re.fullmatch('[0-9a-f]{40}', revision),
          'expected a full 40-character Hub commit')
    repo = repositories(paths)[repository]
    return dict(repo_id=repo['repo_id'], repo_type=repo['repo_type'], revision=revision, subfolder=prefix)


def file_map(primary, expected, payloads):
    """The receipt/manifest and payload files must have distinct portable paths."""
    check(isinstance(payloads, dict) and payloads, 'missing payload digests')
    check(isinstance(primary, str) and primary not in payloads, 'invalid or duplicated receipt path')
    files = {primary: expected, **payloads}
    names = set()
    for name, value in files.items():
        sha(value)
        check(isinstance(name, str) and name, 'invalid release filename')
        for part in name.split('/'):
            identifier(part)
            check(not re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])', part.split('.')[0]),
                  'reserved release filename')
        names.add(name.casefold())
    check(len(names) == len(files), 'duplicate release path')
    check(not any(str(parent) in names for name in names for parent in PurePosixPath(name).parents),
          'conflicting release paths')
    return files


def presence(directory, files, published):
    missing = [name for name in files if not inside(directory, name).is_file()]
    state = 'missing' if not directory.exists() else 'partial' if missing else 'present'
    return dict(state=state, published=published, missing=missing, integrity='unchecked')


def fetch(source, name, directory, expected):
    # Keep Hub cache links and metadata outside the installed tree. No access token is needed.
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError('explicit downloads require huggingface_hub; install it in your environment') from exc
    try:
        cached = hf_hub_download(**source, filename=name, endpoint='https://huggingface.co', token=False)
    except Exception as exc:
        raise OSError(f'Hub download failed: {name} ({type(exc).__name__})') from exc
    target = inside(directory, name)
    target.parent.mkdir(exist_ok=True, parents=True)
    with Path(cached).open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    return verified(target, expected)


@contextmanager
def staging(destination):
    """Publish a complete directory on the same filesystem; never merge into existing data."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix='.pddgen-') as tmp:
        payload = Path(tmp) / 'payload'
        payload.mkdir(mode=0o700)
        yield payload
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        payload.rename(destination)
