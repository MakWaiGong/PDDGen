"""Offline governance checks. The existing `api check` owns runtime contracts."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
SKILL = '.agents/skills/pddgen-platform'
RESOURCES = ('SKILL.md', 'CHANGELOG.md', 'references/handoff.md', 'references/research.md',
             'references/runtime.md', 'templates/server.example.json',
             'templates/task.md', 'templates/experiment.md', 'templates/incoming.md',
             'templates/acceptance.md', 'templates/gates.tsv', 'templates/migration.tsv',
             'scripts/preflight.py', 'scripts/check_layout.py', 'scripts/check_acceptance.py')
REQUIRED = ('AGENTS.md', 'benchmarks/INTAKE.md', 'tests/test_platform_governance.py', 'tests/test_platform_runtime.py',
            '.github/workflows/offline.yml', *(f'{SKILL}/{name}' for name in RESOURCES))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def git(root, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), *args],
                                   timeout=30).decode('utf-8', errors='surrogateescape')


def checkout(root):
    require(not (root / '.remote-ssh.json').exists(), 'Remote SSH mirror: run in the real remote checkout')
    require((root / '.git').exists() and Path(git(root, 'rev-parse', '--show-toplevel').strip()).resolve() == root,
            'not the PDDGen Git root')


def text(root, name):
    path = root / name
    require(path.resolve() == path and path.is_file() and path.stat().st_size, f'missing or linked: {name}')
    return path.read_text(encoding='utf-8')


def policy_version(root):
    require(f'({SKILL}/SKILL.md)' in text(root, 'AGENTS.md'), 'AGENTS.md must link the project skill')
    body = text(root, f'{SKILL}/SKILL.md')
    # Deliberately narrow, versioned format; not a general YAML parser.
    front, sep, instructions = body.partition('\n---\n')
    require(front.startswith('---\n') and sep and instructions.strip(), 'missing skill header or body')
    require(re.findall(r'^name: (.+)$', front, re.M) == ['pddgen-platform'] and
            re.search(r'^description: PDDGen .+', front, re.M) and
            not re.search(r'^disable-model-invocation:', front, re.M), 'invalid or disabled project skill')
    version = re.search(r'^metadata:\n  version: "(\d+\.\d+\.\d+)"$', front, re.M)
    require(version and text(root, f'{SKILL}/CHANGELOG.md').split('## ', 1)[-1].startswith(version[1] + ' '),
            'skill version must match latest changelog entry')
    require(re.findall(r'^(\d+)\. \*\*', instructions, re.M) == [str(n) for n in range(1, 14)],
            'expected all 13 platform rules in order')
    return version[1]


def task_page(page, label):
    require(re.findall(r'^## (\d{2})\s+', page, re.M) == [f'{i:02d}' for i in range(1, 14)],
            f'{label}: expected task sections 01–13 in order')


def check_tasks(root):
    registered = json.loads(text(root, 'benchmarks/registry.json'))
    require(isinstance(registered, dict) and registered, 'invalid task registry')
    dirs = root / 'benchmarks/tasks'
    require(dirs.resolve() == dirs and dirs.is_dir(), 'missing task directory or unexpected link')
    tasks = {p.name for p in dirs.iterdir() if p.is_dir() and not p.name.startswith(('.', '_'))}
    require(registered.keys() <= tasks, f'missing task directories: {sorted(registered.keys() - tasks)}')
    for key in sorted(tasks):
        folder = dirs / key
        task_page(text(root, folder / 'README.md'), key)
        figures = folder / 'figures.json'
        if figures.exists() or figures.is_symlink():
            metadata = json.loads(text(root, figures))
            require(isinstance(metadata, dict), f'{key}: invalid figure catalog')
            ids = [metadata[k] for k in ('task_id', 'task') if k in metadata]
            require(ids and all(value == key for value in ids), f'{key}: figure/task mismatch')
    return {'documented': len(tasks), 'registered': len(registered)}


def check_index(names):
    missing = set(REQUIRED) - names
    require(not missing, 'missing in Git index: ' + ', '.join(sorted(missing)))
    for name in names:
        path = PurePosixPath(name.casefold())
        private_data = path.parts[0] == 'data' and (len(path.parts) < 3 or path.parts[1] not in {'manifests', 'splits'})
        blocked = (private_data or path.parts[0] in {'runs', 'weights', '.pdd_cache', '.dsh'} or
                   path.match('configs/*.local.*') or path.name == '.remote-ssh.json' or
                   path.suffix in {'.pt', '.pth', '.ckpt', '.safetensors'})
        require(not blocked, f'local asset in Git index: {name}')


def check_layout(root, index=False):
    version = policy_version(root)
    for name in REQUIRED:
        contents = text(root, name)
        if name.endswith('.md'):
            for link in re.findall(r'\]\(([^)\n]+)\)', contents):
                if link.startswith(('https://', '#')):
                    continue
                dest = ((root / name).parent / link.split('#')[0]).resolve()
                require(dest.is_relative_to(root) and dest.exists(), f'{name}: invalid local link {link}')
    task_page(text(root, f'{SKILL}/templates/task.md'), 'task template')
    if index:
        checkout(root)
        check_index(set(git(root, 'ls-files', '-z').split('\0')) - {''})
    return {'skill': 'pddgen-platform', 'version': version, 'index_checked': index, **check_tasks(root)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', action='store_true', help='also inspect tracked paths in a release checkout')
    try:
        print(json.dumps(check_layout(ROOT, parser.parse_args().index)))
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
        sys.exit(f'Layout check failed: {exc}')
