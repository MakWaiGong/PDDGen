"""Read-only checkout and Conda path checks. Never execute a configured program."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from check_layout import ROOT, SKILL, checkout, git, policy_version, require


def absolute(value):
    require(isinstance(value, str) and value.isprintable() and value == value.strip(),
            'expected a literal absolute path')
    path = Path(value)
    require(path.is_absolute() and path != path.parent and path.resolve() == path,
            'use the canonical absolute path, not variables, relative paths or directory links')
    return path


def environment(base, spec):
    require(isinstance(spec, dict) and spec.get('state') in ('planned', 'bound'),
            'expected a planned or bound Conda environment')
    prefix = absolute(spec.get('prefix'))
    name = spec.get('name')
    require(name is None or (isinstance(name, str) and name and name.isprintable() and
                             name == name.strip() and name.casefold() != 'base'),
            'omit name for a prefix-only environment; base is not a project environment')
    require(prefix != base and not (base.exists() and prefix.exists() and prefix.samefile(base)),
            'cannot use the Conda base prefix')
    python = prefix / 'bin/python'
    present = ((prefix / 'conda-meta/history').is_file() and python.is_file()
               and python.resolve().is_relative_to(prefix) and os.access(python, os.X_OK))
    return dict(name=name, prefix=str(prefix), python=str(python), state=spec['state'],
                prefix_exists=prefix.is_dir(), paths_present=present)


def runtime_inventory(paths):
    from pddgen.evaluation.cli import load
    from pddgen.lab.paths import identifier

    config = paths.resolve('configs/server.local.json')
    if not config.exists():
        return {'state': 'unconfigured'}
    settings = load(config)
    require(isinstance(settings, dict) and isinstance(settings.get('servers'), dict), 'expected servers map')
    host = socket.gethostname().casefold()
    matches = []
    for key, record in settings['servers'].items():
        require(isinstance(record, dict) and isinstance(record.get('hostname'), str) and record['hostname'].strip(),
                'each server needs an exact hostname')
        if record['hostname'].casefold() == host:
            matches.append((identifier(key), record))
    if not matches:
        return {'state': 'unknown_host'}
    require(len(matches) == 1, 'ambiguous server binding; review local configuration')
    server, record = matches[0]
    base = absolute(record.get('conda_root'))
    conda = base / 'bin/conda'
    init = base / 'etc/profile.d/conda.sh'
    roles = record.get('environments')
    require(isinstance(roles, dict), 'expected environments map')
    return dict(state='matched', server_id=server, conda_root=str(base), conda_exe=str(conda),
                conda_present=conda.is_file() and os.access(conda, os.X_OK),
                conda_sh=str(init) if init.is_file() else None,
                environments={identifier(k): environment(base, v) for k, v in roles.items()})


def select_runtime(info, server, role):
    require(info['state'] == 'matched', 'no local runtime binding: ' + info['state'])
    require(info['server_id'] == server, 'server ID does not match this host')
    require(info['conda_present'], 'configured Conda executable unavailable')
    require(role in info['environments'], 'runtime role not configured on this server')
    env = info['environments'][role]
    require(env['state'] == 'bound', 'runtime is planned only; do not create it or fall back automatically')
    require(env['paths_present'], 'configured environment is missing Conda metadata or a local executable Python')
    return dict(role=role, prefix=env['prefix'], python=env['python'], check='paths_only')


def inspect_checkout(root, server=None, runtime=None):
    checkout(root)
    require(Path.cwd().resolve() == root, 'run from the project root')
    version = policy_version(root)
    sys.path[:0] = [str(root), str(root / 'src')]
    from pddgen.data.artifacts import file_hash
    from pddgen.lab.paths import Paths

    paths = Paths(root)
    data = paths.resolve('data')
    require(not data.exists() or data.is_dir(), 'data is not a directory')
    pending = git(root, 'status', '--porcelain=v1', '--untracked-files=normal').splitlines()
    require(not git(root, 'ls-files', '-u'), 'unresolved merge; review before writing')
    require((server is None) == (runtime is None), 'use --server and --runtime together')
    info = runtime_inventory(paths)
    selected = select_runtime(info, server, runtime) if runtime is not None else None
    return dict(root=str(root), branch=git(root, 'rev-parse', '--abbrev-ref', 'HEAD').strip(),
                head=git(root, 'rev-parse', 'HEAD').strip(), status_entries=len(pending),
                skill_version=version, skill_sha256=file_hash(root / SKILL / 'SKILL.md'),
                bootstrap_python=sys.executable, runtime=info, selected_runtime=selected,
                data_root=str(data), data_mode='pinned' if data != root / 'data' else 'local',
                data_exists=data.exists(), data_free_bytes=shutil.disk_usage(data if data.exists() else root).free,
                grants_write_access=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', help='expected server ID from the authorized connection')
    parser.add_argument('--runtime', help='required environment role, not a Conda environment name')
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_checkout(ROOT, args.server, args.runtime), indent=2))
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError, ImportError) as exc:
        sys.exit(f'Preflight stopped: {exc}')
