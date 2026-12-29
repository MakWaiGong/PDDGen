"""Read-only takeover inventory for a trusted PDDGen checkout. Never authorizes writes."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from check_layout import ROOT, SKILL, checkout, git, policy_version, require


def inspect_checkout(root):
    checkout(root)
    require(Path.cwd().resolve() == root, 'run from the project root')
    version = policy_version(root)
    sys.path[:0] = [str(root), str(root / 'src')]
    from pddgen.data.artifacts import file_hash
    from pddgen.lab.paths import Paths

    data = Paths(root).resolve('data')
    require(not data.exists() or data.is_dir(), 'data is not a directory')
    pending = git(root, 'status', '--porcelain=v1', '--untracked-files=normal').splitlines()
    require(not git(root, 'ls-files', '-u'), 'unresolved merge; review before writing')
    return dict(root=str(root), branch=git(root, 'rev-parse', '--abbrev-ref', 'HEAD').strip(),
                head=git(root, 'rev-parse', 'HEAD').strip(), status_entries=len(pending),
                skill_version=version, skill_sha256=file_hash(root / SKILL / 'SKILL.md'),
                data_root=str(data), data_mode='pinned' if data != root / 'data' else 'local',
                data_exists=data.exists(), data_free_bytes=shutil.disk_usage(data if data.exists() else root).free,
                grants_write_access=False)


if __name__ == '__main__':
    try:
        print(json.dumps(inspect_checkout(ROOT), indent=2))
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError, ImportError) as exc:
        sys.exit(f'Preflight stopped: {exc}')
