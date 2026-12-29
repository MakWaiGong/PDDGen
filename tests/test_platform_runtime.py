"""Synthetic, host-local Conda checks. Do not execute Conda or any registered Python."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / '.agents/skills/pddgen-platform'
sys.path[:0] = [str(SKILL / 'scripts'), str(ROOT / 'src'), str(ROOT)]
import preflight
from pddgen.lab.paths import Paths


class RuntimeBinding(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.paths = Paths(self.root)
        self.config = self.root / 'configs/server.local.json'
        self.config.parent.mkdir()
        self.servers = {}
        for key in ('alpha', 'beta'):
            base = self.root / key / 'conda'
            prefix = self.root / 'scratch space' / key / 'same-name'
            for p in (base / 'bin/conda', prefix / 'bin/python', prefix / 'conda-meta/history'):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('fixture only')
                p.chmod(0o700)
            env = dict(name='same-name', prefix=str(prefix), state='bound')
            self.servers[key] = dict(hostname=key + '.test', conda_root=str(base), environments={'research': env})

    def inspect(self, host='alpha.test'):
        self.config.write_text(json.dumps({'servers': self.servers}), encoding='utf-8')
        with patch('socket.gethostname', return_value=host):
            return preflight.runtime_inventory(self.paths)

    def test_same_name_different_installations_use_explicit_prefix(self):
        with patch.dict(os.environ, {'PATH': '', 'CONDA_PREFIX': 'another/base', 'CONDA_DEFAULT_ENV': 'base'}):
            for key in self.servers:
                info = self.inspect(key.upper() + '.TEST')
                self.assertEqual(info['conda_exe'], str(self.root / key / 'conda/bin/conda'))
                selected = preflight.select_runtime(info, key, 'research')
                self.assertEqual(selected['check'], 'paths_only')
                self.assertEqual(selected['python'], str(self.root / 'scratch space' / key / 'same-name/bin/python'))

    def test_no_implicit_host_or_role(self):
        self.assertEqual(preflight.runtime_inventory(self.paths), {'state': 'unconfigured'})
        self.assertEqual(self.inspect('other.test'), {'state': 'unknown_host'})
        for info, server, role in [(self.inspect('other.test'), 'alpha', 'research'),
                                   (self.inspect(), 'beta', 'research'), (self.inspect(), 'alpha', 'missing')]:
            with self.assertRaises(ValueError):
                preflight.select_runtime(info, server, role)
        self.servers['beta']['hostname'] = 'ALPHA.test'
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.inspect()

    def test_planned_even_if_files_exist_and_missing_prefix(self):
        env = self.servers['alpha']['environments']['research']
        env.pop('name')
        env['state'] = 'planned'
        with self.assertRaisesRegex(ValueError, 'planned only'):
            preflight.select_runtime(self.inspect(), 'alpha', 'research')
        env.update(state='bound', prefix=str(self.root / 'not installed'))
        with self.assertRaisesRegex(ValueError, 'missing Conda'):
            preflight.select_runtime(self.inspect(), 'alpha', 'research')
        self.assertFalse((self.root / 'not installed').exists())

    def test_no_fallback_for_bad_installation_or_base(self):
        site = self.servers['alpha']
        env = site['environments']['research']
        env['prefix'] = site['conda_root']
        with self.assertRaisesRegex(ValueError, 'base prefix'):
            self.inspect()
        env['prefix'] = 'relative-env'
        with self.assertRaisesRegex(ValueError, 'absolute path'):
            self.inspect()
        env['prefix'] = str(self.root / 'scratch space/alpha/same-name')
        site['conda_root'] = str(self.root / 'missing-installation')
        with self.assertRaisesRegex(ValueError, 'Conda executable'):
            preflight.select_runtime(self.inspect(), 'alpha', 'research')

    def test_interpreter_cannot_point_at_another_environment(self):
        prefix = self.root / 'redirected'
        (prefix / 'conda-meta').mkdir(parents=True)
        (prefix / 'conda-meta/history').touch()
        (prefix / 'bin').mkdir()
        try:
            (prefix / 'bin/python').symlink_to(self.root / 'scratch space/beta/same-name/bin/python')
        except (NotImplementedError, OSError) as exc:
            self.skipTest(str(exc))
        self.servers['alpha']['environments']['research']['prefix'] = str(prefix)
        with self.assertRaisesRegex(ValueError, 'local executable Python'):
            preflight.select_runtime(self.inspect(), 'alpha', 'research')

    def test_example_uses_planned_roles_and_index_excludes_private_config(self):
        sample = json.loads((SKILL / 'templates/server.example.json').read_text(encoding='utf-8'))
        self.assertTrue(all(env['state'] == 'planned' for server in sample['servers'].values()
                            for env in server['environments'].values()))
        from check_layout import REQUIRED, check_index
        with self.assertRaisesRegex(ValueError, 'local asset'):
            check_index(set(REQUIRED) | {'configs/server.local.json'})
