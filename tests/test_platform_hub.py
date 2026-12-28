"""Offline end-to-end tests: only the external Hub transport is replaced."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from api import __main__ as cli
from pddgen import lab


def put(path, value):
    raw = value if isinstance(value, bytes) else json.dumps(value).encode('utf-8')
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class HubTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.client = lab.Lab(self.root)
        self.data, self.weights = self.client.data, self.client.weights
        for rel in ('configs/hub.json', 'methods/registry.json'):
            (self.root / rel).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / rel, self.root / rel)

        self.cache = self.root / 'fake-cache'
        self.ds = self.cache / 'dataset/processed/example'
        self.wt = self.cache / 'model/pddgen/stable'
        self.local = self.root / 'data/processed/example'
        self.model = self.root / 'weights/pddgen/stable'
        self.product = dict(kind='example', receipt='receipt.json', sha256=put(self.ds / 'receipt.json', {}),
                            files={'nested/sample.txt': put(self.ds / 'nested/sample.txt', b'synthetic')},
                            remote=dict(repository='datasets', path='processed/example', revision='a' * 40))
        self.meta = dict(method='pddgen', version='stable', status='approved', file='params.bin',
                         sha256=put(self.wt / 'params.bin', b'opaque placeholder'),
                         files={'config.json': put(self.wt / 'config.json', {'demo': True})})
        self.record = dict(repository='models', path='pddgen/stable', revision='b' * 40,
                           manifest_sha256=put(self.wt / 'manifest.json', self.meta))
        self.register()
        self.download = Mock(side_effect=self.cached_file)
        mocked = patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(hf_hub_download=self.download)})
        mocked.start()
        self.addCleanup(mocked.stop)

    def register(self):
        put(self.root / 'data_pipeline/registry.json', {'example': self.product})
        put(self.root / 'methods/weights.json', {'pddgen': {'stable': self.record}})

    def cached_file(self, *, repo_id, repo_type, revision, subfolder, filename, token, endpoint):
        self.assertEqual((repo_id, endpoint), ('MakWaiGong/PDDGen', 'https://huggingface.co'))
        self.assertIs(token, False)
        self.assertEqual(revision, {'model': 'b', 'dataset': 'a'}[repo_type] * 40)
        return str(self.cache / repo_type / subfolder / filename)

    def test_only_download_contacts_the_hub(self):
        self.assertEqual(self.data.status('example')['state'], 'missing')
        self.assertTrue(self.data.status('example')['published'])
        self.assertEqual(self.weights.list(), [])
        self.assertEqual(self.weights.list('pddgen'), ['stable'])
        self.assertFalse(self.weights.describe('pddgen', 'stable')['available'])
        with self.assertRaises(FileNotFoundError):
            self.data.resolve('example')
        with self.assertRaises(FileNotFoundError):
            self.weights.verify('pddgen', 'stable')
        self.download.assert_not_called()
        self.assertFalse((self.root / 'data').exists())

    def test_product_install_is_repeatable_and_not_a_cache_link(self):
        self.assertEqual(self.data.download('example'), self.local)
        self.assertEqual(self.data.status('example')['state'], 'present')
        self.assertEqual(self.data.verify('example')['checked'], 2)
        self.assertFalse((self.local / 'nested/sample.txt').samefile(self.ds / 'nested/sample.txt'))
        self.assertEqual(self.data.download('example'), self.data.resolve('example'))
        self.assertEqual(self.download.call_count, 2)
        put(self.local / 'nested/sample.txt', b'drift')
        self.assertEqual(self.data.status('example')['integrity'], 'unchecked')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.data.download('example')
        self.assertEqual(self.download.call_count, 2)
        self.assertEqual((self.local / 'nested/sample.txt').read_bytes(), b'drift')

    def test_pinned_data_link_only_allows_the_configured_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp).resolve()
            try:
                (self.root / 'data').symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'directory links unavailable: {exc}')
            config = self.root / 'configs/data.local.json'
            with self.assertRaisesRegex(ValueError, 'linked path'):
                self.data.status('example')
            put(config, {'root': str(self.cache)})
            with self.assertRaisesRegex(ValueError, 'data root'):
                self.data.download('example')
            self.download.assert_not_called()
            put(config, {'root': str(target)})
            self.assertEqual(self.client.paths.resolve('data'), target)
            self.assertEqual(self.data.download('example'), target / 'processed/example')
            self.assertTrue(self.data.resolve('example').samefile(self.local))
            self.assertEqual(self.data.verify('example')['checked'], 2)
            (target / 'processed/redirect').symlink_to(self.cache, target_is_directory=True)
            (self.root / 'weights').symlink_to(target, target_is_directory=True)
            for rel in ('data/processed/redirect/item', 'data/../outside', 'data//bad', 'weights/test'):
                with self.subTest(rel=rel), self.assertRaises(ValueError):
                    self.client.paths.resolve(rel)
            (target / 'processed/example/alias').symlink_to(self.ds, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'linked path'):
                self.data.verify('example')
        with self.assertRaisesRegex(ValueError, 'data root'):
            self.data.status('example')

    def test_pinned_data_root_does_not_fall_back_to_system_disk(self):
        put(self.root / 'configs/data.local.json', {'root': str(self.cache)})
        with self.assertRaisesRegex(ValueError, 'data root'):
            self.data.download('example')
        self.download.assert_not_called()
        self.assertFalse((self.root / 'data').exists())

    def test_receipt_only_does_not_pass_full_verification(self):
        put(self.local / 'receipt.json', {})
        self.assertEqual(self.data.resolve('example'), self.local)
        self.assertEqual(self.data.status('example')['state'], 'partial')
        with self.assertRaises(FileNotFoundError):
            self.data.verify('example')
        with self.assertRaises(FileNotFoundError):
            self.data.download('example')
        self.download.assert_not_called()

    def test_undeclared_file_rejected(self):
        self.data.download('example')
        put(self.local / 'other.txt', b'unexpected')
        with self.assertRaisesRegex(ValueError, 'undeclared file'):
            self.data.verify('example')

    def test_rollback_on_corruption_or_transport_failure(self):
        put(self.ds / 'nested/sample.txt', b'bad bytes')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.data.download('example')
        self.assertFalse(self.local.exists())
        self.assertEqual(list(self.local.parent.iterdir()), [])
        self.download.side_effect = [self.ds / 'receipt.json', TimeoutError('network interrupted')]
        with self.assertRaisesRegex(OSError, 'Hub download failed'):
            self.data.download('example')
        self.assertEqual(list(self.local.parent.iterdir()), [])

    def test_no_overwrite_if_another_writer_arrives(self):
        def competing_writer(**kwargs):
            put(self.local / 'user.txt', b'keep')
            return self.cached_file(**kwargs)
        self.download.side_effect = competing_writer
        with self.assertRaises(FileExistsError):
            self.data.download('example')
        self.assertEqual([p.name for p in self.local.iterdir()], ['user.txt'])

    def test_first_bad_asset_path_or_unpinned_release_stops_before_network(self):
        original = self.product['remote']
        for error in [{'revision': 'main'}, {'revision': '9a727a8'}, {'path': '../bad'}, {'repository': 'models'}]:
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.product['remote'] = {**original, **error}
                self.register()
                self.data.download('example')
        self.product['remote'] = original
        for names in (['../bad'], ['.git/config'], ['C:/tmp'], ['x\\y'], ['a', 'A'], ['a', 'a/b'], ['nul.txt']):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.product['files'] = {name: '0' * 64 for name in names}
                self.register()
                self.data.download('example')
        self.download.assert_not_called()

    def test_unpublished_local_products_are_not_remote_releases(self):
        self.product.pop('remote')
        self.register()
        self.assertFalse(self.data.status('example')['published'])
        with self.assertRaisesRegex(ValueError, 'no published release'):
            self.data.download('example')
        with self.assertRaisesRegex(ValueError, 'no published release'):
            self.weights.download('pddgen', 'other')
        self.download.assert_not_called()

    def test_missing_optional_client_does_not_break_offline_operations(self):
        with patch.dict(sys.modules, {'huggingface_hub': None}):
            self.assertEqual(self.data.list(), ['example'])
            self.assertEqual(self.weights.status('pddgen', 'stable')['state'], 'missing')
            with self.assertRaisesRegex(ImportError, 'huggingface_hub'):
                self.data.download('example')
        self.assertFalse(self.local.exists())

    def test_local_weight_not_misreported_as_independently_pinned(self):
        put(self.root / 'methods/weights.json', {})
        shutil.copytree(self.wt, self.model)
        self.assertFalse(self.weights.status('pddgen', 'stable')['published'])
        self.assertEqual(self.weights.verify('pddgen', 'stable')['scope'], 'local_manifest')
        self.assertEqual(self.weights.resolve('pddgen', 'stable'), self.model / 'params.bin')
        self.download.assert_not_called()

    def test_repository_type_must_match_before_install(self):
        source = self.root / 'configs/hub.json'
        cfg = json.loads(source.read_bytes())
        cfg['datasets']['repo_type'] = 'model'
        put(source, cfg)
        with self.assertRaisesRegex(ValueError, 'wrong Hub configuration'):
            self.data.download('example')
        self.download.assert_not_called()

    def test_weight_manifest_is_verified_before_payloads(self):
        put(self.wt / 'manifest.json', {**self.meta, 'file': 'other.bin'})
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.weights.download('pddgen', 'stable')
        self.assertEqual(self.download.call_count, 1)
        self.assertFalse(self.model.exists())
        for error in (dict(status='pending'), dict(version='other'), dict(file='../bad')):
            self.record['manifest_sha256'] = put(self.wt / 'manifest.json', {**self.meta, **error})
            self.register()
            with self.assertRaises(ValueError):
                self.weights.download('pddgen', 'stable')
            self.assertFalse(self.model.exists())
        self.assertEqual(self.download.call_count, 4)

    def test_weights_verify_sidecars_and_keep_local_api(self):
        artifact = self.weights.download('pddgen', 'stable')
        self.assertEqual(artifact, self.model / 'params.bin')
        self.assertEqual(self.weights.resolve('pddgen', 'stable'), artifact)
        self.assertEqual(self.weights.verify('pddgen', 'stable')['checked'], 3)
        self.assertEqual(self.weights.download('pddgen', 'stable'), artifact)
        self.assertEqual(self.download.call_count, 3)
        self.assertEqual(self.weights.list(), [('pddgen', 'stable')])
        put(self.model / 'config.json', {})
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.weights.verify('pddgen', 'stable')
        put(self.model / 'manifest.json', {**self.meta, 'status': 'draft'})
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.weights.resolve('pddgen', 'stable')

    def test_cli_commands_and_help(self):
        def invoke(*args):
            with patch.object(cli, 'ROOT', self.root), redirect_stdout(io.StringIO()) as text:
                cli.main(args)
                return json.loads(text.getvalue())
        self.assertEqual(invoke('weights', 'pddgen'), ['stable'])
        self.assertFalse(invoke('weights', 'pddgen', 'stable')['available'])
        self.assertEqual(invoke('status', 'weights', 'pddgen', 'stable')['state'], 'missing')
        self.assertEqual(invoke('download', 'data', 'example')['path'], str(self.local))
        self.assertEqual(invoke('verify', 'data', 'example')['checked'], 2)
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            cli.main(['download', 'weights', '--help'])
        self.assertEqual(stop.exception.code, 0)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            invoke('download', 'weights', 'pddgen', 'other')
        self.assertEqual(stop.exception.code, 2)
