"""Repository contract and offline intake checks. Never read a real review package."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / '.agents/skills/pddgen-platform'
sys.path.insert(0, str(SKILL / 'scripts'))
import check_acceptance as intake
import check_layout as layout


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value.encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class Governance(unittest.TestCase):
    def test_checkout_docs_and_templates(self):
        summary = layout.check_layout(ROOT)
        self.assertGreaterEqual(summary['documented'], summary['registered'])
        for name, fields in intake.TABLES.items():
            with (SKILL / 'templates' / name).open(encoding='utf-8') as stream:
                rows = csv.reader(stream, delimiter='\t')
                self.assertEqual(next(rows), fields)
                if name == 'gates.tsv':
                    self.assertEqual([(r[0], r[1]) for r in rows], [(key, 'PARTIAL') for key in intake.GATES])

    def test_incomplete_or_mismatched_task(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            put(root / 'benchmarks/registry.json', '{"toy": {}}')
            with self.assertRaisesRegex(ValueError, 'missing task'):
                layout.check_tasks(root)
            dest = root / 'benchmarks/tasks/toy'
            put(dest / 'README.md', '## 01 Short')
            with self.assertRaisesRegex(ValueError, '01–13'):
                layout.check_tasks(root)
            put(dest / 'README.md', (SKILL / 'templates/task.md').read_text(encoding='utf-8'))
            put(dest / 'figures.json', '{"task_id": "other"}')
            with self.assertRaisesRegex(ValueError, 'figure/task'):
                layout.check_tasks(root)

    def test_mirror_is_not_a_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            put(Path(d) / '.remote-ssh.json', '{}')
            with self.assertRaisesRegex(ValueError, 'mirror'):
                layout.checkout(Path(d))

    def test_index_protects_local_paths_and_requires_policy(self):
        good = set(layout.REQUIRED) | {'data/manifests/meta.json', 'data/splits/README.md'}
        layout.check_index(good)
        with self.assertRaisesRegex(ValueError, 'missing in Git'):
            layout.check_index(good - {'AGENTS.md'})
        for name in ('data', 'data/raw/x', 'data/incoming/review', 'configs/data.local.json',
                     '.remote-ssh.json', 'weights/abc/x', 'runs/test/report', 'src/example.ckpt'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'local asset'):
                layout.check_index(good | {name})


class Intake(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pack = self.root / 'data/incoming/toy'
        put(self.pack / 'acceptance.md', '# Test-only review of toy')
        self.gates = []
        for gate in intake.GATES:
            name = 'evidence/' + gate + '.txt'
            self.gates.append([gate, 'PASS', name, put(self.pack / name, gate), 'synthetic fixture'])
        self.source = 'staging/candidate.txt'
        self.target = 'benchmarks/tasks/toy/README.md'
        self.digest = put(self.pack / self.source, 'candidate')
        self.routes = [[self.source, self.target, 'copy', self.digest, '-']]

    def review(self):
        for table, rows in [('gates.tsv', self.gates), ('migration.tsv', self.routes)]:
            with (self.pack / table).open('w', encoding='utf-8', newline='') as stream:
                csv.writer(stream, delimiter='\t').writerows([intake.TABLES[table], *rows])
        return intake.review(self.root, 'toy')

    def test_read_only_review_and_status_precedence(self):
        self.routes.append(['origin/a', '-', 'hold', put(self.pack / 'origin/a', 'source'), '-'])
        result = self.review()
        self.assertEqual(result['state'], 'READY_FOR_REVIEW')
        self.assertFalse(result['approved'])
        self.assertFalse((self.root / self.target).exists())
        self.assertEqual((result['sources'], result['targets']), (2, 1))
        self.gates[0][1:4] = ['PARTIAL', '', '']
        self.assertEqual(self.review()['state'], 'PARTIAL')
        self.gates[1][1] = 'BLOCKED'
        self.assertEqual(self.review()['state'], 'BLOCKED')

    def test_missing_duplicate_and_tampered_evidence(self):
        last = self.gates.pop()
        with self.assertRaisesRegex(ValueError, 'missing mandatory'):
            self.review()
        self.gates.append(self.gates[0])
        with self.assertRaisesRegex(ValueError, 'duplicate gate'):
            self.review()
        self.gates[-1] = last
        put(self.pack / last[2], 'altered')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.review()

    def test_existing_target_and_preimage_mismatch(self):
        old = put(self.root / self.target, 'old')
        with self.assertRaisesRegex(ValueError, 'target exists'):
            self.review()
        self.routes[0][2:] = ['replace', self.digest, old]
        self.assertEqual(self.review()['state'], 'READY_FOR_REVIEW')
        put(self.root / self.target, 'candidate')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.review()
        self.routes[0][2:] = ['reuse', self.digest, self.digest]
        self.assertFalse(self.review()['approved'])
        put(self.pack / self.source, 'changed')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.review()

    def test_unsafe_or_conflicting_routes(self):
        for dest in ('../x', 'data/incoming/x', '/abs/x', 'data/raw/../x', 'docs/x*',
                     'configs/data.local.json', 'history/x', 'runs/abc', 'api/.git/config'):
            self.routes[0][1] = dest
            with self.subTest(target=dest), self.assertRaises(ValueError):
                self.review()
        self.routes[0][1] = self.target
        extra = put(self.pack / 'staging/other', 'other')
        with self.assertRaisesRegex(ValueError, 'unlisted'):
            self.review()
        for dest in (self.target, self.target + '/child', self.target.lower()):
            self.routes[1:] = [['staging/other', dest, 'copy', extra, '-']]
            with self.subTest(duplicate=dest), self.assertRaisesRegex(ValueError, 'conflicting'):
                self.review()

    def test_cannot_modify_raw_file_or_read_outside_package(self):
        old = put(self.root / 'data/raw/x', 'original')
        self.routes[0][1:] = ['data/raw/x', 'replace', self.digest, old]
        with self.assertRaisesRegex(ValueError, 'cannot replace'):
            self.review()
        self.routes[0][0] = '../outside'
        with self.assertRaises(ValueError):
            self.review()
        with self.assertRaises(ValueError):
            intake.review(self.root, '../outside')

    def test_pinned_root_is_allowed_but_nested_links_are_not(self):
        repo = self.root / 'checkout'
        put(repo / 'configs/data.local.json', json.dumps({'root': str(self.root / 'data')}))
        self.review()
        try:
            (repo / 'data').symlink_to(self.root / 'data', target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(str(exc))
        self.assertEqual(intake.review(repo, 'toy')['state'], 'READY_FOR_REVIEW')
        (self.pack / 'staging/redirect').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'linked staged'):
            intake.review(repo, 'toy')
