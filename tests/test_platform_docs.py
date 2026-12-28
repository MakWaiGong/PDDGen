"""Keep GitHub navigation usable in a source-only checkout."""
import hashlib
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PlatformDocumentation(unittest.TestCase):
    def test_archived_readme_is_not_the_editable_homepage(self):
        # Original README commitment in the archived V1 run index, absent in source-only clones.
        self.assertEqual(hashlib.sha256((ROOT / 'README.md').read_bytes()).hexdigest(),
                         '8cbe9b5dfb6285df9197c61cce0a03b39f1a829ce08465142960b4c7a61ddf08')
        self.assertTrue((ROOT / '.github/README.md').is_file())

    def test_navigation_does_not_depend_on_local_assets(self):
        for name in ('.github/README.md', 'docs/github-maintenance.md', 'PLATFORM.md', 'CONTRIBUTING.md',
                     'docs/hub/README.md', 'docs/hub/dataset/README.md', 'docs/hub/model/README.md'):
            source = ROOT / name
            links = re.findall(r'\]\(([^)\n]+)\)', source.read_text(encoding='utf-8'))
            self.assertTrue(links, name)
            for link in links:
                if link.startswith(('https://', '#')):
                    continue
                with self.subTest(document=name, link=link):
                    dest = (source.parent / link.split('#', 1)[0]).resolve()
                    self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), link)
