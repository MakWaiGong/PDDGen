"""No network or model: check both Wei panels and their full method pool."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from analysis.reference_checks import chemical_tables as tables


class ReferenceTables(unittest.TestCase):
    def test_saved_comparison(self):
        self.assertEqual(tables.TARGET.read_text(encoding='utf-8'), tables.render())

    def test_only_the_two_chemical_views_are_reported(self):
        text = tables.render()
        self.assertEqual([s for s in text.splitlines() if s.startswith('## ')], ['## Wei 等 · 化学条件泛化'])
        for label in ('Fig.5a · 单药', 'Fig.5b · 组合'):
            self.assertEqual(text.count(label), 1)

    def test_missing_or_duplicate_chemical_method_is_rejected(self):
        read = tables.rows
        for duplicate in (False, True):
            def changed(path):
                rows = read(path)
                if path.name == 'paper_top100.csv':
                    i = next(i for i, r in enumerate(rows) if r['track'] == 'chemical_single')
                    if duplicate:
                        rows.append(rows[i])
                    else:
                        rows.pop(i)
                return rows
            with self.subTest(duplicate=duplicate), patch.object(tables, 'rows', changed):
                with self.assertRaisesRegex(ValueError, 'incomplete chemical method pool'):
                    tables.render()


if __name__ == '__main__':
    unittest.main()
