"""Offline unit tests for the independent chemistry evaluator."""

from importlib.util import find_spec
from math import inf, nan, sqrt
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pddgen.evaluation.chemistry import (
    describe_smiles, frechet_distance, internal_diversity, rdkit_version, tanimoto,
)


class OptionalDependencyTest(unittest.TestCase):
    def test_missing_rdkit_is_not_an_invalid_molecule(self):
        with patch.dict(sys.modules, {"rdkit": None}):
            with self.assertRaisesRegex(RuntimeError, "RDKit"):
                describe_smiles("CCO")
            with self.assertRaisesRegex(RuntimeError, "RDKit"):
                rdkit_version()

    def test_missing_numpy_does_not_disable_fingerprints(self):
        with patch.dict(sys.modules, {"numpy": None}):
            self.assertEqual(tanimoto([1], {1}), 1.0)
            with self.assertRaisesRegex(RuntimeError, "NumPy"):
                frechet_distance([[0], [1]], [[1], [2]])


@unittest.skipUnless(find_spec("rdkit"), "RDKit not installed")
class SmilesTest(unittest.TestCase):
    def test_real_rdkit_and_binary_morgan(self):
        from rdkit import Chem, rdBase
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

        self.assertEqual(rdkit_version(), rdBase.rdkitVersion)
        result = describe_smiles("Cc1ccccc1")
        self.assertEqual(set(result), {"parent_id", "scaffold_id", "fingerprint"})
        self.assertEqual(result["scaffold_id"], "c1ccccc1")
        fp = result["fingerprint"]
        self.assertTrue(fp)
        self.assertEqual(fp, sorted(set(fp)))
        self.assertTrue(all(type(bit) is int and 0 <= bit < 2048 for bit in fp))
        morgan = GetMorganGenerator(radius=2, fpSize=2048)
        expected = morgan.GetFingerprint(Chem.MolFromSmiles("c1ccccc1C"))
        self.assertEqual(fp, list(expected.GetOnBits()))

    def test_acyclic_and_mapped_duplicates(self):
        result = describe_smiles("CCO")
        self.assertEqual(result["parent_id"], "CCO")
        self.assertIsNone(result["scaffold_id"])
        self.assertEqual(result, describe_smiles("OCC"))
        self.assertEqual(result, describe_smiles("[CH3:9][CH2:1][OH:8]"))

    def test_neutralization_does_not_erase_stereochemistry_or_isotopes(self):
        self.assertEqual(describe_smiles("CC(=O)[O-]"), describe_smiles("OC(C)=O"))
        first = describe_smiles("C[C@H](N)O")
        second = describe_smiles("C[C@@H](N)O")
        self.assertNotEqual(first["parent_id"], second["parent_id"])
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertNotEqual(describe_smiles("[13CH3]CO")["parent_id"], "CCO")

    def test_invalid_or_ambiguous_inputs(self):
        from rdkit import rdBase

        invalid = (None, "", " ", " CCO", "CCO ", "C\nO", "CO\x00C", "CCO ethanol",
                   "CO\tname", "CO |$C;O$|", "CCO|$;;$|", "C1CC", "C(C)(C)(C)(C)C",
                   "not-a-smiles", "C*", "C[1*]", "C~C", "CC>>CO")
        with rdBase.BlockLogs():
            for raw in invalid:
                with self.subTest(raw=raw):
                    self.assertIsNone(describe_smiles(raw))

    def test_never_select_a_component(self):
        for raw in ("CCO.O", "C1.C1", "CC(=O)[O-].[Na+]", "CC(=O)O[Na]"):
            with self.subTest(raw=raw):
                self.assertIsNone(describe_smiles(raw))


class FingerprintTest(unittest.TestCase):
    def test_tanimoto_set_semantics(self):
        self.assertAlmostEqual(tanimoto([0, 1, 1], {1, 2}), 1 / 3)
        self.assertEqual(tanimoto({0}, [1]), 0.0)
        self.assertEqual(tanimoto({1, 2}, [2, 1]), 1.0)

    def test_reject_invalid_bits(self):
        for bad in ([], set(), [-1], [True], [1.0], ["1"], "12"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tanimoto([1], bad)
        with self.assertRaises(ValueError):
            internal_diversity([[1], []])

    def test_diversity_keeps_duplicate_entries_but_excludes_diagonal(self):
        self.assertIsNone(internal_diversity([]))
        self.assertIsNone(internal_diversity([[1]]))
        self.assertEqual(internal_diversity([[1], [1]]), 0.0)
        self.assertAlmostEqual(internal_diversity([[1], [1], {2}]), 2 / 3)
        self.assertAlmostEqual(internal_diversity([[1], [1, 2], [2]]), 2 / 3)


@unittest.skipUnless(find_spec("numpy"), "NumPy not installed")
class FrechetTest(unittest.TestCase):
    def test_unbiased_one_dimensional_covariances(self):
        # Means 1, 3; sample variances 2, 8.  (1-3)^2 + (sqrt(2)-sqrt(8))^2 = 6.
        self.assertAlmostEqual(frechet_distance([[0], [2]], [[1], [5]]), 6.0)

    def test_zero_and_noncommuting_singular_covariances(self):
        x = [[-1, 0], [1, 0]]
        self.assertAlmostEqual(frechet_distance(x, x[::-1]), 0.0)
        self.assertAlmostEqual(frechet_distance(x, [[-1, -1], [1, 1]]), 2.0)
        self.assertAlmostEqual(frechet_distance(x, [[0, -1], [0, 1]]), 4.0)
        self.assertAlmostEqual(frechet_distance([[1, 2]] * 2, [[4, 6]] * 3), 25.0)

    def test_unequal_sample_counts_and_rank_deficiency(self):
        x = [[-1, 0, 0], [1, 0, 0]]
        y = x + [[0, 0, 0]]
        expected = (sqrt(2) - 1) ** 2
        self.assertAlmostEqual(frechet_distance(x, y), expected)
        self.assertAlmostEqual(frechet_distance(y, x), expected)

    def test_small_shift_with_large_covariance(self):
        x = [[-1e8], [1e8]]
        self.assertAlmostEqual(frechet_distance(x, [[-1e8 + 1], [1e8 + 1]]), 1.0)

    def test_insufficient_data(self):
        for too_short in ([], [[1]]):
            self.assertIsNone(frechet_distance(too_short, [[0], [1]]))
            self.assertIsNone(frechet_distance([[0], [1]], too_short))

    def test_invalid_data_is_not_silently_dropped(self):
        for invalid in ([[nan]], [[inf], [1]], [[1], [-inf]], [[0], [1, 2]],
                        [[1, 2], [3, 4]], [[], []], [1, 2], [["text"]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                frechet_distance([[1], [2]], invalid)
        with self.assertRaises(ValueError):
            frechet_distance([[1, 2]], [[1]])


if __name__ == "__main__":
    unittest.main()
