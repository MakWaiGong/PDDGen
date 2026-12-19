"""Synthetic, single-attempt checks; no training, data or evaluator required."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from pddgen.models import grammar
    from pddgen.models.molecule import MoleculeVAE


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class GrammarTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(42)

    def test_shared_syntax_subset(self):
        for text in ("B", "ClCBr", "C(=O)(N)CC", "CC(C(N)O)F", "C#N", r"F/C=C\F",
                     "C0CC0", "C1CC1C1CC1", "C1(CC1)", "C(C1)C1", "C=1CC=1", "C1CC=1",
                     "c1ccc2[nH]ccc2c1", "C12(CCCCC1)CCCCC2", "[13CH3][SiH3]", "[2H]O",
                     "C[C@@H](O)N", "[N+](=O)[O-]", "[NH4+]", "[0C]", "[Se-2]", "[C@](F)(Cl)(Br)I"):
            with self.subTest(text=text):
                self.assertTrue(grammar.accepts(text))
        # Syntax alone deliberately does not assert chemical validity.
        self.assertTrue(grammar.accepts("C(F)(F)(F)(F)F"))

    def test_rejects_malformed_and_out_of_subset(self):
        for text in (None, "", " C", "C\n", "C.C", "*", "H", "Clrl", "Bl", "C@H", "C1", "C11",
                     "C1C1", "C12CC12", "C=1CC-1", "C1(C1)", "C1CC2", "C%10CC%10", "1CC1",
                     "(O)C", "C()", "C(C", "C((N))", "C(=)", "C)C", "C(1)CC1", "C=(N)",
                     "=O", "C-", "C==C", "C=/N", "[]", "[13]", "[1234C]", "[02O+8]", "[C@@@H]",
                     "[C+H]", "[NH3++-]", "[CH3:1]", "[X]", "[H@@]", "[nH", "C]", "[C](O"):
            with self.subTest(text=text):
                self.assertFalse(grammar.accepts(text))

    def _script(self, targets, length, *, preferred=(), bad_z=(), bad_logits=()):
        """Install per-step scores; preferred (row, step, token) must lose to the mask."""
        model = MoleculeVAE(3, 8, length)
        tokens = model.tokenize(targets)
        eos = tokens[0, len(targets[0]) + 1].item()
        scores = torch.full((length + 1, len(targets), model.readout.out_features), -100.0)
        for i, text in enumerate(targets):
            for step in range(len(text) + 1):
                scores[step, i, tokens[i, step + 1] - eos] = 1.0
        for i, step, ch in preferred:
            idx = model.tokenize([ch])[0, 1] - eos if ch else 0
            scores[step, i, idx] = 100.0
        for i, step in bad_logits:
            scores[step, i, 0] = torch.nan

        calls = []

        def force_step(module, inputs, output):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(len(output))
            return scores[len(calls) - 1].unsqueeze(1)

        model.readout.register_forward_hook(force_step)
        z = torch.zeros(len(targets), 3)
        for i in bad_z:
            z[i, 0] = torch.inf
        rng = torch.Generator().manual_seed(2)
        before = rng.get_state()
        raw = grammar.generate(model, z, temperature=0.0, generator=rng)
        self.assertTrue(torch.equal(before, rng.get_state()))
        self.assertTrue(model.training)
        self.assertEqual(calls, [len(targets)] * len(calls))
        return raw, len(calls)

    def test_mask_precedes_greedy_choice_and_preserves_order_and_duplicates(self):
        targets = ["C", "C1CC1", "C(=O)N", "[NH4+]", "C", "ClCBr"]
        preferred = [(0, 0, ""), (1, 0, "1"), (1, 2, "1"), (1, 3, "1"), (1, 4, ""),
                     (2, 2, ")"), (2, 3, ""), (2, 4, ""), (3, 1, "]"), (3, 3, "@"),
                     (3, 5, ""), (4, 1, ")"), (5, 1, "r"), (5, 4, "l")]
        raw, calls = self._script(targets, 12, preferred=preferred)
        self.assertEqual(raw, targets)
        self.assertEqual(calls, 7)

    def test_length_budget_reserves_closures_and_an_extra_eos_step(self):
        targets = ["CCCCC", "C1CC1", "CC(N)", "CC[C]", "CCCCC", "CCCCC"]
        preferred = [(0, 4, "="), (0, 5, "C"), (1, 4, "N"), (2, 4, "O"),
                     (3, 3, "1"), (3, 4, "@"), (4, 3, "("), (4, 4, "["), (5, 2, "1")]
        self.assertEqual(self._script(targets, 5, preferred=preferred), (targets, 6))
        self.assertEqual(self._script(["N"], 1, preferred=[(0, 0, "["), (0, 1, "O")]), (["N"], 2))

    def test_empty_mask_and_nonfinite_rows_are_not_retried_or_repaired(self):
        # After C12CC1 the only remaining label would duplicate an edge.
        targets = ["C12CC12", "C1CC1", "C", "N", "C1CC1"]
        raw, calls = self._script(targets, 7, bad_z=[2], bad_logits=[(3, 1), (4, 6)])
        self.assertEqual(raw, [None, "C1CC1", None, None, "C1CC1"])
        self.assertEqual(calls, 7)

    def test_input_validation_and_empty_batch(self):
        model = MoleculeVAE(3, 8, 8)
        rng = torch.Generator()
        for t in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                grammar.generate(model, torch.zeros(1, 3), temperature=t, generator=rng)
        for shape in ((3,), (1, 2), (1, 1, 3)):
            with self.assertRaises(ValueError):
                grammar.generate(model, torch.zeros(shape), temperature=0, generator=rng)
        self.assertEqual(grammar.generate(model, torch.zeros(0, 3), temperature=1, generator=rng), [])

    def _check_sampling(self, device, rng_device):
        model = MoleculeVAE(3, 8, 16).eval().to(device)
        z = torch.zeros(32, 3, device=device)
        z[0, 0] = torch.nan
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        before = torch.get_rng_state()
        if z.is_cuda:
            cuda_before = torch.cuda.get_rng_state()

        def draw(seed):
            rng = torch.Generator(device=rng_device).manual_seed(seed)
            return grammar.generate(model, z, temperature=0.8, generator=rng)

        raw = draw(13)
        self.assertEqual(raw, draw(13))
        self.assertNotEqual(raw, draw(14))
        self.assertEqual(len(raw), len(z))
        self.assertIsNone(raw[0])
        completed = [s for s in raw if s is not None]
        self.assertTrue(completed)
        self.assertTrue(all(grammar.accepts(s) and len(s) <= model.max_length for s in completed))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        if z.is_cuda:
            self.assertTrue(torch.equal(cuda_before, torch.cuda.get_rng_state()))
        self.assertFalse(model.training)
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in model.state_dict().items()))

    def test_seeded_cpu_sampling_leaves_vae_and_global_rng_untouched(self):
        self._check_sampling("cpu", "cpu")

    @unittest.skipUnless(HAS_TORCH and torch.cuda.is_available(), "CUDA not available")
    def test_cuda_inference_with_cpu_and_cuda_generators(self):
        for rng_device in ("cpu", "cuda"):
            with self.subTest(rng_device=rng_device):
                self._check_sampling("cuda", rng_device)


if __name__ == "__main__":
    unittest.main()
