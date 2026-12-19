"""Local engineering checks only: synthetic strings, no training corpus or scoring."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from pddgen.models.molecule import MoleculeVAE


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class MoleculeVAETest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(13)

    def test_unseen_symbols_are_distinct_and_padding_does_not_change_features(self):
        model = MoleculeVAE(8, 16, 32)
        short = model.tokenize(["C"])
        strings = ["C", "CCl", "CBr", "[13CH3][SiH3]", "C[C@H](O)N", "C[C@@H](O)N", r"F/C=C\F"]
        tokens = model.tokenize(strings)
        self.assertEqual(tokens.dtype, torch.long)
        self.assertEqual(tokens.shape, (len(strings), max(map(len, strings)) + 2))
        self.assertEqual(tokens.unique(dim=0).size(0), len(strings))
        self.assertEqual(short[0].tolist(), tokens[0, :3].tolist())
        self.assertTrue(tokens[0, 3:].eq(0).all())
        self.assertNotEqual(short[0, 0].item(), short[0, -1].item())
        mu, lv = model.encode(tokens)
        self.assertEqual(mu.shape, (len(strings), 8))
        self.assertEqual(lv.shape, mu.shape)
        torch.testing.assert_close(model.encode(tokens), (mu, lv), atol=0, rtol=0)
        torch.testing.assert_close(model.encode(short), (mu[:1], lv[:1]))
        self.assertFalse(torch.equal(mu[1], mu[2]))

    def test_input_errors_are_not_silent_truncation_or_replacement(self):
        model = MoleculeVAE(4, 8, 3)
        self.assertEqual(model.tokenize(["CCO"]).shape, (1, 5))
        for batch in ([], [""], ["CCOC"], ["C O"], ["Cé"], "CO"):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                model.tokenize(batch)
        for temperature in (-1, float("inf"), float("nan")):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                model.generate(torch.zeros(1, 4), temperature=temperature, generator=torch.Generator())

    def test_loss_has_per_molecule_weight_and_counts_eos_not_padding(self):
        model = MoleculeVAE(2, 8, 4).eval()
        tokens = model.tokenize(["C", "CCCC"])
        mu = torch.tensor([[1.0, 2.0], [0.0, -1.0]])
        lv = torch.tensor([[0.0, -1.0], [0.5, 0.0]])
        with torch.no_grad():
            model.readout.weight.zero_()
            model.readout.bias.zero_()
            model.readout.bias[0] = 1.0  # EOS is the first predicted class.
        rec, kl = model.loss(tokens, mu, lv)
        expected_rec = model.readout.bias.logsumexp(0) - (1 / 2 + 1 / 5) / 2
        expected_kl = (mu.square() + lv.exp() - lv - 1).sum() / (2 * len(tokens))
        torch.testing.assert_close(rec, expected_rec)
        torch.testing.assert_close(kl, expected_kl)

    def test_reconstruction_gradient_reaches_both_posterior_parameters(self):
        model = MoleculeVAE(4, 16, 16)
        tokens = model.tokenize(["CCO", "C1CC1"])
        mu, lv = model.encode(tokens)
        mu.retain_grad()
        lv.retain_grad()
        rec, kl = model.loss(tokens, mu, lv)
        self.assertEqual((rec.ndim, kl.ndim), (0, 0))
        rec.backward()  # no KL shortcut for the log-variance gradient
        for tensor in (mu, lv, model.encoder.weight_ih_l0, model.condition.weight, model.readout.weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_greedy_preserves_invalid_strings_failures_duplicates_and_order(self):
        model = MoleculeVAE(4, 8, 2)
        _, c, branch, eos = model.tokenize(["C("])[0].tolist()
        # Six rows: early EOS, empty, unfinished, malformed but terminated,
        # duplicate of the first, nonfinite latent. Only three steps are allowed.
        steps = iter([[c, eos, c, c, c, c], [eos, c, c, branch, eos, eos], [c, c, c, eos, c, c]])

        def force_step(module, inputs, logits):
            ids = torch.tensor(next(steps)) - eos
            return logits.zero_().scatter_(2, ids[:, None, None], 1.0)

        model.readout.register_forward_hook(force_step)
        z = torch.zeros(6, 4)
        z[-1, 0] = float("nan")
        rng = torch.Generator().manual_seed(7)
        before = rng.get_state()
        attempts = model.generate(z, temperature=0, generator=rng)
        self.assertEqual(attempts, ["C", None, None, "C(", "C", None])
        self.assertTrue(torch.equal(before, rng.get_state()))

    def test_positive_temperature_uses_only_supplied_random_stream(self):
        model = MoleculeVAE(4, 8, 6)
        _, c, n, eos = model.tokenize(["CN"])[0].tolist()
        with torch.no_grad():
            model.readout.weight.zero_()
            model.readout.bias.fill_(-100)
            model.readout.bias[[0, c - eos, n - eos]] = 0.0

        def draw(seed):
            rng = torch.Generator().manual_seed(seed)
            return model.generate(torch.zeros(32, 4), temperature=0.8, generator=rng)

        before = torch.get_rng_state()
        first = draw(3)
        self.assertEqual(first, draw(3))
        self.assertNotEqual(first, draw(4))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_tiny_training_reconstructs_from_reordered_latents_without_prefixes(self):
        # Training-path regression, not a claim about unseen molecules.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = MoleculeVAE(8, 32, 5)
        strings = ["C", "N", "CC", "CO", "NC", "NO"]
        tokens = model.tokenize(strings)
        opt = torch.optim.Adam(model.parameters(), lr=0.015)
        for _ in range(100):
            rec, kl = model.loss(tokens, *model.encode(tokens))
            opt.zero_grad()
            (rec + 0.001 * kl).backward()
            opt.step()
        model.eval()
        mu, _ = model.encode(tokens)
        results = model.generate(mu.flip(0), temperature=0, generator=torch.Generator())
        self.assertEqual(results, strings[::-1])

    @unittest.skipUnless(HAS_TORCH and torch.cuda.is_available(), "CUDA not available")
    def test_cuda_batch_backward_and_sampling(self):
        model = MoleculeVAE(4, 16, 8).cuda()
        tokens = model.tokenize(["C", "c1ccccc1"])
        self.assertTrue(tokens.is_cuda)
        mu, lv = model.encode(tokens)
        rec, kl = model.loss(tokens, mu, lv)
        (rec + kl).backward()
        self.assertTrue(torch.isfinite(model.condition.weight.grad).all())
        rng = torch.Generator(device=mu.device).manual_seed(9)
        self.assertEqual(len(model.generate(mu, temperature=0.7, generator=rng)), 2)


if __name__ == "__main__":
    unittest.main()
