"""CPU-only synthetic checks of query handling, diagonal KL and gradients."""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from pddgen.models.response_prior import ResponsePrior, functional_loss, posterior_kl


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class ResponsePriorTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(17)
        self.prior = ResponsePrior(genes=3, context_dim=2, latent_dim=4, hidden_dim=8)
        nan = float("nan")
        self.context = torch.tensor([[[1., 0.], [0., -1.], [nan, nan]],
                                     [[2., 1.], [nan, nan], [1., 3.]]])
        self.target = torch.tensor([[[1., nan, -1.], [nan, 2., nan], [nan, nan, nan]],
                                    [[0., 0., 0.], [nan, nan, nan], [nan, -1., nan]]])
        self.pred = torch.tensor([[[2., nan, 2.], [nan, 4., nan], [nan, nan, nan]],
                                  [[0., 3., 0.], [nan, nan, nan], [nan, 1., nan]]])
        self.weight = torch.tensor([[1., 3., 0.], [4., 0., 6.]])
        self.visible = self.target.isfinite()
        self.mask = self.visible.clone()
        self.mask[1, 1] = True  # A zero-weight pad can also contain stale mask bits.

    def test_per_condition_not_per_gene_weighting_and_gradients(self):
        pred = self.pred.requires_grad_()
        target = self.target.requires_grad_()
        loss = functional_loss(pred, target, self.mask, self.weight)
        # First row: (1*5 + 3*4)/4. Second row: (4*3 + 6*4)/10.
        torch.testing.assert_close(loss, torch.tensor([4.25, 3.6]))
        loss.sum().backward()
        expected = torch.tensor([[[0.25, 0., 0.75], [0., 3., 0.], [0., 0., 0.]],
                                 [[0., 0.8, 0.], [0., 0., 0.], [0., 2.4, 0.]]])
        torch.testing.assert_close(pred.grad, expected)
        torch.testing.assert_close(target.grad, -expected)

    def test_weight_scale_permutation_and_hidden_fill_are_irrelevant(self):
        order = [2, 0, 1]
        weight = (self.weight * torch.tensor([[1e38], [1e-30]]))[:, order]
        for fn, x in ((functional_loss, self.pred), (self.prior, self.context)):
            with self.subTest(fn=type(fn).__name__):
                expected = fn(x, self.target, self.mask, self.weight)
                actual = fn(x.nan_to_num(nan=1e6)[:, order], self.target.nan_to_num(nan=-1e6)[:, order],
                            self.mask[:, order], weight)
                torch.testing.assert_close(actual, expected)
                # Dropping a pad altogether does not change the remaining row.
                single = fn(x[:1, :2], self.target[:1, :2], self.mask[:1, :2], self.weight[:1, :2])
                first = tuple(t[:1] for t in expected) if isinstance(expected, tuple) else expected[:1]
                torch.testing.assert_close(single, first)

    def test_single_condition_reduces_to_visible_mse(self):
        loss = functional_loss(self.pred[:, :1], self.target[:, :1], self.mask[:, :1], self.weight[:, :1])
        torch.testing.assert_close(loss, torch.tensor([5., 3.]))
        pred = torch.tensor([[[300., float("inf")]]], dtype=torch.float16)
        loss = functional_loss(pred, torch.zeros_like(pred), torch.tensor([[[True, False]]]), torch.ones(1, 1))
        torch.testing.assert_close(loss, torch.tensor([90000.]))

    def test_prior_reads_context_mask_amplitude_and_relative_weights(self):
        c, t, m, w = self.context[:1, :1], self.target[:1, :1], self.mask[:1, :1], self.weight[:1, :1]
        t = t.nan_to_num()
        baseline = self.prior(c, t, m, w)
        for changed in ((-c, t, m, w), (c, 2 * t, m, w), (c, t, ~torch.zeros_like(m), w)):
            self.assertFalse(torch.allclose(torch.cat(baseline, -1), torch.cat(self.prior(*changed), -1)))
        args = (self.context[:1, :2], self.target[:1, :2], self.mask[:1, :2])
        a = self.prior(*args, torch.tensor([[1, 3]]))
        b = self.prior(*args, torch.tensor([[3, 1]]))
        self.assertFalse(torch.allclose(torch.cat(a, -1), torch.cat(b, -1)))

    def test_kl_backpropagates_through_prior_without_padding_leaks(self):
        context = self.context.requires_grad_()
        target = self.target.requires_grad_()
        mu, lv = self.prior(context, target, self.mask, self.weight)
        self.assertEqual(mu.shape, (2, 4))
        self.assertEqual(lv.shape, mu.shape)
        self.assertTrue(((lv >= -12) & (lv <= 8)).all())
        kl = posterior_kl(torch.ones_like(mu), torch.zeros_like(lv), mu, lv)
        self.assertEqual(kl.shape, (2,))
        kl.mean().backward()
        for tensor in (target, context, *self.prior.parameters()):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        self.assertFalse(target.grad[~self.visible].any())
        self.assertFalse(context.grad[self.weight == 0].any())

    def test_kl_direction_sum_and_identity_against_normal_distributions(self):
        params = [torch.randn(3, 5, dtype=torch.float64, requires_grad=True) for _ in range(4)]
        mq, lq, mp, lp = params
        q = torch.distributions.Normal(mq, (lq / 2).exp())
        p = torch.distributions.Normal(mp, (lp / 2).exp())
        expected = torch.distributions.kl_divergence(q, p).sum(dim=-1)
        actual = posterior_kl(*params)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(posterior_kl(mq, lq, mq, lq), torch.zeros_like(expected))
        actual.sum().backward()
        for x in params:
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_both_query_paths_reject_invalid_samples(self):
        t, m, w = self.target, self.mask, self.weight
        empty = m.clone()
        empty[0, 0] = False  # Other positive-weight conditions still have observations.
        cases = [(t, empty, w), (t, m.float(), w), (t, m[:, :1], w), (t, m, w[:, :1]),
                 (t[:, :0], m[:, :0], w[:, :0]), (t.masked_fill(self.visible, float("inf")), m, w)]
        for x in (0., -1., float("nan"), float("inf")):
            invalid = w.clone()
            invalid[1] = x
            cases.append((t, m, invalid))
        for fn, x in ((functional_loss, self.pred), (self.prior, self.context)):
            for i, args in enumerate(cases):
                with self.subTest(fn=type(fn).__name__, case=i), self.assertRaises(ValueError):
                    fn(x, *args)
            with self.assertRaises(ValueError):
                fn(x[..., :1], t, m, w)
            with self.assertRaises(ValueError):
                fn(torch.full_like(x, float("nan")), t, m, w)

    def test_dimension_and_gaussian_parameter_validation(self):
        for dims in ((0, 2, 4, 8), (3, -1, 4, 8), (3, 2, True, 8), (3, 2, 4, 1.5)):
            with self.assertRaises(ValueError):
                ResponsePrior(*dims)
        with self.assertRaises(ValueError):
            self.prior(self.context, self.target[..., :2], self.mask[..., :2], self.weight)
        x = torch.zeros(2, 4)
        for bad in (x[:1], x.unsqueeze(-1), x + float("inf")):
            with self.assertRaises(ValueError):
                posterior_kl(x, x, x, bad)


if __name__ == "__main__":
    unittest.main()
