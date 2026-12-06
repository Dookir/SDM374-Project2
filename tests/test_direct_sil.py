import unittest

import torch

from tsp_neural.direct_sil import DirectSIL, _sample_tours, sil_policy_loss
from tsp_neural.model import SIL


class DirectSILTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.prior_threads)

    def setUp(self):
        torch.manual_seed(13)
        self.backbone = SIL()
        self.model = DirectSIL(self.backbone)
        self.points = torch.rand(2, 7, 2)

    def test_adapter_matches_backbone_and_freezes_first_five_blocks(self):
        start, current = torch.tensor([0, 0]), torch.tensor([2, 4])
        available = torch.tensor([[1, 5, 6], [1, 3, 6]])
        original = self.backbone(self.points, start, current, available)
        actual = self.model.logits(self.model.prepare(self.points), available, start, current, start)
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        for name, p in self.backbone.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith(("decoder.layers.5.", "decoder.Linear_final.")))

    def test_replay_uses_sampled_actions_and_closed_cost(self):
        def generator():
            return torch.Generator().manual_seed(23)

        routes = _sample_tours(self.model, self.points, 4, 1.0, generator())
        self.assertTrue(torch.equal(routes.sort().values, torch.arange(7).expand_as(routes)))
        self.assertTrue((routes[:, :, 0] == 0).all())
        raw = self.points * 19 + 3
        tours = routes.flatten(0, 1)
        ordered = raw.repeat_interleave(4, dim=0)[torch.arange(len(tours))[:, None], tours]
        lengths = (ordered - ordered.roll(-1, dims=1)).norm(dim=2).sum(1).reshape(2, 4)
        teacher = torch.tensor([34., 42.])
        baseline = (lengths.sum(1, keepdim=True) - lengths) / 3
        advantage = ((lengths - baseline) / teacher[:, None]).flatten()
        cache = self.model.prepare(self.points.repeat_interleave(4, dim=0))
        log_probs = []
        for depth in range(1, 6):
            available = tours[:, depth:].sort().values
            scores = self.model.logits(cache, available, tours[:, 0], tours[:, depth - 1], tours[:, 0])
            chosen = available == tours[:, depth, None]
            log_probs.append(scores.log_softmax(-1)[chosen])
        expected = (torch.stack(log_probs).mean(0) * advantage).mean()
        actual, stats = sil_policy_loss(self.model, self.points, raw_points=raw, teacher_lengths=teacher,
                                       replay_steps=32, generator=generator())
        torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(stats["mean_length"], lengths.mean().item(), places=5)
        self.assertEqual((stats["sampled_tours"], stats["decisions_per_tour"]), (8, 5))
        actual.backward()
        self.assertTrue(torch.isfinite(self.backbone.decoder.Linear_final.weight.grad).all())
        self.assertGreater(self.backbone.decoder.Linear_final.weight.grad.norm().item(), 0)
        self.assertIsNone(self.backbone.encoder.embedding.weight.grad)


if __name__ == "__main__":
    unittest.main()
