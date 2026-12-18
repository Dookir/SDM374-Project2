"""Compare the frozen network to its bundled upstream forward pass on the same prefixes."""
import unittest

import torch

from submit_transformer import MODEL_ASSETS, load_solver


class UpstreamParityTests(unittest.TestCase):
    @torch.inference_mode()
    def test_next_city_and_probabilities(self):
        model = load_solver("cpu", model="base").model
        points = torch.rand((2, 23, 2), generator=torch.Generator().manual_seed(641))
        cache = model.prepare(points)
        prefix = torch.zeros(2, 1, dtype=torch.long)
        self.assertEqual(len(model.backbone.decoder.layers), 24)
        for _ in range(8):
            chosen, upstream, _, _ = model.backbone(points, prefix, None, prefix.size(1))
            keep = torch.ones(points.shape[:2], dtype=torch.bool)
            keep.scatter_(1, prefix, False)
            available = keep.nonzero(as_tuple=True)[1].reshape(len(points), -1)
            logits = model.logits(cache, available, prefix[:, 0], prefix[:, -1], prefix[:, -1])
            torch.testing.assert_close(logits.softmax(1), upstream.gather(1, available),
                                       atol=2e-5, rtol=2e-4)
            actual = available.gather(1, logits.argmax(dim=1, keepdim=True))
            self.assertTrue(torch.equal(chosen, actual[:, 0]))
            prefix = torch.cat((prefix, actual), dim=1)

    @torch.inference_mode()
    def test_both_trained_heads_change_scores_on_dense_input(self):
        points = torch.rand((1, 32, 2), generator=torch.Generator().manual_seed(122))
        points[:, 1:-1] *= 0.03
        points[:, -1] = 1
        start = torch.zeros(1, dtype=torch.long)
        candidates = torch.arange(1, 32)[None]
        def scores(model):
            return model.logits(model.prepare(points), candidates, start, start, start)
        base = scores(load_solver("cpu", model="base").model)
        for arm in ("hidden", "scale"):
            head = MODEL_ASSETS / (arm + "-0900.pt")
            model = load_solver("cpu", adapter=head).model
            self.assertEqual(arm, model.head.arm)
            delta = (scores(model) - base).abs()
            self.assertGreater(delta.max().item(), 0)
            self.assertLessEqual(delta.max().item(), 2.00001)
