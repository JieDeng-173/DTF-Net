import unittest

import torch

from dtf_net.api import build_fusion_model, fuse_precomputed
from dtf_net.losses import fusion_loss


class TrainingTest(unittest.TestCase):
    def test_update(self):
        torch.manual_seed(1)
        model = build_fusion_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        images = [torch.rand(1, c, 17, 19) for c in (3, 3, 1, 1)]
        out = fuse_precomputed(model, *images)
        loss = fusion_loss(out, torch.rand_like(images[0]))["total"]
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients and all(g.isfinite().all() for g in gradients))
        before = model.image_gate.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(model.image_gate.weight, before))
