import tempfile
import unittest
from pathlib import Path
import torch
from dtf_net import build_fusion_model, fuse_precomputed, load_fusion_checkpoint


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.model = build_fusion_model(width=8)
        self.inputs = [torch.rand(2, c, 17, 19) for c in (3, 3, 1, 1)]

    def test_initialization_and_multiscale_shapes(self):
        out = fuse_precomputed(self.model, *self.inputs)
        self.assertTrue(torch.allclose(out["final"], sum(self.inputs[:2]) / 2))
        self.assertEqual([tuple(g.shape) for g in out["feature_gates"]],
                         [(2, 8, 17, 19), (2, 16, 9, 10), (2, 32, 5, 5)])

    def test_prior_influence_and_gradient(self):
        with torch.no_grad():
            self.model.image_gate.weight[:, -2:].fill_(0.1)
        out = fuse_precomputed(self.model, *self.inputs)
        zeros = [*self.inputs[:2], torch.zeros_like(self.inputs[2]),
                 torch.zeros_like(self.inputs[3])]
        other = fuse_precomputed(self.model, *zeros)
        self.assertFalse(torch.allclose(out["image_gate"], other["image_gate"]))
        out["final"].square().mean().backward()
        grad = self.model.residual_head.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_checkpoint_strictness(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            state = dict(self.model.state_dict())
            state["stage1.example"] = torch.ones(1)
            torch.save({"model": state, "width": 8}, path)
            report = load_fusion_checkpoint(self.model, path)
            self.assertEqual(report["omitted_stage1_tensors"], 1)
            del state["image_gate.weight"]
            torch.save({"model": state}, path)
            with self.assertRaises(RuntimeError):
                load_fusion_checkpoint(self.model, path)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            fuse_precomputed(self.model, *self.inputs[:3], torch.zeros(2, 1, 16, 19))
        with self.assertRaises(ValueError):
            fuse_precomputed(self.model, self.inputs[0] * 2, *self.inputs[1:])


if __name__ == "__main__":
    unittest.main()
