"""Synthetic forward pass only: no trained restoration is demonstrated."""
import torch
from dtf_net import build_fusion_model, fuse_precomputed


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = build_fusion_model().eval()
    d, t = torch.rand(1, 3, 33, 35), torch.rand(1, 3, 33, 35)
    m, u = torch.rand(1, 1, 33, 35), torch.rand(1, 1, 33, 35)
    with torch.inference_mode():
        out = fuse_precomputed(model, d, t, m, u)
    print("Synthetic demo; UNTRAINED model, not a paper result.")
    print("Output:", tuple(out["final"].shape))
    print("Feature gates:", [tuple(g.shape) for g in out["feature_gates"]])
    print("Zero-initialized heads output the equal blend:",
          torch.allclose(out["final"], (d + t) / 2))


if __name__ == "__main__":
    main()
