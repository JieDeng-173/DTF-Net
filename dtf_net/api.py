"""Fusion-only interface. Upstream restoration is not performed here."""
from collections.abc import Mapping
import torch
from torch import nn
from .model import DTFFusionNet


def build_fusion_model(width=32, residual_scale=0.25):
    if not isinstance(width, int) or width < 8 or width % 8:
        raise ValueError("width must be a positive multiple of 8")
    if not 0 <= residual_scale <= 1:
        raise ValueError("residual_scale must be between 0 and 1")
    # Identity receives an ALREADY restored target image with a singleton time axis.
    # It is not a substitute for TMT when starting from raw distorted frames.
    return DTFFusionNet(nn.Identity(), width=width, residual_scale=residual_scale)


def fuse_precomputed(model, template, temporal, flow, uncertainty):
    """D,T: float RGB [B,3,H,W]; M,U: float scalar maps [B,1,H,W], in [0,1]."""
    if not isinstance(model.stage1, nn.Identity):
        raise ValueError("Use build_fusion_model() for precomputed inputs")
    if template.ndim != 4 or template.shape[1] != 3:
        raise ValueError("template must have shape [B,3,H,W]")
    if temporal.shape != template.shape:
        raise ValueError("template and temporal must have identical shapes")
    if min(template.shape[-2:]) < 4:
        raise ValueError("Image dimensions must be at least 4")
    expected = (template.shape[0], 1, *template.shape[-2:])
    for name, value in [("template", template), ("temporal", temporal),
                        ("flow", flow), ("uncertainty", uncertainty)]:
        if name in {"flow", "uncertainty"} and tuple(value.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite floating-point values")
        if value.min() < 0 or value.max() > 1:
            raise ValueError(f"{name} must be normalized to [0,1]")
        if value.device != template.device or value.dtype != template.dtype:
            raise ValueError("All inputs must share device and dtype")
    return model(temporal.unsqueeze(2), template, 0, flow, uncertainty)


def load_fusion_checkpoint(model, path):
    """Load an original model checkpoint or a fusion-only state dict, strictly.

    Only stage1.* keys are omitted. Missing fusion tensors are never ignored.
    Legacy checkpoints lack residual_scale metadata: the caller must provide
    the value used during training (the supplied source defaults to 0.25).
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must be a mapping")
    expected = {"width": model.d0.body[0].out_channels, "fusion_mode": "gate",
                "image_fusion_mode": "gate", "use_flow": True,
                "use_uncertainty": True, "use_residual": True,
                "residual_scale": model.residual_scale}
    for key, value in expected.items():
        if key in checkpoint and checkpoint[key] != value:
            raise ValueError(f"Checkpoint {key}={checkpoint[key]!r}; expected {value!r}")
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Empty or invalid model state")
    state = {k.removeprefix("module."): v for k, v in state.items()}
    skipped = [k for k in state if k.startswith("stage1.")]
    fusion = {k: v for k, v in state.items() if not k.startswith("stage1.")}
    model.load_state_dict(fusion, strict=True)
    return {"loaded_tensors": len(fusion), "omitted_stage1_tensors": len(skipped)}
