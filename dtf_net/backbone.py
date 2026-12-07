from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


def _load_state(path: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    if state and next(iter(state)).startswith("module."):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return state


class OfficialStage1Adapter(nn.Module):
    """Expose official TMT Stage1 with the common [B,C,T,H,W] convention."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        value = self.model(x.permute(0, 2, 1, 3, 4))
        if isinstance(value, (tuple, list)):
            value = value[-1]
        return value.permute(0, 2, 1, 3, 4)


def build_tmt_stage1(code_root: str, checkpoint: str) -> nn.Module:
    code_root = str(Path(code_root).resolve())
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from model.UNet3d_TMT import DetiltUNet3DS

    model = DetiltUNet3DS(norm="LN", residual="pool", conv_type="dw")
    model.load_state_dict(_load_state(checkpoint), strict=True)
    return OfficialStage1Adapter(model)
