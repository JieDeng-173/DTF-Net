from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class PriorGuidedGate(nn.Module):
    """Pixel-wise feature fusion controlled by registration reliability."""

    def __init__(self, channels: int, mode: str = "gate"):
        super().__init__()
        if mode not in {"gate", "concat", "average"}:
            raise ValueError("mode must be gate, concat, or average")
        self.mode = mode
        self.gate = nn.Conv2d(channels * 2 + 2, channels, 3, padding=1)
        self.concat = nn.Conv2d(channels * 2, channels, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, fd: Tensor, ft: Tensor, flow: Tensor, uncertainty: Tensor):
        if self.mode == "average":
            gate = fd.new_full(fd.shape, 0.5)
            return 0.5 * (fd + ft), gate
        if self.mode == "concat":
            gate = fd.new_full(fd.shape, 0.5)
            return self.concat(torch.cat([fd, ft], dim=1)), gate
        prior = torch.cat([flow, uncertainty], dim=1)
        gate = torch.sigmoid(self.gate(torch.cat([fd, ft, prior], dim=1)))
        return (1.0 - gate) * fd + gate * ft, gate


class DTFFusionNet(nn.Module):
    """Diffeomorphic–TMT Feature Fusion Network.

    TMT Stage1 processes the raw distorted sequence.  A diffeomorphic template
    computed from the same raw window and the center Stage1 result are encoded by separate branches and
    fused at three scales.  The output is a learned, bounded residual over a
    pixel-level adaptive blend, not a post-hoc PNG average.
    """

    def __init__(
        self,
        stage1: nn.Module,
        width: int = 32,
        residual_scale: float = 0.25,
        fusion_mode: str = "gate",
        image_fusion_mode: str = "gate",
        use_flow: bool = True,
        use_uncertainty: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.stage1 = stage1
        if image_fusion_mode not in {"gate", "average"}:
            raise ValueError("image_fusion_mode must be gate or average")
        self.image_fusion_mode = image_fusion_mode
        self.use_flow = use_flow
        self.use_uncertainty = use_uncertainty
        self.use_residual = use_residual
        self.residual_scale = residual_scale

        self.d0, self.t0 = ConvBlock(3, width), ConvBlock(3, width)
        self.d1, self.t1 = ConvBlock(width, width * 2, 2), ConvBlock(width, width * 2, 2)
        self.d2, self.t2 = ConvBlock(width * 2, width * 4, 2), ConvBlock(width * 2, width * 4, 2)
        self.f0 = PriorGuidedGate(width, fusion_mode)
        self.f1 = PriorGuidedGate(width * 2, fusion_mode)
        self.f2 = PriorGuidedGate(width * 4, fusion_mode)

        self.up1 = ConvBlock(width * 6, width * 2)
        self.up0 = ConvBlock(width * 3, width)
        self.residual_head = nn.Conv2d(width, 3, 3, padding=1) if use_residual else None
        self.image_gate = nn.Conv2d(width + 8, 1, 3, padding=1)
        if self.residual_head is not None:
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.image_gate.weight)
        nn.init.zeros_(self.image_gate.bias)

    @staticmethod
    def _center(sequence: Tensor, output_index: Tensor | int) -> Tensor:
        b, _, t, _, _ = sequence.shape
        if isinstance(output_index, int):
            return sequence[:, :, output_index]
        index = output_index.to(sequence.device).long().clamp(0, t - 1)
        return sequence[torch.arange(b, device=sequence.device), :, index]

    @staticmethod
    def _prior(value: Optional[Tensor], image: Tensor) -> Tensor:
        if value is None:
            return image.new_zeros((image.shape[0], 1, *image.shape[-2:]))
        return value

    def forward(
        self,
        raw_sequence: Tensor,
        diffeomorphic_template: Tensor,
        output_index: Tensor | int,
        flow_magnitude: Optional[Tensor] = None,
        uncertainty: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if raw_sequence.ndim != 5 or raw_sequence.shape[1] != 3:
            raise ValueError("raw_sequence must be [B,3,T,H,W]")
        if diffeomorphic_template.ndim != 4 or diffeomorphic_template.shape[1] != 3:
            raise ValueError("diffeomorphic_template must be [B,3,H,W]")
        template = diffeomorphic_template
        stage1_sequence = self.stage1(raw_sequence)
        stage1 = self._center(stage1_sequence, output_index)
        flow = self._prior(flow_magnitude, template)
        uncertainty = self._prior(uncertainty, template)
        if not self.use_flow:
            flow = torch.zeros_like(flow)
        if not self.use_uncertainty:
            uncertainty = torch.zeros_like(uncertainty)

        d0, t0 = self.d0(template), self.t0(stage1)
        z0, g0 = self.f0(d0, t0, flow, uncertainty)
        d1, t1 = self.d1(d0), self.t1(t0)
        p1 = [F.interpolate(x, d1.shape[-2:], mode="bilinear", align_corners=False)
              for x in (flow, uncertainty)]
        z1, g1 = self.f1(d1, t1, *p1)
        d2, t2 = self.d2(d1), self.t2(t1)
        p2 = [F.interpolate(x, d2.shape[-2:], mode="bilinear", align_corners=False)
              for x in (flow, uncertainty)]
        z2, g2 = self.f2(d2, t2, *p2)

        x = F.interpolate(z2, z1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, z1], dim=1))
        x = F.interpolate(x, z0.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up0(torch.cat([x, z0], dim=1))
        if self.image_fusion_mode == "average":
            image_gate = template.new_full((template.shape[0], 1, *template.shape[-2:]), 0.5)
        else:
            image_gate = torch.sigmoid(self.image_gate(
                torch.cat([x, template, stage1, flow, uncertainty], dim=1)))
        base = (1.0 - image_gate) * template + image_gate * stage1
        residual = (self.residual_scale * torch.tanh(self.residual_head(x))
                    if self.residual_head is not None else torch.zeros_like(base))
        final = (base + residual).clamp(0.0, 1.0)
        return {
            "final": final, "template": template, "stage1": stage1,
            "stage1_sequence": stage1_sequence, "image_gate": image_gate,
            "feature_gates": (g0, g1, g2), "residual": residual,
        }

    def set_phase(self, phase: str) -> None:
        if phase not in {"fusion", "joint"}:
            raise ValueError("phase must be fusion or joint")
        train_stage1 = phase == "joint"
        for parameter in self.stage1.parameters():
            parameter.requires_grad = train_stage1
        self.stage1.train(train_stage1)
