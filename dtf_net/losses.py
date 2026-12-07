import torch
import torch.nn.functional as F


def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((x - y).square() + eps * eps).mean()


def gradients(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def fusion_loss(outputs, target, edge_weight=0.1, residual_weight=0.01):
    gx, gy = gradients(outputs["final"])
    tx, ty = gradients(target)
    pixel = charbonnier(outputs["final"], target)
    edge = charbonnier(gx, tx) + charbonnier(gy, ty)
    residual = outputs["residual"].abs().mean()
    return {"total": pixel + edge_weight * edge + residual_weight * residual,
            "pixel": pixel, "edge": edge, "residual_reg": residual}


def psnr(x, y):
    return -10.0 * torch.log10(F.mse_loss(x, y).clamp_min(1e-12))
