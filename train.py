from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dtf_net.backbone import build_tmt_stage1
from dtf_net.data import FusionDataset
from dtf_net.losses import fusion_loss, psnr
from dtf_net.model import DTFFusionNet


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--val-manifest", required=True)
    p.add_argument("--tmt-code-root")
    p.add_argument("--cached", action="store_true", help="Read precomputed temporal images from manifests")
    p.add_argument("--stage1")
    p.add_argument("--output", required=True)
    p.add_argument("--phase", choices=("fusion", "joint"), default="fusion")
    p.add_argument("--fusion-mode", choices=("gate", "concat", "average"), default="gate")
    p.add_argument("--image-fusion-mode", choices=("gate", "average"), default="gate")
    p.add_argument("--no-flow", action="store_true")
    p.add_argument("--no-uncertainty", action="store_true")
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--amp", action="store_true")
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        sequence, target = batch["sequence"].to(device), batch["target"].to(device)
        out = model(sequence, batch["template"].to(device), batch["output_index"].to(device),
                    batch["flow"].to(device), batch["uncertainty"].to(device))
        total += psnr(out["final"], target).item() * len(target)
        count += len(target)
    return total / count


def main():
    a = args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for filename in (a.train_manifest, a.val_manifest):
        with open(filename, encoding="utf-8") as f:
            if any(("temporal" in json.loads(line)) != a.cached for line in f if line.strip()):
                raise ValueError("Manifest temporal fields must match --cached")
    if a.cached and a.phase == "joint":
        raise ValueError("Joint training requires an external Stage1")
    if not a.cached and not (a.tmt_code_root and a.stage1):
        raise ValueError("Supply --tmt-code-root and --stage1, or use --cached")
    model = DTFFusionNet(
        torch.nn.Identity() if a.cached else build_tmt_stage1(a.tmt_code_root, a.stage1), width=a.width,
        fusion_mode=a.fusion_mode, image_fusion_mode=a.image_fusion_mode,
        use_flow=not a.no_flow,
        use_uncertainty=not a.no_uncertainty,
        use_residual=not a.no_residual).to(device)
    model.set_phase(a.phase)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=a.lr or (1e-4 if a.phase == "fusion" else 1e-5))
    start, best = 0, float("-inf")
    if a.resume:
        ckpt = torch.load(a.resume, map_location="cpu", weights_only=False)
        expected = {"width": a.width, "fusion_mode": a.fusion_mode,
                    "image_fusion_mode": a.image_fusion_mode,
                    "use_flow": not a.no_flow, "use_uncertainty": not a.no_uncertainty,
                    "use_residual": not a.no_residual}
        for key, value in expected.items():
            default = "gate" if key == "image_fusion_mode" else True if key == "use_residual" else None
            saved = ckpt.get(key, default)
            if saved != value:
                raise ValueError(f"Checkpoint {key}={saved!r} does not match requested {value!r}")
        model.load_state_dict(ckpt["model"], strict=True)
        # Optimizer groups differ when switching from frozen-fusion training to
        # joint fine-tuning; only restore them when the phase is unchanged.
        if ckpt.get("phase") == a.phase and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            start, best = ckpt["epoch"], ckpt.get("best_psnr", best)
    train_loader = DataLoader(FusionDataset(a.train_manifest, a.patch_size, True),
        a.batch_size, shuffle=True, num_workers=a.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(FusionDataset(a.val_manifest), 1, shuffle=False,
        num_workers=a.workers, pin_memory=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda")
    destination = Path(a.output); destination.mkdir(parents=True, exist_ok=True)
    log = destination / "history.jsonl"
    for epoch in range(start + 1, a.epochs + 1):
        model.train(); model.stage1.eval() if a.phase == "fusion" else None
        running, steps = 0.0, 0
        for batch in train_loader:
            sequence, target = batch["sequence"].to(device), batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                out = model(sequence, batch["template"].to(device), batch["output_index"].to(device),
                            batch["flow"].to(device), batch["uncertainty"].to(device))
                loss = fusion_loss(out, target)
            scaler.scale(loss["total"]).backward()
            scaler.step(optimizer); scaler.update()
            running += loss["total"].item(); steps += 1
        val_psnr = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": running / steps, "val_psnr": val_psnr}
        print(json.dumps(row));
        with log.open("a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_psnr": max(best, val_psnr), "width": a.width,
                 "phase": a.phase,
                 "fusion_mode": a.fusion_mode, "image_fusion_mode": a.image_fusion_mode,
                 "use_flow": not a.no_flow,
                 "use_uncertainty": not a.no_uncertainty,
                 "use_residual": not a.no_residual}
        torch.save(state, destination / "last.pth")
        if val_psnr > best:
            best = val_psnr; torch.save(state, destination / "best.pth")


if __name__ == "__main__":
    main()
