from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dtf_net.backbone import build_tmt_stage1
from dtf_net.data import FusionDataset
from dtf_net.losses import psnr
from dtf_net.model import DTFFusionNet


def save(x, path):
    array = x.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True); p.add_argument("--tmt-code-root", required=True)
    p.add_argument("--stage1", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = DTFFusionNet(build_tmt_stage1(a.tmt_code_root, a.stage1),
        width=ckpt["width"], fusion_mode=ckpt["fusion_mode"],
        image_fusion_mode=ckpt.get("image_fusion_mode", "gate"),
        use_flow=ckpt["use_flow"], use_uncertainty=ckpt["use_uncertainty"],
        use_residual=ckpt.get("use_residual", True)).to(device)
    model.load_state_dict(ckpt["model"], strict=True); model.eval()
    root = Path(a.output); root.mkdir(parents=True, exist_ok=True); rows = []
    with torch.no_grad():
        for i, batch in enumerate(DataLoader(FusionDataset(a.manifest), 1, shuffle=False)):
            if a.limit and i >= a.limit: break
            out = model(batch["sequence"].to(device), batch["template"].to(device),
                        batch["output_index"].to(device),
                        batch["flow"].to(device), batch["uncertainty"].to(device))
            target = batch["target"].to(device); name = batch["id"][0]
            folder = root / name; folder.mkdir(exist_ok=True)
            input_center = model._center(batch["sequence"], batch["output_index"])
            save(input_center[0], folder / "input_center.png")
            save(out["template"][0], folder / "template_rgb.png")
            save(out["stage1"][0], folder / "stage1_center.png")
            save(out["final"][0], folder / "out_center.png"); save(target[0], folder / "gt.png")
            Image.fromarray(out["image_gate"][0, 0].mul(255).byte().cpu().numpy()).save(folder / "gate.png")
            row = {"sequence": name, "psnr": psnr(out["final"], target).item()}
            rows.append(row); print(f"[{i+1}] {row}")
    with (root / "quick_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=("sequence", "psnr")); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__": main()
