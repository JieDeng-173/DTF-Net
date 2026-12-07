"""Inference on cached D/T/M/U images; requires compatible trained weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .api import build_fusion_model, fuse_precomputed, load_fusion_checkpoint


def read_image(path, mode):
    with Image.open(path) as im:
        if im.mode not in {"RGB", "RGBA", "L", "P"}:
            raise ValueError("This example accepts 8-bit images only")
        array = np.array(im.convert(mode), dtype=np.float32) / 255.0
    if mode == "L":
        array = array[..., None]
    return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)


def save_rgb(value, path):
    array = value[0].detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(array).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="options/test/fusion.json")
    for name in ("template", "temporal", "flow", "uncertainty", "checkpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output", default="results/inference")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = build_fusion_model(**cfg)
    report = load_fusion_checkpoint(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()
    images = [read_image(getattr(args, key), mode).to(device)
              for key, mode in [("template", "RGB"), ("temporal", "RGB"),
                                ("flow", "L"), ("uncertainty", "L")]]
    with torch.inference_mode():
        out = fuse_precomputed(model, *images)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    save_rgb(out["final"], folder / "out_center.png")
    gate = out["image_gate"][0, 0].cpu().mul(255).byte().numpy()
    Image.fromarray(gate).save(folder / "image_gate.png")
    print(json.dumps(report))
    print("Saved fusion result to", folder)


if __name__ == "__main__":
    main()
