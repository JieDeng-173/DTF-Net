"""Batch inference for a JSONL manifest with cached temporal images."""
import argparse
import json
from pathlib import Path

import torch

from .api import build_fusion_model, fuse_precomputed, load_fusion_checkpoint
from .infer import read_image, save_rgb
from .losses import psnr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "checkpoint", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = build_fusion_model()
    load_fusion_checkpoint(model, args.checkpoint)
    model.to(args.device).eval()
    seen = set()
    with open(args.manifest, encoding="utf-8") as stream, torch.inference_mode():
        for line in filter(str.strip, stream):
            row = json.loads(line)
            name = row["id"]
            if not name or Path(name).name != name or name in {".", ".."} or name in seen:
                raise ValueError("Each id must be a unique directory name")
            seen.add(name)
            images = [read_image(row[key], mode).to(args.device) for key, mode in
                      (("template", "RGB"), ("temporal", "RGB"),
                       ("flow_magnitude", "L"), ("uncertainty", "L"))]
            pred = fuse_precomputed(model, *images)["final"]
            folder = Path(args.output) / name
            folder.mkdir(parents=True, exist_ok=True)
            save_rgb(pred, folder / "out_center.png")
            if "target" in row:
                ref = read_image(row["target"], "RGB").to(args.device)
                if ref.shape != pred.shape:
                    raise ValueError("Reference dimensions must match output")
                print(name, "PSNR", psnr(pred, ref).item())


if __name__ == "__main__":
    main()
