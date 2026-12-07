from __future__ import annotations

import json
import random
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


def rgb(path: str):
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB")).float().div_(255.0)


def gray(path: str | None, shape):
    if not path:
        raise ValueError('Both prior paths are required')
    with Image.open(path) as image:
        image = image.convert("L").resize((shape[1], shape[0]))
        return pil_to_tensor(image).float().div_(255.0)


class FusionDataset(Dataset):
    """Each JSONL row describes one target and its template-domain window."""

    def __init__(self, manifest: str, patch_size: int = 0, training: bool = False):
        self.records: List[Dict] = [json.loads(line) for line in
            open(manifest, encoding="utf-8") if line.strip()]
        if not self.records:
            raise ValueError(f"empty manifest: {manifest}")
        self.patch_size = patch_size
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        paths = [record["temporal"]] if "temporal" in record else record["frames"]
        sequence = torch.stack([rgb(path) for path in paths], dim=1)
        h, w = sequence.shape[-2:]
        template = rgb(record["template"])
        target = rgb(record["target"])
        if template.shape[-2:] != (h, w) or target.shape[-2:] != (h, w):
            raise ValueError(f"Template, temporal input and reference sizes differ: {record['id']}")
        flow = gray(record.get("flow_magnitude"), (h, w))
        uncertainty = gray(record.get("uncertainty"), (h, w))
        if self.training and self.patch_size:
            p = min(self.patch_size, h, w)
            top, left = random.randint(0, h - p), random.randint(0, w - p)
            sequence = sequence[..., top:top + p, left:left + p]
            template = template[..., top:top + p, left:left + p]
            target = target[..., top:top + p, left:left + p]
            flow = flow[..., top:top + p, left:left + p]
            uncertainty = uncertainty[..., top:top + p, left:left + p]
            if random.random() < 0.5:
                sequence, template, target, flow, uncertainty = [
                    x.flip(-1) for x in (sequence, template, target, flow, uncertainty)]
            if random.random() < 0.5:
                sequence, template, target, flow, uncertainty = [
                    x.flip(-2) for x in (sequence, template, target, flow, uncertainty)]
        return {
            "id": record["id"],
            "sequence": sequence,
            "template": template,
            "target": target,
            "output_index": torch.tensor(0 if "temporal" in record else record["output_index"], dtype=torch.long),
            "flow": flow,
            "uncertainty": uncertainty,
        }
