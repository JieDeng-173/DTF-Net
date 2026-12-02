from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def mapping(folder: Path):
    values = {}
    path = folder / "mapping.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line:
                key, value = line.split("=", 1); values[key.strip()] = value.strip()
    return values


def main():
    p = argparse.ArgumentParser(description="Build same-raw-window Diffeomorphic/TMT JSONL")
    p.add_argument("--cache-root", required=True, help="Directory directly containing seq_* folders")
    p.add_argument("--output", required=True); p.add_argument("--frames", type=int, default=20)
    p.add_argument("--target-name", default="gt.png")
    p.add_argument("--dataset-root", default=None,
                   help="Linux dataset root used with relative directories in mapping CSV")
    p.add_argument("--mapping-csv", default=None,
                   help="Defaults to the single mapping*.csv under cache-root when available")
    a = p.parse_args(); root = Path(a.cache_root)
    scenes = defaultdict(list)
    candidates = [Path(a.mapping_csv)] if a.mapping_csv else sorted(root.glob("mapping*.csv"))
    table = candidates[0] if len(candidates) == 1 else None
    if table and a.dataset_root:
        dataset_root = Path(a.dataset_root)
        with table.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                folder = root / row["seq"]
                if not (folder / "template_rgb.png").exists(): continue
                def dataset_path(directory_key, name_key):
                    relative = row[directory_key].replace("\\", "/")
                    return dataset_root.joinpath(*Path(relative).parts, row[name_key])
                meta = dict(row)
                meta["input"] = str(dataset_path("input_dir_relative", "input_name"))
                meta["gt"] = str(dataset_path("gt_dir_relative", "gt_name"))
                scenes[row.get("scene", "default")].append((folder, meta))
    else:
        for folder in sorted(root.glob("seq_*")):
            if not (folder / "template_rgb.png").exists(): continue
            meta = mapping(folder); scenes[meta.get("scene", "default")].append((folder, meta))
    records = []
    for scene, items in scenes.items():
        n = len(items)
        if n < a.frames: raise RuntimeError(f"scene {scene} has {n} samples, fewer than {a.frames}")
        for i, (folder, meta) in enumerate(items):
            start = min(max(i - a.frames // 2, 0), n - a.frames)
            window = items[start:start + a.frames]
            target = folder / a.target_name
            if not target.exists() and meta.get("gt"):
                target = Path(meta["gt"])
            if not target.exists():
                raise FileNotFoundError(f"GT missing for {folder}; copy gt.png or fix mapping.txt")
            raw_paths = []
            for raw_folder, raw_meta in window:
                raw = raw_folder / "input_center.png"
                if not raw.exists() and raw_meta.get("input"):
                    raw = Path(raw_meta["input"])
                if not raw.exists():
                    raise FileNotFoundError(
                        f"raw frame missing for {raw_folder}; copy input_center.png or fix mapping.txt")
                raw_paths.append(str(raw))
            record = {"id": folder.name, "scene": scene,
                "frames": raw_paths, "template": str(folder / "template_rgb.png"),
                "target": str(target), "output_index": i - start}
            for key, name in (("flow_magnitude", "flow_magnitude.png"),
                              ("uncertainty", "uncertainty.png")):
                path = folder / name
                if not path.is_file(): raise FileNotFoundError(f"Missing required prior: {path}")
                record[key] = str(path)
            records.append(record)
    destination = Path(a.output); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        for record in records: f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records from {len(scenes)} scene(s): {destination}")


if __name__ == "__main__": main()
