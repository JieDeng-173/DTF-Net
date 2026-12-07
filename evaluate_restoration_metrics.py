#!/usr/bin/env python3
"""Evaluate distortion-correction results against a static-water reference.

Expected directory layout:

    result_root/
      seq_000000/
        input_center.png
        out_center.png
        gt.png

For every sequence, the script evaluates both input_center -> GT and
out_center -> GT. This makes the reported improvement attributable to the
restoration model rather than to the intrinsic difficulty of each scene.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


HIGHER_IS_BETTER = {"psnr", "ssim", "sld"}
LOWER_IS_BETTER = {
    "lpips",
    "delta_e00",
    "gmsd",
    "edge_chamfer_px",
    "edge_chamfer_norm",
    "sift_nme",
    "sld_error_to_gt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate input and restored images against static-water GT."
    )
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--canny-low", type=int, default=100)
    parser.add_argument("--canny-high", type=int, default=200)
    parser.add_argument("--sld-min-length", type=float, default=10.0)
    parser.add_argument("--max-seqs", type=int, default=None)
    return parser.parse_args()


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def ensure_same_shape(candidate: np.ndarray, reference: np.ndarray, name: str) -> None:
    if candidate.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch for {name}: candidate={candidate.shape}, "
            f"reference={reference.shape}. Images are not resized automatically."
        )


def to_gray_255(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def gmsd(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Gradient Magnitude Similarity Deviation (Xue et al., TIP 2014)."""
    candidate_gray = to_gray_255(candidate)
    reference_gray = to_gray_255(reference)
    prewitt_x = np.array(
        [[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]],
        dtype=np.float32,
    ) / 3.0
    prewitt_y = prewitt_x.T

    def magnitude(image: np.ndarray) -> np.ndarray:
        gx = cv2.filter2D(image, cv2.CV_32F, prewitt_x)
        gy = cv2.filter2D(image, cv2.CV_32F, prewitt_y)
        return np.sqrt(gx * gx + gy * gy)

    grad_candidate = magnitude(candidate_gray)
    grad_reference = magnitude(reference_gray)
    stability = 170.0
    similarity = (
        2.0 * grad_candidate * grad_reference + stability
    ) / (
        grad_candidate * grad_candidate
        + grad_reference * grad_reference
        + stability
    )
    return float(np.std(similarity, ddof=0))


def edge_chamfer(
    candidate: np.ndarray,
    reference: np.ndarray,
    canny_low: int,
    canny_high: int,
) -> tuple[float, float]:
    """Symmetric Chamfer distance between Canny edge maps."""
    candidate_gray = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    edge_candidate = cv2.Canny(candidate_gray, canny_low, canny_high) > 0
    edge_reference = cv2.Canny(reference_gray, canny_low, canny_high) > 0
    if not edge_candidate.any() or not edge_reference.any():
        return math.nan, math.nan

    distance_to_reference = cv2.distanceTransform(
        (~edge_reference).astype(np.uint8), cv2.DIST_L2, 5
    )
    distance_to_candidate = cv2.distanceTransform(
        (~edge_candidate).astype(np.uint8), cv2.DIST_L2, 5
    )
    forward = float(distance_to_reference[edge_candidate].mean())
    backward = float(distance_to_candidate[edge_reference].mean())
    symmetric_px = 0.5 * (forward + backward)
    height, width = candidate_gray.shape
    diagonal = math.hypot(width, height)
    return symmetric_px, symmetric_px / diagonal


def sift_nme(candidate: np.ndarray, reference: np.ndarray) -> tuple[float, float, int]:
    """Direct keypoint displacement for ratio-tested RANSAC inlier matches.

    RANSAC is used only to reject mismatches. The reported displacement is
    measured in the original image coordinates; the fitted homography is not
    used to remove the geometric error being evaluated.
    """
    if not hasattr(cv2, "SIFT_create"):
        return math.nan, math.nan, 0
    sift = cv2.SIFT_create()
    gray_candidate = cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY)
    gray_reference = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    key_candidate, desc_candidate = sift.detectAndCompute(gray_candidate, None)
    key_reference, desc_reference = sift.detectAndCompute(gray_reference, None)
    if desc_candidate is None or desc_reference is None:
        return math.nan, math.nan, 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(desc_candidate, desc_reference, k=2)
    good = [first for first, second in pairs if first.distance < 0.75 * second.distance]
    if len(good) < 4:
        return math.nan, math.nan, len(good)

    points_candidate = np.float32([key_candidate[m.queryIdx].pt for m in good])
    points_reference = np.float32([key_reference[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(
        points_candidate, points_reference, cv2.RANSAC, 3.0
    )
    if mask is None:
        return math.nan, math.nan, len(good)
    inliers = mask.ravel().astype(bool)
    if not inliers.any():
        return math.nan, 0.0, len(good)

    displacement = np.linalg.norm(
        points_candidate[inliers] - points_reference[inliers], axis=1
    )
    height, width = gray_candidate.shape
    nme = float(displacement.mean() / math.hypot(width, height))
    inlier_ratio = float(inliers.mean())
    return nme, inlier_ratio, len(good)


def sld_score(image: np.ndarray, min_length: float) -> tuple[float, int]:
    """No-reference straight-line detection score.

    Following the principle of Hofmann et al. (Applied Optics 2021), the score
    is the mean detected straight-line length normalized by image diagonal.
    It should be interpreted together with GMSD because blur can affect line
    detection.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(gray)[0]
    if detected is None:
        return math.nan, 0
    lines = detected.reshape(-1, 4)
    lengths = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    lengths = lengths[lengths >= min_length]
    if lengths.size == 0:
        return math.nan, 0
    diagonal = math.hypot(gray.shape[1], gray.shape[0])
    return float(lengths.mean() / diagonal), int(lengths.size)


class LpipsMetric:
    def __init__(self, device: str, disabled: bool) -> None:
        self.device = torch.device(device)
        self.model = None
        if disabled:
            return
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "LPIPS is not installed. Run 'pip install lpips' or use --skip-lpips."
            ) from exc
        self.model = lpips.LPIPS(net="alex").to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, candidate: np.ndarray, reference: np.ndarray) -> float:
        if self.model is None:
            return math.nan

        def tensor(image: np.ndarray) -> torch.Tensor:
            value = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
            return (value.unsqueeze(0).to(self.device) / 127.5) - 1.0

        return float(self.model(tensor(candidate), tensor(reference)).item())


def full_reference_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
    lpips_metric: LpipsMetric,
    canny_low: int,
    canny_high: int,
) -> dict[str, float | int]:
    ensure_same_shape(candidate, reference, "full-reference metrics")
    psnr = float(peak_signal_noise_ratio(reference, candidate, data_range=255))
    ssim = float(
        structural_similarity(reference, candidate, channel_axis=2, data_range=255)
    )
    candidate_lab = rgb2lab(candidate.astype(np.float32) / 255.0)
    reference_lab = rgb2lab(reference.astype(np.float32) / 255.0)
    delta_e = float(deltaE_ciede2000(reference_lab, candidate_lab).mean())
    chamfer_px, chamfer_norm = edge_chamfer(
        candidate, reference, canny_low, canny_high
    )
    nme, inlier_ratio, match_count = sift_nme(candidate, reference)
    return {
        "psnr": psnr,
        "ssim": ssim,
        "lpips": lpips_metric(candidate, reference),
        "delta_e00": delta_e,
        "gmsd": gmsd(candidate, reference),
        "edge_chamfer_px": chamfer_px,
        "edge_chamfer_norm": chamfer_norm,
        "sift_nme": nme,
        "sift_inlier_ratio": inlier_ratio,
        "sift_match_count": match_count,
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def finite_mean(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def flatten_pair(prefix: str, values: dict[str, Any], row: dict[str, Any]) -> None:
    for key, value in values.items():
        row[f"{prefix}_{key}"] = value


def main() -> None:
    args = parse_args()
    result_root = args.result_root.resolve()
    sequence_dirs = sorted(
        path for path in result_root.glob("seq_*") if path.is_dir()
    )
    if args.max_seqs is not None:
        sequence_dirs = sequence_dirs[: args.max_seqs]
    if not sequence_dirs:
        raise RuntimeError(f"No seq_* directories found under {result_root}")

    lpips_metric = LpipsMetric(args.device, args.skip_lpips)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for index, sequence_dir in enumerate(sequence_dirs, start=1):
        print(f"[{index}/{len(sequence_dirs)}] {sequence_dir.name}", flush=True)
        try:
            input_image = read_rgb(sequence_dir / "input_center.png")
            output_image = read_rgb(sequence_dir / "out_center.png")
            gt_image = read_rgb(sequence_dir / "gt.png")
            ensure_same_shape(input_image, gt_image, "input vs GT")
            ensure_same_shape(output_image, gt_image, "output vs GT")

            input_metrics = full_reference_metrics(
                input_image,
                gt_image,
                lpips_metric,
                args.canny_low,
                args.canny_high,
            )
            output_metrics = full_reference_metrics(
                output_image,
                gt_image,
                lpips_metric,
                args.canny_low,
                args.canny_high,
            )
            input_sld, input_line_count = sld_score(input_image, args.sld_min_length)
            output_sld, output_line_count = sld_score(output_image, args.sld_min_length)
            gt_sld, gt_line_count = sld_score(gt_image, args.sld_min_length)
            input_metrics.update({"sld": input_sld, "sld_line_count": input_line_count})
            output_metrics.update({"sld": output_sld, "sld_line_count": output_line_count})

            row: dict[str, Any] = {
                "sequence": sequence_dir.name,
                "gt_sld": gt_sld,
                "gt_sld_line_count": gt_line_count,
            }
            flatten_pair("input", input_metrics, row)
            flatten_pair("output", output_metrics, row)

            for metric in HIGHER_IS_BETTER:
                if metric in input_metrics and metric in output_metrics:
                    row[f"improvement_{metric}"] = (
                        float(output_metrics[metric]) - float(input_metrics[metric])
                    )
            for metric in LOWER_IS_BETTER:
                if metric in input_metrics and metric in output_metrics:
                    row[f"improvement_{metric}"] = (
                        float(input_metrics[metric]) - float(output_metrics[metric])
                    )

            if math.isfinite(gt_sld):
                input_sld_error = abs(input_sld - gt_sld) if math.isfinite(input_sld) else math.nan
                output_sld_error = abs(output_sld - gt_sld) if math.isfinite(output_sld) else math.nan
            else:
                input_sld_error = output_sld_error = math.nan
            row["input_sld_error_to_gt"] = input_sld_error
            row["output_sld_error_to_gt"] = output_sld_error
            row["improvement_sld_error_to_gt"] = input_sld_error - output_sld_error

            rows.append(row)
            with (sequence_dir / "extended_metrics.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(json_safe(row), file, indent=2, ensure_ascii=False)
        except Exception as exc:  # Continue so one corrupt sample does not lose the run.
            print(f"  ERROR: {exc}", flush=True)
            failures.append({"sequence": sequence_dir.name, "error": str(exc)})

    if not rows:
        raise RuntimeError("Every sequence failed; no metrics were produced.")

    columns = list(rows[0].keys())
    with (result_root / "extended_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(json_safe(row))

    numeric_columns = [column for column in columns if column != "sequence"]
    mean_metrics = {
        column: finite_mean([row.get(column) for row in rows])
        for column in numeric_columns
    }
    summary = {
        "result_root": str(result_root),
        "num_sequences": len(rows),
        "num_failures": len(failures),
        "comparison": {
            "input": "input_center.png vs gt.png",
            "output": "out_center.png vs gt.png",
            "positive_improvement": "model output is better than input",
        },
        "directions": {
            "higher_is_better": sorted(HIGHER_IS_BETTER),
            "lower_is_better": sorted(LOWER_IS_BETTER),
            "sift_inlier_ratio": "diagnostic only; higher usually indicates more consistent matches",
        },
        "notes": {
            "sld": "Automatic no-reference straight-line detection score, not manually annotated LineAcc.",
            "sift_nme": "Automatic SIFT/RANSAC-inlier landmark approximation; not a substitute for manual landmarks.",
            "lineacc": "Requires manually annotated corresponding lines and is therefore not computed here.",
        },
        "mean": mean_metrics,
        "failures": failures,
    }
    with (result_root / "extended_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(json_safe(summary), file, indent=2, ensure_ascii=False)

    print(f"Done: {len(rows)} sequences, {len(failures)} failures")
    print(result_root / "extended_metrics.csv")
    print(result_root / "extended_summary.json")


if __name__ == "__main__":
    main()
