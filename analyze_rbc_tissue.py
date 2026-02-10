#!/usr/bin/env python3
"""
Extract color features from RBC and regular tissue sample images.

Reads pure RBC samples and pure tissue samples from two directories,
computes mean RGB (and optional HSV stats), and saves a JSON model
for use by histogram_matching.py to exclude RBC-like pixels from matching.

Usage:
  python ref_image/analyze_rbc_tissue.py
  python ref_image/analyze_rbc_tissue.py --rbc-dir /mnt/j/HandE/rbc --tissue-dir /mnt/j/HandE/regular --output ref_image/rbc_tissue_model.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from skimage.io import imread
from skimage.color import rgb2hsv

# Default paths (WSL): J:\HandE\rbc -> /mnt/j/HandE/rbc, J:\HandE\regular -> /mnt/j/HandE/regular
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RBC_DIR = Path("/mnt/j/HandE/rbc")
DEFAULT_TISSUE_DIR = Path("/mnt/j/HandE/regular")
DEFAULT_OUTPUT = SCRIPT_DIR / "rbc_tissue_model.json"

# Image extensions to load
IMAGE_EXTS = (".tiff", ".tif", ".png", ".jpg", ".jpeg", ".bmp")

# Cap sampled pixels per class for HSV to avoid OOM (112M+ pixels killed the process)
MAX_HSV_PIXELS_PER_CLASS = 200_000
MAX_HSV_PIXELS_PER_IMAGE = 50_000

# Pixels with luminance >= this (0-1) are treated as white/blank and ignored
DEFAULT_WHITE_THRESHOLD = 0.9


def _normalize_rgb(img: np.ndarray) -> np.ndarray:
    """Return RGB float 0-255, shape (H, W, 3)."""
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] > 3:
        img = img[..., :3]
    if np.issubdtype(img.dtype, np.integer):
        max_val = np.iinfo(img.dtype).max
        img = img.astype(np.float64) / max_val * 255.0
    elif img.max() <= 1.0:
        img = img.astype(np.float64) * 255.0
    return np.clip(img.astype(np.float64), 0, 255)


def _non_white_mask(pixels: np.ndarray, white_threshold: float) -> np.ndarray:
    """
    pixels: (N, 3) in 0-255. Return 1D boolean: True where pixel is not white.
    White = luminance >= white_threshold (0-1 scale).
    """
    luminance = pixels.mean(axis=1) / 255.0
    return luminance < white_threshold


def _welford_update(count: int, mean: np.ndarray, m2: np.ndarray, new_pixels: np.ndarray) -> tuple:
    """Update running count, mean, and M2 (for variance) with new pixels. new_pixels: (N, 3)."""
    for i in range(new_pixels.shape[0]):
        count += 1
        delta = new_pixels[i] - mean
        mean += delta / count
        delta2 = new_pixels[i] - mean
        m2 += delta * delta2
    return count, mean, m2


def _get_image_paths(directory: Path) -> list:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(directory.glob(f"*{ext}"))
    return sorted(paths)


def compute_rgb_stats_streaming(directory: Path, white_threshold: float = DEFAULT_WHITE_THRESHOLD) -> dict:
    """
    Compute mean and std per channel from all images in directory without loading
    all pixels into memory (Welford's online algorithm). White/blank pixels are excluded.
    """
    paths = _get_image_paths(directory)
    if not paths:
        raise FileNotFoundError(f"No images found in {directory}")

    count = 0
    mean = np.zeros(3, dtype=np.float64)
    m2 = np.zeros(3, dtype=np.float64)

    for p in paths:
        try:
            img = imread(p)
        except Exception as e:
            print(f"  Skip (read error): {p.name} — {e}", file=sys.stderr)
            continue
        img = _normalize_rgb(img)
        if img.ndim != 3 or img.shape[-1] != 3:
            continue
        pixels = img.reshape(-1, 3)
        keep = _non_white_mask(pixels, white_threshold)
        pixels = pixels[keep]
        if pixels.shape[0] == 0:
            continue
        count, mean, m2 = _welford_update(count, mean, m2, pixels)

    if count == 0:
        raise ValueError(f"No valid (non-white) pixels from {directory}")
    variance = m2 / count
    std = np.sqrt(np.maximum(variance, 0))
    return {"mean_rgb": mean.tolist(), "std_rgb": std.tolist()}


def sample_pixels_for_hsv(
    directory: Path,
    max_total: int,
    max_per_image: int,
    white_threshold: float = DEFAULT_WHITE_THRESHOLD,
) -> np.ndarray:
    """
    Load images one at a time and sample up to max_per_image non-white pixels each, capping at max_total.
    Returns (N, 3) RGB float 0-255 for N <= max_total. White/blank pixels are excluded.
    """
    paths = _get_image_paths(directory)
    if not paths:
        raise FileNotFoundError(f"No images found in {directory}")

    rng = np.random.default_rng(42)
    collected = []
    total = 0

    for p in paths:
        if total >= max_total:
            break
        try:
            img = imread(p)
        except Exception as e:
            print(f"  Skip (read error): {p.name} — {e}", file=sys.stderr)
            continue
        img = _normalize_rgb(img)
        if img.ndim != 3 or img.shape[-1] != 3:
            continue
        pixels = img.reshape(-1, 3)
        keep = _non_white_mask(pixels, white_threshold)
        pixels = pixels[keep]
        if pixels.shape[0] == 0:
            continue
        n = pixels.shape[0]
        take = min(max_per_image, max_total - total, n)
        if take >= n:
            chosen = pixels
        else:
            idx = rng.choice(n, size=take, replace=False)
            chosen = pixels[idx]
        collected.append(chosen)
        total += chosen.shape[0]

    if not collected:
        raise ValueError(f"No valid (non-white) pixels from {directory}")
    return np.vstack(collected)


def compute_hsv_stats(pixels: np.ndarray) -> dict:
    """
    Convert RGB pixels to HSV and compute stats.
    pixels: (N, 3) in 0-255.
    Hue in [0, 1], Saturation and Value in [0, 1].
    """
    # rgb2hsv expects image in [0, 1]
    rgb_01 = (pixels / 255.0).reshape(-1, 1, 3)
    hsv = rgb2hsv(rgb_01).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return {
        "hue_mean": float(np.mean(h)),
        "hue_std": float(np.std(h)),
        "hue_min": float(np.percentile(h, 2)),
        "hue_max": float(np.percentile(h, 98)),
        "sat_mean": float(np.mean(s)),
        "sat_std": float(np.std(s)),
        "sat_min": float(np.percentile(s, 2)),
        "value_mean": float(np.mean(v)),
        "value_min": float(np.percentile(v, 2)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract RBC vs tissue color features and save JSON model for histogram_matching.py.",
    )
    parser.add_argument(
        "--rbc-dir",
        type=Path,
        default=DEFAULT_RBC_DIR,
        help=f"Directory of RBC-only sample images (default: {DEFAULT_RBC_DIR})",
    )
    parser.add_argument(
        "--tissue-dir",
        type=Path,
        default=DEFAULT_TISSUE_DIR,
        help=f"Directory of regular tissue-only sample images (default: {DEFAULT_TISSUE_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--white-threshold",
        type=float,
        default=DEFAULT_WHITE_THRESHOLD,
        help="Luminance threshold (0-1): pixels at or above this are treated as white and ignored (default: 0.9)",
    )
    args = parser.parse_args()

    print("Computing RGB stats (streaming) from RBC samples (ignoring white):", args.rbc_dir)
    rbc_rgb = compute_rgb_stats_streaming(args.rbc_dir, white_threshold=args.white_threshold)
    print("  RBC RGB done")

    print("Computing RGB stats (streaming) from tissue samples (ignoring white):", args.tissue_dir)
    tissue_rgb = compute_rgb_stats_streaming(args.tissue_dir, white_threshold=args.white_threshold)
    print("  Tissue RGB done")

    print("Sampling pixels for HSV (RBC, max {}, ignoring white):".format(MAX_HSV_PIXELS_PER_CLASS), args.rbc_dir)
    rbc_sample = sample_pixels_for_hsv(
        args.rbc_dir, MAX_HSV_PIXELS_PER_CLASS, MAX_HSV_PIXELS_PER_IMAGE, white_threshold=args.white_threshold
    )
    print(f"  Sampled {rbc_sample.shape[0]:,} pixels")
    rbc_hsv = compute_hsv_stats(rbc_sample)

    print("Sampling pixels for HSV (tissue, max {}, ignoring white):".format(MAX_HSV_PIXELS_PER_CLASS), args.tissue_dir)
    tissue_sample = sample_pixels_for_hsv(
        args.tissue_dir, MAX_HSV_PIXELS_PER_CLASS, MAX_HSV_PIXELS_PER_IMAGE, white_threshold=args.white_threshold
    )
    print(f"  Sampled {tissue_sample.shape[0]:,} pixels")
    tissue_hsv = compute_hsv_stats(tissue_sample)

    model = {
        "version": 1,
        "description": "RBC vs tissue color model for excluding RBC from histogram matching",
        "method": "mean_rgb",
        "rbc_mean_rgb": rbc_rgb["mean_rgb"],
        "rbc_std_rgb": rbc_rgb["std_rgb"],
        "tissue_mean_rgb": tissue_rgb["mean_rgb"],
        "tissue_std_rgb": tissue_rgb["std_rgb"],
        "rbc_hsv": rbc_hsv,
        "tissue_hsv": tissue_hsv,
        "exclude_if_closer_to_rbc": True,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(model, f, indent=2)

    print()
    print("Saved model to:", out_path)
    print("  RBC mean RGB:", [round(x, 2) for x in model["rbc_mean_rgb"]])
    print("  Tissue mean RGB:", [round(x, 2) for x in model["tissue_mean_rgb"]])
    print("  RBC hue (mean, min–max):", round(rbc_hsv["hue_mean"], 4), round(rbc_hsv["hue_min"], 4), "–", round(rbc_hsv["hue_max"], 4))
    print("  Tissue hue (mean, min–max):", round(tissue_hsv["hue_mean"], 4), round(tissue_hsv["hue_min"], 4), "–", round(tissue_hsv["hue_max"], 4))


if __name__ == "__main__":
    main()
