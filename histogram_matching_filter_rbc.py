#!/usr/bin/env python3
"""
Batch histogram matching for histology tiles.

Uses skimage.exposure.match_histograms to match the color distribution of
source images to a reference image (per RGB channel). Based on the approach
from the benchmarking paper (arXiv:2506.19106).

Masked mode (default): only tissue pixels are matched; white/background pixels
are left unchanged to avoid creating artificial stains in empty regions and
over-darkening tissue on tiles with lots of white space.

Reference image: ref_image/ref_image.tiff
Input: directory of tiles (e.g. QuPath export folder)
Output: same directory, filenames with suffix '_hm_rbc.tiff'
"""

import json
import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import uniform_filter, generic_filter
from skimage.exposure import match_histograms
from skimage.io import imread, imsave
from skimage.color import rgb2gray

# Default paths (WSL)
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_REF_IMAGE = SCRIPT_DIR / "ref_image.tiff"
# WSL path for QuPath tiles (Windows: C:\Apps\QuPath-v0.6.0-Windows\projects\JN_HandE_QuPath\tiles_manual\JN_TS_013)
# /mnt/c/Apps/QuPath-v0.6.0-Windows/projects/JN_HandE_QuPath/tiles_manual/JN_TS_013
DEFAULT_INPUT_DIR = Path("/mnt/j/HandE/results/SOW1885_n=201_AT2 40X/JN_TS_test/original_tiles")
DEFAULT_OUTPUT_DIR = Path("/mnt/j/HandE/results/SOW1885_n=201_AT2 40X/JN_TS_test/SCN_HM_RBC_filter_2")
DEFAULT_RBC_MODEL = SCRIPT_DIR / "rbc_tissue_model.json"


def load_reference(ref_path: Path) -> np.ndarray:
    """Load reference image and return RGB array."""
    ref_path = Path(ref_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")
    img = imread(ref_path)
    if img.ndim == 2:
        raise ValueError("Reference image must be RGB (3 channels).")
    if img.ndim == 3 and img.shape[-1] > 3:
        img = img[..., :3]
    return img


def _local_median_rgb_nonwhite(
    rgb: np.ndarray,
    nonwhite_mask: np.ndarray,
    size: int,
    min_nonwhite_ratio: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute local median over non-white neighbors in a size x size window per channel.
    
    Args:
        rgb: (H, W, 3) RGB image, float 0-255.
        nonwhite_mask: (H, W) boolean mask, True = non-white pixel.
        size: Window size (e.g. 7 for 7x7).
        min_nonwhite_ratio: Minimum fraction of non-white neighbors required (default 0.3).
    
    Returns:
        local_median: (H, W, 3) local median RGB, same value range as input.
        valid_mask: (H, W) boolean, True where >= min_nonwhite_ratio neighbors are non-white.
    """
    rgb = rgb.astype(np.float64)
    h, w, c = rgb.shape
    local_median = np.zeros_like(rgb)
    valid_mask = np.zeros((h, w), dtype=bool)
    
    min_nonwhite_count = int(min_nonwhite_ratio * size * size)
    half_size = size // 2
    
    # Pad arrays for boundary handling
    rgb_padded = np.pad(rgb, ((half_size, half_size), (half_size, half_size), (0, 0)), mode='reflect')
    mask_padded = np.pad(nonwhite_mask, ((half_size, half_size), (half_size, half_size)), mode='reflect')
    
    for i in range(h):
        for j in range(w):
            # Extract window
            i_start, i_end = i, i + size
            j_start, j_end = j, j + size
            window_rgb = rgb_padded[i_start:i_end, j_start:j_end, :]  # (size, size, 3)
            window_mask = mask_padded[i_start:i_end, j_start:j_end]  # (size, size)
            
            # Filter to non-white pixels only
            nonwhite_in_window = window_mask.ravel()  # (size*size,)
            nonwhite_count = nonwhite_in_window.sum()
            
            if nonwhite_count >= min_nonwhite_count:
                # Extract non-white RGB values
                window_rgb_flat = window_rgb.reshape(-1, c)  # (size*size, 3)
                nonwhite_rgb = window_rgb_flat[nonwhite_in_window]  # (nonwhite_count, 3)
                
                # Compute median per channel
                for ch in range(c):
                    local_median[i, j, ch] = np.median(nonwhite_rgb[:, ch])
                valid_mask[i, j] = True
            else:
                # Not enough non-white neighbors: use original pixel value as fallback
                # (will be treated as "not RBC-like" in the caller)
                local_median[i, j, :] = rgb[i, j, :]
                valid_mask[i, j] = False
    
    return local_median, valid_mask


def rbc_like_mask(
    rgb: np.ndarray,
    rbc_mean: np.ndarray,
    tissue_mean: np.ndarray,
    window_size: int = 7,
    max_val: float = 255.0,
    tissue_threshold: float = 0.9,
    min_nonwhite_ratio: float = 0.3,
) -> np.ndarray:
    """
    True = pixel (by local median over non-white neighbors) is closer to RBC mean than to tissue mean → exclude from matching.
    
    Only pixels with >= min_nonwhite_ratio non-white neighbors are classified.
    Pixels with < min_nonwhite_ratio non-white neighbors are treated as "not RBC-like" (False).
    
    Args:
        rgb: (H, W, 3), any scale; will be normalized to 0-255 for comparison.
        rbc_mean, tissue_mean: (3,) in 0-255.
        window_size: Size of local window (e.g. 7 for 7x7).
        max_val: Maximum value in rgb (for normalization).
        tissue_threshold: Luminance threshold for white/blank pixels (same as tissue_mask).
        min_nonwhite_ratio: Minimum fraction of non-white neighbors required (default 0.3).
    
    Returns:
        (H, W) boolean mask, True = RBC-like (exclude from matching).
    """
    rgb_255 = rgb.astype(np.float64)
    if max_val != 255.0:
        rgb_255 = rgb_255 / max_val * 255.0
    rgb_255 = np.clip(rgb_255, 0, 255)
    
    # Create non-white mask using same luminance threshold as tissue_mask
    nonwhite_mask = tissue_mask(rgb_255, tissue_threshold)
    
    # Compute local median over non-white neighbors only
    local_median, valid_mask = _local_median_rgb_nonwhite(
        rgb_255, nonwhite_mask, window_size, min_nonwhite_ratio
    )
    
    # Compare local median to RBC and tissue means
    rbc = np.asarray(rbc_mean, dtype=np.float64).reshape(1, 1, 3)
    tissue = np.asarray(tissue_mean, dtype=np.float64).reshape(1, 1, 3)
    d_rbc = np.sqrt(np.sum((local_median - rbc) ** 2, axis=-1))
    d_tissue = np.sqrt(np.sum((local_median - tissue) ** 2, axis=-1))
    
    # Only mark as RBC-like if:
    # 1. Valid (enough non-white neighbors)
    # 2. Closer to RBC than to tissue
    rbc_like = valid_mask & (d_rbc < d_tissue)
    
    return rbc_like


def tissue_mask(rgb: np.ndarray, threshold: float) -> np.ndarray:
    """
    True = tissue (darker), False = background (bright/white).
    Uses luminance; pixels with normalized luminance >= threshold are background.
    """
    gray = rgb2gray(rgb)
    if gray.max() > 1.0:
        gray = gray.astype(np.float64) / (np.iinfo(rgb.dtype).max if np.issubdtype(rgb.dtype, np.integer) else 255.0)
    return (gray < threshold).astype(bool)


def _cdf_lut_channel(src_tissue: np.ndarray, ref_tissue: np.ndarray, max_val: int) -> np.ndarray:
    """Build a LUT of length max_val+1: LUT[src_val] = ref_val at same CDF percentile."""
    src_tissue = src_tissue.ravel().astype(np.float64)
    ref_tissue = ref_tissue.ravel().astype(np.float64)
    if src_tissue.size == 0 or ref_tissue.size == 0:
        return np.arange(max_val + 1, dtype=np.float64)  # identity
    # For uint16, build LUT at 256 levels then interpolate to avoid 65k iterations
    if max_val > 255:
        scale = 255.0 / max_val
        src_bin = (src_tissue * scale).clip(0, 255)
        ref_bin = (ref_tissue * scale).clip(0, 255)
        lut_256 = _cdf_lut_channel(src_bin, ref_bin, 255)
        # Interpolate lut_256 (indices 0..255, values 0..255) to full range
        x_full = np.linspace(0, 255, max_val + 1)
        lut = np.interp(x_full, np.arange(256), lut_256) * (max_val / 255.0)
        return lut.astype(np.float64)
    src_sorted = np.sort(src_tissue)
    n_src = len(src_sorted)
    lut = np.zeros(256, dtype=np.float64)
    for v in range(256):
        p = (np.searchsorted(src_sorted, v, side="right") / n_src) * 100.0
        p = np.clip(p, 0, 100)
        lut[v] = np.percentile(ref_tissue, p)
    return lut


def masked_histogram_match(
    src: np.ndarray,
    ref: np.ndarray,
    src_mask: np.ndarray,
    ref_mask: np.ndarray,
    max_val: int,
) -> np.ndarray:
    """
    Match histograms per channel using only tissue pixels. Background pixels unchanged.
    """
    out = src.astype(np.float64).copy()
    for c in range(src.shape[-1]):
        src_tissue = src[..., c][src_mask]
        ref_tissue = ref[..., c][ref_mask]
        lut = _cdf_lut_channel(src_tissue, ref_tissue, max_val)
        # Apply LUT only to tissue pixels
        out[..., c][src_mask] = lut[src[..., c][src_mask].astype(np.intp)]
        # Background: keep original
        out[..., c][~src_mask] = src[..., c][~src_mask].astype(np.float64)
    return out


def process_image(
    src_path: Path,
    ref_img: np.ndarray,
    ref_mask: Optional[np.ndarray],
    output_dir: Path,
    suffix: str = "_hm_rbc",
    use_masked: bool = True,
    tissue_threshold: float = 0.9,
    min_tissue_fraction: float = 0.02,
    rbc_model: Optional[dict] = None,
    rbc_window: int = 7,
) -> Optional[Path]:
    """
    Load one image, match its histograms to ref_img (per channel), save as TIFF.

    If use_masked=True, only tissue pixels are matched; background is unchanged.
    Output filename: stem + suffix + .tiff (e.g. tile_001_hm_rbc.tiff).
    Returns path to saved file or None on failure.
    """
    src_path = Path(src_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_name = f"{src_path.stem}{suffix}.tiff"
    out_path = output_dir / out_name

    try:
        img = imread(src_path)
    except Exception as e:
        print(f"  Skip (read error): {src_path.name} — {e}", file=sys.stderr)
        return None

    if img.ndim == 2:
        print(f"  Skip (grayscale): {src_path.name}", file=sys.stderr)
        return None
    if img.ndim == 3 and img.shape[-1] < 3:
        print(f"  Skip (not RGB): {src_path.name}", file=sys.stderr)
        return None
    if img.ndim == 3 and img.shape[-1] > 3:
        img = img[..., :3]

    dtype = img.dtype
    max_val = int(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 255

    if use_masked:
        src_mask = tissue_mask(img, tissue_threshold)
        if rbc_model is not None and rbc_model.get("exclude_if_closer_to_rbc", True):
            rbc_mean = np.array(rbc_model["rbc_mean_rgb"], dtype=np.float64)
            tissue_mean = np.array(rbc_model["tissue_mean_rgb"], dtype=np.float64)
            rbc_like = rbc_like_mask(
                img, rbc_mean, tissue_mean,
                window_size=rbc_window,
                max_val=float(max_val),
                tissue_threshold=tissue_threshold,
            )
            src_mask = src_mask & ~rbc_like
        tissue_frac = src_mask.sum() / src_mask.size
        if tissue_frac < min_tissue_fraction:
            # Too little tissue: skip matching, copy original to avoid artifacts
            matched = img.copy()
        else:
            # Normalize ref to same range for LUT if needed (ref may be different dtype)
            ref_work = ref_img.astype(np.float64)
            if ref_img.max() > 1.0 and np.issubdtype(ref_img.dtype, np.integer):
                ref_max = np.iinfo(ref_img.dtype).max
                ref_work = (ref_img.astype(np.float64) / ref_max) * max_val
            ref_work = np.clip(ref_work, 0, max_val).astype(np.float64)
            ref_m = ref_mask if ref_mask is not None else tissue_mask(ref_img, tissue_threshold)
            matched = masked_histogram_match(
                img.astype(np.float64),
                ref_work,
                src_mask,
                ref_m,
                max_val,
            )
            matched = np.clip(matched, 0, max_val).astype(dtype)
    else:
        matched = match_histograms(img, ref_img, channel_axis=-1)
        if matched.max() <= 1.0 and np.issubdtype(dtype, np.integer):
            matched = (np.clip(matched, 0, 1) * max_val).astype(dtype)
        else:
            matched = np.clip(matched, 0, 65535 if dtype == np.uint16 else 255).astype(dtype)

    try:
        imsave(out_path, matched, check_contrast=False)
    except Exception as e:
        print(f"  Skip (write error): {out_path} — {e}", file=sys.stderr)
        return None

    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Batch histogram matching of tiles to a reference image (skimage)."
    )
    parser.add_argument(
        "--ref",
        type=Path,
        default=DEFAULT_REF_IMAGE,
        help=f"Reference image path (default: {DEFAULT_REF_IMAGE})",
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        nargs="?",
        default=DEFAULT_INPUT_DIR,
        help="Input directory of tiles (default: QuPath JN_TS_013 WSL path)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--suffix",
        default="_hm_rbc_2",
        help="Suffix for output filenames before .tiff (default: _hm_rbc)",
    )
    parser.add_argument(
        "--ext",
        default=".tiff",
        help="Input file extension to process (default: .tiff)",
    )
    parser.add_argument(
        "--no-masked",
        action="store_true",
        help="Disable masked matching (match full image; can create stains in white space)",
    )
    parser.add_argument(
        "--tissue-threshold",
        type=float,
        default=0.9,
        help="Luminance threshold: pixels below are tissue, above are background (default: 0.9)",
    )
    parser.add_argument(
        "--min-tissue-fraction",
        type=float,
        default=0.02,
        help="If tissue fraction below this, skip matching and copy original (default: 0.02)",
    )
    parser.add_argument(
        "--rbc-model",
        type=Path,
        default=None,
        help="JSON path for RBC vs tissue model (exclude RBC-like pixels from matching); default: ref_image/rbc_tissue_model.json if exists",
    )
    parser.add_argument(
        "--rbc-window",
        type=int,
        default=7,
        choices=[3, 5, 7],
        help="Local window size (3x3, 5x5, or 7x7) for RBC vs tissue comparison (default: 7)",
    )
    args = parser.parse_args()

    ref_path = args.ref
    if not ref_path.is_absolute():
        ref_path = (REPO_ROOT / ref_path) if (REPO_ROOT / ref_path).exists() else ref_path

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        print(f"Error: Input directory does not exist: {input_dir}", file=sys.stderr)
        sys.exit(1)

    print("Loading reference image:", ref_path)
    ref_img = load_reference(ref_path)
    print(f"  Shape: {ref_img.shape}, dtype: {ref_img.dtype}")

    use_masked = not args.no_masked
    ref_mask = tissue_mask(ref_img, args.tissue_threshold) if use_masked else None
    rbc_model = None
    if use_masked and args.rbc_model is not None:
        rbc_path = Path(args.rbc_model)
        if not rbc_path.is_absolute():
            rbc_path = REPO_ROOT / rbc_path if (REPO_ROOT / rbc_path).exists() else rbc_path
        if rbc_path.exists():
            with open(rbc_path) as f:
                rbc_model = json.load(f)
            print(f"  RBC exclusion: {rbc_path.name} (window={args.rbc_window}x{args.rbc_window})")
        else:
            print(f"  Warning: RBC model not found: {rbc_path}", file=sys.stderr)
    elif use_masked and (SCRIPT_DIR / "rbc_tissue_model.json").exists():
        with open(SCRIPT_DIR / "rbc_tissue_model.json") as f:
            rbc_model = json.load(f)
        print(f"  RBC exclusion: rbc_tissue_model.json (window={args.rbc_window}x{args.rbc_window})")
    if use_masked:
        print(f"  Masked mode: tissue threshold={args.tissue_threshold}, min tissue frac={args.min_tissue_fraction}")

    files = sorted(input_dir.glob(f"*{args.ext}"))
    if not files:
        print(f"No files matching *{args.ext} in {input_dir}", file=sys.stderr)
        sys.exit(0)

    print(f"Processing {len(files)} images from {input_dir}")
    print(f"Output directory: {output_dir}")
    print()

    done = 0
    for p in files:
        out = process_image(
            p,
            ref_img,
            ref_mask,
            output_dir,
            suffix=args.suffix,
            use_masked=use_masked,
            tissue_threshold=args.tissue_threshold,
            min_tissue_fraction=args.min_tissue_fraction,
            rbc_model=rbc_model,
            rbc_window=args.rbc_window,
        )
        if out is not None:
            done += 1
            print(f"  {p.name} -> {out.name}")

    print()
    print(f"Done: {done}/{len(files)} images written to {output_dir}")


if __name__ == "__main__":
    main()
