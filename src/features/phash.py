"""Perceptual hashing with automatic border stripping and multi-view variants (Section 5.6.1).

Social media reposts frequently add black letterbox/pillarbox bars, watermarks,
crops (10-20%), or horizontal flips to evade standard DCT perceptual hashes.
This module provides:
  * ``strip_solid_borders``: detects and trims dark/uniform border padding before
    computing perceptual hashes or visual embeddings.
  * ``compute_phash``: canonical 64-bit pHash on the border-stripped image.
  * ``compute_phash_variants``: multi-view hashes (border-stripped full frame,
    85% center crop, and horizontal flip) so query-side candidate retrieval
    survives border padding, cropping, and mirroring without changing the
    database schema.
"""
from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

from src.storage.remote import ensure_local

_BORDER_LUMA_THRESHOLD = 18.0
_BORDER_STD_THRESHOLD = 12.0
_COLOR_BORDER_STD_THRESHOLD = 10.0
_COLOR_BORDER_DIFF_THRESHOLD = 14.0
_MAX_TRIM_RATIO = 0.30


def strip_solid_borders(img: Image.Image) -> Image.Image:
    """Trim uniform dark or colored letterbox/pillarbox borders from a PIL image.

    Returns the original image if no border is detected or if trimming would
    remove more than ``_MAX_TRIM_RATIO`` on a side.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 32 or w < 32:
        return rgb

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    def _is_border_line(rgb_line: np.ndarray, luma_line: np.ndarray, edge_rgb: np.ndarray) -> bool:
        if float(luma_line.mean()) < _BORDER_LUMA_THRESHOLD and float(luma_line.std()) < _BORDER_STD_THRESHOLD:
            return True
        if float(rgb_line.std(axis=0).max()) < _COLOR_BORDER_STD_THRESHOLD:
            if float(np.abs(rgb_line.mean(axis=0) - edge_rgb).max()) < _COLOR_BORDER_DIFF_THRESHOLD:
                return True
        return False

    top_edge = arr[0, :, :].mean(axis=0)
    max_top = int(h * _MAX_TRIM_RATIO)
    top = 0
    while top < max_top and _is_border_line(arr[top, :, :], luma[top, :], top_edge):
        top += 1

    bot_edge = arr[h - 1, :, :].mean(axis=0)
    max_bottom = int(h * _MAX_TRIM_RATIO)
    bottom = h
    while (h - bottom) < max_bottom and bottom > top + 16 and _is_border_line(arr[bottom - 1, :, :], luma[bottom - 1, :], bot_edge):
        bottom -= 1

    left_edge = arr[top:bottom, 0, :].mean(axis=0)
    max_left = int(w * _MAX_TRIM_RATIO)
    left = 0
    while left < max_left and _is_border_line(arr[top:bottom, left, :], luma[top:bottom, left], left_edge):
        left += 1

    right_edge = arr[top:bottom, w - 1, :].mean(axis=0)
    max_right = int(w * _MAX_TRIM_RATIO)
    right = w
    while (w - right) < max_right and right > left + 16 and _is_border_line(arr[top:bottom, right - 1, :], luma[top:bottom, right - 1], right_edge):
        right -= 1

    if top == 0 and bottom == h and left == 0 and right == w:
        return rgb
    return rgb.crop((left, top, right, bottom))


def center_crop(img: Image.Image, keep_ratio: float = 0.85) -> Image.Image:
    """Return a central crop keeping ``keep_ratio`` of width and height."""
    w, h = img.size
    if w < 16 or h < 16 or not (0.1 < keep_ratio < 1.0):
        return img
    margin_x = int(round(w * (1.0 - keep_ratio) / 2.0))
    margin_y = int(round(h * (1.0 - keep_ratio) / 2.0))
    return img.crop((margin_x, margin_y, w - margin_x, h - margin_y))


def compute_phash(image_path: Path, hash_size: int = 8) -> str:
    """Returns a hex-encoded perceptual hash (64 bits for hash_size=8) after border stripping."""
    image_path = ensure_local(image_path)
    with Image.open(image_path) as img:
        clean = strip_solid_borders(img)
        return str(imagehash.phash(clean, hash_size=hash_size))


def gray_world_balance(img: Image.Image) -> Image.Image:
    """Apply Gray-World white-balance normalisation to counter sepia/color-graded filters."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    means = arr.mean(axis=(0, 1), keepdims=True)
    gray = float(means.mean())
    if gray < 1.0:
        return img
    balanced = np.clip(arr * (gray / np.maximum(means, 1.0)), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(balanced)


def compute_phash_variants(image_path: Path, hash_size: int = 8) -> list[str]:
    """Return deduplicated pHash variants for query-side invariance to borders, crops, flips, and color filters."""
    image_path = ensure_local(image_path)
    with Image.open(image_path) as img:
        raw_rgb = img.convert("RGB")
        clean = strip_solid_borders(raw_rgb)
        cropped85 = center_crop(clean, keep_ratio=0.85)
        cropped78 = center_crop(clean, keep_ratio=0.78)
        flipped = ImageOps.mirror(clean)
        flipped_crop85 = center_crop(flipped, keep_ratio=0.85)
        flipped_crop78 = center_crop(flipped, keep_ratio=0.78)
        gw_clean = gray_world_balance(clean)
        gw_flipped = gray_world_balance(flipped)
        gw_flipped_crop82 = center_crop(gw_flipped, keep_ratio=0.82)

        variants: list[str] = []
        for view in (
            clean,
            raw_rgb,
            cropped85,
            cropped78,
            flipped,
            flipped_crop85,
            flipped_crop78,
            gw_clean,
            gw_flipped,
            gw_flipped_crop82,
        ):
            h_str = str(imagehash.phash(view, hash_size=hash_size))
            if h_str not in variants:
                variants.append(h_str)
        return variants


def hamming_distance(hash_a: str, hash_b: str) -> int:
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)


def min_hamming_distance(query_hashes: str | list[str], candidate_hash: str) -> int:
    """Minimum Hamming distance between one or more query frame hash variants and a candidate hash."""
    if isinstance(query_hashes, str):
        return hamming_distance(query_hashes, candidate_hash)
    if not query_hashes:
        return 64
    return min(hamming_distance(qh, candidate_hash) for qh in query_hashes)


def is_near_duplicate(hash_a: str, hash_b: str, threshold: int) -> bool:
    return hamming_distance(hash_a, hash_b) <= threshold


def crop_panel_image(
    img: Image.Image,
    box_frac: tuple[float, float, float, float],
) -> Image.Image:
    """Crop a fractional ``(left, top, right, bottom)`` panel and strip its solid borders."""
    w, h = img.size
    lf, tf, rf, bf = box_frac
    left = max(0, min(w - 1, int(round(lf * w))))
    top = max(0, min(h - 1, int(round(tf * h))))
    right = max(left + 1, min(w, int(round(rf * w))))
    bottom = max(top + 1, min(h, int(round(bf * h))))
    return strip_solid_borders(img.crop((left, top, right, bottom)))


def _find_uniform_divider(
    line_stds: np.ndarray,
    length: int,
    *,
    min_band_px: int = 2,
) -> tuple[int, int] | None:
    """Find the widest contiguous low-variance divider band in the central 25%..75% span."""
    lo = int(length * 0.25)
    hi = int(length * 0.75)
    if hi <= lo + min_band_px:
        return None
    best: tuple[int, int] | None = None
    run_start: int | None = None
    for idx in range(lo, hi):
        if float(line_stds[idx]) < 6.0:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None and (idx - run_start) >= min_band_px:
                if best is None or (idx - run_start) > (best[1] - best[0]):
                    best = (run_start, idx)
            run_start = None
    if run_start is not None and (hi - run_start) >= min_band_px:
        if best is None or (hi - run_start) > (best[1] - best[0]):
            best = (run_start, hi)
    return best


def _find_abutted_seam(diffs: np.ndarray, length: int) -> int | None:
    """Detect a persistent razor-sharp split seam in the central 42%..58% span."""
    lo = max(2, int(length * 0.42))
    hi = min(length - 3, int(length * 0.58))
    if hi <= lo:
        return None
    med = float(np.median(diffs))
    best_idx = int(lo + np.argmax(diffs[lo:hi]))
    peak = float(diffs[best_idx])
    local_neighbor = max(float(diffs[best_idx - 2]), float(diffs[best_idx + 2]), 1e-3)
    if peak >= max(25.0, 3.0 * med) and peak >= 2.0 * local_neighbor:
        return best_idx
    return None


def detect_split_panels(
    image_paths: list[Path],
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Detect side-by-side (left/right) or stacked (top/bottom) split-screen layouts.

    Returns a list of ``(panel_name, (left_frac, top_frac, right_frac, bottom_frac))``
    entries when a multi-panel layout is detected, or ``[]`` for single-view videos.
    """
    existing = [p for p in image_paths if p.exists()]
    if not existing:
        return []

    sample_indices = sorted({int(i * (len(existing) - 1) / min(3, len(existing) - 1)) if len(existing) > 1 else 0 for i in range(min(4, len(existing)))})
    arrays: list[np.ndarray] = []
    orig_size: tuple[int, int] | None = None
    for idx in sample_indices:
        with Image.open(existing[idx]) as im:
            rgb = im.convert("RGB")
            if orig_size is None:
                orig_size = rgb.size
            w, h = rgb.size
            scale = min(1.0, 320.0 / max(w, h))
            sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            thumb = rgb.resize((sw, sh), Image.Resampling.BILINEAR)
            arrays.append(np.asarray(thumb, dtype=np.float32))

    if not arrays or orig_size is None:
        return []
    sh, sw, _ = arrays[0].shape

    # Per-column and per-row channel std (75th percentile across sampled frames)
    col_stds = np.percentile(
        np.stack([a.std(axis=0).max(axis=-1) for a in arrays], axis=0), 75, axis=0
    )
    row_stds = np.percentile(
        np.stack([a.std(axis=1).max(axis=-1) for a in arrays], axis=0), 75, axis=0
    )

    col_diffs = np.mean(
        np.stack([np.abs(a[:, 1:, :] - a[:, :-1, :]).mean(axis=(0, 2)) for a in arrays], axis=0),
        axis=0,
    )
    row_diffs = np.mean(
        np.stack([np.abs(a[1:, :, :] - a[:-1, :, :]).mean(axis=(1, 2)) for a in arrays], axis=0),
        axis=0,
    )

    candidates: list[tuple[str, tuple[float, float, float, float]]] = []
    h_band = _find_uniform_divider(col_stds, sw)
    if h_band is not None:
        b0, b1 = h_band
        candidates = [
            ("left", (0.0, 0.0, b0 / sw, 1.0)),
            ("right", (b1 / sw, 0.0, 1.0, 1.0)),
        ]
    else:
        h_seam = _find_abutted_seam(col_diffs, sw)
        if h_seam is not None:
            candidates = [
                ("left", (0.0, 0.0, h_seam / sw, 1.0)),
                ("right", (h_seam / sw, 0.0, 1.0, 1.0)),
            ]

    if not candidates:
        v_band = _find_uniform_divider(row_stds, sh)
        if v_band is not None:
            b0, b1 = v_band
            candidates = [
                ("top", (0.0, 0.0, 1.0, b0 / sh)),
                ("bottom", (0.0, b1 / sh, 1.0, 1.0)),
            ]
        else:
            v_seam = _find_abutted_seam(row_diffs, sh)
            if v_seam is not None:
                candidates = [
                    ("top", (0.0, 0.0, 1.0, v_seam / sh)),
                    ("bottom", (0.0, v_seam / sh, 1.0, 1.0)),
                ]

    if len(candidates) != 2:
        return []

    # Validate both cropped panels retain substantial area and non-blank content
    ow, oh = orig_size
    is_horizontal = candidates[0][0] == "left"
    with Image.open(existing[0]) as first_im:
        for _, box in candidates:
            panel = crop_panel_image(first_im, box)
            pw, ph = panel.size
            if is_horizontal:
                if pw < ow * 0.20 or ph < oh * 0.35:
                    return []
            else:
                if pw < ow * 0.35 or ph < oh * 0.20:
                    return []
            if float(np.asarray(panel, dtype=np.float32).std()) < 12.0:
                return []

    return candidates
