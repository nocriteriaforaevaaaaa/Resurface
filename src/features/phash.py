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
_MAX_TRIM_RATIO = 0.30


def strip_solid_borders(img: Image.Image) -> Image.Image:
    """Trim uniform dark/solid letterbox or pillarbox borders from a PIL image.

    Returns the original image if no border is detected or if trimming would
    remove more than ``_MAX_TRIM_RATIO`` on a side.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 32 or w < 32:
        return rgb

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    def _is_border_line(line: np.ndarray) -> bool:
        return float(line.mean()) < _BORDER_LUMA_THRESHOLD and float(line.std()) < _BORDER_STD_THRESHOLD

    max_top = int(h * _MAX_TRIM_RATIO)
    top = 0
    while top < max_top and _is_border_line(luma[top, :]):
        top += 1

    max_bottom = int(h * _MAX_TRIM_RATIO)
    bottom = h
    while (h - bottom) < max_bottom and bottom > top + 16 and _is_border_line(luma[bottom - 1, :]):
        bottom -= 1

    max_left = int(w * _MAX_TRIM_RATIO)
    left = 0
    while left < max_left and _is_border_line(luma[top:bottom, left]):
        left += 1

    max_right = int(w * _MAX_TRIM_RATIO)
    right = w
    while (w - right) < max_right and right > left + 16 and _is_border_line(luma[top:bottom, right - 1]):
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
