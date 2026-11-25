"""OpenCLIP frame embeddings with border-stripping and multi-crop aggregation (Section 5.6.2, Eq. 5.1-5.2)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import settings
from src.features.phash import center_crop, gray_world_balance, strip_solid_borders
from src.storage.remote import ensure_local


def resolve_device(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load_model():
    import open_clip

    device = resolve_device(settings.torch_device)
    model, _, preprocess = open_clip.create_model_and_transforms(
        settings.open_clip_model_name, pretrained=settings.open_clip_pretrained
    )
    model = model.to(device).eval()
    return model, preprocess, device


@torch.no_grad()
def embed_images(image_paths: list[Path], *, multi_view: bool = False) -> np.ndarray:
    """Returns an (N, D) float32 array of L2-normalised OpenCLIP embeddings.

     solid black borders (letterbox/pillarbox) are automatically trimmed before
    preprocessing so padded social-media reposts match their unpadded originals.
    When ``multi_view=True``, each frame embedding is pooled across its
    border-stripped full view, an 85% central crop, and a horizontal flip to
    improve robustness against cropping and mirroring edits.
    """
    if not image_paths:
        return np.empty((0, 512), dtype=np.float32)

    model, preprocess, device = _load_model()
    image_paths = [ensure_local(p) for p in image_paths]

    if not multi_view:
        tensors = []
        for p in image_paths:
            with Image.open(p) as img:
                clean = strip_solid_borders(img)
                tensors.append(preprocess(clean))
        batch = torch.stack(tensors).to(device)
        features = model.encode_image(batch)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype("float32")

    # Multi-view pooling: [clean, 85% center crop, mirrored] weighted average
    view_weights = torch.tensor([0.55, 0.30, 0.15], device=device).view(1, 3, 1)
    all_views = []
    for p in image_paths:
        with Image.open(p) as img:
            clean = strip_solid_borders(img)
            cropped = center_crop(clean, keep_ratio=0.85)
            flipped = ImageOps.mirror(clean)
            all_views.extend([preprocess(clean), preprocess(cropped), preprocess(flipped)])

    raw_chunks = []
    chunk_size = 18  # 6 frames * 3 views per chunk to avoid CPU RAM/cache thrashing
    for i in range(0, len(all_views), chunk_size):
        batch = torch.stack(all_views[i : i + chunk_size]).to(device)
        chunk_feat = model.encode_image(batch)
        chunk_feat = chunk_feat / chunk_feat.norm(dim=-1, keepdim=True)
        raw_chunks.append(chunk_feat)
    raw_features = torch.cat(raw_chunks, dim=0)
    n = len(image_paths)
    grouped = raw_features.view(n, 3, -1)
    pooled = (grouped * view_weights).sum(dim=1)
    pooled = pooled / pooled.norm(dim=-1, keepdim=True)
    return pooled.cpu().numpy().astype("float32")


def embed_images_views(image_paths: list[Path]) -> list[np.ndarray]:
    """Return a list of (N, 512) L2-normalised OpenCLIP embedding matrices across
    canonical geometric & photometric views:
      0. Clean border-stripped full frame
      1. Multi-view pooled (clean + 85% crop + horizontal flip)
      2. Horizontally flipped + 82% cropped + Gray-World color-balanced view
         (Recovers clips that were simultaneously mirrored, color-graded/sepia,
         and watermarked/subtitled on the edges).
    """
    if not image_paths:
        empty = np.empty((0, 512), dtype=np.float32)
        return [empty, empty, empty]

    model, preprocess, device = _load_model()
    image_paths = [ensure_local(p) for p in image_paths]

    view_weights = torch.tensor([0.55, 0.30, 0.15], device=device).view(1, 3, 1)
    all_views = []
    for p in image_paths:
        with Image.open(p) as img:
            clean = strip_solid_borders(img)
            cropped = center_crop(clean, keep_ratio=0.85)
            flipped = ImageOps.mirror(clean)
            flip_crop_gw = gray_world_balance(center_crop(flipped, keep_ratio=0.82))
            all_views.extend(
                [
                    preprocess(clean),
                    preprocess(cropped),
                    preprocess(flipped),
                    preprocess(flip_crop_gw),
                ]
            )

    raw_chunks = []
    chunk_size = 20  # 5 frames * 4 views per chunk
    with torch.no_grad():
        for i in range(0, len(all_views), chunk_size):
            batch = torch.stack(all_views[i : i + chunk_size]).to(device)
            chunk_feat = model.encode_image(batch)
            chunk_feat = chunk_feat / chunk_feat.norm(dim=-1, keepdim=True)
            raw_chunks.append(chunk_feat)
        raw_features = torch.cat(raw_chunks, dim=0)
        n = len(image_paths)
        grouped = raw_features.view(n, 4, -1)
        clean_feats = grouped[:, 0, :]
        pooled = (grouped[:, :3, :] * view_weights).sum(dim=1)
        pooled = pooled / pooled.norm(dim=-1, keepdim=True)
        flip_gw_feats = grouped[:, 3, :]

    return [
        clean_feats.cpu().numpy().astype("float32"),
        pooled.cpu().numpy().astype("float32"),
        flip_gw_feats.cpu().numpy().astype("float32"),
    ]


def video_level_similarity(query_embeddings: np.ndarray, candidate_embeddings: np.ndarray) -> float:
    """S_visual = mean over query frames of the best cosine similarity to any candidate frame (Eq. 5.2).

    Embeddings are assumed to already be L2-normalised, so cosine similarity reduces to a dot product.
    """
    sims = query_embeddings @ candidate_embeddings.T  # (Nq, Nc), Eq. 5.1
    best_per_query_frame = sims.max(axis=1)
    return float(best_per_query_frame.mean())
