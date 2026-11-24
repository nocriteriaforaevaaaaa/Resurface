"""DINOv2 Structural & Patch-Level Visual Verification + VLM Prompt Grounding (Phase 2).

Why two vision foundation models?
  * **OpenCLIP (ViT-B-32)** is trained on global image-caption pairs, so it
    excels at coarse semantic retrieval (Stage 1 FAISS search) and zero-shot
    VLM text-image prompt probing. However, Meta AI's DISC21 / SSCD research
    shows CLIP can confuse two distinct events of the same semantic class
    (e.g. two different muddy river floods in Nepal).
  * **DINOv2 (facebook/dinov2-small)** is a self-supervised Vision Transformer
    trained with local-to-global patch distillation (Oquab et al., TMLR 2024).
    Its ``[CLS]`` and patch tokens encode fine-grained structural geometry,
    architectural landmarks, terrain contours, and camera framing rather than
    generic semantic class labels.

Crucially, using DINOv2 as a **Stage-2 Structural Reranker / Zero-Shot Visual
Grounding probe** does NOT require rebuilding the 160-video FAISS repository:
  1. When local candidate keyframes are present (or cached), DINOv2 computes
     patch-level structural similarity between query and candidate keyframes.
  2. In all cases (even when historical keyframes are archived on Google Drive),
     OpenCLIP acts as a zero-shot Vision-Language Model (VLM) on the query's
     keyframes to infer **visual scene attributes** (disaster type, environment,
     time of day, and synthetic/CGI visual cues) and cross-check them against
     both the user's textual claim and the candidate video's recorded metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import settings
from src.db.models import EventCategory
from src.features.openclip_embed import _load_model as _load_openclip, resolve_device
from src.features.phash import strip_solid_borders

# Zero-shot VLM visual scene prompts mapped to EventCategory
_VLM_SCENE_PROMPTS: dict[EventCategory, str] = {
    EventCategory.flood: "a photo of a river flood, submerged houses, muddy floodwater, or monsoon inundation",
    EventCategory.landslide: "a photo of a mountain landslide, mudslide, collapsed hillside, or blocked highway",
    EventCategory.earthquake: "a photo of earthquake destruction, collapsed brick buildings, rubble, and seismic aftermath",
    EventCategory.fire: "a photo of a raging fire, burning building, forest wildfire, flames, and thick smoke",
    EventCategory.protest: "a photo of a street protest, crowd demonstration, political rally, or police clash",
    EventCategory.road_accident: "a photo of a road accident, crashed bus or vehicle, and highway rescue operation",
    EventCategory.aviation_incident: "a photo of a plane crash, aircraft wreckage, or airport emergency",
}

_AUTHENTICITY_PROMPTS = [
    "a real authentic news broadcast footage or smartphone camera video frame of an event in Nepal",
    "an AI-generated synthetic video frame, 3D CGI render, midjourney artwork, or digital animation",
]


@dataclass
class VLMVisualAnalysis:
    inferred_category: EventCategory | None
    category_confidence: float
    category_probabilities: dict[str, float]
    synthetic_visual_probability: float
    visual_caption_consistency: float


@lru_cache(maxsize=1)
def _get_openclip_tokenizer():
    import open_clip

    return open_clip.get_tokenizer(settings.open_clip_model_name)


@lru_cache(maxsize=1)
def _encode_vlm_text_prompts() -> tuple[list[EventCategory], torch.Tensor, torch.Tensor, str]:
    """Pre-compute L2-normalised OpenCLIP text embeddings for zero-shot VLM scene & authenticity probing."""
    model, _, device = _load_openclip()
    tokenizer = _get_openclip_tokenizer()

    categories = list(_VLM_SCENE_PROMPTS.keys())
    scene_texts = [_VLM_SCENE_PROMPTS[c] for c in categories]

    with torch.no_grad():
        scene_tokens = tokenizer(scene_texts).to(device)
        scene_feats = model.encode_text(scene_tokens)
        scene_feats = scene_feats / scene_feats.norm(dim=-1, keepdim=True)

        auth_tokens = tokenizer(_AUTHENTICITY_PROMPTS).to(device)
        auth_feats = model.encode_text(auth_tokens)
        auth_feats = auth_feats / auth_feats.norm(dim=-1, keepdim=True)

    return categories, scene_feats, auth_feats, device


@torch.no_grad()
def analyze_query_visual_semantics(
    query_embeddings: np.ndarray,
    caption_text: str | None = None,
) -> VLMVisualAnalysis:
    """Use OpenCLIP as a zero-shot Vision-Language Model (VLM) over query keyframes.

    Takes the already-computed ``(N_q, 512)`` query frame embeddings (zero extra
    image forward passes!) and probes them against:
      1. Disaster/event category visual descriptions (to verify what the video
         *actually shows* regardless of a lying caption).
      2. Real-footage vs. AI/CGI rendering prompts.
      3. Direct Cross-Modal Image-Text Entailment against the user's caption.
    """
    if len(query_embeddings) == 0:
        return VLMVisualAnalysis(None, 0.0, {}, 0.0, 0.0)

    import open_clip

    model, _, device = _load_openclip()
    categories, scene_feats, auth_feats, _ = _encode_vlm_text_prompts()

    q_tensor = torch.from_numpy(query_embeddings.astype(np.float32)).to(device)
    # Mean-pool frame embeddings into a video-level visual representation
    video_feat = q_tensor.mean(dim=0, keepdim=True)
    video_feat = video_feat / video_feat.norm(dim=-1, keepdim=True)

    # 1. Zero-shot event classification over temperature-scaled cosine logits
    logits = (video_feat @ scene_feats.T).squeeze(0) * 30.0
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    best_idx = int(np.argmax(probs))
    inferred_cat = categories[best_idx]
    cat_conf = float(probs[best_idx])
    prob_dict = {categories[i].value: round(float(probs[i]), 4) for i in range(len(categories))}

    # 2. Zero-shot synthetic/CGI visual probability
    auth_logits = (video_feat @ auth_feats.T).squeeze(0) * 25.0
    auth_probs = torch.softmax(auth_logits, dim=-1).cpu().numpy()
    synthetic_prob = float(auth_probs[1])

    # 3. Direct VLM Visual-Caption alignment (COSMOS / CLIPScore style)
    vis_cap_sim = 0.0
    if caption_text and caption_text.strip():
        tokenizer = _get_openclip_tokenizer()
        cap_tokens = tokenizer([caption_text.strip()[:200]]).to(device)
        cap_feat = model.encode_text(cap_tokens)
        cap_feat = cap_feat / cap_feat.norm(dim=-1, keepdim=True)
        # Typical CLIP image-text cosine sits in [0.15, 0.38]; rescale to [0, 1]
        raw_sim = float((video_feat @ cap_feat.T).item())
        vis_cap_sim = float(min(1.0, max(0.0, (raw_sim - 0.16) / 0.20)))

    return VLMVisualAnalysis(
        inferred_category=inferred_cat if cat_conf >= 0.25 else None,
        category_confidence=cat_conf,
        category_probabilities=prob_dict,
        synthetic_visual_probability=synthetic_prob,
        visual_caption_consistency=vis_cap_sim,
    )


@lru_cache(maxsize=1)
def _load_dinov2():
    """Lazy-load DINOv2-small via HuggingFace transformers if cached/available."""
    try:
        from transformers import AutoImageProcessor, AutoModel

        device = resolve_device(settings.torch_device)
        model_id = "facebook/dinov2-small"
        processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
        return processor, model, device
    except Exception:
        return None, None, None


@torch.no_grad()
def compute_dinov2_structural_similarity(
    query_frame_paths: list[Path],
    candidate_frame_paths: list[Path],
) -> float | None:
    """Compute DINOv2 structural similarity between local query and candidate keyframes.

    Only executes if candidate keyframes exist locally on disk (never triggers
    slow Google Drive downloads during query time) and DINOv2 weights are
    available. Returns ``None`` when skipped so the reranker seamlessly falls
    back to the FAISS spatio-temporal matrix score.
    """
    local_q = [p for p in query_frame_paths if p.exists()][:8]
    local_c = [p for p in candidate_frame_paths if p.exists()][:12]
    if not local_q or not local_c:
        return None

    processor, model, device = _load_dinov2()
    if processor is None or model is None:
        return None

    def _embed(paths: list[Path]) -> np.ndarray:
        imgs = []
        for p in paths:
            with Image.open(p) as im:
                imgs.append(strip_solid_borders(im))
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        outputs = model(**inputs)
        # Concatenate [CLS] token and mean-pooled patch tokens for structural + layout invariance
        cls_tok = outputs.last_hidden_state[:, 0, :]
        patch_mean = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        feat = torch.cat([cls_tok, patch_mean], dim=-1)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)

    q_emb = _embed(local_q)
    c_emb = _embed(local_c)
    sims = q_emb @ c_emb.T
    best_per_q = sims.max(axis=1)
    # Rescale DINOv2 cosine similarity (floor ~0.45) to [0, 1]
    rescaled = np.clip((best_per_q - 0.45) / 0.55, 0.0, 1.0)
    return float(rescaled.mean())
