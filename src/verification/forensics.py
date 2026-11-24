"""Forensic & AI-Misinformation Detection Layer (Phase 2 — SNIFFER / FakeSV style).

Detects three modern misinformation vectors beyond simple unedited reposts:
  1. **Cross-Modal Audio/Overlay Tampering ("Hybrid Cheapfake + AI Voiceover")**:
     When a query video has high visual & temporal similarity to a historical
     repository video, yet its audio transcript or on-screen OCR banner
     diverges sharply from the historical video's original audio/OCR (e.g., an
     ElevenLabs AI voiceover or fake breaking-news ticker added over 2021 flood
     footage).
  2. **Internal Visual-Claim Contradiction (Zero-Shot VLM Entailment)**:
     When the user's caption claims an event category (e.g., "Earthquake in
     Kathmandu") that contradicts what the Vision-Language Model directly
     observes in the video frames (e.g., a wildfire or street protest).
  3. **Spatio-Temporal & Spectral Synthetic Media Forensics**:
     Analyzes keyframe spatial frequency spectra (2D-FFT high-frequency roll-off
     and patch variance anomalies typical of diffusion/GAN video generators like
     Sora/Kling/Runway) combined with VLM authenticity probing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.db.models import EventCategory, Video
from src.features.dinov2_vlm import VLMVisualAnalysis
from src.retrieval.text_similarity import token_set
from src.verification.claim_extraction import StructuredClaim


@dataclass
class ForensicAnalysis:
    manipulation_flags: list[str] = field(default_factory=list)
    audio_tampering_suspected: bool = False
    overlay_tampering_suspected: bool = False
    vlm_claim_contradiction: bool = False
    synthetic_media_probability: float = 0.0
    spectral_anomaly_score: float = 0.0
    forensic_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "manipulation_flags": self.manipulation_flags,
            "audio_tampering_suspected": self.audio_tampering_suspected,
            "overlay_tampering_suspected": self.overlay_tampering_suspected,
            "vlm_claim_contradiction": self.vlm_claim_contradiction,
            "synthetic_media_probability": round(self.synthetic_media_probability, 4),
            "spectral_anomaly_score": round(self.spectral_anomaly_score, 4),
            "forensic_summary": self.forensic_summary,
        }


def compute_spectral_synthetic_score(frame_paths: list[Path]) -> float:
    """Estimate spatial-frequency anomaly score from keyframes using 2D-FFT radial power spectrum.

    Real camera/news sensors exhibit natural 1/f power-law decay with sensor
    noise in high frequencies, whereas AI-generated video frames often exhibit
    abnormal high-frequency attenuation or periodic upsampling grid peaks.
    Returns a score in ``[0.0, 1.0]`` where higher values indicate stronger
    synthetic/diffusion frequency signatures.
    """
    valid_paths = [p for p in frame_paths if p.exists()][:6]
    if not valid_paths:
        return 0.0

    scores = []
    for p in valid_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape[0] < 64 or img.shape[1] < 64:
            continue
        resized = cv2.resize(img, (256, 256)).astype(np.float32)
        f_transform = np.fft.fftshift(np.fft.fft2(resized))
        mag = np.log1p(np.abs(f_transform))

        # Compare mid-band energy (r in [32, 80]) vs high-frequency energy (r in [80, 120])
        cy, cx = 128, 128
        y, x = np.ogrid[:256, :256]
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        mid_energy = float(mag[(r >= 32) & (r < 80)].mean())
        high_energy = float(mag[(r >= 80) & (r < 120)].mean())

        if mid_energy > 1e-5:
            ratio = high_energy / mid_energy
            # Abnormal steep roll-off (< 0.58) or periodic grid spikes (> 0.92)
            if ratio < 0.58:
                scores.append(min(1.0, (0.58 - ratio) / 0.25))
            elif ratio > 0.92:
                scores.append(min(1.0, (ratio - 0.92) / 0.15))
            else:
                scores.append(0.0)

    return float(np.mean(scores)) if scores else 0.0


def analyze_forensics(
    *,
    claim: StructuredClaim,
    vlm_analysis: VLMVisualAnalysis | None,
    query_frame_paths: list[Path],
    query_transcript: str,
    query_ocr: str,
    matched_video: Video | None,
    visual_score: float,
    transcript_score: float,
    ocr_score: float,
) -> ForensicAnalysis:
    """Run multimodal consistency and synthetic media forensics."""
    flags: list[str] = []
    summaries: list[str] = []

    spectral_score = compute_spectral_synthetic_score(query_frame_paths)
    vlm_synth_prob = vlm_analysis.synthetic_visual_probability if vlm_analysis else 0.0
    combined_synth_prob = float(min(1.0, 0.65 * vlm_synth_prob + 0.35 * spectral_score))

    # 1. Cross-modal Audio Tampering / AI Voiceover Replacement check
    audio_tampered = False
    if matched_video is not None and visual_score >= 0.55:
        cand_transcript = (
            matched_video.transcript.full_text if matched_video.transcript else ""
        )
        q_toks = token_set(query_transcript)
        c_toks = token_set(cand_transcript)
        if len(q_toks) >= 4 and len(c_toks) >= 4 and transcript_score < 0.12:
            audio_tampered = True
            flags.append("audio_track_diverges_from_original")
            summaries.append(
                "Visuals match historical footage, but the audio track/voiceover diverges "
                "significantly from the original broadcast (possible redubbing or AI voiceover)."
            )

    # 2. Cross-modal Overlay / Fake Ticker Insertion check
    overlay_tampered = False
    if matched_video is not None and visual_score >= 0.55:
        cand_ocr = " ".join(
            (r.cleaned_text or r.raw_text or "") for r in matched_video.ocr_results
        )
        q_ocr_toks = token_set(query_ocr)
        c_ocr_toks = token_set(cand_ocr)
        if len(q_ocr_toks) >= 3 and (not c_ocr_toks or ocr_score < 0.10):
            overlay_tampered = True
            flags.append("modified_text_overlay_or_banner")
            summaries.append(
                "Detected on-screen text overlay/banner that was not present in the original historical footage."
            )

    # 3. Internal VLM Visual-Claim Semantic Contradiction
    vlm_contradiction = False
    if (
        vlm_analysis is not None
        and vlm_analysis.inferred_category is not None
        and vlm_analysis.category_confidence >= 0.55
        and claim.claimed_event_category is not None
        and vlm_analysis.inferred_category != claim.claimed_event_category
    ):
        # Flood and landslide often co-occur visually in Nepal monsoon videos; don't flag flood<->landslide as hard contradiction
        co_occurring = {EventCategory.flood, EventCategory.landslide}
        if not (
            vlm_analysis.inferred_category in co_occurring
            and claim.claimed_event_category in co_occurring
        ):
            vlm_contradiction = True
            flags.append(
                f"vlm_visual_scene_mismatch({vlm_analysis.inferred_category.value}_vs_{claim.claimed_event_category.value})"
            )
            summaries.append(
                f"VLM visual scene analysis identifies '{vlm_analysis.inferred_category.value}' "
                f"(conf={vlm_analysis.category_confidence:.2f}), which contradicts the claimed "
                f"event category '{claim.claimed_event_category.value}'."
            )

    # 4. Synthetic / AI-Generated Visual Warning
    if combined_synth_prob >= 0.55 and visual_score < 0.45:
        flags.append("suspected_synthetic_or_cgi_media")
        summaries.append(
            f"High synthetic/AI visual signature detected (prob={combined_synth_prob:.2f}) with no authentic historical match."
        )

    return ForensicAnalysis(
        manipulation_flags=flags,
        audio_tampering_suspected=audio_tampered,
        overlay_tampering_suspected=overlay_tampered,
        vlm_claim_contradiction=vlm_contradiction,
        synthetic_media_probability=combined_synth_prob,
        spectral_anomaly_score=spectral_score,
        forensic_summary=" ".join(summaries),
    )
