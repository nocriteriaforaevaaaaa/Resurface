"""Unit tests for Phase 2: ViSiL Spatio-Temporal Matrix Alignment, FAISS vector
reconstruction, VLM visual semantics, and Forensic / AI-Misinformation analysis."""
from datetime import datetime, timezone
import uuid

import numpy as np

from src.db.models import EventCategory, Source, Transcript, Video
from src.features.dinov2_vlm import VLMVisualAnalysis
from src.indexing.faiss_index import _new_index, add_vectors, reconstruct_vectors
from src.retrieval.temporal_matrix import (
    compute_spatio_temporal_alignment,
    smith_waterman_temporal_score,
)
from src.verification.claim_extraction import StructuredClaim
from src.verification.forensics import analyze_forensics


def test_faiss_reconstruct_vectors_in_memory():
    index = _new_index(dim=512)
    vecs = np.random.randn(3, 512).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = np.array([10, 25, 42], dtype="int64")
    add_vectors(index, ids, vecs)

    reconstructed = reconstruct_vectors(index, [10, 42, 999])
    assert set(reconstructed.keys()) == {10, 42}
    assert np.allclose(reconstructed[10], vecs[0], atol=1e-5)
    assert np.allclose(reconstructed[42], vecs[2], atol=1e-5)


def test_spatio_temporal_matrix_rewards_diagonal_subsequence():
    # Create a 10-frame candidate video with orthogonal random unit vectors
    rng = np.random.default_rng(42)
    cand = rng.standard_normal((10, 512)).astype("float32")
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)

    # Query is a 4-frame sub-clip taken from candidate frames [3, 4, 5, 6] with slight noise
    noise = rng.standard_normal((4, 512)).astype("float32") * 0.015
    query_ordered = cand[3:7] + noise
    query_ordered /= np.linalg.norm(query_ordered, axis=1, keepdims=True)

    # Scrambled query in reverse order [6, 5, 4, 3]
    query_reversed = query_ordered[::-1].copy()

    res_ordered = compute_spatio_temporal_alignment(query_ordered, cand, floor=0.65)
    res_reversed = compute_spatio_temporal_alignment(query_reversed, cand, floor=0.65)

    assert res_ordered.combined_visual_score >= 0.80
    assert res_ordered.temporal_alignment >= 0.75
    assert res_ordered.smith_waterman_score > res_reversed.smith_waterman_score


def test_spatio_temporal_matrix_penalizes_single_frame_hub_collapse():
    rng = np.random.default_rng(7)
    cand = rng.standard_normal((10, 512)).astype("float32")
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)

    # All 4 query frames closely match only candidate frame 4 (generic hub frame),
    # with zero sequential progression across distinct candidate frames.
    hub_query = np.stack([cand[4] + rng.standard_normal(512).astype("float32") * 0.15 for _ in range(4)])
    hub_query /= np.linalg.norm(hub_query, axis=1, keepdims=True)

    res = compute_spatio_temporal_alignment(hub_query, cand, floor=0.65)
    assert res.temporal_alignment <= 0.50
    assert res.combined_visual_score < 0.75


def test_forensics_detects_audio_redubbing_and_vlm_contradiction():
    source = Source(
        source_id=uuid.uuid4(),
        name="Verified TV",
        reliability_tier=1,
        is_verified=True,
    )
    video = Video(
        video_id=uuid.uuid4(),
        source=source,
        title="Melamchi Flood 2021",
        source_url="https://example.com/v1",
        publication_ts=datetime(2021, 6, 16, tzinfo=timezone.utc),
        event_category=EventCategory.flood,
        is_verified_subset=True,
    )
    video.transcript = Transcript(
        transcript_id=uuid.uuid4(),
        video_id=video.video_id,
        full_text="Heavy monsoon rainfall caused severe flooding in Melamchi river destroying bridges",
        language="en",
    )

    # User posts this flood video claiming an earthquake today, with a completely different AI voiceover
    claim = StructuredClaim(
        claimed_date=datetime(2026, 11, 24, tzinfo=timezone.utc),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.earthquake,
    )
    vlm = VLMVisualAnalysis(
        inferred_category=EventCategory.flood,
        category_confidence=0.82,
        category_probabilities={"flood": 0.82, "earthquake": 0.05},
        synthetic_visual_probability=0.08,
        visual_caption_consistency=0.12,
    )

    forensics = analyze_forensics(
        claim=claim,
        vlm_analysis=vlm,
        query_frame_paths=[],
        query_transcript="Breaking news a massive earthquake just struck Kathmandu valley moments ago",
        query_ocr="BREAKING NEWS KATHMANDU EARTHQUAKE TODAY",
        matched_video=video,
        visual_score=0.88,
        transcript_score=0.0,
        ocr_score=0.0,
    )

    assert forensics.audio_tampering_suspected is True
    assert forensics.overlay_tampering_suspected is True
    assert forensics.vlm_claim_contradiction is True
    assert "audio_track_diverges_from_original" in forensics.manipulation_flags
    assert "modified_text_overlay_or_banner" in forensics.manipulation_flags
