"""Unit tests for the similarity-based visual score and dynamic modality reranking (no DB / FAISS needed)."""
from src.db.models import RerankingWeightSet
from src.retrieval.reranking import (
    RerankScores,
    soft_hash_similarity_score,
    temporal_alignment_ratio,
    visual_similarity_score,
)

FLOOR = 0.65


def _default_weights() -> RerankingWeightSet:
    return RerankingWeightSet(
        label="default_v0",
        w_visual=0.40,
        w_hash=0.20,
        w_transcript=0.20,
        w_ocr=0.10,
        w_metadata=0.10,
        is_active=True,
    )


def test_identical_frames_score_one():
    assert visual_similarity_score({0: 1.0, 1: 1.0}, 2, FLOOR) == 1.0


def test_unrelated_frames_score_zero():
    # Typical unrelated CLIP similarity sits below the floor.
    assert visual_similarity_score({0: 0.55, 1: 0.60}, 2, FLOOR) == 0.0


def test_partial_match_is_not_full_score():
    # One strong match out of four query frames must not look like a full match.
    assert visual_similarity_score({0: 1.0}, 4, FLOOR) == 0.25


def test_stronger_similarity_scores_higher():
    weak = visual_similarity_score({0: 0.75}, 1, FLOOR)
    strong = visual_similarity_score({0: 0.95}, 1, FLOOR)
    assert 0.0 < weak < strong < 1.0


def test_no_frames_or_no_hits():
    assert visual_similarity_score({}, 3, FLOOR) == 0.0
    assert visual_similarity_score({0: 0.9}, 0, FLOOR) == 0.0


def test_dynamic_modality_masking_recovers_silent_cropped_repost():
    """A cropped/bordered silent clip (hash=0, no transcript, no OCR) with strong
    visual similarity (0.78) and temporal alignment (1.0) must exceed the 0.55
    decision threshold instead of being capped at 0.40 * 0.78 + 0.10 * 0.75 = 0.387."""
    weights = _default_weights()
    scores = RerankScores(
        visual_score=0.78,
        hash_score=0.0,
        transcript_score=0.0,
        ocr_score=0.0,
        metadata_score=0.75,
    )
    final = scores.final_score(
        weights,
        has_transcript=False,
        has_ocr=False,
        temporal_alignment=1.0,
    )
    assert final >= 0.65


def test_temporal_alignment_ratio_monotonic_vs_scrambled():
    assert temporal_alignment_ratio([1.0, 4.0, 8.0, 12.0]) == 1.0
    assert temporal_alignment_ratio([12.0, 8.0, 4.0, 1.0]) == 0.25


def test_soft_hash_similarity_gives_credit_near_threshold():
    score = soft_hash_similarity_score(
        hash_matches=1,
        best_hash_distances={0: 2, 1: 11},
        n_query_frames=2,
        threshold=10,
    )
    assert score > 0.5
