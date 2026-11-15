"""Unit tests for the similarity-based visual score (no DB / FAISS needed)."""
from src.retrieval.reranking import visual_similarity_score

FLOOR = 0.65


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
