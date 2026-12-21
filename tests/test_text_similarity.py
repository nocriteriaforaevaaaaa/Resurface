"""Unit tests for the lexical transcript/OCR similarity scorer."""
from src.retrieval.text_similarity import (
    build_nlp_evidence,
    normalize_text,
    shared_informative_token_count,
    text_similarity,
    text_stats,
    token_set,
    word_count,
)


def test_identical_text_scores_one():
    assert text_similarity("flood in nepal today", "flood in nepal today") == 1.0


def test_unrelated_text_scores_zero():
    assert text_similarity("flood in nepal", "earthquake in india") == 0.0


def test_short_query_contained_in_long_transcript_scores_high():
    query = "flood in kathmandu"
    candidate = (
        "Rescue teams continued work in Kathmandu after the flood destroyed "
        "several homes and blocked the main road."
    )
    assert text_similarity(query, candidate) >= 0.6


def test_stopwords_do_not_create_false_matches():
    assert text_similarity("the and of", "the and of") == 0.0


def test_empty_text_scores_zero():
    assert text_similarity("", "flood") == 0.0
    assert text_similarity(None, None) == 0.0


def test_normalize_and_tokens_keep_devanagari():
    text = "बाढी in Nepal!"
    assert "बाढी" in token_set(text)
    assert normalize_text(text) == "बाढी in nepal"


def test_cross_lingual_nepali_romanized_and_english_match():
    # Devanagari 'बाढी सिन्धुपाल्चोकमा' should match English/Romanized 'flood in sindhupalchok'
    assert text_similarity("flood in sindhupalchok", "सिन्धुपाल्चोकमा भयानक बाढी") >= 0.8
    assert text_similarity("kalikot badhi pahiro", "कालीकोटमा बाढी र पहिरो") >= 0.8


def test_whisper_repetition_hallucination_is_rejected():
    hallucinated = ("आप " * 25) + ("आ\ufffd " * 30)
    candidate = "आज देशभर भारी वर्षा र बाढी पहिरो आप आ आएको छ"
    assert token_set(hallucinated) == set()
    assert text_similarity(hallucinated, candidate) == 0.0


def test_word_count_and_text_stats():
    assert word_count("Flood in Kathmandu today") == 4
    assert word_count("") == 0
    assert word_count(None) == 0
    stats = text_stats("the flood flood in Kathmandu")
    assert stats["word_count"] == 5
    assert stats["unique_word_count"] == 4
    # "the"/"in" are stopwords; informative tokens keep both "flood" occurrences.
    assert stats["informative_token_count"] == 3
    assert stats["unique_informative_token_count"] == 2
    assert stats["hallucinated_text"] is False
    assert text_stats(None)["informative_token_count"] == 0


def test_text_stats_flag_hallucinated_asr_loop():
    stats = text_stats(("आप " * 25) + ("आ\ufffd " * 30))
    assert stats["hallucinated_text"] is True
    assert stats["informative_token_count"] == 0


def test_shared_informative_token_count_uses_canonical_tokens():
    assert shared_informative_token_count("flood in sindhupalchok", "सिन्धुपाल्चोकमा भयानक बाढी") == 2
    assert shared_informative_token_count("flood", "") == 0
    assert shared_informative_token_count(None, "flood") == 0


def test_build_nlp_evidence_reports_counts_scores_and_comparability():
    evidence = build_nlp_evidence(
        caption_text="Flood in Kathmandu today",
        query_transcript_text="flood water entered homes in Kathmandu",
        query_ocr_text="breaking flood news",
        matched_transcript_text="",
        matched_ocr_text="flood news from Kathmandu",
        query_transcript_language="en",
        matched_transcript_language="ne",
        transcript_score=0.0,
        ocr_score=0.5,
        candidate_accepted=False,
    )
    assert evidence["caption"]["word_count"] == 4
    assert evidence["query_transcript"]["word_count"] == 6
    assert evidence["query_transcript"]["language"] == "en"
    assert evidence["matched_transcript"]["word_count"] == 0
    assert evidence["matched_transcript"]["language"] == "ne"
    assert evidence["query_ocr"]["word_count"] == 3
    assert evidence["matched_ocr"]["word_count"] == 4
    assert evidence["shared_ocr_tokens"] == 2
    # An empty archive transcript is "not comparable" (no evidence), which must
    # not be presented as a 0.0 divergence score.
    assert evidence["transcript_comparable"] is False
    assert evidence["ocr_comparable"] is True
    assert evidence["text_evidence_available"] is True
    assert evidence["transcript_score"] == 0.0
    assert evidence["ocr_score"] == 0.5
    assert evidence["candidate_accepted"] is False


def test_build_nlp_evidence_empty_texts_are_not_comparable():
    evidence = build_nlp_evidence(
        caption_text="",
        query_transcript_text="",
        query_ocr_text="",
        matched_transcript_text="long archive transcript about floods",
        matched_ocr_text="",
    )
    assert evidence["transcript_comparable"] is False
    assert evidence["ocr_comparable"] is False
    assert evidence["text_evidence_available"] is False
    assert evidence["transcript_score"] is None


def test_single_token_collision_in_long_transcript_is_capped():
    long_cand = " ".join(f"word{i}" for i in range(40)) + " flood"
    assert text_similarity("flood", long_cand) < 0.35
