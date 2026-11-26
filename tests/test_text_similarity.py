"""Unit tests for the lexical transcript/OCR similarity scorer."""
from src.retrieval.text_similarity import normalize_text, text_similarity, token_set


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


def test_single_token_collision_in_long_transcript_is_capped():
    long_cand = " ".join(f"word{i}" for i in range(40)) + " flood"
    assert text_similarity("flood", long_cand) < 0.35
