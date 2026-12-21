"""Cross-lingual & fuzzy text similarity for transcript and OCR evidence.

Supports English, Devanagari Nepali, and Romanized Nepali (Nepanglish) news
transcripts and OCR banners through:
  1. Canonical cross-lingual concept normalisation (mapping Devanagari,
     Romanized Nepali, and English disaster/location/news synonyms into shared
     semantic tokens).
  2. Informative token containment + Jaccard similarity.
  3. Character 3-gram Jaccard fallback to tolerate EasyOCR and Whisper ASR
     spelling noise in low-resource Nepali audio/text.
"""
from __future__ import annotations

from collections import Counter
import re

_WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)
_ALLOWED_TOKEN_RE = re.compile(r"^[a-z0-9_\u0900-\u097F]+$")

# Small stop-word list for English and romanised/Nepali particles.  This is not
# meant to be exhaustive; it removes the high-frequency tokens that would make
# unrelated news transcripts look artificially similar.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "in", "is", "it",
    "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "we", "were", "will", "with",
    "you", "your", "को", "का", "मा", "र", "हो", "छ", "छन्", "गर्न", "भएको",
    "एक", "यो", "त्यो", "पनि", "लाई", "बाट", "सँग", "हुन", "गरेको", "लागि",
    "भने", "गर्दै", "रहेको", "थियो", "गरेका", "भए", "तथा",
}

# Cross-lingual equivalence map: maps Devanagari & Romanized Nepali terms to
# canonical tokens so cross-script transcripts/OCR match seamlessly.
_CROSS_LINGUAL_SYNONYMS: dict[str, str] = {
    # Disasters & events
    "बाढी": "flood", "बाढि": "flood", "भेलबाढी": "flood", "भेलबाढि": "flood",
    "डुबान": "flood", "डुबानमा": "flood", "badhi": "flood", "baadhi": "flood",
    "पहिरो": "landslide", "पहिरोले": "landslide", "pahiro": "landslide",
    "भूकम्प": "earthquake", "भुकम्प": "earthquake", "भूकम्पले": "earthquake",
    "bhukampa": "earthquake", "bhukamp": "earthquake",
    "आगलागी": "fire", "आगो": "fire", "डढेलो": "fire", "वनडढेलो": "fire",
    "aaglagi": "fire", "dadhelo": "fire", "wildfire": "fire", "wildfires": "fire",
    "आन्दोलन": "protest", "प्रदर्शन": "protest", "जुलुस": "protest",
    "aandolan": "protest", "pradarshan": "protest",
    "दुर्घटना": "accident", "durghatana": "accident", "crash": "accident",
    # Key locations & rivers
    "काठमाडौँ": "kathmandu", "काठमाडौं": "kathmandu", "काठमाण्डौ": "kathmandu", "ktm": "kathmandu",
    "सिन्धुपाल्चोक": "sindhupalchok", "सिन्धुपाल्चोकमा": "sindhupalchok", "sindhupalchowk": "sindhupalchok",
    "मेलम्ची": "melamchi", "मेलम्चीमा": "melamchi",
    "डोटी": "doti", "डोटीमा": "doti", "डोटीका": "doti",
    "जाजरकोट": "jajarkot", "जाजरकोटमा": "jajarkot",
    "रुकुम": "rukum", "गोर्खा": "gorkha", "गोरखा": "gorkha",
    "रसुवा": "rasuwa", "रसुवामा": "rasuwa",
    "नुवाकोट": "nuwakot", "धादिङ": "dhading", "चितवन": "chitwan",
    "मुग्लिन": "mugling", "नारायणगढ": "narayanghat", "narayanghad": "narayanghat",
    "सिमलताल": "simaltal", "त्रिशूली": "trishuli", "त्रिशुली": "trishuli", "trisuli": "trishuli",
    "सोलुखुम्बु": "solukhumbu", "solukhambu": "solukhumbu", "थामे": "thame",
    "सिंहदरबार": "singhadurbar", "singhadarbar": "singhadurbar",
    "पोखरा": "pokhara", "ललितपुर": "lalitpur", "भक्तपुर": "bhaktapur",
    "कालीकोट": "kalikot", "कालिकोट": "kalikot", "मुस्ताङ": "mustang", "मनाङ": "manang",
    "कोशी": "koshi", "बागमती": "bagmati", "कर्णाली": "karnali", "सेती": "seti",
    "विराटनगर": "biratnagar", "जनकपुर": "janakpur", "बुटवल": "butwal",
    "नेपाल": "nepal", "नेपालको": "nepal", "नेपालमा": "nepal",
}


_DEVANAGARI_CASE_SUFFIXES = (
    "हरूमा", "हरूको", "हरूलाई", "हरू",
    "बाट", "देखि", "सम्म", "लाई", "सँग", "भित्र", "माथि",
    "मा", "को", "का", "की", "ले", "कै",
)


def _strip_nepali_suffix(token: str) -> str:
    """Strip common Nepali agglutinative postpositions/case suffixes from Devanagari words."""
    if not any("\u0900" <= ch <= "\u097F" for ch in token):
        return token
    for suffix in _DEVANAGARI_CASE_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def _canonicalize_token(token: str) -> str:
    if token in _CROSS_LINGUAL_SYNONYMS:
        return _CROSS_LINGUAL_SYNONYMS[token]
    stem = _strip_nepali_suffix(token)
    return _CROSS_LINGUAL_SYNONYMS.get(stem, stem)


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(_WORD_RE.findall(text.lower()))


def is_hallucinated_text(text: str | None) -> bool:
    """Detect repetitive Whisper ASR loops or severely garbled encoding output."""
    if not text:
        return False
    non_space = "".join(text.split())
    if not non_space:
        return False
    bad_chars = text.count("\ufffd")
    if bad_chars >= 4 and (bad_chars / len(non_space)) >= 0.10:
        return True
    raw_tokens = normalize_text(text).split()
    if len(raw_tokens) >= 6:
        counts = Counter(raw_tokens)
        most_common_freq = counts.most_common(1)[0][1]
        if (len(counts) / len(raw_tokens)) < 0.25 or (most_common_freq / len(raw_tokens)) >= 0.45:
            return True
    return False


def _clean_informative_tokens(text: str | None) -> list[str]:
    if not text or is_hallucinated_text(text):
        return []
    tokens: list[str] = []
    for tok in normalize_text(text).split():
        if tok in _STOPWORDS:
            continue
        if len(tok) < 2 or not _ALLOWED_TOKEN_RE.match(tok):
            continue
        tokens.append(tok)
    return tokens


def token_set(text: str | None) -> set[str]:
    raw_tokens = _clean_informative_tokens(text)
    expanded: set[str] = set()
    for tok in raw_tokens:
        expanded.add(tok)
        canonical = _canonicalize_token(tok)
        if canonical:
            expanded.add(canonical)
    return expanded


def _char_ngrams(tokens: set[str], n: int = 3) -> set[str]:
    joined = " ".join(sorted(tok for tok in tokens if len(tok) >= n))
    if len(joined) < n:
        return set()
    return {joined[i : i + n] for i in range(len(joined) - n + 1)}


def text_similarity(query_text: str | None, candidate_text: str | None) -> float:
    """Return a 0..1 cross-lingual and OCR/ASR-noise-tolerant similarity score.

    ``0.0`` means no shared informative tokens; ``1.0`` means every query token
    is present in the candidate.  The score is deliberately asymmetric: a short
    query that is fully contained in a long candidate transcript should score
    highly, while hallucinated ASR loops and stray single-token collisions in
    long transcripts are rejected.
    """
    q_raw = set(_clean_informative_tokens(query_text))
    c_raw = set(_clean_informative_tokens(candidate_text))
    if not q_raw or not c_raw:
        return 0.0

    # Strip canonical expansion tokens when calculating denominator so single-script
    # identical strings still score 1.0 and non-overlapping strings score 0.0.
    q_canon = {_canonicalize_token(t) for t in q_raw}
    c_canon = {_canonicalize_token(t) for t in c_raw}

    shared = q_canon & c_canon
    if shared:
        containment = len(shared) / len(q_canon)
        jaccard = len(shared) / len(q_canon | c_canon)
        # Prevent a single stray/noisy query token from scoring 1.0 against a long
        # multi-hundred-word candidate transcript.
        if len(q_canon) == 1 and len(c_canon) >= 10:
            containment = min(containment, 0.25)
        return float(min(1.0, max(containment, jaccard)))

    # Fuzzy character 4-gram fallback for noisy OCR / ASR tokens (only triggers above 0.45 overlap)
    if len(q_canon) >= 2 and len(c_canon) >= 2:
        q_ngrams = _char_ngrams(q_canon, n=4)
        c_ngrams = _char_ngrams(c_canon, n=4)
        if q_ngrams and c_ngrams:
            ngram_shared = len(q_ngrams & c_ngrams)
            ngram_containment = ngram_shared / len(q_ngrams)
            if ngram_containment >= 0.45:
                return float(min(0.85, ngram_containment * 0.8))

    return 0.0


def word_count(text: str | None) -> int:
    """Number of words after the same normalisation used for scoring."""
    if not text:
        return 0
    return len(normalize_text(text).split())


def text_stats(text: str | None) -> dict:
    """Word/token counts describing how much usable NLP evidence a text carries.

    ``word_count`` is the raw count a presenter would quote; the informative
    counts are what ``text_similarity`` actually scores on (stopwords and
    sub-2-character tokens removed, hallucinated ASR loops excluded), so a
    0.0 score from a text with 0 informative tokens means "no evidence",
    not "the texts disagree".
    """
    words = normalize_text(text).split() if text else []
    informative = _clean_informative_tokens(text)
    return {
        "word_count": len(words),
        "char_count": len(text or ""),
        "unique_word_count": len(set(words)),
        "informative_token_count": len(informative),
        "unique_informative_token_count": len(set(informative)),
        "hallucinated_text": is_hallucinated_text(text),
    }


def shared_informative_token_count(query_text: str | None, candidate_text: str | None) -> int:
    """Canonical informative tokens shared by both texts (the overlap ``text_similarity`` scores)."""
    q_canon = {_canonicalize_token(t) for t in _clean_informative_tokens(query_text)}
    c_canon = {_canonicalize_token(t) for t in _clean_informative_tokens(candidate_text)}
    return len(q_canon & c_canon)


def build_nlp_evidence(
    *,
    caption_text: str | None,
    query_transcript_text: str | None,
    query_ocr_text: str | None,
    matched_transcript_text: str | None,
    matched_ocr_text: str | None,
    query_transcript_language: str | None = None,
    matched_transcript_language: str | None = None,
    transcript_score: float | None = None,
    ocr_score: float | None = None,
    candidate_accepted: bool = True,
) -> dict:
    """Assemble the NLP parameters that must accompany a presented verdict.

    Word counts, informative-token counts and shared-token counts for the
    caption / ASR transcript / OCR of both the submitted post and the
    closest archive candidate, plus the transcript/OCR similarity scores
    and whether each text channel was comparable at all (both sides carried
    at least one informative token). ``candidate_accepted`` records whether
    the matched candidate was accepted as the same footage; when it is
    False the counts describe the rejected closest candidate, not a match.
    """
    query_transcript = text_stats(query_transcript_text)
    matched_transcript = text_stats(matched_transcript_text)
    query_ocr = text_stats(query_ocr_text)
    matched_ocr = text_stats(matched_ocr_text)
    transcript_comparable = bool(
        query_transcript["informative_token_count"] and matched_transcript["informative_token_count"]
    )
    ocr_comparable = bool(
        query_ocr["informative_token_count"] and matched_ocr["informative_token_count"]
    )
    return {
        "caption": text_stats(caption_text),
        "query_transcript": {**query_transcript, "language": query_transcript_language},
        "query_ocr": query_ocr,
        "matched_transcript": {**matched_transcript, "language": matched_transcript_language},
        "matched_ocr": matched_ocr,
        "shared_transcript_tokens": shared_informative_token_count(
            query_transcript_text, matched_transcript_text
        ),
        "shared_ocr_tokens": shared_informative_token_count(query_ocr_text, matched_ocr_text),
        "transcript_score": round(float(transcript_score), 4) if transcript_score is not None else None,
        "ocr_score": round(float(ocr_score), 4) if ocr_score is not None else None,
        "transcript_comparable": transcript_comparable,
        "ocr_comparable": ocr_comparable,
        "text_evidence_available": transcript_comparable or ocr_comparable,
        "candidate_accepted": bool(candidate_accepted),
    }
