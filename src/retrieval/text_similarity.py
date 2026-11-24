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

import re

_WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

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


def token_set(text: str | None) -> set[str]:
    raw_tokens = [tok for tok in normalize_text(text).split() if tok not in _STOPWORDS]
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
    highly.
    """
    query_tokens = token_set(query_text)
    candidate_tokens = token_set(candidate_text)
    if not query_tokens or not candidate_tokens:
        return 0.0

    # Strip canonical expansion tokens when calculating denominator so single-script
    # identical strings still score 1.0 and non-overlapping strings score 0.0.
    q_raw = {tok for tok in normalize_text(query_text).split() if tok not in _STOPWORDS}
    c_raw = {tok for tok in normalize_text(candidate_text).split() if tok not in _STOPWORDS}
    q_canon = {_canonicalize_token(t) for t in q_raw}
    c_canon = {_canonicalize_token(t) for t in c_raw}

    shared = q_canon & c_canon
    if shared:
        containment = len(shared) / len(q_canon)
        jaccard = len(shared) / len(q_canon | c_canon)
        return float(min(1.0, max(containment, jaccard)))

    # Fuzzy character 4-gram fallback for noisy OCR / ASR tokens (only triggers above 0.35 overlap)
    q_ngrams = _char_ngrams(q_canon, n=4)
    c_ngrams = _char_ngrams(c_canon, n=4)
    if q_ngrams and c_ngrams:
        ngram_shared = len(q_ngrams & c_ngrams)
        ngram_containment = ngram_shared / len(q_ngrams)
        if ngram_containment >= 0.45:
            return float(min(0.85, ngram_containment * 0.8))

    return 0.0
