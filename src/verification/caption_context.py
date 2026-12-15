"""Compatibility exports for the shared caption-claim parser."""

import re

from src.verification.claim_extraction import (
    CaptionContext,
    NEPAL_LOCATION_ALIASES,
    extract_canonical_locations,
    extract_caption_context,
)

PLACES = {
    "Nepal": ("nepal", "नेपाल"),
    "India": ("india", "भारत", "uttarakhand", "उत्तराखण्ड", "chamoli", "चमोली"),
    "USA": ("alaska", "अलास्का", "united states", "usa"),
    "China": ("china", "चीन", "tibet", "तिब्बत"),
    "Japan": ("japan", "जापान"),
}


def countries(text: str, nepal_places: set[str] | frozenset[str] | None = None) -> set[str]:
    found = {
        name
        for name, terms in PLACES.items()
        if any(
            re.search(
                r"(?<!\w)"
                + re.escape(term)
                + (r"(?:मा|को)?" if not term.isascii() else "")
                + r"(?!\w)",
                text,
                re.I,
            )
            for term in terms
        )
    }
    if nepal_places:
        found.add("Nepal")
    return found


__all__ = [
    "CaptionContext",
    "NEPAL_LOCATION_ALIASES",
    "countries",
    "extract_canonical_locations",
    "extract_caption_context",
]
