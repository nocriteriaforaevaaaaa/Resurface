"""Conservative contradiction tests on affirmative, single-event captions."""

import re
from datetime import date, datetime

from src.verification.calendar_dates import claimed_period

PLACES = {
    "Nepal": ("nepal", "नेपाल", "kathmandu", "काठमाडौं", "rasuwa", "रसुवा"),
    "India": ("india", "भारत", "uttarakhand", "उत्तराखण्ड", "chamoli", "चमोली"),
    "USA": ("alaska", "अलास्का", "united states"),
    "China": ("china", "चीन", "tibet", "तिब्बत"),
    "Japan": ("japan", "जापान"),
}
QUALIFIED = re.compile(
    r"\b(not|never|historic\w*|anniversary|remember\w*|ago|throwback|old|previous\w*|reported|compilation|compared|maybe|alleged|repost|shared|from .* to)\b|[?？]|पुरानो|होइन|होईन|थियो|सम्झना|वर्षअघि|हैन",
    re.I,
)
ASSERTED = re.compile(
    r"^(?:(?:this|the) (?:video|footage|clip) (?:shows|captures|was filmed)|(?:flood(?:ing)?|earthquake|landslide|avalanche|wildfire) (?:in|at) )",
    re.I,
)


def countries(text):
    return {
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


def compare(claim, posted, reference):
    places = countries(claim)
    place = next(iter(places)) if len(places) == 1 else None
    result = {
        "claimed_location": place,
        "temporal_consistency": "unknown",
        "geographical_consistency": "unknown",
    }
    # Language coverage is deliberately narrow. A caption can quote somebody or date a repost.
    if QUALIFIED.search(claim) or len(re.findall(r"[.!।](?:\s|$)", claim.strip())) > 1:
        return result
    if not (
        ASSERTED.search(claim)
        or re.fullmatch(
            r"(?:आज|हिजो|अहिले)\s+[\u0900-\u097f ]+(?:बाढी|पहिरो|भूकम्प)[।.!]?",
            claim.strip(),
        )
    ):
        return result
    anchor = (
        datetime.fromisoformat(posted)
        if posted and len(posted) > 10
        else date.fromisoformat(posted)
        if posted
        else None
    )
    period = claimed_period(claim, anchor)
    if period:
        result["claimed_period"] = [d.isoformat() for d in period]
        if (
            reference.get("published")
            and date.fromisoformat(reference["published"][:10]) < period[0]
        ):
            result["temporal_consistency"] = "contradicted"
    known = countries(reference.get("location") or "")
    locative = place and any(
        re.search(r"\b(?:in|at|near)\s+" + re.escape(t) + r"\b", claim, re.I)
        or t + "मा" in claim
        for t in PLACES[place]
    )
    if locative and len(known) == 1 and reference.get("source_dataset") == "fact_check":
        result["geographical_consistency"] = (
            "consistent" if place in known else "contradicted"
        )
    return result
