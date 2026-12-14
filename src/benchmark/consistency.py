"""Claim-vs-reference consistency with field-level evidence provenance.

Temporal, location and event assertions are evaluated separately. A
contradiction requires a demonstrably incompatible assertion tied to the
matched segment plus documented provenance for the reference field being
used; corroboration requires specific affirmative support. Everything else
stays ``unknown`` with an explicit unresolved question — inference from a
title, a district in a headline, or an unprovenanced date never promotes a
result. Source *dataset names* no longer gate geography: callers pass
``location_source`` / ``published_provenance`` per field (legacy
``source_dataset`` is still honoured when no field-level value is given).
"""

import re
from datetime import date, datetime, timezone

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
# A debunk / quotation is not an assertion by the uploader.
DEBUNK = re.compile(
    r"\b(debunk\w*|viral claim|false claim|old footage|recycled footage|myth|but actually)\b"
    r"|तर वास्तवमा|गलत दाबी|पुरानो भिडियो|भ्रम",
    re.I,
)
ASSERTED = re.compile(
    r"^(?:(?:this|the) (?:video|footage|clip) (?:shows|captures|was filmed|is from|depicts)|(?:flood(?:ing)?|earthquake|landslide|avalanche|wildfire) (?:in|at) )",
    re.I,
)
NEPALI_EVENT = re.compile(r"(बाढी|पहिरो|भूकम्प|आगलागी)")
RELATIVE = re.compile(r"(?<!\w)(आज|अहिले|हिजो|today|now|yesterday)(?!\w)", re.I)

# District -> province for the hierarchy checks (canonical names as used by
# src.verification.claim_extraction.NEPAL_LOCATION_ALIASES).
DISTRICT_PROVINCE = {
    "Kathmandu": "Bagmati", "Lalitpur": "Bagmati", "Bhaktapur": "Bagmati",
    "Rasuwa": "Bagmati", "Nuwakot": "Bagmati", "Dhading": "Bagmati",
    "Kavre": "Bagmati", "Sindhupalchok": "Bagmati", "Makwanpur": "Bagmati",
    "Chitwan": "Bagmati", "Trishuli": "Bagmati", "Melamchi": "Bagmati",
    "Sindhuli": "Bagmati", "Ramechhap": "Bagmati", "Dolakha": "Bagmati",
    "Gorkha": "Gandaki", "Tanahu": "Gandaki", "Lamjung": "Gandaki",
    "Syangja": "Gandaki", "Kaski": "Gandaki", "Pokhara": "Gandaki",
    "Manang": "Gandaki", "Myagdi": "Gandaki", "Baglung": "Gandaki",
    "Parbat": "Gandaki", "Nawalpur": "Gandaki",
    "Jajarkot": "Karnali", "Dailekh": "Karnali", "Kalikot": "Karnali",
    "Humla": "Karnali", "Jumla": "Karnali", "Mugu": "Karnali",
    "Dolpa": "Karnali", "Salyan": "Karnali", "Surkhet": "Karnali",
    "Doti": "Sudurpaschim", "Kailali": "Sudurpaschim", "Kanchanpur": "Sudurpaschim",
    "Achham": "Sudurpaschim", "Bajura": "Sudurpaschim", "Bajhang": "Sudurpaschim",
    "Dadeldhura": "Sudurpaschim", "Baitadi": "Sudurpaschim", "Darchula": "Sudurpaschim",
    "Banke": "Lumbini", "Bardiya": "Lumbini", "Dang": "Lumbini",
    "Kapilvastu": "Lumbini", "Rupandehi": "Lumbini", "Butwal": "Lumbini",
    "Palpa": "Lumbini", "Gulmi": "Lumbini", "Arghakhanchi": "Lumbini",
    "Pyuthan": "Lumbini", "Rolpa": "Lumbini",
    "Jhapa": "Koshi", "Morang": "Koshi", "Biratnagar": "Koshi",
    "Sunsari": "Koshi", "Ilam": "Koshi", "Taplejung": "Koshi",
    "Panchthar": "Koshi", "Dhankuta": "Koshi", "Terhathum": "Koshi",
    "Sankhuwasabha": "Koshi", "Okhaldhunga": "Koshi", "Khotang": "Koshi",
    "Udayapur": "Koshi", "Saptari": "Koshi", "Siraha": "Koshi",
    "Solukhumbu": "Koshi", "Thame": "Koshi", "Bhojpur": "Koshi",
    "Dhanusha": "Madhesh", "Janakpur": "Madhesh", "Mahottari": "Madhesh",
    "Sarlahi": "Madhesh", "Rautahat": "Madhesh", "Bara": "Madhesh",
    "Parsa": "Madhesh", "Birgunj": "Madhesh",
}
PROVINCES = {"Bagmati", "Gandaki", "Karnali", "Sudurpaschim", "Lumbini", "Koshi", "Madhesh"}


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


def _nepal_places(text):
    if not text:
        return set()
    try:
        from src.verification.claim_extraction import extract_canonical_locations

        return extract_canonical_locations(text)
    except Exception:  # pragma: no cover - gazetteer import must never break a verdict
        return set()


def _provenance_ok(value, legacy):
    """Field-level provenance: explicit source wins; inference never counts."""
    if value:
        low = str(value).lower()
        return "infer" not in low and "unknown" not in low and "ingestion" not in low
    return bool(legacy)


def _parse_anchor(posted):
    if not posted:
        return None
    if isinstance(posted, datetime):
        return posted
    if isinstance(posted, date):
        return posted
    text = str(posted).strip()
    try:
        if len(text) > 10:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        return date.fromisoformat(text)
    except ValueError:
        return None


def _year_period(text):
    """A bare AD year (not part of a full date, not a BS साल year)."""
    m = re.search(r"(?<!\d)((?:19\d{2}|20[0-5]\d))(?!\d)", text)
    if not m:
        return None
    tail = text[m.end():m.end() + 12]
    if "साल" in tail or re.match(r"\s*(?:BS|वि\.?सं)\b", tail, re.I):
        return None
    y = int(m[1])
    return date(y, 1, 1), date(y, 12, 31)


def _ref_date(reference):
    for key in ("event_start", "published"):
        value = reference.get(key)
        if value:
            try:
                return date.fromisoformat(str(value)[:10]), key
            except ValueError:
                continue
    return None, None


def compare(claim, posted, reference):
    claim = claim or ""
    reference = reference or {}
    places = countries(claim)
    place = next(iter(places)) if len(places) == 1 else None
    claimed_places = _nepal_places(claim)
    result = {
        "claimed_location": place,
        "claimed_places": sorted(claimed_places),
        "temporal_consistency": "unknown",
        "geographical_consistency": "unknown",
        "event_consistency": "unknown",
        "affirmative": False,
        "unresolved": [],
    }
    sentences = len(re.findall(r"[.!।](?:\s|$)", claim.strip()))
    qualified = bool(QUALIFIED.search(claim) or DEBUNK.search(claim))
    nepali_asserted = bool(
        re.search(r"(?:आज|हिजो|अहिले)\s+[\u0900-\u097f ]+(?:बाढी|पहिरो|भूकम्प)[।.!]?", claim.strip())
        or (NEPALI_EVENT.search(claim) and ("मा" in claim or claimed_places))
    )
    asserted = bool(ASSERTED.search(claim) or nepali_asserted)
    if qualified or sentences > 1 or not asserted:
        if qualified:
            result["unresolved"].append(
                "caption is qualified, quoted or a debunk, so it is not treated as the uploader's assertion"
            )
        elif not asserted:
            result["unresolved"].append("no specific affirmative date or place assertion to check")
        return result
    result["affirmative"] = True

    anchor = _parse_anchor(posted)
    period = claimed_period(claim, anchor) or _year_period(claim)
    ref_d, ref_d_key = _ref_date(reference)
    date_ok = _provenance_ok(
        reference.get("published_provenance") or reference.get("date_source"),
        reference.get("source_dataset"),
    )
    if period:
        result["claimed_period"] = [d.isoformat() for d in period]
        if ref_d and date_ok:
            if ref_d < period[0]:
                result["temporal_consistency"] = "contradicted"
            elif period[0] <= ref_d <= period[1]:
                result["temporal_consistency"] = "consistent"
        elif ref_d and not date_ok:
            result["unresolved"].append(
                "reference date has no documented provenance, so timing cannot be checked"
            )
        elif not ref_d:
            result["unresolved"].append("no documented reference publication or event date")
    elif RELATIVE.search(claim) and anchor is None:
        result["unresolved"].append(
            "missing post date to anchor the relative date claim"
        )

    known = countries(reference.get("location") or "")
    ref_places = _nepal_places(reference.get("location") or "")
    result["reference_places"] = sorted(ref_places)
    loc_ok = _provenance_ok(
        reference.get("location_source") or reference.get("location_provenance"),
        reference.get("source_dataset"),
    )
    locative = bool(place) or bool(claimed_places)
    if locative and len(known) == 1:
        if not loc_ok:
            result["unresolved"].append(
                "reference location has no documented provenance, so place cannot be checked"
            )
        elif place and known != {place}:
            # Different country: contradicted only when the claim actually
            # locates the footage there (preposition / मा / district name).
            locative_claim = place in known or any(
                re.search(r"\b(?:in|at|near)\s+" + re.escape(t) + r"\b", claim, re.I)
                or t + "मा" in claim
                for t in PLACES.get(place, ())
            ) or bool(claimed_places)
            if locative_claim:
                result["geographical_consistency"] = "contradicted"
        elif place == "Nepal" and claimed_places and ref_places:
            result["geographical_consistency"] = _nepal_geo(
                claimed_places, ref_places, result
            )
        elif place == "Nepal" and not claimed_places:
            # "in Nepal" (broader) vs any specific Nepali reference place.
            result["geographical_consistency"] = "consistent" if "Nepal" in known else "unknown"
        elif place is not None and place in known:
            result["geographical_consistency"] = "consistent"
    elif locative and not known:
        result["unresolved"].append("reference location is not documented")

    # Event assertion is reported separately and never contradicted on type
    # alone: flooding and a landslide can describe parts of one incident.
    if reference.get("event_type") or reference.get("disaster_type"):
        ref_event = str(reference.get("event_type") or reference.get("disaster_type")).lower()
        low = claim.lower()
        claimed_event = next(
            (e for e in ("flood", "landslide", "earthquake", "avalanche", "wildfire", "fire")
             if e in low or _nepal_event_word(e, claim)),
            None,
        )
        if claimed_event:
            result["claimed_event"] = claimed_event
            if claimed_event in ref_event or ref_event in claimed_event:
                result["event_consistency"] = "consistent"
            else:
                result["unresolved"].append(
                    "event-type wording differs, which alone does not contradict a shared incident"
                )
    return result


def _nepal_event_word(event, claim):
    words = {
        "flood": ("बाढी", "बाढि"), "landslide": ("पहिरो",),
        "earthquake": ("भूकम्प", "भुकम्प"), "fire": ("आगलागी", "डढेलो"),
    }
    return any(w in claim for w in words.get(event, ()))


def _nepal_geo(claimed, ref, result):
    """District/province hierarchy: broader-accurate is consistent, wrong
    district (both specific, incompatible) is contradicted, and a broader
    reference cannot corroborate a narrower claim."""
    claimed_d = {p for p in claimed if p not in PROVINCES}
    claimed_p = {p for p in claimed if p in PROVINCES}
    ref_d = {p for p in ref if p not in PROVINCES}
    ref_p = {p for p in ref if p in PROVINCES}
    if claimed_d & ref_d:
        return "consistent"
    if claimed_d and ref_d:
        result["unresolved"].append("claimed and reference districts differ")
        return "contradicted"
    if claimed_p and ref_d:
        if any(DISTRICT_PROVINCE.get(d) in claimed_p for d in ref_d):
            return "consistent"
        return "contradicted"
    if claimed_d and ref_p:
        result["unresolved"].append(
            "reference identifies only a broader region, so the specific claimed district is not corroborated"
        )
        return "unknown"
    if claimed_p and ref_p:
        return "consistent" if claimed_p & ref_p else "contradicted"
    return "unknown"


def claim_outcome(checks):
    """Map per-assertion consistency to the three claim outcomes."""
    contradicted = [
        name for name in ("temporal", "geographical")
        if checks.get(name + "_consistency") == "contradicted"
    ]
    if contradicted:
        return {
            "verdict": "misleading",
            "claim_assessment": "contradicted",
            "conflicts": contradicted,
        }
    consistent = [
        name for name in ("temporal", "geographical")
        if checks.get(name + "_consistency") == "consistent"
    ]
    if consistent and checks.get("affirmative"):
        return {
            "verdict": "supported",
            "claim_assessment": "supported",
            "conflicts": [],
            "corroborated": consistent,
        }
    return {
        "verdict": "insufficient_evidence",
        "claim_assessment": "unknown",
        "conflicts": [],
        "unresolved": checks.get("unresolved") or [],
    }
