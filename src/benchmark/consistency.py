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

from datetime import date, datetime

<<<<<<< HEAD
from src.verification.caption_context import countries, extract_canonical_locations, extract_caption_context
=======
from src.verification.claim_extraction import extract_caption_context, extract_canonical_locations

PLACES = {
    "Nepal": ("nepal", "नेपाल"),
    "India": ("india", "भारत", "uttarakhand", "उत्तराखण्ड", "chamoli", "चमोली"),
    "USA": ("alaska", "अलास्का", "united states"),
    "China": ("china", "चीन", "tibet", "तिब्बत"),
    "Japan": ("japan", "जापान"),
}
>>>>>>> origin/master

# District -> province for the hierarchy checks (canonical names as used by
# src.verification.caption_context.NEPAL_LOCATION_ALIASES).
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
    "Udayapur": "Koshi", "Saptari": "Madhesh", "Siraha": "Madhesh",
    "Solukhumbu": "Koshi", "Thame": "Koshi", "Bhojpur": "Koshi",
    "Dhanusha": "Madhesh", "Janakpur": "Madhesh", "Mahottari": "Madhesh",
    "Sarlahi": "Madhesh", "Rautahat": "Madhesh", "Bara": "Madhesh",
    "Parsa": "Madhesh", "Birgunj": "Madhesh",
}
PROVINCES = {"Bagmati", "Gandaki", "Karnali", "Sudurpaschim", "Lumbini", "Koshi", "Madhesh"}


<<<<<<< HEAD
=======
def countries(text, nepal_places):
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


>>>>>>> origin/master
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


def _ref_date(reference):
    for key in ("event_start", "published"):
        value = reference.get(key)
        if value:
            try:
                return date.fromisoformat(str(value)[:10]), key
            except ValueError:
                continue
    return None, None


<<<<<<< HEAD
def compare(claim, posted, reference):
    claim = claim or ""
    reference = reference or {}
    anchor = _parse_anchor(posted)
    context = extract_caption_context(claim, anchor)
    claimed_places = extract_canonical_locations(context.location)
    places = countries(context.location or "")
    place = "Nepal" if claimed_places else next(iter(places), None)
    result = {
        "claimed_location": context.location,
        "claimed_date_text": context.date_text,
=======
def interpret_caption(claim, posted):
    """Extract context independently of whether the archive returns a match."""
    context = extract_caption_context(claim or "", _parse_anchor(posted))
    claimed_places = context.locations
    places = countries(context.assertion, claimed_places)
    place = next(iter(places)) if len(places) == 1 else None
    result = {
        "assertion": context.assertion,
        "claimed_country": place,
        "claimed_location": ", ".join(sorted(claimed_places)) or place,
>>>>>>> origin/master
        "claimed_places": sorted(claimed_places),
        "affirmative": bool(context.assertion),
        "unresolved": [context.issue] if context.issue else [],
    }
<<<<<<< HEAD
    if context.qualified:
        result["unresolved"].append("caption is qualified, quoted or a debunk")
        return result
    if context.location_ambiguous:
        result["unresolved"].append("multiple possible footage locations")
    if context.date_ambiguous:
        result["unresolved"].append("multiple possible footage dates")
    if not (context.location or context.date_text):
        if not result["unresolved"]:
            result["unresolved"].append("no specific affirmative date or place assertion to check")
        return result
    result["affirmative"] = True
    period = context.period
=======
    if context.period:
        result["claimed_period"] = [day.isoformat() for day in context.period]
    if context.relative_phrase:
        result["relative_date_phrase"] = context.relative_phrase
        if not context.period:
            result["unresolved"].append("missing post date to anchor the relative date claim")
    return result


def compare(claim, posted, reference):
    result = interpret_caption(claim, posted)
    result.update(temporal_consistency="unknown", geographical_consistency="unknown", event_consistency="unknown")
    if not result["affirmative"]:
        return result
    claim = result["assertion"]
    place = result["claimed_country"]
    claimed_places = set(result["claimed_places"])
    reference = reference or {}
>>>>>>> origin/master
    ref_d, ref_d_key = _ref_date(reference)
    date_ok = _provenance_ok(
        reference.get("published_provenance") or reference.get("date_source"),
        reference.get("source_dataset"),
    )
    if result.get("claimed_period"):
        start, end = map(date.fromisoformat, result["claimed_period"])
        if ref_d and date_ok:
            if ref_d < start:
                result["temporal_consistency"] = "contradicted"
            elif start <= ref_d <= end:
                result["temporal_consistency"] = "consistent"
        elif ref_d and not date_ok:
            result["unresolved"].append(
                "reference date has no documented provenance, so timing cannot be checked"
            )
        elif not ref_d:
            result["unresolved"].append("no documented reference publication or event date")
<<<<<<< HEAD
    elif context.date_text and anchor is None:
        result["unresolved"].append(
            "missing post date to anchor the relative date claim"
        )

    known = countries(reference.get("location") or "")
    ref_places = extract_canonical_locations(reference.get("location"))
    if ref_places and not known:
        known = {"Nepal"}
=======
    ref_text = reference.get("location") or ""
    ref_places = extract_canonical_locations(ref_text)
    known = countries(ref_text, ref_places)
>>>>>>> origin/master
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
            result["geographical_consistency"] = "contradicted"
        elif place == "Nepal" and claimed_places and ref_places:
            result["geographical_consistency"] = _nepal_geo(
                claimed_places, ref_places, result
            )
        elif place == "Nepal" and not claimed_places:
            # "in Nepal" (broader) vs any specific Nepali reference place.
            result["geographical_consistency"] = "consistent" if "Nepal" in known else "unknown"
<<<<<<< HEAD
        elif place is not None and place in known and not claimed_places:
=======
        elif place == "Nepal" and claimed_places and not ref_places:
            result["unresolved"].append("reference gives only the country for a more specific place claim")
        elif place is not None and place in known:
>>>>>>> origin/master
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
    time_unresolved = (checks.get("relative_date_phrase") or checks.get("claimed_period")) and "temporal" not in consistent
    place_unresolved = checks.get("claimed_location") and "geographical" not in consistent
    if consistent and checks.get("affirmative") and not (time_unresolved or place_unresolved):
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
