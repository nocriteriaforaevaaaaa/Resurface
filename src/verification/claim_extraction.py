"""Structured claim extraction, C_q = {d_q, l_q, e_q} (Section 5.11, Eq. 5.4).

Includes multilingual (English, Devanagari Nepali, and Romanized Nepali) event
detection, Bikram Sambat (BS) and relative temporal parsing, and a comprehensive
Nepal gazetteer covering 77 districts, provinces, major municipalities, rivers,
and landmarks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

import dateparser
from dateparser.search import search_dates

from src.db.models import EventCategory
from src.verification.calendar_dates import claimed_period

_RELATIVE_TERMS = {
    "today", "yesterday", "now", "currently", "just now", "this morning", "tonight",
    "गत वर्ष", "last year",
    "आज", "भर्खरै", "अहिले", "हिजो", "aaja", "ahile", "bharkharai", "hijo",
}

_RELATIVE_TERM_MAP = {
    "आज": "today", "aaja": "today",
    "भर्खरै": "now", "bharkharai": "now",
    "अहिले": "now", "ahile": "now",
    "हिजो": "yesterday", "hijo": "yesterday",
    "गत वर्ष": "last year",
}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_EVENT_KEYWORDS: dict[EventCategory, list[str]] = {
    EventCategory.flood: [
        "flood", "floods", "flooding", "inundation", "cloudburst", "glacier collapse",
        "lake outburst", "बाढी", "बाढि", "भेलबाढी", "भेलबाढि", "डुबान", "badhi", "baadhi",
    ],
    EventCategory.landslide: [
        "landslide", "landslides", "mudslide", "rockfall", "पहिरो", "पहिरोले", "pahiro",
    ],
    EventCategory.earthquake: [
        "earthquake", "earthquakes", "tremor", "seismic", "aftershock",
        "भूकम्प", "भुकम्प", "भूकम्पले", "bhukampa", "bhukamp",
    ],
    EventCategory.fire: [
        "fire", "wildfire", "wildfires", "forest fire", "ablaze", "burning",
        "आगलागी", "डढेलो", "आगो", "aaglagi", "dadhelo",
    ],
    EventCategory.protest: [
        "protest", "protests", "rally", "demonstration", "clash", "riot", "revolution",
        "आन्दोलन", "प्रदर्शन", "जुलुस", "aandolan", "pradarshan",
    ],
    EventCategory.road_accident: [
        "accident", "crash", "bus accident", "collision", "plunged",
        "दुर्घटना", "durghatana",
    ],
    EventCategory.aviation_incident: [
        "plane accident", "plane crash", "aircraft crash", "helicopter crash", "विमान दुर्घटना",
    ],
    EventCategory.political_incident: [
        "political", "election", "parliament", "राजनीतिक", "निर्वाचन", "चुनाव",
    ],
}

# Canonical Nepal location gazetteer: maps lowercase English, Romanized, or Devanagari
# place tokens/phrases to their canonical English name for matching and conflict detection.
NEPAL_LOCATION_ALIASES: dict[str, str] = {
    # Major valleys, capitals, landmarks, rivers, and municipalities in the repository
    "kathmandu": "Kathmandu", "काठमाडौँ": "Kathmandu", "काठमाडौं": "Kathmandu", "काठमाण्डौ": "Kathmandu",
    "singha durbar": "Kathmandu", "singha darbar": "Kathmandu", "singhadurbar": "Kathmandu", "सिंहदरबार": "Kathmandu",
    "new baneshwor": "Kathmandu", "baneshwor": "Kathmandu", "बानेश्वर": "Kathmandu",
    "lalitpur": "Lalitpur", "ललितपुर": "Lalitpur", "patan": "Lalitpur",
    "bhaktapur": "Bhaktapur", "भक्तपुर": "Bhaktapur",
    "melamchi": "Melamchi", "मेलम्ची": "Melamchi", "मेलम्चीमा": "Melamchi",
    "sindhupalchok": "Sindhupalchok", "sindhupalchowk": "Sindhupalchok", "सिन्धुपाल्चोक": "Sindhupalchok", "सिन्धुपाल्चोकमा": "Sindhupalchok",
    "chumnubri": "Chumnubri", "dharche": "Dharche", "budhi gandaki": "Gorkha", "budhigandaki": "Gorkha",
    "gorkha": "Gorkha", "गोर्खा": "Gorkha", "गोरखा": "Gorkha",
    "doti": "Doti", "डोटी": "Doti", "डोटीमा": "Doti", "डोटीका": "Doti", "dipayal": "Doti", "दिपायल": "Doti",
    "jajarkot": "Jajarkot", "जाजरकोट": "Jajarkot", "barekot": "Jajarkot", "ramidanda": "Jajarkot",
    "rukum": "Rukum", "रुकुम": "Rukum",
    "solukhumbu": "Solukhumbu", "solukhambu": "Solukhumbu", "सोलुखुम्बु": "Solukhumbu",
    "thame": "Thame", "थामे": "Thame", "khumbu": "Solukhumbu",
    "rasuwa": "Rasuwa", "रसुवा": "Rasuwa", "रसुवामा": "Rasuwa", "timure": "Rasuwa", "syabrubesi": "Rasuwa",
    "nuwakot": "Nuwakot", "नुवाकोट": "Nuwakot", "devighat": "Nuwakot",
    "dhading": "Dhading", "धादिङ": "Dhading", "jhyaple": "Dhading", "झ्याप्ले": "Dhading",
    "chitwan": "Chitwan", "चितवन": "Chitwan", "simaltal": "Chitwan", "सिमलताल": "Chitwan",
    "mugling": "Chitwan", "मुग्लिन": "Chitwan", "narayanghat": "Chitwan", "narayanghad": "Chitwan",
    "trishuli": "Trishuli", "trisuli": "Trishuli", "त्रिशूली": "Trishuli", "त्रिशुली": "Trishuli",
    "kalikot": "Kalikot", "कालीकोट": "Kalikot", "कालिकोट": "Kalikot",
    "mustang": "Mustang", "मुस्ताङ": "Mustang", "kali gandaki": "Mustang", "lete": "Mustang",
    "manang": "Manang", "मनाङ": "Manang", "marsyangdi": "Manang", "chame": "Manang",
    "baglung": "Baglung", "बाग्लुङ": "Baglung", "balewa": "Baglung",
    "myagdi": "Myagdi", "म्याग्दी": "Myagdi", "parbat": "Parbat", "पर्वत": "Parbat",
    "banke": "Banke", "बाँके": "Banke", "bardiya": "Bardiya", "बर्दिया": "Bardiya",
    "surkhet": "Surkhet", "सुर्खेत": "Surkhet", "makwanpur": "Makwanpur", "मकवानपुर": "Makwanpur",
    "tanahu": "Tanahu", "tanahun": "Tanahu", "तनहुँ": "Tanahu",
    "pokhara": "Pokhara", "पोखरा": "Pokhara", "kaski": "Kaski", "कास्की": "Kaski",
    "biratnagar": "Biratnagar", "विराटनगर": "Biratnagar", "विराटनगरका": "Biratnagar", "morang": "Biratnagar", "मोरङ": "Biratnagar",
    "sankhuwasabha": "Sankhuwasabha", "संखुवासभा": "Sankhuwasabha",
    "koshi": "Koshi", "कोशी": "Koshi", "karnali": "Karnali", "कर्णाली": "Karnali",
    "seti": "Seti", "सेती": "Seti", "bagmati": "Bagmati", "बागमती": "Bagmati",
    "gandaki": "Gandaki", "गण्डकी": "Gandaki", "sudurpaschim": "Sudurpaschim", "सुदूरपश्चिम": "Sudurpaschim",
    "lumbini": "Lumbini", "लुम्बिनी": "Lumbini", "madhesh": "Madhesh", "मधेश": "Madhesh",
    "janakpur": "Janakpur", "जनकपुर": "Janakpur", "dhanusha": "Dhanusha",
    "butwal": "Butwal", "बुटवल": "Butwal", "rupandehi": "Rupandehi",
    "jhapa": "Jhapa", "झापा": "Jhapa", "sunsari": "Sunsari", "सुनसरी": "Sunsari",
    "ilam": "Ilam", "इलाम": "Ilam", "taplejung": "Taplejung", "ताप्लेजुङ": "Taplejung",
    "panchthar": "Panchthar", "bhojpur": "Bhojpur", "dhankuta": "Dhankuta", "terhathum": "Terhathum",
    "okhaldhunga": "Okhaldhunga", "khotang": "Khotang", "udayapur": "Udayapur",
    "saptari": "Saptari", "siraha": "Siraha", "mahottari": "Mahottari", "sarlahi": "Sarlahi",
    "rautahat": "Rautahat", "bara": "Bara", "parsa": "Parsa", "birgunj": "Parsa",
    "sindhuli": "Sindhuli", "ramechhap": "Ramechhap", "dolakha": "Dolakha", "kavrepalanchok": "Kavre", "kavre": "Kavre",
    "lamjung": "Lamjung", "syangja": "Syangja", "nawalpur": "Nawalpur", "kapilvastu": "Kapilvastu",
    "palpa": "Palpa", "gulmi": "Gulmi", "arghakhanchi": "Arghakhanchi", "pyuthan": "Pyuthan",
    "rolpa": "Rolpa", "dang": "Dang", "dailekh": "Dailekh", "dolpa": "Dolpa",
    "humla": "Humla", "jumla": "Jumla", "mugu": "Mugu", "salyan": "Salyan",
    "bajura": "Bajura", "bajhang": "Bajhang", "achham": "Achham", "kailali": "Kailali",
    "dhangadhi": "Kailali", "kanchanpur": "Kanchanpur", "dadeldhura": "Dadeldhura",
    "baitadi": "Baitadi", "darchula": "Darchula",
}


@dataclass
class StructuredClaim:
    claimed_date: datetime | None
    claimed_location: str | None
    claimed_event_category: EventCategory | None


def _as_utc(value: datetime | None) -> datetime | None:
    """Normalise dateparser/database datetimes to timezone-aware UTC.

    ``dateparser`` returns naive datetimes by default while Postgres
    ``TIMESTAMPTZ`` columns come back aware.  Mixing the two raises
    ``TypeError: can't subtract offset-naive and offset-aware datetimes`` in
    the decision logic, so normalise once here.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _date_settings(reference_ts: datetime) -> dict:
    return {
        "RELATIVE_BASE": _as_utc(reference_ts),
        "PREFER_DATES_FROM": "past",
        "RETURN_AS_TIMEZONE_AWARE": True,
        "TIMEZONE": "UTC",
    }


def _extract_date(
    text: str,
    reference_ts: datetime | None,
    *,
    search_embedded: bool = True,
) -> datetime | None:
    if not text or not text.strip():
        return None

    lowered = text.lower()
    period = claimed_period(text,reference_ts)
    if period:
        if period[0] != period[1]:
            return None  # Legacy single-day field cannot represent a year interval.
        return datetime.combine(period[0],datetime.min.time(),tzinfo=timezone.utc)
    for term in _RELATIVE_TERMS:
        # Word-boundary match so "know" does not accidentally match "now".
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered):
            if reference_ts is None:
                return None
            eng_term = _RELATIVE_TERM_MAP.get(term, term)
            parsed = dateparser.parse(eng_term, settings=_date_settings(reference_ts))
            if parsed:
                return _as_utc(parsed)

    normalized = text.translate(_DEVANAGARI_DIGITS)
    if re.search(r"(?<![0-9])20[7-9][0-9](?![0-9])", normalized):
        return None  # A BS year alone does not specify a Gregorian day.
    if reference_ts is None:
        full_date = re.search(r"(?<![0-9])((?:19|20)[0-9]{2}-[01][0-9]-[0-3][0-9])(?![0-9])", normalized)
        if full_date:
            try:
                return datetime.fromisoformat(full_date[1]).replace(tzinfo=timezone.utc)
            except ValueError:
                return None
        # Avoid dateparser anchoring a relative/partial date to today's clock.
        return None

    if search_embedded:
        # Captions/OCR often contain dates embedded in a sentence, e.g.
        # "Flood in Kathmandu on 1 January 2020".  search_dates handles that.
        try:
            found = search_dates(text, settings=_date_settings(reference_ts))
        except Exception:
            found = None
        if found:
            for _, parsed in found:
                if parsed:
                    return _as_utc(parsed)

    # Transcripts are noisier; only accept a date if the whole text parses.
    parsed = dateparser.parse(text, settings=_date_settings(reference_ts))
    return _as_utc(parsed)


def _extract_event_category(*texts: str) -> EventCategory | None:
    # Check caption first, then OCR, then transcript.  Within a single text the
    # keyword-table order is used as a deterministic tie-breaker.
    for text in texts:
        if not text:
            continue
        lowered = text.lower()
        for category, keywords in _EVENT_KEYWORDS.items():
            if any(kw.lower() in lowered for kw in keywords):
                return category
    return None


def extract_canonical_locations(text: str | None) -> set[str]:
    """Extract all recognized canonical Nepal locations from free text (English or Devanagari)."""
    if not text:
        return set()
    lowered = text.lower()
    found: set[str] = set()
    for alias, canonical in NEPAL_LOCATION_ALIASES.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered):
            found.add(canonical)
    return found


def _extract_location(*texts: str) -> str | None:
    # 1. Explicit English preposition pattern ("in <Place>", "at <Place>")
    for text in texts:
        if not text:
            continue
        match = re.search(
            r"\b(?:in|In|at|At|near|Near) ([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)", text
        )
        if match:
            candidate = match.group(1)
            if candidate.lower() not in {"the", "a", "an", "this", "that"}:
                return candidate

        # 2. Fallback to Nepal gazetteer lookup (handles Devanagari & uncapitalised place names)
        locs = extract_canonical_locations(text)
        if locs:
            return sorted(locs)[0]
    return None


def extract_claim(
    caption_text: str,
    ocr_text: str,
    transcript_text: str,
    post_timestamp: datetime | None,
) -> StructuredClaim:
    claimed_date = (
        _extract_date(caption_text, post_timestamp)
        or _extract_date(ocr_text, post_timestamp)
        or _extract_date(transcript_text, post_timestamp, search_embedded=False)
    )
    return StructuredClaim(
        claimed_date=claimed_date,
        claimed_location=_extract_location(caption_text, ocr_text, transcript_text),
        claimed_event_category=_extract_event_category(
            caption_text, ocr_text, transcript_text
        ),
    )
