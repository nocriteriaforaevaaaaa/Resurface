"""Structured claim extraction, C_q = {d_q, l_q, e_q} (Section 5.11, Eq. 5.4).

Includes multilingual (English, Devanagari Nepali, and Romanized Nepali) event
detection, Bikram Sambat (BS) and relative temporal parsing, and a comprehensive
Nepal gazetteer covering 77 districts, provinces, major municipalities, rivers,
and landmarks.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timezone
from calendar import monthrange

import dateparser
from dateparser.search import search_dates

from src.db.models import EventCategory
from src.verification.calendar_dates import NEPAL_TIME, claimed_period, relative_day

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_EVENT_KEYWORDS: dict[EventCategory, list[str]] = {
    EventCategory.flood: [
        "flood", "floods", "flooded", "flooding", "inundation", "cloudburst", "glacier collapse",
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
        "accident", "accidents", "crash", "crashes", "crashed", "bus accident", "collision", "plunged",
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
    "kathmandu": "Kathmandu", "ktm": "Kathmandu", "katmandu": "Kathmandu",
    "काठमाडौँ": "Kathmandu", "काठमाडौं": "Kathmandu", "काठमाण्डौ": "Kathmandu",
    "काठमाण्डौं": "Kathmandu", "काठमाण्डू": "Kathmandu", "काठमांडू": "Kathmandu",
    "काठमाण्डु": "Kathmandu", "काठमान्डौ": "Kathmandu",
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

# Longest alias wins. The final boundary includes vowel marks, which Python's
# word boundary omits. This avoids matching a prefix of a longer Nepali name.
_WORD = r"[\w\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963]"
_EVENT_NAMES = {word: category for category, words in _EVENT_KEYWORDS.items() for word in words}
_EVENT_PATTERN = re.compile(
    rf"(?<!{_WORD})(?P<event>"
    + "|".join(re.escape(k) for k in sorted(_EVENT_NAMES, key=len, reverse=True))
    + rf")(?:ले|मा|को|का|बाट)?(?!{_WORD})", re.I
)
_PLACE = re.compile(
    rf"(?<!{_WORD})(?P<name>"
    + "|".join(re.escape(k) for k in sorted(NEPAL_LOCATION_ALIASES, key=len, reverse=True))
    + rf")(?:बाट|देखि|भित्र|मा|को|का|की|ले|maa?|bata|ko)?(?!{_WORD})", re.I
)
_DOTTED_KTM = re.compile(r"(?<!\w)k\.\s*t\.\s*m\b", re.I)
_DISASTER_TAG = re.compile(
    r"#([a-z]+?)_?(flood(?:s|ing)?|earthquakes?|landslides?|fires?|avalanches?)(?!\w)", re.I
)
_NO_ASSERTION = "no specific affirmative date or place assertion to check"
_MONTH_NAMES = "January February March April May June July August September October November December".split()
_MONTH_CLAIM = re.compile(
    r"\b(?P<last>last\s+)?(?P<month>" + "|".join(_MONTH_NAMES) +
    r")(?:\s+(?P<year>19\d{2}|20[0-5]\d))?\b",
    re.I,
)


def _caption_period(text: str, posted: date | None):
    period = claimed_period(text, posted)
    if period:
        return period
    match = _MONTH_CLAIM.search(text)
    if not match:
        return None
    month = _MONTH_NAMES.index(match["month"].title()) + 1
    if match["year"]:
        year = int(match["year"])
    else:
        if isinstance(posted, datetime):
            posted = posted.astimezone(NEPAL_TIME).date() if posted.tzinfo else None
        if not posted:
            return None
        year = posted.year - (month >= posted.month)
    start = date(year, month, 1)
    return start, date(year, month, monthrange(year, month)[1])


def normalise_caption(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u200d", "").replace("\u200c", "")
    text = _DOTTED_KTM.sub("KTM", text)
    return _DISASTER_TAG.sub(
        lambda m: f"{m[1]} {m[2]}" if m[1].lower() in NEPAL_LOCATION_ALIASES else m[0], text
    )


_QUALIFIED = re.compile(
    r"\b(not|never|historic\w*|anniversary|remember\w*|ago|throwback|old|previous\w*|reported|"
    r"compilation|compared|maybe|alleged\w*|repost|shared|from .* to|debunk\w*|viral claim|false claim|"
    r"but actually|recycled footage|myth|if|might|could)\b|[?？“”\"]|‘[^’]+’|पुरानो|होइन|होईन|थियो|सम्झना|वर्षअघि|हैन|गलत दाबी|भ्रम|तर वास्तवमा", re.I
)
_MEDIA_ASSERTION = re.compile(
    r"(?:(?:this|the)\s+)?(?:video|footage|clip)\s+"
    r"(?:(?:was|is)\s+)?(?:filmed|recorded|shot|captured|shows?|captures?|depicts?|from)\b|"
    r"(?:(?:this|it)\s+is\s+|it['’]s\s+)?happening\s+(?:right\s+)?now\b",
    re.I,
)
_CALL_TO_ACTION = re.compile(r"\b(?:share|subscribe|watch|click|follow|donate)\s+(?:(?:this|it|us|here)\s+)?(?:right\s+)?now\b", re.I)
# These words date the circulation of the post, not the scene in the clip.
_CIRCULATION_TIME = re.compile(
    r"\b(?:(?:now|currently|today)\s+(?:circulating|trending|going viral)|"
    r"(?:circulating|trending|going viral|uploaded|posted)\s+(?:right now|today|now))\b", re.I
)
_PROMO_TAIL = re.compile(
    r"(?:^|[,;|—])\s*(?:follow|subscribe|donate|contact)\b[^.!?।\n]*", re.I
)
_AVALANCHE = re.compile(r"\bavalanches?\b|हिमपहिरो", re.I)
_RELATIVE_DAY_FOR_CLAUSE = re.compile(
    r"(?<!\w)(?P<previous>yesterday|last night|हिजो(?:को)?|hijo)|"
    r"(?<!\w)(?:today|now|currently|this morning|tonight|आज(?:को|ै)?|"
    r"अहिले(?:को|नै)?|यतिबेला|भर्खरै|भर्खर|aaj(?:a)?|aja|ahile|aile|"
    r"bharkharai|bharkhar)(?![\w\u0900-\u0903\u093a-\u094f])",
    re.I,
)


def caption_assertion(text: str, posted: date | None = None) -> tuple[str, str | None]:
    """Select the event assertion, leaving unrelated sentences out of its date/place."""
    text = normalise_caption(text).strip()
    text = _CALL_TO_ACTION.sub("", _CIRCULATION_TIME.sub("", _PROMO_TAIL.sub("", text)))
    if _QUALIFIED.search(text):
        return "", "caption is qualified, quoted or a debunk"
    selected = []
    for sentence in re.split(r"[.!।;\n]+", text):
        clause = sentence.strip(" ,:-")
        if not clause:
            continue
        media_marker = _MEDIA_ASSERTION.search(clause)
        words = re.sub(r"^(?:breaking(?: news)?|update)\s*[:–-]\s*", "", clause, flags=re.I).strip("# ")
        time_only = relative_day(words)
        # Elliptical captions such as “KTM right now” or “in Kathmandu” contain
        # only place/time and optional linking words. A mention in “I live in
        # KTM” does not, by itself, locate the footage.
        remainder = words
        if time_only:
            remainder = words[:time_only.start()] + " " + words[time_only.end():]
        place = _PLACE.search(remainder)
        if place:
            remainder = remainder[:place.start()] + " " + remainder[place.end():]
        shorthand = (place or time_only) and re.fullmatch(r"(?:[\s,#:–-]|\b(?:in|at|near|maa?)\b)*", remainder, re.I)
        standalone_date = _caption_period(words, None) if re.fullmatch(r"[\w\s,./-]{4,32}", words) and words[:1].isdigit() else None
        incident_action = re.search(r"\b(?:arrived|rescued|evacuated|affected|hit|struck|flooded)\b", clause, re.I)
        if (
            media_marker
            or _EVENT_PATTERN.search(clause)
            or _AVALANCHE.search(clause)
            or incident_action
            or shorthand
            or standalone_date
            or (
                _caption_period(clause, None)
                and re.search(r"\b(?:video|footage|clip)\b|भिडियो", clause, re.I)
            )
        ):
            if media_marker:
                prefix = clause[:media_marker.start()].strip()
                fronted = re.match(r"^(?:in|at|near|on|today|yesterday)\b", prefix, re.I)
                marker_text = clause[media_marker.start():]
                is_time_only = re.match(
                    r"(?:(?:this|it)\s+is\s+|it['’]s\s+)?happening\s+now\b",
                    marker_text,
                    re.I,
                )
                selected.append(
                    clause if fronted or is_time_only else marker_text
                )
            else:
                selected.append(clause)
    if not selected:
        # A misspelled event word should not erase a clear place-and-time
        # assertion, but bare unrelated place mentions remain unselected.
        for clause in re.split(r"[.!।;\n]+", text):
            if extract_canonical_locations(clause) and relative_day(clause):
                selected.append(clause.strip())
                break
    if not selected:
        return "", _NO_ASSERTION
    for clause in selected:
        matches = list(_RELATIVE_DAY_FOR_CLAUSE.finditer(clause))
        if len(matches) > 1 and len({bool(match["previous"]) for match in matches}) > 1:
            return " ".join(selected), "caption contains conflicting dates"
    # Repeated descriptions of the same event are common in news captions.
    # Only join them if their event types, named places and day anchors agree.
    events = [s for s in selected if _EVENT_PATTERN.search(s) or _AVALANCHE.search(s)]
    if len(events) > 1:
        categories = [{_EVENT_NAMES[m["event"].lower()] for m in _EVENT_PATTERN.finditer(s)}
                      for s in events]
        if not set.intersection(*categories):
            return "", "caption contains multiple event assertions"
        if any(re.search(r"\b(?:in|near|at)\s+[A-Z]", s) and not extract_canonical_locations(s) for s in events[1:]):
            return "", "caption may describe events in multiple places"
    if len(selected) > 1:
        locations = {frozenset(extract_canonical_locations(s)) for s in selected} - {frozenset()}
        periods = {_caption_period(s, posted) for s in selected} - {None}
        offsets = {bool(m["previous"]) for s in selected if (m := relative_day(s))}
        if len(locations) > 1 or len(periods) > 1 or len(offsets) > 1:
            return "", "caption contains conflicting places or times"
    return " ".join(selected), None


@dataclass(frozen=True)
class CaptionContext:
    assertion: str
    locations: frozenset[str]
    period: tuple[date, date] | None
    relative_phrase: str | None
    issue: str | None

    @property
    def location(self) -> str | None:
        return next(iter(self.locations)) if len(self.locations) == 1 else None

    @property
    def date_text(self) -> str | None:
        match = relative_day(self.assertion)
        if match:
            return match.group(0)
        match = _MONTH_CLAIM.search(self.assertion)
        if match:
            return match.group(0)
        match = re.search(r"\b(?:19|20)\d{2}(?:[-/]\d{1,2}[-/]\d{1,2})?\b", self.assertion)
        return match.group(0) if match else None

    @property
    def location_ambiguous(self) -> bool:
        return len(self.locations) > 1

    @property
    def date_ambiguous(self) -> bool:
        return self.issue == "caption contains conflicting dates"

    @property
    def qualified(self) -> bool:
        return bool(self.issue and "qualified" in self.issue)


def extract_caption_context(text: str, posted: date | None) -> CaptionContext:
    """Ground place and time in the same event assertion for either submission path."""
    assertion, issue = caption_assertion(text, posted)
    date_ambiguous = issue == "caption contains conflicting dates"
    explicit = None if date_ambiguous else _caption_period(assertion, None)
    relative = relative_day(assertion) if explicit is None and not date_ambiguous else None
    period = None if date_ambiguous else explicit or _caption_period(assertion, posted)
    return CaptionContext(assertion, frozenset(extract_canonical_locations(assertion)),
                          period, relative[0] if relative else None, issue)

@dataclass
class StructuredClaim:
    claimed_date: datetime | None
    claimed_location: str | None
    claimed_event_category: EventCategory | None
    date_text: str | None = None
    period: tuple[date, date] | None = None
    location_ambiguous: bool = False
    date_ambiguous: bool = False
    unresolved_context: str | None = None
    claimed_period: tuple[date, date] | None = None
    relative_phrase: str | None = None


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

    import dateparser
    from dateparser.search import search_dates

    lowered = text.lower()
    period = claimed_period(text,reference_ts)
    if period:
        if period[0] != period[1]:
            return None  # Legacy single-day field cannot represent a year interval.
        return datetime.combine(period[0],datetime.min.time(),tzinfo=timezone.utc)
    if relative_day(lowered) or "last year" in lowered or "गत वर्ष" in lowered:
        return None  # The shared parser requires a usable original post date.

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
    # Check caption first, then OCR, then speech. Multiword names such as
    # "plane crash" take precedence over the generic "crash" at the same site.
    for text in texts:
        if not text:
            continue
        match = _EVENT_PATTERN.search(text)
        if match:
            return _EVENT_NAMES[match["event"].lower()]
    return None


def extract_canonical_locations(text: str | None) -> set[str]:
    """Extract all recognized canonical Nepal locations from free text (English or Devanagari)."""
    if not text:
        return set()
    normalized = normalise_caption(text)
    locations = set()
    for match in _PLACE.finditer(normalized):
        prefix = normalized[:match.start()]
        if re.search(r"\b(?:teams?|workers?|rescuers?|people)\s+from\s*$", prefix, re.I):
            continue
        locations.add(NEPAL_LOCATION_ALIASES[match["name"].lower()])
    return locations


def _extract_location(*texts: str) -> str | None:
    # 1. Explicit English preposition pattern ("in <Place>", "at <Place>")
    for text in texts:
        if not text:
            continue
        text = normalise_caption(text)
        locs = extract_canonical_locations(text)
        match = re.search(
            r"\b(?:in|In|at|At|near|Near) ([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)", text
        )
        if match:
            candidate = match.group(1)
            if candidate.lower() not in {"the", "a", "an", "this", "that"}:
                named = extract_canonical_locations(candidate)
                if named:
                    return sorted(named)[0]
                if not locs or candidate.casefold() != "nepal":
                    return candidate

        # 2. Fallback to Nepal gazetteer lookup (handles Devanagari & uncapitalised place names)
        if locs:
            return sorted(locs)[0]
    return None


def extract_claim(
    caption_text: str,
    ocr_text: str,
    transcript_text: str,
    post_timestamp: datetime | None,
) -> StructuredClaim:
    if (caption_text or "").strip():
        context = extract_caption_context(caption_text, post_timestamp)
        day = None
        if context.period and context.period[0] == context.period[1]:
            day = datetime.combine(context.period[0], datetime.min.time(), tzinfo=timezone.utc)
        if context.issue and context.issue != _NO_ASSERTION and not context.date_ambiguous:
            return StructuredClaim(
                claimed_date=None,
                claimed_location=None,
                claimed_event_category=None,
                unresolved_context=context.issue,
                date_text=context.date_text,
                period=context.period,
                location_ambiguous=context.location_ambiguous,
                date_ambiguous=context.date_ambiguous,
                claimed_period=context.period,
                relative_phrase=context.relative_phrase,
            )
        return StructuredClaim(
            claimed_date=day,
            claimed_location=context.location,
            claimed_event_category=_extract_event_category(context.assertion),
            date_text=context.date_text,
            period=context.period,
            location_ambiguous=context.location_ambiguous,
            date_ambiguous=context.date_ambiguous,
            unresolved_context=(
                "The relative date needs the original post date."
                if context.relative_phrase and not context.period
                else None
            ),
            claimed_period=context.period,
            relative_phrase=context.relative_phrase,
        )
    # OCR and speech may provide context only when the user did not supply a
    # caption; they are observations, not silent replacements for claim text.
    claimed_date = (
        _extract_date(ocr_text, post_timestamp)
        or _extract_date(transcript_text, post_timestamp, search_embedded=False)
    )
    return StructuredClaim(
        claimed_date=claimed_date,
        claimed_location=_extract_location(ocr_text, transcript_text),
        claimed_event_category=_extract_event_category(ocr_text, transcript_text),
    )
