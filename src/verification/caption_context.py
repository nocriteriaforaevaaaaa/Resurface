"""Select the place and time attributed to the footage in a caption."""

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from src.verification.calendar_dates import ALIASES, DIGITS, MONTHS, claimed_period

# Canonical Nepal location gazetteer: maps lowercase English, Romanized, or Devanagari
# place tokens/phrases to their canonical English name for matching and conflict detection.
NEPAL_LOCATION_ALIASES: dict[str, str] = {
    # Major valleys, capitals, landmarks, rivers, and municipalities in the repository
    "kathmandu": "Kathmandu", "ktm": "Kathmandu", "काठमाडौँ": "Kathmandu", "काठमाडौं": "Kathmandu", "काठमाण्डौ": "Kathmandu",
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


PLACES = {
    "Nepal": ("nepal", "नेपाल", "kathmandu", "ktm", "काठमाडौं", "rasuwa", "रसुवा"),
    "India": ("india", "भारत", "uttarakhand", "उत्तराखण्ड", "chamoli", "चमोली"),
    "USA": ("alaska", "अलास्का", "united states", "usa"),
    "China": ("china", "चीन", "tibet", "तिब्बत"),
    "Japan": ("japan", "जापान"),
}
QUALIFIED = re.compile(
    r"\b(not|never|historic\w*|anniversary|remember\w*|ago|throwback|old|previous\w*|reported|compilation|compared|maybe|alleged|repost)\b|[?？]|पुरानो|होइन|होईन|थियो|सम्झना|वर्षअघि|हैन",
    re.I,
)
# A debunk / quotation is not an assertion by the uploader.
DEBUNK = re.compile(
    r"\b(debunk\w*|viral claim|false claim|old footage|recycled footage|myth|but actually)\b"
    r"|तर वास्तवमा|गलत दाबी|पुरानो भिडियो|भ्रम",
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


# An explicit description of the clip takes precedence over surrounding news.
_FOOTAGE = re.compile(
    r"\b(?:(?:footage|clip|video)\s+(?:(?:was|is)\s+)?"
    r"(?:filmed|recorded|shot|captured|shows?|depicts?|from)\b"
    r"|(?:filmed|recorded|shot)\s+(?=in\b|at\b|on\b|near\b))", re.I
)
_BOUNDARY = re.compile(r"[.!?।;]|,?\s+\b(?:whereas|while|although|but|unlike)\b", re.I)
_MONTH_NAMES = "January February March April May June July August September October November December".split()
_MONTH = "(?:" + "|".join(_MONTH_NAMES) + ")"
_BS_MONTH = "(?:" + "|".join([*MONTHS, *ALIASES]) + ")"
_DATE = re.compile(
    rf"(?<!\w)(?:20[6-9]\d\s*(?:साल\s*)?{_BS_MONTH}\s*\d{{1,2}}"
    r"|20[6-9]\d[-/]\d{1,2}[-/]\d{1,2}\s*(?:bs|वि\.?सं)"
    r"|\d{4}-\d{2}-\d{2}"
    rf"|\d{{1,2}}\s+{_MONTH}\s+\d{{4}}|{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}"
    rf"|(?:last\s+{_MONTH}|{_MONTH}\s+\d{{4}})"
    r"|last year|गत वर्ष|today|yesterday|this morning|tonight|just now|now|currently"
    r"|आज|अहिले|हिजो|भर्खरै|aaja|hijo|ahile|bharkharai|19\d{2}|20[0-5]\d)(?!\w)", re.I
)
_RELATIVE_DAY = {"currently", "just now", "this morning", "tonight", "भर्खरै", "ahile", "bharkharai"}
_PLACE_NAME = re.compile(r"\b(?i:in|at|near|from|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)")
_LOCATION_WORDS = {**{term: name for name, terms in PLACES.items() for term in terms},
                   **NEPAL_LOCATION_ALIASES}
_LOCATION = re.compile(
    r"(?<!\w)(?P<name>" + "|".join(map(re.escape, sorted(_LOCATION_WORDS, key=len, reverse=True)))
    + r")(?:(?<=[\u0900-\u097f])(?:मा|को))?(?!\w)", re.I
)


@dataclass
class CaptionContext:
    location: str | None = None
    date_text: str | None = None
    period: tuple[date, date] | None = None
    location_ambiguous: bool = False
    date_ambiguous: bool = False
    qualified: bool = False


def _date_period(expression, posted):
    phrase = expression.lower().translate(DIGITS)
    period = claimed_period("today" if phrase in _RELATIVE_DAY else phrase, posted)
    if period:
        return period
    if re.fullmatch(r"\d{4}", phrase):
        return date(int(phrase), 1, 1), date(int(phrase), 12, 31)
    for fmt in ("%d %B %Y", "%B %d %Y"):
        try:
            day = datetime.strptime(phrase.replace(",", ""), fmt).date()
            return day, day
        except ValueError:
            pass
    month_match = re.fullmatch(rf"(last )?({_MONTH})(?: (\d{{4}}))?", phrase, re.I)
    if month_match:
        month = _MONTH_NAMES.index(month_match[2].title()) + 1
        if month_match[3]:
            year = int(month_match[3])
        else:
            if isinstance(posted, datetime):
                posted = posted.astimezone(ZoneInfo("Asia/Kathmandu")).date() if posted.tzinfo else None
            if not posted:
                return None
            year = posted.year - (month >= posted.month)
        if 1 <= year <= 9999:
            return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    return None


def _locations(scope):
    names = set()
    spans = []
    for match in _LOCATION.finditer(scope):
        spans.append(match.span())
        # A rescue team's point of departure is distinct from the scene.
        if re.search(r"\b(?:teams?|workers?|rescuers?|people)\s+from\s*$", scope[:match.start()], re.I):
            continue
        names.add(_LOCATION_WORDS[match["name"].lower()])
    for match in _PLACE_NAME.finditer(scope):
        if not any(start < match.end(1) and end > match.start(1) for start, end in spans):
            if match[1] not in _MONTH_NAMES:
                names.add(match[1])
    if "Nepal" in names and any(n in NEPAL_LOCATION_ALIASES.values() for n in names):
        names.remove("Nepal")
    return names


# Publication and appeal clauses describe what people do with a clip.
_NON_SCENE = re.compile(
    r"\b(?:(?:(?:today|yesterday)\s+)?(?:I\s+|we\s+)?(?:uploaded|posted|shared)|donate|subscribe)\b"
    r"|,\s*(?:after|before|as|during)\b", re.I
)


def extract_caption_context(text: str, posted: date | None = None) -> CaptionContext:
    text = (text or "").strip()
    if QUALIFIED.search(text) or DEBUNK.search(text) or re.search(r'[“”"]', text):
        return CaptionContext(qualified=True)
    explicit = []
    ordinary = []
    for clause in _BOUNDARY.split(text):
        marker = _FOOTAGE.search(clause)
        if marker:
            # Include fronted scene modifiers ("In Gorkha, this clip was filmed ...").
            # Discard a news lead-in ("After today's flood, here is footage ...").
            prefix = clause[:marker.start()].strip()
            fronted = re.match(r"^(?:in|at|near|on|today|yesterday)\b", prefix, re.I)
            scene = clause if fronted else clause[marker.start():]
            explicit.append(_NON_SCENE.split(scene, 1)[0])
        else:
            ordinary.append(_NON_SCENE.split(clause, 1)[0])
    scope = " ; ".join(explicit or ordinary)
    locations = _locations(scope)
    dates = {}
    for match in _DATE.finditer(scope.translate(DIGITS)):
        original = scope[match.start():match.end()]
        period = _date_period(original, posted)
        dates[period or original.casefold()] = (original, period)
    date_text, period = next(iter(dates.values())) if len(dates) == 1 else (None, None)
    return CaptionContext(
        location=next(iter(locations)) if len(locations) == 1 else None,
        date_text=date_text,
        period=period,
        location_ambiguous=len(locations) > 1,
        date_ambiguous=len(dates) > 1,
    )
