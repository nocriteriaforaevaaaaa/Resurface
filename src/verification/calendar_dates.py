"""Day- or year-precision date evidence, anchored to the original Nepal post time."""

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import nepali_datetime

DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NEPAL_TIME = ZoneInfo("Asia/Kathmandu")
# Keep the matched wording to explain why a post date was used.
_RELATIVE_DAY = re.compile(
    r"(?<!\w)(?:(?P<previous>yesterday|last night|हिजो(?:को)?|hijo)|"
    r"(?:happening\s+)?(?:right\s+now|at\s+(?:the\s+moment|this\s+moment))|happening\s+now|"
    r"just now|today|now|currently|this morning|tonight|"
    r"आज(?:को|ै)?|अहिले(?:को|नै)?|यतिबेला|भर्खरै|भर्खर|aaj(?:a)?|aja|ahile|aile|bharkharai|bharkhar)(?![\w\u0900-\u0903\u093a-\u094f])", re.I
)


def relative_day(text: str):
    return _RELATIVE_DAY.search(text)


_EN_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_NAMED_DATE = re.compile(
    rf"\b(?:(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m>{_EN_MONTH})|"
    rf"(?P<m2>{_EN_MONTH})\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?),?\s+(?P<y>(?:19|20)\d{{2}})\b", re.I
)
_MONTH_NUMBERS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
MONTHS = [
    "वैशाख",
    "जेठ",
    "असार",
    "साउन",
    "भदौ",
    "असोज",
    "कात्तिक",
    "मंसिर",
    "पुस",
    "माघ",
    "फागुन",
    "चैत",
]
ALIASES = {
    "बैशाख": "वैशाख",
    "ज्येष्ठ": "जेठ",
    "श्रावण": "साउन",
    "भद्र": "भदौ",
    "आश्विन": "असोज",
    "कार्तिक": "कात्तिक",
    "मङ्सिर": "मंसिर",
    "पौष": "पुस",
    "फाल्गुन": "फागुन",
    "चैत्र": "चैत",
}


def claimed_period(text: str, posted: date | None):
    """Return inclusive (start, end) dates. An unanchored relative expression is unknown."""
    s = text.lower().translate(DIGITS)
    for a, b in ALIASES.items():
        s = s.replace(a, b)
    m = re.search(
        r"\b(20[6-9]\d)\s*(?:साल\s*)?(" + "|".join(MONTHS) + r")\s*(\d{1,2})", s
    )
    try:
        if m:
            d = nepali_datetime.date(
                int(m[1]), MONTHS.index(m[2]) + 1, int(m[3])
            ).to_datetime_date()
            return d, d
        m = re.search(r"\b(20[6-9]\d)[-/](\d{1,2})[-/](\d{1,2})\s*(?:bs|वि\.?सं)", s)
        if m:
            d = nepali_datetime.date(*map(int, m.groups())).to_datetime_date()
            return d, d
        m = re.search(r"\b((?:19\d{2}|20[0-5]\d)-\d\d-\d\d)\b", s)
        if m:
            d = date.fromisoformat(m[1])
            return d, d
        m = _NAMED_DATE.search(s)
        if m:
            month = _MONTH_NUMBERS[(m["m"] or m["m2"])[:3]]
            d = date(int(m["y"]), month, int(m["d"] or m["d2"]))
            return d, d
    except (ValueError, OverflowError):
        return None
    # A stated year is evidence at year precision. "Now circulating ... from
    # 2021" must never turn 2021 into the publication day of the new post.
    year = re.search(r"(?<![\w/-])((?:19\d{2}|20[0-5]\d))(?![\w/-])", s)
    if year and not re.match(r"\s*(?:साल|bs\b|वि\.?सं)", s[year.end():]):
        y = int(year[1])
        return date(y, 1, 1), date(y, 12, 31)
    if isinstance(posted, datetime):
        if posted.tzinfo is None:
            return None
        posted = posted.astimezone(NEPAL_TIME).date()
    if re.search(r"(?<!\w)(गत वर्ष|last year)(?!\w)", s):
        if not posted:
            return None
        if "गत वर्ष" in s:
            y = nepali_datetime.date.from_datetime_date(posted).year - 1
            return nepali_datetime.date(
                y, 1, 1
            ).to_datetime_date(), nepali_datetime.date(
                y + 1, 1, 1
            ).to_datetime_date() - timedelta(days=1)
        return date(posted.year - 1, 1, 1), date(posted.year - 1, 12, 31)
    match = relative_day(s)
    if posted and match:
        d = posted - timedelta(days=1 if match["previous"] else 0)
        return d, d
    return None
