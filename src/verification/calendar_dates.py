"""Day- or year-precision date evidence, anchored to the original Nepal post time."""

import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import nepali_datetime

DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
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
    except (ValueError, OverflowError):
        return None
    if isinstance(posted, datetime):
        if posted.tzinfo is None:
            return None
        posted = posted.astimezone(ZoneInfo("Asia/Kathmandu")).date()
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
    for pattern, delta in [(r"आज|अहिले|today|now|aaja", 0), (r"हिजो|yesterday|hijo", 1)]:
        if re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", s):
            if not posted:
                return None
            d = posted - timedelta(days=delta)
            return d, d
    return None
