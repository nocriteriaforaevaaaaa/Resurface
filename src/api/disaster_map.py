"""District-name resolution shared by the map and original-event result view."""
import json
import re
from pathlib import Path

DATA_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "disaster_map_data"
    / "disaster_map_data.json"
)

with DATA_FILE.open(encoding="utf-8") as _data_file:
    _map_data = json.load(_data_file)

DISTRICTS = {item["name"]: item["province"] for item in _map_data["districts"]}

# Map-data names to names used by the GeoJSON.
DISTRICT_NAME_MAP = {
    "Chitwan": "Chitawan",
    "Dhanusha": "Dhanusa",
    "Kapilvastu": "Kapilbastu",
    "Nawalpur": "Nawalparasi East",
    "Parasi": "Nawalparasi West",
    "Tanahun": "Tanahu",
}

ALIASES = {
    "tanahu": "Tanahun",
    "kavre": "Kavrepalanchok",
    "pokhara": "Kaski",
    "bardia": "Bardiya",
    "melamchi": "Sindhupalchok",
    "aarughat": "Gorkha",
    "rajapur": "Bardiya",
    "ghandruk": "Kaski",
    "biratnagar": "Morang",
    "thame": "Solukhumbu",
    "singha durbar": "Kathmandu",
    "syaphrubesi": "Rasuwa",
    "syabrubesi": "Rasuwa",
    "tribhuvan airport": "Kathmandu",
    "budhanilkantha": "Kathmandu",
    "balaju": "Kathmandu",
    "thapathali": "Kathmandu",
}

_name_targets = {name.casefold(): name for name in DISTRICTS}
_name_targets.update(
    {geo_name.casefold(): data_name for data_name, geo_name in DISTRICT_NAME_MAP.items()}
)
_name_targets.update({alias.casefold(): district for alias, district in ALIASES.items()})
_name_patterns = [
    (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE), district)
    for alias, district in sorted(_name_targets.items(), key=lambda item: -len(item[0]))
    if district in DISTRICTS
]
_low_confidence = re.compile(
    r"\b(?:claimed|likely|unverified|vs|reports)\b|per\s+map|\?",
    re.IGNORECASE,
)


def resolve_districts(location_text: str | None, *, allow_province: bool = False) -> dict[str, object] | None:
    """Resolve named districts in free text without guessing from absent locations.

    With ``allow_province``, text that names a province but no district resolves to all
    of that province's districts (used to map a caption's claimed place). Off by default,
    so the map and atlas never turn a province name into a guessed district.
    """
    if not isinstance(location_text, str) or not location_text.strip():
        return None

    matches: list[tuple[int, int, str]] = []
    for pattern, district in _name_patterns:
        for match in pattern.finditer(location_text):
            if not any(match.start() < end and start < match.end() for start, end, _ in matches):
                matches.append((match.start(), match.end(), district))

    districts = list(dict.fromkeys(
        district for _, _, district in sorted(matches, key=lambda match: match[0])
    ))
    if not districts:
        return _resolve_provinces(location_text) if allow_province else None

    confidence = (
        "low"
        if _low_confidence.search(location_text)
        else "high"
        if len(districts) == 1
        else "medium"
    )
    return {"districts": districts, "confidence": confidence}


PROVINCE_ALIASES = {
    "koshi": "Koshi", "province 1": "Koshi", "province no. 1": "Koshi",
    "madhesh": "Madhesh", "madhes": "Madhesh", "province 2": "Madhesh", "province no. 2": "Madhesh",
    "bagmati": "Bagmati", "province 3": "Bagmati",
    "gandaki": "Gandaki", "province 4": "Gandaki",
    "lumbini": "Lumbini", "province 5": "Lumbini",
    "karnali": "Karnali", "province 6": "Karnali",
    "sudurpashchim": "Sudurpashchim", "sudurpaschim": "Sudurpashchim",
    "far-western province": "Sudurpashchim", "far western province": "Sudurpashchim",
    "province 7": "Sudurpashchim",
}
_province_patterns = [
    (re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE), province)
    for alias, province in sorted(PROVINCE_ALIASES.items(), key=lambda item: -len(item[0]))
]


def _resolve_provinces(location_text: str) -> dict[str, object] | None:
    """Fall back to whole provinces when the text names a province but no district.

    A caption such as "landslides in Bagmati Province" claims a province. Only used
    when no district matched, so "Karnali river in Surkhet" still resolves to Surkhet.
    """
    provinces: list[str] = []
    spans: list[tuple[int, int]] = []
    for pattern, province in _province_patterns:
        for match in pattern.finditer(location_text):
            if any(match.start() < end and start < match.end() for start, end in spans):
                continue
            spans.append((match.start(), match.end()))
            if province not in provinces:
                provinces.append(province)
    if not provinces:
        return None
    return {
        "districts": [name for name, province in DISTRICTS.items() if province in provinces],
        "confidence": "low" if _low_confidence.search(location_text) else "medium",
        "level": "province",
        "provinces": provinces,
    }
