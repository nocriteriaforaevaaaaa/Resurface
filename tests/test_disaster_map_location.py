import pytest

from src.api.disaster_map import resolve_districts


@pytest.mark.parametrize(
    ("location", "districts"),
    [
        ("Barekot, Jajarkot, Karnali Province", ["Jajarkot"]),
        ("Rasuwa, Nuwakot, Dhading", ["Rasuwa", "Nuwakot", "Dhading"]),
        ("Chitwan", ["Chitwan"]),
        ("Tanahun", ["Tanahun"]),
        ("Nawalpur", ["Nawalpur"]),
        ("Nawalparasi West", ["Parasi"]),
        ("Pokhara", ["Kaski"]),
        ("Melamchi", ["Sindhupalchok"]),
    ],
)
def test_resolve_districts(location, districts):
    result = resolve_districts(location)

    assert result is not None
    assert result["districts"] == districts


def test_confidence_reflects_multiple_or_uncertain_locations():
    assert resolve_districts("Rasuwa and Nuwakot")["confidence"] == "medium"
    assert resolve_districts("likely Rasuwa")["confidence"] == "low"
    assert resolve_districts("Jajarkot?")["confidence"] == "low"


@pytest.mark.parametrize(
    "location",
    [None, "", "Nationwide", "Nepal", "Karnali Province", "Somewhere in Nepal"],
)
def test_unresolved_locations_return_none(location):
    assert resolve_districts(location) is None


@pytest.mark.parametrize(("location", "province", "count"), [
    ("Bagmati", "Bagmati", 13),
    ("LANDSLIDES IN BAGMATI PROVINCE", "Bagmati", 13),
    ("Province 1", "Koshi", 14),
    ("Sudurpaschim", "Sudurpashchim", 9),
])
def test_province_claims_resolve_to_all_their_districts(location, province, count):
    assert resolve_districts(location) is None  # only on request: the map never guesses
    result = resolve_districts(location, allow_province=True)
    assert result["level"] == "province"
    assert result["provinces"] == [province]
    assert len(result["districts"]) == count


def test_a_named_district_wins_over_its_province():
    result = resolve_districts("Barekot, Jajarkot, Karnali Province", allow_province=True)
    assert result["districts"] == ["Jajarkot"]
