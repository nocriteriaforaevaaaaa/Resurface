from collections import Counter

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.routes.atlas import atlas_data, claim_region


def test_claims_keep_the_asserted_place_and_foreign_cases():
    claims = atlas_data()["claims"]
    rasuwa = next(r for r in claims if r["id"] == "RS0001")
    assert (
        rasuwa["province"] == "Bagmati" and rasuwa["originLocation"] == "Chamoli, India"
    )
    assert rasuwa["date"] and rasuwa["publisher"]
    assert claim_region("Tibet, China") == (None, "Outside Nepal")
    assert claim_region("Pokhara–Muglin road, Nepal") == (
        None,
        "Cross-province corridor",
    )
    assert claim_region("Bhotekoshi catchment") == (None, "Unspecified province")
    assert claim_region("Nepal") == (None, "Unspecified province")
    assert len({r["id"] for r in claims}) == len(claims)


def test_impact_annual_totals_and_complete_calendar_window():
    rows = atlas_data()["impact"]
    totals = Counter()
    for r in rows:
        assert 0 <= r["with_death_count"] <= r["incidents"]
        totals[r["year"]] += r["deaths"]
    assert set(totals) == {2023, 2024, 2025}
    assert all(
        {r["month"] for r in rows if r["year"] == y} == set(range(1, 13))
        for y in totals
    )
    # The frozen 12 December extract is a traceable comparison in the atlas.
    if atlas_data()["retrieved"] == "2026-12-12":
        assert totals == {2023: 561, 2024: 756, 2025: 474}


def test_station_values_and_missingness_match_dhm_annex():
    rows = atlas_data()["stations"]
    lumle = {r["year"]: r["rain_mm"] for r in rows if r["station"] == "Lumle"}
    assert lumle == {2023: 4030.3, 2024: 3949.1}
    assert Counter(r["year"] for r in rows) == {2023: 111, 2024: 112}
    assert len({r["province"] for r in rows}) == 7
    assert any(r["rain_mm"] is None for r in rows)


def test_atlas_navigation_and_display_boundaries():
    client = TestClient(app)
    assert 'href="/about"' in client.get("/").text
    assert 'href="/about"' in client.get("/map").text
    assert 'id="atlas-map"' in client.get("/about").text
    display = client.get("/disaster-map/boundaries?detail=display")
    full = client.get("/disaster-map/boundaries")

    def names(response):
        return {f["properties"]["adm2_name"] for f in response.json()["features"]}

    assert names(display) == names(full)
    assert len(names(display)) == 77
    assert len(display.content) < len(full.content) // 20


def test_terrain_mesh_matches_provinces_and_preserves_height_units():
    import gzip
    import json

    client = TestClient(app)
    response = client.get("/atlas-assets/terrain/nepal.json.gz")
    assert response.is_success
    mesh = json.loads(gzip.decompress(response.content))
    districts = client.get("/disaster-map/data").json()["districts"]
    assert set(mesh["provinces"]) == {d["province"] for d in districts}
    for region in mesh["provinces"].values():
        v = region["vertices"]
        scale = mesh["coordinateScale"]
        assert len(v) % 3 == 0
        assert all(80 <= x / scale <= 89 for x in v[::3])
        assert all(26 <= y / scale <= 31 for y in v[1::3])
        assert 0 <= min(v[2::3]) < max(v[2::3]) < 8900
        assert region["faces"] and len(region["faces"]) % 3 == 0
        assert region["outline"] and len(region["outline"]) % 2 == 0
        assert all(0 <= i < len(v) // 3 for i in region["faces"] + region["outline"])
    assert max(mesh["provinces"]["Koshi"]["vertices"][2::3]) > 8000
