"""Read-only evidence for the public Nepal atlas. Every dataset works offline."""

import csv
import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from src.api.disaster_map import DISTRICTS, resolve_districts

router = APIRouter(prefix="/about", tags=["research atlas"])
ROOT = Path(__file__).resolve().parents[3]
MAP_DATA = ROOT / "data/disaster_map_data"
RELEASE = ROOT / "research/release"

# Only the place asserted by the post determines map placement.
CLAIM_DISTRICTS = {
    "Mugling, Nepal": "Chitwan",
    "Muglin–Narayangadh road, Nepal": "Chitwan",
    "Trishuli Bazaar, Nepal": "Nuwakot",
}
FOREIGN = {
    "Venezuela",
    "Tibet, China",
    "Broad Peak, Pakistan",
    "Dirang–Tawang road, India",
    "New Zealand",
    "Chamoli, India",
}


def claim_region(place):
    if place in FOREIGN:
        return None, "Outside Nepal"
    if place == "Pokhara–Muglin road, Nepal":
        return None, "Cross-province corridor"
    district = CLAIM_DISTRICTS.get(place)
    if district:
        return DISTRICTS[district], None
    # A country, catchment or otherwise ambiguous place stays in the overall count.
    if not place.endswith(", Nepal"):
        return None, "Unspecified province"
    match = resolve_districts(place)
    provinces = {DISTRICTS[d] for d in match["districts"]} if match else set()
    if len(provinces) == 1:
        return provinces.pop(), None
    return None, "Unspecified province"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@router.get("", include_in_schema=False)
def atlas_page():
    return FileResponse(ROOT / "src/api/static/atlas/index.html")


@router.get("/impact.csv", include_in_schema=False)
def impact_csv():
    return FileResponse(
        MAP_DATA / "bipad_impact.csv", filename="nepal-bipad-impact.csv"
    )


@router.get("/rainfall.csv", include_in_schema=False)
def rainfall_csv():
    return FileResponse(
        MAP_DATA / "dhm_monsoon_stations.csv", filename="nepal-dhm-monsoon-stations.csv"
    )


@router.get("/data")
@lru_cache(maxsize=1)
def atlas_data():
    posts = {r["post_id"]: r for r in read_csv(RELEASE / "v1/posts.csv")}
    investigations = {r["url"]: r for r in read_csv(RELEASE / "v1/investigations.csv")}
    samples = {r["sample_id"]: r for r in read_csv(RELEASE / "v1/samples.csv")}
    claims = []
    for line in (RELEASE / "claims.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        sample = samples[row["sample_id"]]
        if sample["is_synthetic"] != "0" or sample["origin"] != "published_fact_check":
            continue
        post = posts[sample["post_id"]]
        article = investigations[row["investigation"]]
        province, off_map = claim_region(sample["claimed_location"])
        claims.append(
            {
                "id": sample["sample_id"],
                "title": sample["normalized_claim"],
                "province": province,
                "offMap": off_map,
                "location": sample["claimed_location"],
                "originLocation": row["verified_location"],
                "platform": post["platform"],
                "postDate": post["original_post_date"],
                "hazard": row["disaster_type"],
                "verdict": sample["verdict"],
                "tags": json.loads(sample["subtypes"]),
                "url": row["investigation"],
                "publisher": article["publisher"],
                "date": article["publication_date"],
                "status": sample["adjudication_status"],
                "reference": row["reference_url"],
            }
        )
    impact = read_csv(MAP_DATA / "bipad_impact.csv")
    retrieved = impact[0]["retrieved_on"]
    for r in impact:
        r.pop("retrieved_on")
        for key in ("year", "month", "incidents", "deaths", "with_death_count"):
            r[key] = int(r[key])
    stations = read_csv(MAP_DATA / "dhm_monsoon_stations.csv")
    for r in stations:
        r["year"] = int(r["year"])
        for key in ("rain_mm", "percent_normal", "latitude", "longitude"):
            r[key] = float(r[key]) if r[key] else None
    return {
        "claims": claims,
        "impact": impact,
        "retrieved": retrieved,
        "stations": stations,
    }
