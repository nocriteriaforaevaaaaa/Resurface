"""Refresh the public BIPAD aggregate served by the research atlas (no incident details retained)."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/disaster_map_data"
API = "https://bipadportal.gov.np/api/v1/"
YEARS = (2023, 2024, 2025)
NEPAL = ZoneInfo("Asia/Kathmandu")


def session():
    client = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    client.mount("https://", HTTPAdapter(max_retries=retry))
    return client


def pages(client, endpoint, limit, **params):
    offset = 0
    while True:
        response = client.get(
            API + endpoint + "/",
            params={**params, "limit": limit, "offset": offset},
            timeout=90,
        )
        response.raise_for_status()
        rows = response.json()["results"]
        yield from rows
        # BIPAD supplies a placeholder count and sometimes a next URL on its last page.
        if len(rows) < limit:
            return
        offset += len(rows)


def lookups():
    with session() as client:

        def lookup(endpoint, field, limit):
            rows = pages(client, endpoint, limit, fields=f"id,{field}")
            return {r["id"]: r[field] for r in rows}

        wards = lookup("ward", "municipality", 10000)
        municipalities = lookup("municipality", "district", 1000)
        districts = lookup("district", "province", 100)
        provinces = lookup("province", "title", 100)
        hazards = lookup("hazard", "title", 100)
    # Normalize alternative spellings used by the two province inventories.
    aliases = {
        "Sudurpashchim Province": "Sudurpashchim",
        "Sudurpaschim": "Sudurpashchim",
        "Province No 2": "Madhesh",
        "Province 2": "Madhesh",
    }
    names = {k: aliases.get(v, v) for k, v in provinces.items()}
    expected = {
        r["province"]
        for r in json.loads((DEST / "disaster_map_data.json").read_text())["districts"]
    }
    if set(names.values()) != expected:
        raise ValueError(f"Review province names before publishing: {names}")
    return {
        w: names.get(districts.get(municipalities.get(m))) for w, m in wards.items()
    }, hazards


def summarize(year, wards, hazards):
    start = date(year, 1, 1)
    seen = set()
    counts = defaultdict(lambda: [0, 0, 0])
    with session() as client:
        records = pages(
            client,
            "incident",
            500,
            ordering="id",
            expand="loss",
            fields="id,incident_on,wards,hazard,loss,verified,approved",
            incident_on__gt=(start - timedelta(days=1)).isoformat(),
            incident_on__lt=date(year + 1, 1, 1).isoformat(),
        )
        for r in records:
            if r["id"] in seen:
                raise ValueError(f"Duplicate paginated record {r['id']}")
            seen.add(r["id"])
            day = datetime.fromisoformat(r["incidentOn"]).astimezone(NEPAL)
            if day.year != year or not (r["verified"] and r["approved"]):
                continue
            places = {wards.get(w) for w in r["wards"]}
            province = next(iter(places)) if len(places) == 1 else None
            key = (
                year,
                day.month,
                province or "Unallocated",
                hazards.get(r["hazard"], "Unspecified"),
            )
            agg = counts[key]
            agg[0] += 1
            deaths = (r["loss"] or {}).get("peopleDeathCount")
            if deaths is not None:
                agg[1] += deaths
                agg[2] += 1
    if {k[1] for k in counts} != set(range(1, 13)):
        raise ValueError(f"Incomplete monthly coverage for {year}")
    print(
        f"{year}: {sum(v[0] for v in counts.values())} verified and approved incidents",
        flush=True,
    )
    return counts


def main():
    wards, hazards = lookups()
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(lambda y: summarize(y, wards, hazards), YEARS))
    output = DEST / "bipad_impact.csv"
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "year",
                "month",
                "province",
                "hazard",
                "incidents",
                "deaths",
                "with_death_count",
                "retrieved_on",
            ]
        )
        retrieved = datetime.now(NEPAL).date().isoformat()
        for group in groups:
            for key, counts in sorted(group.items()):
                writer.writerow([*key, *counts, retrieved])
    temp.replace(output)


if __name__ == "__main__":
    main()
