"""Extract 2023/24 DHM monsoon station observations from the published Annex 1 tables.

Download the two seasonal PDFs linked in /about, then pass their paths in year order.
Requires pdftotext and Shapely. Coordinates are joined to the original OCHA geometry.
"""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

from shapely import Point, STRtree
from shapely.geometry import shape

DATA = Path(__file__).resolve().parents[1] / "data/disaster_map_data"
STATION = re.compile(
    r"(?:^| {2,})([A-Za-z][A-Za-z ()./'-]*?)\s*"
    r"(2[6-9]\.\d+|30\.\d+)\s+(8[0-8]\.\d+)\s+\d+\s+([\d.]+|-)\s+([\d.]+|-)(?=\s|$)"
)


def main(paths):
    boundaries = json.loads((DATA / "nepal_districts.geojson").read_text())["features"]
    tree = STRtree([shape(f["geometry"]) for f in boundaries])
    rows = []
    for year, path in zip((2023, 2024), paths, strict=True):
        text = subprocess.check_output(["pdftotext", "-layout", path, "-"], text=True)
        annex = text.split("Annex 1: Seasonal precipitation and temperature data")[
            1
        ].split("Note:")[0]
        names = set()
        for line in annex.splitlines():
            for name, lat, lon, rain, percent in STATION.findall(line):
                name = name.strip()
                if name in names:
                    raise ValueError(f"Duplicate station in {year}: {name}")
                names.add(name)
                places = tree.query(
                    Point(float(lon), float(lat)), predicate="intersects"
                )
                if len(places) != 1:
                    raise ValueError(f"Check {name} station coordinates")
                district = boundaries[places[0]]["properties"]
                province = district["adm1_name"].replace(
                    "Sudur Paschim", "Sudurpashchim"
                )
                rows.append(
                    (
                        year,
                        name,
                        province,
                        lat,
                        lon,
                        "" if rain == "-" else rain,
                        "" if percent == "-" else percent,
                    )
                )
        if len(names) != {2023: 111, 2024: 112}[year]:
            raise ValueError(
                f"Check Annex 1 extraction for {year} ({len(names)} stations)"
            )
    with (DATA / "dhm_monsoon_stations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            (
                "year",
                "station",
                "province",
                "latitude",
                "longitude",
                "rain_mm",
                "percent_normal",
            )
        )
        out.writerows(sorted(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
