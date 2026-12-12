"""Build display geometry from the licensed full-resolution OCHA district boundaries."""

import json
from pathlib import Path

import shapely
from shapely.geometry import shape

DATA = Path(__file__).resolve().parents[1] / "data/disaster_map_data"


def main():
    original = json.loads((DATA / "nepal_districts.geojson").read_text())
    features = original["features"]
    # Simplify all districts together so adjacent borders retain identical coordinates.
    geometries = shapely.coverage_simplify(
        [shape(f["geometry"]) for f in features], 0.012
    )
    if not shapely.coverage_is_valid(geometries):
        raise ValueError("District boundaries no longer form a valid coverage")
    display = []
    for f, geometry in zip(features, geometries, strict=True):
        name = f["properties"]["adm2_name"]
        display.append(
            {
                "type": "Feature",
                "properties": {"adm2_name": name},
                "geometry": json.loads(shapely.to_geojson(geometry)),
            }
        )
    data = {"type": "FeatureCollection", "features": display}
    (DATA / "nepal_districts_display.geojson").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
