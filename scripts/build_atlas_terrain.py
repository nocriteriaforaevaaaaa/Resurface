"""Build the static Nepal relief mesh. Run from any directory with the project venv."""

import argparse
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
import shapely
from PIL import Image
from shapely.geometry import shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
BOUNDARIES = ROOT / "data/disaster_map_data"
OUT = ROOT / "src/api/static/atlas/terrain/nepal.json.gz"
ZOOM = 8
STEP = 0.025  # Grid spacing in degrees, about 2.5 km across Nepal.
Q = 100_000  # Store longitude and latitude in integer hundred-thousandths of a degree.


def terrarium(cache):
    cache.mkdir(exist_ok=True, parents=True)
    session = requests.Session()

    @lru_cache(maxsize=100)
    def tile(x, y):
        path = cache / f"{ZOOM}-{x}-{y}.png"
        if not path.exists():
            response = session.get(
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{ZOOM}/{x}/{y}.png",
                timeout=45,
            )
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                image.verify()
            path.write_bytes(response.content)
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise ValueError(f"Unexpected DEM tile shape: {path}")
            return np.array(image.convert("RGB"))

    @lru_cache(maxsize=None)
    def sample(lon, lat):
        scale = 256 * 2**ZOOM
        u = int((lon / Q + 180) / 360 * scale)
        v = int((1 - math.asinh(math.tan(math.radians(lat / Q))) / math.pi) / 2 * scale)
        r, g, b = tile(u // 256, v // 256)[v % 256, u % 256].tolist()
        return round(r * 256 + g + b / 256 - 32768)

    return sample


def province_mesh(area, sample):
    west, south, east, north = area.bounds
    xs = np.arange(math.floor(west / STEP), math.ceil(east / STEP))
    ys = np.arange(math.floor(south / STEP), math.ceil(north / STEP))
    x, y = np.meshgrid(xs, ys)
    cells = shapely.box(
        x.ravel() * STEP,
        y.ravel() * STEP,
        (x.ravel() + 1) * STEP,
        (y.ravel() + 1) * STEP,
    )
    shapely.prepare(area)
    cells = cells[shapely.intersects(area, cells)]
    inside = shapely.covers(area, cells)
    vertices, faces = [], []
    index = {}
    edges = Counter()

    def vertex(xy):
        coord = tuple(round(v * Q) for v in xy)
        if coord not in index:
            index[coord] = len(vertices) // 3
            vertices.extend((*coord, sample(*coord)))
        return index[coord]

    def triangle(a, b, c):
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        ids = [vertex(p) for p in ((a, b, c) if cross >= 0 else (a, c, b))]
        if len(set(ids)) == 3:
            faces.extend(ids)
            edges.update(tuple(sorted(pair)) for pair in zip(ids, ids[1:] + ids[:1]))

    for cell in cells[inside]:
        a, b, c, d, _ = cell.exterior.coords
        triangle(a, b, c)
        triangle(a, c, d)
    # Clip edge cells to the shared administrative boundaries before triangulation.
    pieces = shapely.intersection(cells[~inside], area)
    for face in shapely.get_parts(shapely.constrained_delaunay_triangles(pieces)):
        triangle(*list(face.exterior.coords)[:3])
    outline = [i for edge, n in edges.items() if n == 1 for i in edge]
    return {"vertices": vertices, "faces": faces, "outline": outline}


def build(cache):
    original = json.loads((BOUNDARIES / "nepal_districts.geojson").read_text())[
        "features"
    ]
    provinces = {
        f["properties"]["adm2_name"]: f["properties"]["adm1_name"] for f in original
    }
    display = json.loads((BOUNDARIES / "nepal_districts_display.geojson").read_text())[
        "features"
    ]
    districts = defaultdict(list)
    for feature in display:
        province = provinces[feature["properties"]["adm2_name"]].replace(
            "Sudur Paschim", "Sudurpashchim"
        )
        districts[province].append(shape(feature["geometry"]))
    elevation = terrarium(cache)
    mesh = {
        p: province_mesh(unary_union(ds), elevation)
        for p, ds in sorted(districts.items())
    }
    encoded = json.dumps(
        {"coordinateScale": Q, "provinces": mesh}, separators=(",", ":")
    ).encode()
    OUT.with_suffix(".tmp").write_bytes(
        gzip.compress(encoded, compresslevel=9, mtime=0)
    )
    OUT.with_suffix(".tmp").replace(OUT)
    print(
        f"{len(mesh)} province meshes, {sum(len(m['faces']) // 3 for m in mesh.values())} triangles, {OUT.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-cache", required=True, type=Path)
    build(parser.parse_args().tile_cache)
