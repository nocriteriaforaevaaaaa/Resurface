"""FastAPI application entry point (Figure 6.1: User Interface / REST API).

Run with: uvicorn src.api.main:app --reload
Then open http://localhost:8000 for the upload-and-verify web UI.
"""
import os
from pathlib import Path
from typing import Literal

# macOS: torch/faiss/OpenCV each bundle an OpenMP runtime. When the query pipeline runs in the API's
# background worker thread, OpenMP worker threads crash the server with SIGSEGV in libomp
# (__kmp_suspend_initialize_thread). Single-threaded OpenMP avoids it. Must be set before torch is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.body_limit import LimitUploadBody
from src.api.routes import atlas, disaster_map, health, query, social

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Evidence-Grounded Detection of Old Videos Reposted as Recent News",
    description="Nepal-focused multimodal retrieval and verification API.",
    version="0.1.0",
)

app.add_middleware(LimitUploadBody)

app.include_router(atlas.router)
app.mount("/atlas-assets", StaticFiles(directory=STATIC_DIR / "atlas"), name="atlas-assets")
app.include_router(health.router)
app.include_router(query.router)
app.include_router(social.router)
app.include_router(disaster_map.router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/map", include_in_schema=False)
def disaster_map() -> FileResponse:
    return FileResponse(STATIC_DIR / "disaster-map.html")


@app.get("/disaster-map/data", include_in_schema=True)
def disaster_map_data() -> FileResponse:
    data_file = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "disaster_map_data"
        / "disaster_map_data.json"
    )
    return FileResponse(data_file, media_type="application/json")


@app.get("/disaster-map/boundaries", include_in_schema=False)
def disaster_map_boundaries(detail: Literal["full", "display"] = "full") -> FileResponse:
    geojson_file = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "disaster_map_data"
        / ("nepal_districts_display.geojson" if detail == "display" else "nepal_districts.geojson")
    )
    return FileResponse(geojson_file, media_type="application/geo+json")


@app.get("/disaster-map/component.js", include_in_schema=False)
def disaster_map_component() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "disaster-map-component.js",
        media_type="application/javascript",
    )
