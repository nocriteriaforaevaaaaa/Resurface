"""FastAPI application entry point (Figure 6.1: User Interface / REST API).

Run with: uvicorn src.api.main:app --reload
Then open http://localhost:8000 for the upload-and-verify web UI.
"""
import os
from pathlib import Path

# macOS: torch/faiss/OpenCV each bundle an OpenMP runtime. When the query pipeline runs in the API's
# background worker thread, OpenMP worker threads crash the server with SIGSEGV in libomp
# (__kmp_suspend_initialize_thread). Single-threaded OpenMP avoids it. Must be set before torch is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi import FastAPI
from fastapi.responses import FileResponse

from src.api.body_limit import LimitUploadBody
from src.api.routes import health, query, social

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Evidence-Grounded Detection of Old Videos Reposted as Recent News",
    description="Nepal-focused multimodal retrieval and verification API.",
    version="0.1.0",
)

app.add_middleware(LimitUploadBody)

app.include_router(health.router)
app.include_router(query.router)
app.include_router(social.router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
