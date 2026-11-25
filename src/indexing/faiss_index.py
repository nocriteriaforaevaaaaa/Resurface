"""FAISS-backed dense visual index (Section 5.9, Section 4.3).

Stores OpenCLIP frame embeddings with an IndexIDMap so each vector can be mapped
back to a `keyframes.faiss_vector_id` -> `videos.video_id` join in Postgres. The
index is persisted to disk under settings.faiss_index_dir.
"""
from __future__ import annotations

import threading
from pathlib import Path

# macOS: faiss and torch (OpenCLIP/EasyOCR) each ship their own OpenMP runtime.
# Loaded together they abort ("multiple copies of the OpenMP runtime") or
# segfault (exit 139) inside faiss.search / torch inference, in either import
# order.  Tested fix: allow the duplicate runtime AND run faiss single-threaded
# (the index is tiny, so search stays fast).  Neither half works on its own.
# The env var must be set before faiss is imported.
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

from src.config import settings

faiss.omp_set_num_threads(1)  # see the OpenMP note above

_EMBEDDING_DIM = 512  # ViT-B-32 output dimension
INDEX_PATH = settings.faiss_index_dir / "visual_index.faiss"
_lock = threading.Lock()


def _new_index(dim: int = _EMBEDDING_DIM) -> faiss.Index:
    # Inner product over L2-normalised vectors == cosine similarity (Eq. 5.1).
    base = faiss.IndexFlatIP(dim)
    return faiss.IndexIDMap2(base)


def load_or_create_index(path: Path = INDEX_PATH) -> faiss.Index:
    if path.exists():
        return faiss.read_index(str(path))
    return _new_index()


def save_index(index: faiss.Index, path: Path = INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def add_vectors(index: faiss.Index, ids: np.ndarray, vectors: np.ndarray) -> None:
    """ids: (N,) int64 array of faiss_vector_id values; vectors: (N, D) float32, L2-normalised."""
    with _lock:
        faiss.omp_set_num_threads(1)  # per-thread setting, see search()
        index.add_with_ids(vectors.astype("float32"), ids.astype("int64"))


def search(index: faiss.Index, query_vectors: np.ndarray, top_k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (distances, ids) both shaped (Nq, top_k). Distances are cosine similarities."""
    top_k = top_k or settings.faiss_top_k
    # omp_set_num_threads is per-thread: the module-level call above only covers the importing
    # (main) thread. The API runs queries in a worker thread, where faiss would otherwise use
    # all cores and deadlock against torch's OpenMP runtime on macOS (search never returns).
    faiss.omp_set_num_threads(1)
    distances, ids = index.search(query_vectors.astype("float32"), top_k)
    return distances, ids


def next_vector_id(index: faiss.Index, db_max_id: int | None = None) -> int:
    """Monotonically increasing id allocator; takes the max of FAISS IDs, index.ntotal, and db_max_id + 1."""
    next_id = int(index.ntotal)
    try:
        if index.ntotal > 0 and hasattr(index, "id_map"):
            arr = faiss.vector_to_array(index.id_map)
            if len(arr) > 0:
                next_id = max(next_id, int(arr.max()) + 1)
    except Exception:
        pass
    if db_max_id is not None:
        next_id = max(next_id, int(db_max_id) + 1)
    return next_id


def reconstruct_vectors(index: faiss.Index, vector_ids: list[int]) -> dict[int, np.ndarray]:
    """Reconstruct raw L2-normalised 512-D vectors from FAISS by their ``faiss_vector_id``s.

    Because the index is an ``IndexIDMap2(IndexFlatIP)``, every indexed keyframe's
    vector can be retrieved in O(1) memory lookup without re-downloading the
    keyframe image from Google Drive or re-running OpenCLIP.
    """
    out: dict[int, np.ndarray] = {}
    for vid in vector_ids:
        if vid is None or int(vid) < 0:
            continue
        try:
            vec = index.reconstruct(int(vid))
            out[int(vid)] = np.asarray(vec, dtype=np.float32)
        except RuntimeError:
            # ID not present in this index snapshot
            continue
    return out
