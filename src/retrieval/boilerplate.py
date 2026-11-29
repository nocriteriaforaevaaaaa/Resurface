"""Boilerplate-frame suppression for retrieval (outlet logos, end cards, title cards).

Why: news outlets stamp the same logo/end card on every video. Such a frame is near-identical across
unrelated incidents, so it produces perceptual-hash and visual matches that look like copied footage
(measured: a flood video from India matched a Nepal flash-flood video at 0.945 purely because both
end on the same New York Post card).

What: `data/faiss_index/boilerplate_ids.json` lists the FAISS vector ids of repository keyframes judged
to be graphic cards rather than scene footage. It is produced offline by
`scripts/find_boilerplate_frames.py` and loaded here. Frames on the list are ignored by candidate
retrieval (FAISS hits and pHash matches) and by the aligned-frame matrix, so they cannot supply
copy-identity evidence. If the file is missing, nothing is suppressed.

Disable with SUPPRESS_BOILERPLATE_FRAMES=false (used for before/after evaluation).
"""
from __future__ import annotations

import json
from functools import lru_cache

from loguru import logger

from src.config import settings

BOILERPLATE_PATH = settings.faiss_index_dir / "boilerplate_ids.json"


@lru_cache(maxsize=1)
def boilerplate_vector_ids() -> frozenset[int]:
    if not settings.suppress_boilerplate_frames:
        return frozenset()
    try:
        from src.storage.remote import ensure_local, pull

        # Same list for every teammate: refresh from Drive (keep local copy if Drive is slow).
        if BOILERPLATE_PATH.exists():
            pull(BOILERPLATE_PATH, tolerate_failure=True)
        else:
            ensure_local(BOILERPLATE_PATH)
    except Exception as exc:  # remote storage is optional
        logger.debug(f"boilerplate list not fetched from remote: {exc}")
    if not BOILERPLATE_PATH.exists():
        return frozenset()
    ids = frozenset(int(i) for i in json.loads(BOILERPLATE_PATH.read_text())["vector_ids"])
    logger.info(f"boilerplate-frame suppression active: {len(ids)} repository frames ignored")
    return ids
