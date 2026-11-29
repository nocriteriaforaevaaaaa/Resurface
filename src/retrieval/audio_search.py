"""Audio-fingerprint lookup for a query (roadmap step 6). Confirmation only.

Returns, per archived video, how many landmark hashes of the query's soundtrack agree on one time
offset with that video (src/features/audio_fingerprint.py). On the frozen set, re-uploads that keep
the original sound score a median of ~320 aligned hashes; the 14 negative clips at most 22. The
pipeline uses audio only to CONFIRM a candidate that already has moderate visual copy evidence; it
never creates a match on its own and never vetoes one (music beds, voice-overs, replaced or sped-up
audio make absence of an audio match meaningless).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from loguru import logger

from src.config import settings
from src.features.audio_fingerprint import AudioIndex, AudioMatch, load_audio

AUDIO_INDEX_PATH = settings.faiss_index_dir / "audio_index.npz"


@lru_cache(maxsize=1)
def _load() -> AudioIndex | None:
    from src.storage.remote import pull

    try:
        pull(AUDIO_INDEX_PATH, tolerate_failure=True)
    except Exception as exc:
        logger.warning(f"audio index pull failed: {str(exc)[:100]}")
    if not AUDIO_INDEX_PATH.exists():
        logger.info("audio_index.npz not found: audio confirmation disabled")
        return None
    return AudioIndex.load(AUDIO_INDEX_PATH)


def match(video_path: Path, top: int = 10) -> dict[str, AudioMatch]:
    """{video_id (str): AudioMatch} for the best-aligned archived videos."""
    if not settings.audio_search_enabled:
        return {}
    index = _load()
    if index is None:
        return {}
    y = load_audio(video_path, max_seconds=600)
    if len(y) == 0:
        return {}
    return {index.video_ids[m.video_index]: m for m in index.query(y, top=top)}
