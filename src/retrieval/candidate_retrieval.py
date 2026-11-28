"""Two-stage candidate retrieval (Section 5.10)."""
from __future__ import annotations

from collections import defaultdict

from functools import lru_cache

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import settings
from src.db.models import Keyframe
from src.features.phash import min_hamming_distance
from src.indexing.faiss_index import search
from src.retrieval.boilerplate import boilerplate_vector_ids


@lru_cache(maxsize=1)
def _cached_repository_keyframes() -> tuple[dict[int, tuple], dict]:
    """Cache `{faiss_vector_id: (video_id, timestamp_seconds)}` and `{video_id: [int64_phash, ...]}`
    in memory so repeated queries don't re-fetch keyframes over the network."""
    from src.db.session import SessionLocal

    s = SessionLocal()
    try:
        rows = s.execute(
            select(
                Keyframe.video_id,
                Keyframe.timestamp_seconds,
                Keyframe.phash,
                Keyframe.faiss_vector_id,
            )
        ).all()
        by_vec_id: dict[int, tuple] = {}
        by_video_phash: dict = defaultdict(list)
        boilerplate = boilerplate_vector_ids()  # logos / end cards: never evidence of copied footage
        for vid, ts, ph, fvid in rows:
            if fvid is not None and int(fvid) in boilerplate:
                continue
            if fvid is not None:
                by_vec_id[int(fvid)] = (vid, float(ts))
            if ph:
                by_video_phash[vid].append(int(ph, 16))
        return by_vec_id, dict(by_video_phash)
    finally:
        s.close()


def stage1_fast_candidates(
    db: Session,
    index,
    query_embeddings: np.ndarray,
    query_phashes: list[str] | list[list[str]],
) -> dict:
    """Group top-K FAISS + pHash matches by candidate video_id.

    Returns ``{video_id: {...}}`` with:

    * ``visual_frame_matches``: number of top-K FAISS hits for that video
    * ``frame_similarities``: ``{query_frame_index: best cosine similarity}`` --
      the strongest FAISS hit for that query frame within this video.  This (not
      the raw hit count) drives the visual score.
    * ``hash_matches``: number of query keyframes that match a candidate keyframe
      within the pHash threshold (supports multi-view query hash lists per frame)
    * ``best_hash_distances``: ``{query_frame_index: min_hamming_distance}`` for
      matched frames, enabling soft hash similarity scoring in Stage 2.
    * ``matched_visual_timestamps``: ``(query_frame_index, candidate_timestamp)``
      pairs for the best visual match per query frame, used to check temporal
      consistency in the reranker.
    """
    scores: dict = defaultdict(
        lambda: {
            "visual_frame_matches": 0,
            "frame_similarities": {},
            "hash_matches": 0,
            "best_hash_distances": {},
            "matched_visual_timestamps": [],
        }
    )

    by_vector_id, by_video = _cached_repository_keyframes()

    # --- FAISS visual search ---
    if len(query_embeddings):
        sims, ids = search(index, query_embeddings, settings.faiss_top_k)
        for query_frame_index, row in enumerate(ids):
            best_per_video: dict = {}
            for col, vector_id in enumerate(row):
                if int(vector_id) == -1:
                    continue
                entry = by_vector_id.get(int(vector_id))
                if entry is None:
                    continue
                vid_id, ts_sec = entry

                scores[vid_id]["visual_frame_matches"] += 1
                sim_val = float(sims[query_frame_index][col])
                prev_best = scores[vid_id]["frame_similarities"].get(
                    query_frame_index, -1.0
                )
                if sim_val > prev_best:
                    best_per_video[vid_id] = ts_sec
                    scores[vid_id]["frame_similarities"][
                        query_frame_index
                    ] = sim_val

            for video_id, timestamp in best_per_video.items():
                scores[video_id]["matched_visual_timestamps"].append(
                    (query_frame_index, timestamp)
                )

    # --- Perceptual hash search (fast bitwise XOR popcount over 64-bit ints) ---
    if query_phashes:
        soft_limit = settings.phash_hamming_threshold + 4
        q_int_lists: list[list[int]] = []
        for entry in query_phashes:
            if isinstance(entry, str):
                q_int_lists.append([int(entry, 16)])
            else:
                q_int_lists.append([int(h, 16) for h in entry if h])

        for video_id, cand_int_hashes in by_video.items():
            for q_idx, q_ints in enumerate(q_int_lists):
                if not q_ints:
                    continue
                best_dist = min(
                    (qi ^ ci).bit_count() for qi in q_ints for ci in cand_int_hashes
                )
                if best_dist <= settings.phash_hamming_threshold:
                    scores[video_id]["hash_matches"] += 1
                    scores[video_id]["best_hash_distances"][q_idx] = best_dist
                elif best_dist <= soft_limit and video_id in scores:
                    scores[video_id]["best_hash_distances"][q_idx] = best_dist

    return dict(scores)
