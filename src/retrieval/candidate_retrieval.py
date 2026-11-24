"""Two-stage candidate retrieval (Section 5.10)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import settings
from src.db.models import Keyframe
from src.features.phash import min_hamming_distance
from src.indexing.faiss_index import search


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

    # --- FAISS visual search ---
    if len(query_embeddings):
        sims, ids = search(index, query_embeddings, settings.faiss_top_k)
        flat_ids = {
            int(i) for row in ids for i in row if i != -1
        }
        if flat_ids:
            rows = (
                db.execute(select(Keyframe).where(Keyframe.faiss_vector_id.in_(flat_ids)))
                .scalars()
                .all()
            )
            by_vector_id = {
                int(kf.faiss_vector_id): kf
                for kf in rows
                if kf.faiss_vector_id is not None
            }

            for query_frame_index, row in enumerate(ids):
                best_per_video: dict = {}
                for col, vector_id in enumerate(row):
                    if int(vector_id) == -1:
                        continue
                    kf = by_vector_id.get(int(vector_id))
                    if kf is None:
                        continue

                    scores[kf.video_id]["visual_frame_matches"] += 1
                    sim_val = float(sims[query_frame_index][col])
                    prev_best = scores[kf.video_id]["frame_similarities"].get(
                        query_frame_index, -1.0
                    )
                    if sim_val > prev_best:
                        best_per_video[kf.video_id] = float(kf.timestamp_seconds)
                        scores[kf.video_id]["frame_similarities"][
                            query_frame_index
                        ] = sim_val

                for video_id, timestamp in best_per_video.items():
                    scores[video_id]["matched_visual_timestamps"].append(
                        (query_frame_index, timestamp)
                    )

    # --- Perceptual hash search (multi-view Hamming with soft distance tracking) ---
    if query_phashes:
        all_keyframes = (
            db.execute(select(Keyframe).where(Keyframe.phash.is_not(None)))
            .scalars()
            .all()
        )
        # Group candidate keyframes by video_id so each query frame is counted at most once per video
        by_video: dict = defaultdict(list)
        for kf in all_keyframes:
            if kf.phash:
                by_video[kf.video_id].append(kf.phash)

        soft_limit = settings.phash_hamming_threshold + 4  # allow soft credit near threshold
        for video_id, cand_hashes in by_video.items():
            for q_idx, query_hash_entry in enumerate(query_phashes):
                best_dist = min(
                    min_hamming_distance(query_hash_entry, ch) for ch in cand_hashes
                )
                if best_dist <= settings.phash_hamming_threshold:
                    scores[video_id]["hash_matches"] += 1
                    scores[video_id]["best_hash_distances"][q_idx] = best_dist
                elif best_dist <= soft_limit and video_id in scores:
                    # Only record soft hash distance if candidate already has visual or hash signal
                    scores[video_id]["best_hash_distances"][q_idx] = best_dist

    return dict(scores)
