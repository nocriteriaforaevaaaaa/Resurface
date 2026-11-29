"""Copy-descriptor search: "which archived videos contain THIS footage?" (roadmap steps 1, 2, 5).

Runs next to the CLIP search. For each query keyframe we embed the frame, its mirror image
and (optionally) sub-regions for picture-in-picture, search ``copy_index_<backend>.faiss``,
and score every archived video:

    frame score  = best similarity to any keyframe of the video
                   minus the mean similarity of that query frame's 20th-40th neighbours
                   (query-adaptive normalisation: generic scenes resemble everything, copies don't)
    video score  = mean of the video's 3 best frame scores (one coincidental frame is not enough)

This is exactly the scoring evaluated in scripts/bench_copy_descriptors.py; the identity
threshold (settings.copy_identity_threshold) is calibrated there on the DEV split only.

If the index file is absent (e.g. a teammate has not built it) the module returns nothing and
the pipeline behaves exactly as before.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from loguru import logger

from src.config import settings
from src.features import copy_descriptor as cd

TOPK = 200


@dataclass
class CopyEvidence:
    score: float                      # normalised video score (see module doc)
    frames_over: int                  # query frames whose normalised score clears the threshold
    pairs: list[tuple[int, float]] = field(default_factory=list)  # (query frame idx, candidate ts), best first
    via_region: bool = False          # best frame came from a sub-region crop (PiP / split screen)
    threshold: float = 1.0            # identity threshold that applies to how this score was computed
    segment: dict | None = None       # Temporal Network alignment: copied query/archive time span
    channel: str = "copy"             # "copy" (SSCD pixels) | "structure" (edge-map layout)


@lru_cache(maxsize=2)
def _load_index(backend: str):
    import faiss

    from src.storage.remote import pull

    path = cd.copy_index_path(backend)
    try:
        pull(path, tolerate_failure=True)
    except Exception as exc:  # Drive unreachable and no local copy: just run without it
        logger.warning(f"copy index pull failed: {str(exc)[:100]}")
    if not path.exists():
        logger.info(f"copy index {path.name} not found: copy-descriptor evidence disabled")
        return None
    faiss.omp_set_num_threads(1)
    return faiss.read_index(str(path))


def available() -> bool:
    return settings.copy_search_enabled and _load_index(settings.copy_descriptor) is not None


def score_videos(query_frame_paths: list[Path], query_times: list[float] | None = None) -> dict:
    """{video_id (UUID): CopyEvidence} for archived videos reached by the copy search."""
    if not settings.copy_search_enabled or not query_frame_paths:
        return {}
    index = _load_index(settings.copy_descriptor)
    if index is None:
        return {}
    import faiss
    from PIL import Image

    from src.retrieval.candidate_retrieval import _cached_repository_keyframes

    by_vec_id, _ = _cached_repository_keyframes()  # boilerplate frames already excluded
    frames = []
    for p in query_frame_paths:
        with Image.open(p) as im:
            frames.append(im.convert("RGB"))

    # (owner frame, image, is_region) for every view we search
    views: list[tuple[int, object, bool]] = [(i, f, False) for i, f in enumerate(frames)]
    best: list[dict] = [dict() for _ in frames]  # per frame, per video: (score, cand ts, via_region)
    faiss.omp_set_num_threads(1)
    _search(index, by_vec_id, [(views, False), (views, True)], best)  # straight + mirrored
    times = query_times if query_times and len(query_times) == len(frames) else [float(i) for i in range(len(frames))]
    if settings.copy_whole_frame_scoring == "tn":
        out = _aggregate_tn(best, times, settings.copy_identity_threshold)
    else:
        out = _aggregate(best, settings.copy_identity_threshold)

    mode = settings.copy_search_regions
    found = any(ev.score >= settings.copy_identity_threshold for ev in out.values())
    calibrated = settings.copy_region_threshold < 1.0
    if calibrated and (mode == "always" or (mode == "fallback" and not found)):
        regions = [(i, c, True) for i, f in enumerate(frames) for c in cd.region_crops(f)]
        _search(index, by_vec_id, [(regions, False)], best)
        out = _aggregate(best, settings.copy_region_threshold)
        found = any(ev.score >= ev.threshold for ev in out.values())

    # Structure tier: layout-only (edge-map) descriptor for restyled copies. Like region matches,
    # a structure-only match must be confirmed by SIFT geometry before it counts as identity.
    s_thr = settings.copy_structure_threshold
    if s_thr is not None and not found:
        s_index = _load_index(settings.copy_structure_backend)
        if s_index is not None:
            s_best: list[dict] = [dict() for _ in frames]
            _search(s_index, by_vec_id, [(views, False), (views, True)], s_best,
                    backend=settings.copy_structure_backend)
            s_out = _aggregate(s_best, s_thr)
            for vid, ev in s_out.items():
                ev.via_region = True          # reuse the "needs geometric confirmation" path
                ev.channel = "structure"
                if vid not in out or (ev.score - s_thr) > (out[vid].score - out[vid].threshold):
                    out[vid] = ev
    return out


def _search(index, by_vec_id, batches, best: list[dict], backend: str | None = None) -> None:
    for items, flip in batches:
        if not items:
            continue
        q = cd.embed([im for _, im, _ in items], backend or settings.copy_descriptor, flip=flip)
        S, I = index.search(q.astype(np.float32), TOPK)
        for k, (owner, _im, is_region) in enumerate(items):
            bg = float(S[k, 20:40].mean())
            for s, vec in zip(S[k], I[k]):
                entry = by_vec_id.get(int(vec))
                if entry is None:
                    continue
                vid, ts = entry
                sc = float(s) - bg
                if sc > best[owner].get(vid, (-9.0,))[0]:
                    best[owner][vid] = (sc, float(ts), is_region)

def _aggregate(best: list[dict], thr: float) -> dict:
    per_video: dict = defaultdict(list)
    for fi, d in enumerate(best):
        for vid, (sc, ts, reg) in d.items():
            per_video[vid].append((sc, fi, ts, reg))
    out = {}
    for vid, lst in per_video.items():
        lst.sort(reverse=True)
        out[vid] = CopyEvidence(
            score=float(np.mean([x[0] for x in lst[:3]])),
            frames_over=sum(x[0] >= thr for x in lst),
            pairs=[(fi, ts) for _, fi, ts, _ in lst[:8]],
            via_region=any(x[3] for x in lst[:3]),  # the score relies on a region crop
            threshold=thr,
        )
    return out


def _aggregate_tn(best: list[dict], times: list[float], thr: float) -> dict:
    """Temporal Network video scores: only time-consistent chains of frame matches count."""
    from src.retrieval import temporal_network as tn

    per_video: dict = defaultdict(list)
    for fi, d in enumerate(best):
        for vid, (sc, ts, reg) in d.items():
            per_video[vid].append((fi, sc, ts))
    out = {}
    for vid, lst in per_video.items():
        al = tn.align([(times[fi], ts, sc) for fi, sc, ts in lst], min_sim=0.0)
        ranked = sorted(lst, key=lambda x: -x[1])
        out[vid] = CopyEvidence(
            score=tn.video_score(al),
            frames_over=sum(sc >= thr for _, sc, _ in lst),
            pairs=[(fi, ts) for fi, _, ts in ranked[:8]],
            via_region=False,
            threshold=thr,
            segment=al.to_dict() if al.n >= 2 else None,
        )
    return out


def top_videos(evidence: dict, n: int) -> list:
    return sorted(evidence, key=lambda v: evidence[v].score, reverse=True)[:n]
