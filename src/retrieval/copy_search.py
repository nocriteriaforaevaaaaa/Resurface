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


@lru_cache(maxsize=4)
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


def sample_frames(video_path: Path, every_s: float = 1.0, max_frames: int = 32):
    """(PIL frames, times) sampled exactly like scripts/bench_copy_descriptors.py (1 fps, <= 32
    frames, evenly thinned for long clips). The copy thresholds were calibrated on this sampling,
    so the live search must use it too (scene keyframes are fewer and give lower scores)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = n / fps if fps else 0
    ts = list(np.arange(0.5, max(dur - 0.25, 0.6), every_s))
    if len(ts) > max_frames:
        ts = list(np.linspace(ts[0], ts[-1], max_frames))
    frames, times = [], []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            times.append(float(t))
    cap.release()
    return frames, times


def score_videos(frames: list, query_times: list[float] | None = None, *, index=None, by_vec_id=None) -> dict:
    """{video_id (UUID): CopyEvidence} for archived videos reached by the copy search.
    ``frames``: PIL images from sample_frames (pair indices refer to this list)."""
    if not settings.copy_search_enabled or not frames:
        return {}
    if index is None:
        index = _load_index(settings.copy_descriptor)
    if index is None:
        return {}

    if by_vec_id is None:
        from src.retrieval.candidate_retrieval import _cached_repository_keyframes

        by_vec_id, _ = _cached_repository_keyframes()  # boilerplate frames already excluded

    # (owner frame, image, is_region) for every view we search
    views: list[tuple[int, object, bool]] = [(i, f, False) for i, f in enumerate(frames)]
    best: list[dict] = [dict() for _ in frames]  # per frame, per video: (score, cand ts, via_region)
    _search(index, by_vec_id, [(views, False), (views, True)], best)  # straight + mirrored
    times = query_times if query_times and len(query_times) == len(frames) else [float(i) for i in range(len(frames))]
    if settings.copy_whole_frame_scoring == "tn":
        out = _aggregate_tn(best, times, settings.copy_identity_threshold)
    else:
        out = _aggregate(best, settings.copy_identity_threshold, times)

    mode = settings.copy_search_regions
    found = any(ev.score >= settings.copy_identity_threshold for ev in out.values())
    calibrated = settings.copy_region_threshold < 1.0
    if calibrated and (mode == "always" or (mode == "fallback" and not found)):
        regions = [(i, c, True) for i, f in enumerate(frames) for c in cd.region_crops(f)]
        _search(index, by_vec_id, [(regions, False)], best)
        out = _aggregate(best, settings.copy_region_threshold, times)
        found = any(ev.score >= ev.threshold for ev in out.values())

    return out


def _search(index, by_vec_id, batches, best: list[dict], backend: str | None = None) -> None:
    import faiss

    for items, flip in batches:
        if not items:
            continue
        q = cd.embed([im for _, im, _ in items], backend or settings.copy_descriptor, flip=flip)
        # On Linux the neural model and FAISS can share an OpenMP runtime.
        # Restrict just the small index search, not the next image batch.
        threads = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(1)
            S, I = index.search(q.astype(np.float32), TOPK)
        finally:
            faiss.omp_set_num_threads(threads)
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

def _aggregate(best: list[dict], thr: float, times: list[float] | None = None) -> dict:
    from src.retrieval import temporal_network as tn

    per_video: dict = defaultdict(list)
    for fi, d in enumerate(best):
        for vid, (sc, ts, reg) in d.items():
            per_video[vid].append((sc, fi, ts, reg))
    out = {}
    for vid, lst in per_video.items():
        lst.sort(reverse=True)
        # Recover an ordered, time-consistent segment even for region/PiP hits:
        # scattered region hits must not be reported as a copied segment, but a
        # consistent chain (the PiP case) must carry its span downstream so the
        # geometric verifier and repository search do not discard it.
        qtimes = times or [float(fi) for fi in range(len(best))]
        al = tn.align([(qtimes[fi], ts, sc) for _, fi, ts, _ in lst], min_sim=0.0)
        out[vid] = CopyEvidence(
            score=float(np.mean([x[0] for x in lst[:3]])),
            frames_over=sum(x[0] >= thr for x in lst),
            pairs=[(fi, ts) for _, fi, ts, _ in lst[:8]],
            via_region=any(x[3] for x in lst[:3]),  # the score relies on a region crop
            threshold=thr,
            segment=al.to_dict() if al.n >= 2 else None,
        )
    return out


def _aggregate_tn(best: list[dict], times: list[float], thr: float) -> dict:
    """Temporal Network video scores: only time-consistent chains of frame matches count."""
    from src.retrieval import temporal_network as tn

    per_video: dict = defaultdict(list)
    for fi, d in enumerate(best):
        for vid, (sc, ts, reg) in d.items():
            per_video[vid].append((fi, sc, ts, reg))
    out = {}
    for vid, lst in per_video.items():
        al = tn.align([(times[fi], ts, sc) for fi, sc, ts, _ in lst], min_sim=0.0)
        ranked = sorted(lst, key=lambda x: -x[1])
        out[vid] = CopyEvidence(
            score=tn.video_score(al),
            frames_over=sum(sc >= thr for _, sc, _, _ in lst),
            pairs=[(fi, ts) for fi, _, ts, _ in ranked[:8]],
            via_region=any(reg for _, _, _, reg in ranked[:3]),
            threshold=thr,
            segment=al.to_dict() if al.n >= 2 else None,
        )
    return out


def structure_hint(frames: list):
    """(video_id, score, segment) of the best layout-only (edge-map) match, or None.

    For restyled copies (cartoon / painterly / AI-filter looks) that the pixel descriptor and SIFT
    cannot prove. Used only as a human-review hint, never as identity evidence."""
    thr = settings.copy_structure_hint_threshold
    if thr is None or not frames:
        return None
    index = _load_index(settings.copy_structure_backend)
    if index is None:
        return None
    from src.retrieval.candidate_retrieval import _cached_repository_keyframes

    by_vec_id, _ = _cached_repository_keyframes()
    views = [(i, f, False) for i, f in enumerate(frames)]
    best: list[dict] = [dict() for _ in frames]
    _search(index, by_vec_id, [(views, False), (views, True)], best, backend=settings.copy_structure_backend)
    out = _aggregate(best, thr)
    if not out:
        return None
    vid = max(out, key=lambda v: out[v].score)
    if out[vid].score < thr:
        return None
    agree = settings.copy_hint_agree_backend
    if agree:  # a second, independently trained channel must name the same video
        a_index = _load_index(agree)
        if a_index is None:
            return None
        a_best: list[dict] = [dict() for _ in frames]
        _search(a_index, by_vec_id, [(views, False), (views, True)], a_best, backend=agree)
        a_out = _aggregate(a_best, 1.0)
        if not a_out or max(a_out, key=lambda v: a_out[v].score) != vid:
            return None
    return vid, out[vid].score, out[vid].pairs


def top_videos(evidence: dict, n: int) -> list:
    return sorted(evidence, key=lambda v: evidence[v].score, reverse=True)[:n]
