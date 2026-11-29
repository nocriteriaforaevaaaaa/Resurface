"""Temporal Network alignment of frame matches (roadmap step 3).

Copied footage keeps its time order: if query frame at t=3 s matches archive t=310 s, the query
frame at t=8 s should match archive ~315 s (or ~316 s if the repost was sped up 1.25x).
Coincidental look-alike matches are scattered in time. A Temporal Network (Tan et al., 2009;
the alignment used in the VCSL benchmark, where it beat DTW / dynamic programming by 10-14 F1
points) keeps only the longest chain of matches that moves forward in BOTH videos at a
consistent speed:

    nodes : (query frame i, archive time c, similarity s), one or a few per query frame
    edges : i1 < i2,  c1 < c2,  and the implied speed (c2-c1)/(q2-q1) within [1/MAX_SPEED, MAX_SPEED],
            with gaps of at most MAX_GAP_S seconds in the query
    path  : maximum total similarity (DAG longest path, O(n^2) on <= a few hundred nodes)

The aligned path gives a video score that ignores scattered coincidences and the copied segment
(query start/end, archive start/end) for the explanation. No training.
"""
from __future__ import annotations

from dataclasses import dataclass

MAX_SPEED = 2.0      # allow sped-up / slowed-down reposts up to 2x
MAX_GAP_S = 12.0     # max query-time gap between consecutive aligned frames
SLACK_S = 2.5        # keyframes are sparse; tolerate this much timing jitter in the archive


@dataclass
class Alignment:
    score: float = 0.0          # sum of similarities on the path
    n: int = 0                  # aligned frames
    mean: float = 0.0           # mean similarity on the path
    q_start: float = 0.0
    q_end: float = 0.0
    c_start: float = 0.0
    c_end: float = 0.0

    def to_dict(self) -> dict:
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in self.__dict__.items()}


def align(matches: list[tuple[float, float, float]], min_sim: float = 0.0) -> Alignment:
    """``matches``: (query_time, archive_time, similarity) for ONE archived video.
    Returns the best time-consistent chain."""
    nodes = sorted((q, c, s) for q, c, s in matches if s > min_sim)
    if not nodes:
        return Alignment()
    n = len(nodes)
    best = [s for _, _, s in nodes]
    prev = [-1] * n
    for j in range(n):
        qj, cj, sj = nodes[j]
        for i in range(j):
            qi, ci, _ = nodes[i]
            dq = qj - qi
            if dq <= 0 or dq > MAX_GAP_S:
                continue
            dc = cj - ci
            # forward in the archive at a plausible speed (with keyframe jitter slack)
            if dc < dq / MAX_SPEED - SLACK_S or dc > dq * MAX_SPEED + SLACK_S or dc < -SLACK_S:
                continue
            if best[i] + sj > best[j]:
                best[j] = best[i] + sj
                prev[j] = i
    end = max(range(n), key=best.__getitem__)
    path = []
    k = end
    while k != -1:
        path.append(nodes[k])
        k = prev[k]
    path.reverse()
    return Alignment(
        score=float(best[end]), n=len(path), mean=float(best[end] / len(path)),
        q_start=path[0][0], q_end=path[-1][0], c_start=path[0][1], c_end=path[-1][1],
    )


def video_score(al: Alignment, top: int = 3) -> float:
    """Score comparable to the old top-3 mean, but computed only over time-consistent frames:
    path sum divided by max(n, top), so a single isolated match scores 1/3 of its similarity."""
    if al.n == 0:
        return -1.0
    return al.score / max(al.n, top)
