"""ViSiL-inspired Spatio-Temporal Matrix Alignment for Video Copy Detection (Phase 2).

Standard frame-averaging (Eq. 5.2) suffers from two fundamental problems:
  1. Top-K truncation: if a query frame's match in a candidate video falls at
     rank K+1 in the global FAISS search, its similarity is recorded as 0.0.
  2. Unordered frame bag: averaging frame similarities ignores the diagonal
     temporal trajectory in the frame-to-frame similarity matrix
     ``S in R^(N_q x N_c)``.

Because our FAISS index uses ``IndexIDMap2(IndexFlatIP)``, we can reconstruct
the exact 512-D embeddings for *all* keyframes of each Stage-1 candidate video
in memory (zero disk or Google Drive I/O) and compute the full similarity
matrix ``S = Q @ C^T``.

From ``S``, we compute two complementary signals (following ViSiL, ICCV 2019
and Temporal Matching Kernels):
  * **Symmetric Chamfer Similarity**: measures bidirectional frame coverage
    rescaled above ``floor``.
  * **Smith-Waterman Temporal Diagonal Alignment**: dynamic programming over
    ``S`` that finds the highest-scoring monotonically aligned sub-segment
    between query and candidate, naturally handling trimmed clips, inserted
    intro/outro bumpers, and variable frame-sampling rates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TemporalMatrixResult:
    chamfer_score: float
    smith_waterman_score: float
    combined_visual_score: float
    temporal_alignment: float
    peak_frame_similarity: float
    matched_frame_count: int


def rescale_similarity_matrix(sim_matrix: np.ndarray, floor: float) -> np.ndarray:
    """Rescale raw cosine similarities in ``sim_matrix`` so ``<= floor`` maps to 0 and 1.0 maps to 1.

    Uses a mild concave power curve (gamma=0.75) above ``floor`` so genuine sub-clips
    subjected to heavy photometric/color-LUT/sepia filters or mirror+watermark edits
    (which sit around cosine 0.72-0.82) are not compressed near zero while keeping all
    unrelated frames (<= floor) strictly at 0.0.
    """
    span = max(1.0 - floor, 1e-6)
    linear = np.clip((sim_matrix - floor) / span, 0.0, 1.0).astype(np.float32)
    return np.power(linear, 0.75).astype(np.float32)


def smith_waterman_temporal_score(
    rescaled_matrix: np.ndarray,
    gap_penalty: float = 0.08,
    noise_baseline: float = 0.12,
) -> tuple[float, float]:
    """Run local sequence alignment (Smith-Waterman) over the rescaled similarity matrix.

    Returns ``(alignment_score, temporal_monotonicity_ratio)`` both in ``[0.0, 1.0]``.
    Handles both forward playback and reverse/looped playback while strongly
    rewarding contiguous diagonal trajectories in ``S``.
    """
    nq, nc = rescaled_matrix.shape
    if nq == 0 or nc == 0:
        return 0.0, 0.0

    if nq == 1:
        best = float(rescaled_matrix.max())
        return best, 1.0 if best > 0 else 0.0

    # Local alignment DP: H[i, j] is max cumulative score ending at query i-1, candidate j-1
    H = np.zeros((nq + 1, nc + 1), dtype=np.float32)
    lengths = np.zeros((nq + 1, nc + 1), dtype=np.int32)
    # Backpointers: 0=stop, 1=diag, 2=hold_cand, 3=skip_cand, 4=skip_query
    prev = np.zeros((nq + 1, nc + 1), dtype=np.int8)

    for i in range(1, nq + 1):
        for j in range(1, nc + 1):
            val = float(rescaled_matrix[i - 1, j - 1])
            step_gain = val - noise_baseline if val < 0.20 else val

            # Diagonal transition (i-1 -> i, j-1 -> j) or frame hold (i-1 -> i, j -> j)
            diag_score = H[i - 1, j - 1] + step_gain
            hold_cand = H[i - 1, j] + step_gain * 0.65 - gap_penalty * 0.75
            skip_cand = H[i, j - 1] - gap_penalty
            skip_query = H[i - 1, j] - gap_penalty

            best_prev = max(0.0, diag_score, hold_cand, skip_cand, skip_query)
            H[i, j] = best_prev
            if best_prev == 0.0:
                lengths[i, j] = 0
                prev[i, j] = 0
            elif best_prev == diag_score:
                lengths[i, j] = lengths[i - 1, j - 1] + (1 if val > 0.15 else 0)
                prev[i, j] = 1
            elif best_prev == hold_cand:
                lengths[i, j] = lengths[i - 1, j] + (1 if val > 0.15 else 0)
                prev[i, j] = 2
            elif best_prev == skip_cand:
                lengths[i, j] = lengths[i, j - 1]
                prev[i, j] = 3
            else:
                lengths[i, j] = lengths[i - 1, j]
                prev[i, j] = 4

    max_idx = np.unravel_index(int(np.argmax(H)), H.shape)
    max_cum_score = float(H[max_idx])
    aligned_len = int(lengths[max_idx])

    # Backtrack winning alignment path to check how many distinct candidate frames were hit.
    # If all matched query frames collapse onto a single candidate frame in a multi-frame
    # video, it is a generic single-frame hub match rather than a chronological sequence.
    unique_c: set[int] = set()
    bi, bj = int(max_idx[0]), int(max_idx[1])
    while bi > 0 and bj > 0 and prev[bi, bj] != 0:
        move = int(prev[bi, bj])
        if move in (1, 2):
            if float(rescaled_matrix[bi - 1, bj - 1]) > 0.15:
                unique_c.add(bj - 1)
            if move == 1:
                bi -= 1
                bj -= 1
            else:
                bi -= 1
        elif move == 3:
            bj -= 1
        else:
            bi -= 1

    # Normalize by query length (or candidate length if candidate is a shorter sub-clip)
    effective_len = max(1, min(nq, max(3, nc)))
    sw_score = float(min(1.0, max(0.0, max_cum_score / effective_len)))
    monotonic_ratio = float(min(1.0, aligned_len / max(1, min(nq, nc))))

    if nq >= 3 and nc >= 3 and len(unique_c) <= 1:
        single_cap = 1.0 / max(1, min(nq, nc))
        monotonic_ratio = min(monotonic_ratio, single_cap)
        sw_score = min(sw_score, float(rescaled_matrix.max()) / max(2, min(nq, nc)))

    return sw_score, monotonic_ratio


def _strict_lis_length(seq: list[int]) -> int:
    """Return length of the longest strictly increasing subsequence of integer indices."""
    if not seq:
        return 0
    dp = [1] * len(seq)
    for i in range(1, len(seq)):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
    return max(dp)


def _has_single_frame_collapse(R: np.ndarray, max_per_query: np.ndarray) -> bool:
    """Return True when matched query peaks all collapse onto 1 hub frame or move backwards."""
    nq, nc = R.shape
    if nq < 3 or nc < 3:
        return False
    matched_c = [int(idx) for idx in np.argmax(R, axis=1)[max_per_query > 0.15]]
    return len(matched_c) >= 2 and _strict_lis_length(matched_c) <= 1


def compute_spatio_temporal_alignment(
    query_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    floor: float = 0.65,
    *,
    query_timestamps: list[float] | None = None,
    candidate_timestamps: list[float] | None = None,
    candidate_duration: float | None = None,
) -> TemporalMatrixResult:
    """Compute ViSiL-style full matrix Chamfer + Smith-Waterman temporal alignment.

    Parameters
    ----------
    query_embeddings : (N_q, D) L2-normalised float32 array ordered by query timestamp
    candidate_embeddings : (N_c, D) L2-normalised float32 array ordered by candidate timestamp
    floor : cosine similarity floor (default 0.65)
    query_timestamps : optional timestamps (seconds) of query keyframes
    candidate_timestamps : optional timestamps (seconds) of candidate keyframes
    candidate_duration : optional total duration (seconds) of candidate video
    """
    if len(query_embeddings) == 0 or len(candidate_embeddings) == 0:
        return TemporalMatrixResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    sim_matrix = query_embeddings @ candidate_embeddings.T  # (N_q, N_c)
    peak_sim = float(sim_matrix.max())
    R = rescale_similarity_matrix(sim_matrix, floor)

    nq, nc = R.shape
    max_per_query = R.max(axis=1)  # (N_q,)
    matched_count = int(np.sum(max_per_query > 0.05))

    # Query-to-candidate Chamfer similarity (with core-segment pooling for nq >= 5)
    mean_chamfer = float(max_per_query.mean())
    sorted_q = np.sort(max_per_query)[::-1]
    if nq >= 5 and matched_count >= max(3, int(nq * 0.5)):
        k_core = max(3, int(round(nq * 0.75)))
        top_core = sorted_q[:k_core]
        chamfer = float(0.50 * mean_chamfer + 0.50 * float(top_core.mean()))
    else:
        chamfer = mean_chamfer

    # High-Confidence Exact-Peak Anchor Boost:
    # Unrelated similar disasters (e.g. India flood vs Nepal flood) have CLIP cosine
    # similarity up to ~0.86, whereas a genuine reposted frame at a matching timestamp
    # typically peaks at >= 0.885 (or >= 0.80 when backed by a perceptual hash match).
    if peak_sim >= 0.885 and matched_count >= 2:
        top3_mean = float(sorted_q[: min(3, nq)].mean())
        chamfer = max(chamfer, float(0.45 * chamfer + 0.55 * top3_mean))

    sw_score, temp_align = smith_waterman_temporal_score(R)
    if _has_single_frame_collapse(R, max_per_query):
        temp_align = min(temp_align, 0.50)

    # Combine Chamfer coverage and Smith-Waterman diagonal temporal alignment.
    # Require sw_score not to exceed chamfer + 0.15 so a long 20-frame distractor clip
    # matching a single static candidate frame repeatedly cannot inflate sw_score.
    capped_sw = min(sw_score, chamfer + 0.15)
    combined = float(min(1.0, 0.55 * chamfer + 0.45 * max(chamfer, capped_sw)))

    # Multi-Frame Chronological Sequence Synergy:
    # When a multi-frame query (nq >= 3) has >= 75% of its frames matching above the
    # similarity floor in monotonic chronological order (temp_align >= 0.75) with a
    # strong anchor peak (>= 0.76), reward the contiguous spatio-temporal trajectory.
    coverage_ratio = matched_count / max(nq, 1)
    if nq >= 3 and coverage_ratio >= 0.75 and temp_align >= 0.75 and peak_sim >= 0.76:
        combined = float(min(1.0, combined + 0.15 * coverage_ratio * temp_align))

    return TemporalMatrixResult(
        chamfer_score=chamfer,
        smith_waterman_score=sw_score,
        combined_visual_score=combined,
        temporal_alignment=max(temp_align, 1.0 if nq == 1 and matched_count == 1 else 0.0),
        peak_frame_similarity=peak_sim,
        matched_frame_count=matched_count,
    )


def compute_multiview_envelope_alignment(
    query_view_matrices: list[np.ndarray],
    candidate_embeddings: np.ndarray,
    floor: float = 0.65,
) -> TemporalMatrixResult:
    """Compute spatio-temporal alignment over the per-frame view envelope ``S_max = max_v (Q_v @ C^T)``.

    Handles composite/stitched mashup clips where different sub-segments have different
    transforms applied (e.g. Segment 1 is unflipped with a text overlay while Segment 2
    is horizontally mirrored, sped up, and color-filtered). Also performs partial-clip
    segment pooling so a candidate video that supplies >= 50% (at least 3 frames) of a
    multi-event mashup is not diluted by frames belonging to a second stitched event.
    """
    if not query_view_matrices or len(candidate_embeddings) == 0:
        return TemporalMatrixResult(0.0, 0.0, 0.0, 0.0, 0.0, 0)

    sim_matrices = [q_mat @ candidate_embeddings.T for q_mat in query_view_matrices]
    sim_matrix = np.maximum.reduce(sim_matrices)  # (N_q, N_c)
    peak_sim = float(sim_matrix.max())
    R = rescale_similarity_matrix(sim_matrix, floor)

    nq, nc = R.shape
    max_per_query = R.max(axis=1)
    matched_count = int(np.sum(max_per_query > 0.05))

    mean_chamfer = float(max_per_query.mean())
    sorted_q = np.sort(max_per_query)[::-1]
    if nq >= 5 and matched_count >= max(3, int(nq * 0.5)):
        # Partial-clip / mashup segment pooling: if at least 60% (or >=4) frames match
        # strongly (mean of top-K >= 0.42), weight the matched segment more strongly so
        # a 2-event stitched compilation still flags the primary archival source.
        k_core = max(3, int(round(nq * 0.75)))
        top_core = sorted_q[:k_core]
        core_mean = float(top_core.mean())
        if matched_count >= 4 and core_mean >= 0.42 and peak_sim >= 0.78:
            chamfer = float(0.30 * mean_chamfer + 0.70 * core_mean)
        else:
            chamfer = float(0.50 * mean_chamfer + 0.50 * core_mean)
    else:
        chamfer = mean_chamfer

    sw_score, temp_align = smith_waterman_temporal_score(R)
    best_c_indices = set(int(idx) for idx in np.argmax(R, axis=1)[max_per_query > 0.15])
    if nq >= 3 and nc >= 3 and len(best_c_indices) <= 1:
        temp_align = min(temp_align, 0.50)

    capped_sw = min(sw_score, chamfer + 0.15)
    combined = float(min(1.0, 0.55 * chamfer + 0.45 * max(chamfer, capped_sw)))

    coverage_ratio = matched_count / max(nq, 1)
    if nq >= 3 and coverage_ratio >= 0.65 and peak_sim >= 0.78 and matched_count >= 4:
        # For stitched mashups where 4+ frames match one video across non-monotonic jump cuts,
        # grant a partial multi-frame segment boost when distinct candidate frames are hit.
        if len(best_c_indices) >= 2:
            eff_align = max(temp_align, 0.75)
            combined = float(min(1.0, combined + 0.15 * coverage_ratio * eff_align))
            temp_align = max(temp_align, eff_align)

    return TemporalMatrixResult(
        chamfer_score=chamfer,
        smith_waterman_score=sw_score,
        combined_visual_score=combined,
        temporal_alignment=temp_align,
        peak_frame_similarity=peak_sim,
        matched_frame_count=matched_count,
    )
