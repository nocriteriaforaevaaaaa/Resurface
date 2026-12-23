"""End-to-end query pipeline (Figure 5.1).

This module is the reusable core behind both the CLI and the web UI.  It takes a
`query_posts` row, normalises the uploaded video, extracts multimodal features,
retrieves candidates from the shared FAISS index, reranks them, extracts the
claim, and stores a final decision.

The API runs this function in a background task after `POST /queries`; the CLI
(`scripts/run_query_pipeline.py`) remains a thin wrapper for batch/manual use.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from PIL import Image
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, selectinload

from src.config import settings
from src.db.models import (
    Decision,
    DecisionLabel,
    ProcessingStatus,
    QueryKeyframe,
    QueryOcrResult,
    QueryPost,
    QueryTranscript,
    RetrievalCandidate,
    Video,
)
from src.db.session import SessionLocal
from src.features import ocr as ocr_module
from src.features import whisper_asr
from src.features.dinov2_vlm import (
    analyze_query_visual_semantics,
    compute_dinov2_structural_similarity,
)
from src.features.openclip_embed import embed_images, embed_images_views
from src.features.phash import (
    compute_phash,
    compute_phash_variants,
    crop_panel_image,
    detect_split_panels,
)
from src.indexing.faiss_index import (
    INDEX_PATH,
    load_or_create_index,
    reconstruct_vectors,
)
from src.preprocessing import ffmpeg_utils
from src.preprocessing.keyframes import extract_keyframes
from src.retrieval.boilerplate import boilerplate_vector_ids
from src.retrieval import audio_search, copy_search
from src.retrieval.candidate_retrieval import stage1_fast_candidates
from src.retrieval.reranking import (
    RerankScores,
    check_temporal_consistency,
    get_active_weights,
    metadata_score,
    soft_hash_similarity_score,
    temporal_alignment_ratio,
    visual_similarity_score,
)
from src.retrieval.temporal_matrix import compute_spatio_temporal_alignment
from src.retrieval.text_similarity import build_nlp_evidence, text_similarity, token_set
from src.storage.remote import pull
from src.verification.claim_extraction import extract_claim
from src.verification.decision_logic import EvidenceReport, decide, has_copy_identity_evidence
from src.verification.geometric import GeoResult, verify_candidate
from src.verification.entailment import evaluate_cross_modal_entailment
from src.verification.forensics import analyze_forensics

MAX_OCR_FRAMES_PER_QUERY = 2


def _geo_pairs(
    query_emb: np.ndarray,
    cand: list[tuple[np.ndarray, float]],
    query_imgs: list,
    limit: int = 8,
) -> list[tuple[int, float]]:
    """(query_frame_index, candidate_timestamp) pairs to check geometrically, most similar first.
    Each query frame contributes its best-matching candidate frame, so pairs cover the clip."""
    if not cand or not len(query_emb):
        return []
    mat = np.stack([v for v, _ in cand])
    sims = query_emb @ mat.T
    best = [(float(sims[q].max()), q, cand[int(sims[q].argmax())][1]) for q in range(sims.shape[0])
            if q < len(query_imgs) and query_imgs[q] is not None]
    best.sort(reverse=True)
    return [(q, ts) for _, q, ts in best[:limit]]


def _provenance(index, *, dino_ran: bool, geo_ran: bool, copy_ran: bool = False) -> dict:
    """What this answer was computed against, so two teammates' results can be compared."""
    import hashlib

    def _digest(path: Path) -> str | None:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        except OSError:
            return None

    from src.retrieval.boilerplate import BOILERPLATE_PATH

    return {
        "index_vectors": int(index.ntotal) if index is not None else 0,
        "index_sha256": _digest(INDEX_PATH),
        "boilerplate_frames_suppressed": len(boilerplate_vector_ids()),
        "boilerplate_sha256": _digest(BOILERPLATE_PATH) if settings.suppress_boilerplate_frames else None,
        "dinov2_ran": dino_ran,
        "geometric_verification_ran": geo_ran,
        "copy_descriptor": settings.copy_descriptor if copy_ran else None,
        "copy_identity_threshold": settings.copy_identity_threshold if copy_ran else None,
        "copy_regions": settings.copy_search_regions if copy_ran else None,
    }


def _match_timing(
    *,
    verified_match: bool,
    copy_evidence: dict | None,
    geometric: dict | None,
    retrieval_matches=None,
    query_timestamps: list[float] | None = None,
    geometric_rejected: bool = False,
) -> dict | None:
    """Summarise already-computed submitted/archive timing evidence for an accepted match.

    This is pass-through only: it does not change retrieval, ranking, scores, or match
    acceptance. A continuous span is reported only for a copy-descriptor temporal-network
    segment with at least two aligned frames. Verified geometric pairs are reported as a
    pair range (or individual points), never inflated into a continuous span.
    """
    if not verified_match:
        return None
    query_timestamps = query_timestamps or []

    def _num(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if number == number and number not in (float("inf"), float("-inf")) else None

    copy_evidence = copy_evidence or {}
    geometric = geometric or {}
    geo_verified = bool(geometric.get("verified"))
    span = None
    pair_range = None
    points_by_key: dict[tuple[float, float], dict] = {}

    def _add_point(query_ts, archive_ts, source: str) -> None:
        q = _num(query_ts)
        a = _num(archive_ts)
        if q is None or a is None:
            return
        key = (round(q, 3), round(a, 3))
        if key not in points_by_key:
            points_by_key[key] = {
                "query_ts": round(q, 3),
                "archive_ts": round(a, 3),
                "source": source,
            }

    copy_score = _num(copy_evidence.get("score"))
    copy_threshold = _num(copy_evidence.get("threshold"))
    copy_accepted = (
        copy_score is not None
        and copy_threshold is not None
        and copy_score >= copy_threshold
        and not geometric_rejected
        and (not copy_evidence.get("needs_geometric_confirmation") or geo_verified)
    )
    if copy_accepted:
        segment = copy_evidence.get("aligned_segment") or {}
        q_start, q_end = _num(segment.get("q_start")), _num(segment.get("q_end"))
        c_start, c_end = _num(segment.get("c_start")), _num(segment.get("c_end"))
        aligned_frames = _num(segment.get("n"))
        if (
            None not in (q_start, q_end, c_start, c_end)
            and q_end >= q_start
            and c_end >= c_start
            and aligned_frames is not None
            and aligned_frames >= 2
        ):
            span = {
                "query_start_s": round(q_start, 3),
                "query_end_s": round(q_end, 3),
                "archive_start_s": round(c_start, 3),
                "archive_end_s": round(c_end, 3),
                "aligned_frames": int(aligned_frames),
                "basis": "copy_temporal_network",
            }
        for point in copy_evidence.get("matched_points") or []:
            if isinstance(point, dict):
                _add_point(point.get("query_ts"), point.get("archive_ts"), "copy_descriptor")

    geo_pairs: list[tuple[float, float]] = []
    if geo_verified:
        for pair in geometric.get("passed_pairs") or []:
            if not isinstance(pair, dict):
                continue
            q, a = _num(pair.get("query_ts")), _num(pair.get("candidate_ts"))
            if q is None or a is None:
                continue
            geo_pairs.append((q, a))
            _add_point(q, a, "geometric")
        if len(geo_pairs) >= 2:
            pair_range = {
                "query_start_s": round(min(q for q, _ in geo_pairs), 3),
                "query_end_s": round(max(q for q, _ in geo_pairs), 3),
                "archive_start_s": round(min(a for _, a in geo_pairs), 3),
                "archive_end_s": round(max(a for _, a in geo_pairs), 3),
                "pair_count": len(geo_pairs),
                "basis": "geometric_passed_pairs",
            }

    for match in retrieval_matches or []:
        try:
            if isinstance(match, dict):
                q_ts = _num(match.get("query_ts"))
                a_ts = _num(match.get("archive_ts", match.get("candidate_ts")))
                q_index = match.get("query_frame_index", match.get("query_frame"))
            else:
                q_index, a_ts_raw = match[0], match[1]
                q_ts = None
                a_ts = _num(a_ts_raw)
        except (IndexError, TypeError):
            continue
        if q_ts is None:
            try:
                q_index_int = int(q_index)
            except (TypeError, ValueError):
                continue
            if not (0 <= q_index_int < len(query_timestamps)):
                continue
            q_ts = _num(query_timestamps[q_index_int])
        _add_point(q_ts, a_ts, "visual_retrieval")

    points = sorted(points_by_key.values(), key=lambda p: (p["query_ts"], p["archive_ts"]))
    return {"span": span, "pair_range": pair_range, "points": points}


def _reset_query_artifacts(db: Session, query_id: uuid.UUID) -> None:
    """Remove previous decision/candidate rows while keeping extracted keyframes/ASR/OCR."""
    db.query(Decision).filter_by(query_id=query_id).delete(synchronize_session=False)
    db.query(RetrievalCandidate).filter_by(query_id=query_id).delete(
        synchronize_session=False
    )
    db.commit()


def _score_track_for_candidate(
    *,
    track_frame_paths: list[Path],
    track_view_matrices: list[np.ndarray],
    track_embeddings: np.ndarray,
    signal: dict | None,
    n_query_frames: int,
    query_timestamps: list[float],
    cand_matrix: np.ndarray | None,
    cand_timestamps: list[float],
    cand_duration: float | None,
    cand_frame_paths: list[Path],
) -> tuple[float, float, float, int, int, float | None, bool]:
    """Compute (visual_score, hash_score, temp_align, hash_matches, vf_matches, dino, temp_ok) for one query track."""
    sig = signal or {
        "frame_similarities": {},
        "hash_matches": 0,
        "best_hash_distances": {},
        "visual_frame_matches": 0,
        "matched_visual_timestamps": [],
    }
    stage1_visual = visual_similarity_score(
        sig["frame_similarities"],
        n_query_frames,
        settings.visual_similarity_floor,
    )

    if cand_matrix is not None and len(track_embeddings) > 0:
        best_matrix_vis = 0.0
        matrix_temp_align = 0.0
        view_list = [
            q_mat for q_mat in (track_view_matrices or [track_embeddings])
            if len(q_mat) == len(track_embeddings)
        ]
        for q_mat in view_list:
            st_res = compute_spatio_temporal_alignment(
                q_mat,
                cand_matrix,
                floor=settings.visual_similarity_floor,
                query_timestamps=query_timestamps,
                candidate_timestamps=cand_timestamps,
                candidate_duration=cand_duration,
            )
            if st_res.combined_visual_score > best_matrix_vis:
                best_matrix_vis = st_res.combined_visual_score
            if st_res.temporal_alignment > matrix_temp_align:
                matrix_temp_align = st_res.temporal_alignment

        if len(view_list) > 1:
            from src.retrieval.temporal_matrix import compute_multiview_envelope_alignment

            st_env = compute_multiview_envelope_alignment(
                view_list,
                cand_matrix,
                floor=settings.visual_similarity_floor,
            )
            if st_env.combined_visual_score > best_matrix_vis:
                best_matrix_vis = st_env.combined_visual_score
            if st_env.temporal_alignment > matrix_temp_align:
                matrix_temp_align = st_env.temporal_alignment

        visual_score = max(stage1_visual, best_matrix_vis)
    else:
        visual_score = stage1_visual
        matrix_temp_align = 0.0

    dino_score = compute_dinov2_structural_similarity(track_frame_paths, cand_frame_paths)
    if dino_score is not None:
        visual_score = float(0.75 * visual_score + 0.25 * dino_score)

    hash_score = soft_hash_similarity_score(
        sig["hash_matches"],
        sig.get("best_hash_distances"),
        max(n_query_frames, 1),
        settings.phash_hamming_threshold,
    )
    matched_timestamps = sorted(
        sig.get("matched_visual_timestamps", []), key=lambda item: item[0]
    )
    ordered_ts = [timestamp for _, timestamp in matched_timestamps]
    temp_align = max(temporal_alignment_ratio(ordered_ts), matrix_temp_align)
    temp_ok = check_temporal_consistency(ordered_ts) or (temp_align >= 0.70)
    return (
        visual_score,
        hash_score,
        temp_align,
        int(sig["hash_matches"]),
        int(sig["visual_frame_matches"]),
        dino_score,
        temp_ok,
    )


def _extract_split_panel_tracks(
    query_id: uuid.UUID,
    kf_paths: list[Path],
    output_dir: Path | None = None,
) -> list[tuple[str, list[Path], list[np.ndarray], np.ndarray, list[list[str]]]]:
    """Detect split-screen panels and build per-panel embedding/pHash tracks."""
    split_specs = detect_split_panels(kf_paths)
    if not split_specs:
        return []

    tracks: list[tuple[str, list[Path], list[np.ndarray], np.ndarray, list[list[str]]]] = []
    base_dir = output_dir or settings.keyframes_dir / f"query_{query_id}"
    for panel_name, box_frac in split_specs:
        panel_dir = base_dir / f"panel_{panel_name}"
        panel_dir.mkdir(parents=True, exist_ok=True)
        panel_paths: list[Path] = []
        for idx, src_path in enumerate(kf_paths):
            out_path = panel_dir / f"frame_{idx:05d}.jpg"
            with Image.open(src_path) as im:
                cropped = crop_panel_image(im, box_frac)
                cropped.save(out_path, format="JPEG", quality=92)
            panel_paths.append(out_path)
        panel_views = embed_images_views(panel_paths)
        panel_phashes = [compute_phash_variants(p) for p in panel_paths]
        tracks.append((panel_name, panel_paths, panel_views, panel_views[1], panel_phashes))
    logger.info(
        f"Query {query_id}: detected split-screen panels {[name for name, _ in split_specs]}"
    )
    return tracks


def _process_query(
    query: QueryPost,
    db: Session,
    *,
    pull_index: bool = True,
    work_dir: Path | None = None,
) -> EvidenceReport:
    _reset_query_artifacts(db, query.query_id)

    query.status = ProcessingStatus.normalising
    db.commit()

    raw_path = Path(query.video_file_path)
    normalised_path = work_dir / "query.norm.mp4" if work_dir else raw_path.with_suffix(".norm.mp4")
    ffmpeg_utils.normalise_video(raw_path, normalised_path)

    query.status = ProcessingStatus.extracting_features
    db.commit()

    # --- Keyframes + visual features (Sec 5.5, 5.6) ---
    # Scene-midpoint keyframes mirror the repository's indexing strategy; if scene
    # detection yields <= 3 keyframes on a continuous-shot clip, extract_keyframes
    # automatically switches to 4-second interval sampling when ensure_dense_coverage=True.
    existing_kfs = (
        db.query(QueryKeyframe)
        .filter_by(query_id=query.query_id)
        .order_by(QueryKeyframe.frame_index)
        .all()
    )
    if existing_kfs and all(Path(k.frame_path).exists() for k in existing_kfs):
        from src.preprocessing.keyframes import Keyframe as ExtractedKeyframe

        keyframes = [
            ExtractedKeyframe(
                frame_index=int(k.frame_index),
                timestamp_seconds=float(k.timestamp_seconds),
                scene_index=None,
                frame_path=Path(k.frame_path),
            )
            for k in existing_kfs
        ]
        kf_paths = [kf.frame_path for kf in keyframes]
        query_phashes = [k.phash or compute_phash(Path(k.frame_path)) for k in existing_kfs]
        query_phash_variants = [compute_phash_variants(p) for p in kf_paths]
    else:
        db.query(QueryKeyframe).filter_by(query_id=query.query_id).delete(
            synchronize_session=False
        )
        keyframes = extract_keyframes(
            f"query_{query.query_id}", normalised_path, ensure_dense_coverage=True,
            output_dir=work_dir / "keyframes" if work_dir else None,
        )
        kf_paths = [kf.frame_path for kf in keyframes]
        query_phashes = [compute_phash(p) for p in kf_paths]
        query_phash_variants = [compute_phash_variants(p) for p in kf_paths]
        for keyframe, phash in zip(keyframes, query_phashes):
            db.add(
                QueryKeyframe(
                    query_id=query.query_id,
                    frame_index=keyframe.frame_index,
                    timestamp_seconds=keyframe.timestamp_seconds,
                    frame_path=str(keyframe.frame_path),
                    phash=phash,
                )
            )
        db.commit()

    if keyframes:
        query_view_matrices = embed_images_views(kf_paths)
        query_embeddings_clean = query_view_matrices[0]
        query_embeddings = query_view_matrices[1]
    else:
        query_embeddings_clean = np.empty((0, 512), dtype=np.float32)
        query_embeddings = np.empty((0, 512), dtype=np.float32)
        query_view_matrices = []

    # --- Audio transcription (Sec 5.7) ---
    existing_tr = (
        db.query(QueryTranscript).filter_by(query_id=query.query_id).one_or_none()
    )
    if existing_tr is not None:
        query_transcript_text = existing_tr.full_text or ""
        query_transcript_language = existing_tr.language
    else:
        audio_path = work_dir / "query.wav" if work_dir else raw_path.with_suffix(".wav")
        if ffmpeg_utils.has_audio_stream(normalised_path):
            ffmpeg_utils.extract_audio(normalised_path, audio_path)
            transcript_result = whisper_asr.transcribe(audio_path)
        else:
            logger.warning(
                f"Query {query.query_id} has no audio track; storing an empty transcript"
            )
            transcript_result = {"full_text": "", "segments": [], "language": None}

        db.add(
            QueryTranscript(
                query_id=query.query_id,
                full_text=transcript_result["full_text"],
                segments=transcript_result["segments"],
                language=transcript_result["language"],
                asr_model=settings.whisper_model_name,
            )
        )
        db.commit()
        query_transcript_text = transcript_result["full_text"] or ""
        query_transcript_language = transcript_result["language"]

    # --- OCR on selected frames (Sec 5.8) ---
    existing_ocr = (
        db.query(QueryOcrResult)
        .filter_by(query_id=query.query_id)
        .order_by(QueryOcrResult.frame_index)
        .all()
    )
    if existing_ocr:
        query_ocr_text = " ".join(
            (r.cleaned_text or r.raw_text or "") for r in existing_ocr
        ).strip()
    else:
        ocr_texts: list[str] = []
        for keyframe in keyframes[:MAX_OCR_FRAMES_PER_QUERY]:
            cleaned_text, _confidence = ocr_module.extract_text(keyframe.frame_path)
            if not cleaned_text:
                continue
            ocr_texts.append(cleaned_text)
            db.add(
                QueryOcrResult(
                    query_id=query.query_id,
                    frame_index=keyframe.frame_index,
                    raw_text=cleaned_text,
                    cleaned_text=cleaned_text,
                )
            )
        db.commit()
        query_ocr_text = " ".join(ocr_texts)

    # --- Stage 1: fast candidate generation (Sec 5.10.1), including split-screen panels ---
    if pull_index:
        pull(INDEX_PATH, tolerate_failure=True)  # latest teammate vectors; keep local copy if Drive is slow
    index = load_or_create_index()
    query_frame_paths = [kf.frame_path for kf in keyframes]
    split_tracks = _extract_split_panel_tracks(query.query_id, query_frame_paths, work_dir)
    tracks = [
        ("full", query_frame_paths, query_view_matrices, query_embeddings, query_phash_variants),
        *split_tracks,
    ]
    track_signals: dict[str, dict] = {}
    all_candidate_ids: set[uuid.UUID] = set()
    for track_name, _t_paths, _t_views, t_emb, t_phashes in tracks:
        sig = stage1_fast_candidates(db, index, t_emb, t_phashes)
        track_signals[track_name] = sig
        all_candidate_ids.update(sig.keys())

    # Copy-descriptor search (same footage, not same topic): adds videos CLIP missed and gives
    # every candidate a calibrated same-footage score. Empty when the copy index is absent.
    copy_ev: dict = {}
    copy_frames: list = []
    copy_times: list[float] = []
    try:
        if settings.copy_search_enabled and copy_search.available():
            copy_frames, copy_times = copy_search.sample_frames(normalised_path)
        copy_ev = copy_search.score_videos(copy_frames, copy_times)
    except Exception as exc:  # never let the extra channel break a query
        logger.warning(f"copy search failed: {str(exc)[:200]}")
    all_candidate_ids.update(copy_search.top_videos(copy_ev, settings.copy_candidates))

    # --- Stage 2: multimodal reranking with ViSiL Spatio-Temporal Matrix + DINOv2 (Sec 5.10.2) ---
    weights = get_active_weights(db)
    candidate_rows: list[RetrievalCandidate] = []
    videos_by_id: dict[uuid.UUID, Video] = {}
    dino_scores: dict[uuid.UUID, float] = {}
    score_breakdowns: dict[uuid.UUID, dict] = {}
    geo_inputs: dict[uuid.UUID, list[tuple[np.ndarray, float]]] = {}
    panel_best: dict[str, tuple[float, Video, float]] = {}

    if all_candidate_ids:
        cand_videos = (
            db.execute(
                select(Video)
                .where(Video.video_id.in_(list(all_candidate_ids)))
                .options(
                    selectinload(Video.source),
                    selectinload(Video.keyframes),
                    selectinload(Video.transcript),
                    selectinload(Video.ocr_results),
                )
            )
            .scalars()
            .all()
        )
        videos_by_id = {v.video_id: v for v in cand_videos}

    query_has_transcript = bool(token_set(query_transcript_text))
    query_has_ocr = bool(token_set(query_ocr_text))
    query_timestamps = [float(k.timestamp_seconds) for k in keyframes]

    for video_id in all_candidate_ids:
        video = videos_by_id.get(video_id)
        if video is None:
            continue

        _skip = boilerplate_vector_ids()
        ordered_cand_kfs = sorted(
            (k for k in video.keyframes if k.faiss_vector_id is None or int(k.faiss_vector_id) not in _skip),
            key=lambda k: float(k.timestamp_seconds),
        )
        cand_vec_ids = [
            int(k.faiss_vector_id) for k in ordered_cand_kfs if k.faiss_vector_id is not None
        ]
        cand_timestamps = [
            float(k.timestamp_seconds) for k in ordered_cand_kfs if k.faiss_vector_id is not None
        ]
        cand_duration = float(video.duration_seconds) if video.duration_seconds else None
        cand_frame_paths = [Path(k.frame_path) for k in ordered_cand_kfs]

        reconstructed = reconstruct_vectors(index, cand_vec_ids)
        geo_inputs[video.video_id] = [
            (reconstructed[vid], ts) for vid, ts in zip(cand_vec_ids, cand_timestamps) if vid in reconstructed
        ]
        cand_matrix = (
            np.stack([reconstructed[vid] for vid in cand_vec_ids if vid in reconstructed], axis=0)
            if reconstructed
            else None
        )

        candidate_transcript = (
            video.transcript.full_text if video.transcript is not None else ""
        )
        candidate_ocr = " ".join(
            (row.cleaned_text or row.raw_text or "") for row in video.ocr_results
        )
        transcript_score = text_similarity(
            query_transcript_text, candidate_transcript
        )
        ocr_score = text_similarity(query_ocr_text, candidate_ocr)
        has_transcript = query_has_transcript and bool(token_set(candidate_transcript))
        has_ocr = query_has_ocr and bool(token_set(candidate_ocr))
        meta_score = metadata_score(db, video)

        best_track_res = None
        for track_name, t_paths, t_views, t_emb, _t_phashes in tracks:
            vis_s, hash_s, temp_align, h_hits, vf_hits, dino_s, temp_ok = _score_track_for_candidate(
                track_frame_paths=t_paths,
                track_view_matrices=t_views,
                track_embeddings=t_emb,
                signal=track_signals[track_name].get(video_id),
                n_query_frames=len(keyframes),
                query_timestamps=query_timestamps,
                cand_matrix=cand_matrix,
                cand_timestamps=cand_timestamps,
                cand_duration=cand_duration,
                cand_frame_paths=cand_frame_paths,
            )
            rerank_scores = RerankScores(
                visual_score=vis_s,
                hash_score=hash_s,
                transcript_score=transcript_score,
                ocr_score=ocr_score,
                metadata_score=meta_score,
            )
            breakdown = rerank_scores.breakdown(
                weights,
                has_transcript=has_transcript,
                has_ocr=has_ocr,
                temporal_alignment=temp_align,
            )
            fin_s = breakdown["final"]
            if track_name != "full":
                prev_panel = panel_best.get(track_name)
                if prev_panel is None or (vis_s, fin_s) > (prev_panel[2], prev_panel[0]):
                    panel_best[track_name] = (fin_s, video, vis_s)
            if best_track_res is None or (fin_s, vis_s, hash_s) > (
                best_track_res[0],
                best_track_res[1],
                best_track_res[2],
            ):
                best_track_res = (fin_s, vis_s, hash_s, h_hits, vf_hits, dino_s, temp_ok)
                score_breakdowns[video.video_id] = breakdown

        assert best_track_res is not None
        final_score, visual_score, hash_score, hash_matches, vf_matches, dino_score, temp_ok = best_track_res
        if dino_score is not None:
            dino_scores[video.video_id] = float(dino_score)

        row = RetrievalCandidate(
            query_id=query.query_id,
            video_id=video.video_id,
            hash_matches=hash_matches,
            visual_frame_matches=vf_matches,
            visual_score=visual_score,
            hash_score=hash_score,
            transcript_score=transcript_score,
            ocr_score=ocr_score,
            metadata_score=meta_score,
            final_score=final_score,
            temporal_consistent=temp_ok,
        )
        candidate_rows.append(row)

    # Rank before inserting: one batched INSERT instead of an INSERT plus one UPDATE per candidate
    # (a query can have ~80 candidates; on a lossy link those round trips stalled for minutes).
    candidate_rows.sort(key=lambda row: float(row.final_score or 0), reverse=True)
    for rank, row in enumerate(candidate_rows, start=1):
        row.rank = rank
    db.add_all(candidate_rows)
    db.commit()

    audio_ev: dict = {}
    try:
        audio_ev = audio_search.match(normalised_path)
    except Exception as exc:  # confirmation channel only: never break a query
        logger.warning(f"audio search failed: {str(exc)[:200]}")

    for row in candidate_rows:
        am = audio_ev.get(str(row.video_id))
        row.audio_aligned = am.aligned_hashes if am is not None else 0
        row.dino_score = dino_scores.get(row.video_id)
        ev = copy_ev.get(row.video_id)
        row.copy_score = ev.score if ev is not None else None
        row.copy_threshold = ev.threshold if ev is not None else None
        row.copy_needs_geometry = bool(ev is not None and ev.via_region)

    # --- Geometric same-footage verification on the top candidates ---
    geo_results: dict[uuid.UUID, GeoResult] = {}
    if settings.geometric_verification and candidate_rows and len(query_embeddings_clean):
        query_imgs = [cv2.imread(str(p)) for p in query_frame_paths]
        geo_targets = list(candidate_rows[: settings.geometric_top_k])
        if copy_ev:  # also check the strongest copy-search candidate if it ranked lower
            top_copy = max(candidate_rows, key=lambda r: getattr(r, "copy_score", None) or -9.0)
            if top_copy not in geo_targets and (top_copy.copy_score or -9.0) > 0:
                geo_targets.append(top_copy)
        copy_imgs = [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR) for f in copy_frames]
        for row in geo_targets:
            ev = copy_ev.get(row.video_id)
            vid = videos_by_id.get(row.video_id)
            if ev is not None and ev.pairs and copy_imgs:
                # copy-descriptor frame pairs (indices into the copy-search frames) are better
                # same-footage guesses than CLIP's
                res = verify_candidate(copy_imgs, ev.pairs, str(row.video_id),
                                       vid.raw_file_path if vid else None, query_times=copy_times)
            else:
                pairs = _geo_pairs(query_embeddings_clean, geo_inputs.get(row.video_id, []), query_imgs)
                if not pairs:
                    continue
                res = verify_candidate(query_imgs, pairs, str(row.video_id),
                                       vid.raw_file_path if vid else None, query_times=query_timestamps)
            geo_results[row.video_id] = res
            row.geo_verified = res.verified
            # Looked properly and found nothing: weak hash hits on this candidate are coincidences.
            row.geo_rejected = (not res.verified) and res.pairs_tried >= 3 and res.inliers < 10
            logger.info(f"geometric {row.video_id}: {res.note} verified={res.verified} best_pair={res.best_pair}")

    best_candidate = candidate_rows[0] if candidate_rows else None
    # A crop/border edit can push the true source to rank 2 behind a merely similar-looking scene.
    # Promote a lower-ranked candidate only on GEOMETRIC proof, and only if the top one lacks
    # identity evidence. (Weaker signals, e.g. one coincidental pHash hit, must never pull up a
    # rank-3 stranger: observed on a negative, it produced a false "old repost" accusation.)
    if best_candidate is not None and not has_copy_identity_evidence(best_candidate):
        promoted = None
        for row in candidate_rows[1:]:
            if getattr(row, "geo_verified", False):
                promoted = row
                logger.info(f"promoting rank-{row.rank} candidate {row.video_id}: geometric same-footage proof")
                break
        if promoted is None:
            # calibrated copy-descriptor evidence (never against a failed keypoint check)
            strong = [r for r in candidate_rows[1:]
                      if (getattr(r, "copy_score", None) or -9.0) >= (r.copy_threshold or 1.0)
                      and not getattr(r, "geo_rejected", False)
                      and not getattr(r, "copy_needs_geometry", False)]
            if strong:
                promoted = max(strong, key=lambda r: r.copy_score)
                logger.info(f"promoting rank-{promoted.rank} candidate {promoted.video_id}: "
                            f"copy score {promoted.copy_score:.3f} >= {promoted.copy_threshold}")
        if promoted is not None:
            best_candidate = promoted
    best_video = (
        videos_by_id.get(best_candidate.video_id) if best_candidate is not None else None
    )

    # --- Claim extraction + VLM Zero-Shot Visual Grounding (Sec 5.11) ---
    claim = extract_claim(
        caption_text=query.caption_text or "",
        ocr_text=query_ocr_text,
        transcript_text=query_transcript_text,
        post_timestamp=query.post_timestamp,
    )
    vlm_analysis = analyze_query_visual_semantics(
        query_embeddings, caption_text=query.caption_text
    )
    # The VLM-inferred event category is deliberately NOT copied into the structured
    # claim.  A model guess derived from the same frames is not a claim made by the
    # poster and must never create a context "conflict" (e.g. a generic river clip
    # inferred as "flood" being accused of mismatching an archival "landslide" video).
    # It stays available to the forensic layer for visual-claim contradiction checks
    # against the actual caption/OCR/ASR claim.
    query.claimed_date = claim.claimed_date
    query.claimed_location = claim.claimed_location
    query.claimed_event_category = claim.claimed_event_category
    db.commit()

    # --- Decision + Forensic / AI-Misinformation & Cross-Modal Entailment Analysis (Sec 5.12) ---
    report = decide(best_candidate, best_video, claim)
    verified_video = best_video if report.matched_video_id else None
    geo = geo_results.get(best_candidate.video_id) if best_candidate is not None else None
    if geo is not None:
        report.geometric = geo.to_dict()
        if verified_video is not None and geo.verified:
            edits = []
            if geo.mirrored:
                edits.append("horizontally mirrored")
            if geo.scale is not None and abs(geo.scale - 1.0) > 0.08:
                edits.append(f"rescaled/cropped (scale x{geo.scale:.2f})")
            report.explanation += (
                f" Same-footage check: {geo.inliers} keypoints in the new video map onto the archived "
                f"video by a single geometric transform"
                + (f"; the copy was {', '.join(edits)}" if edits else "")
                + "."
            )
    report.provenance = _provenance(
        index,
        dino_ran=bool(dino_scores),
        geo_ran=bool(geo_results),
        copy_ran=bool(copy_ev),
    )
    # Restyled-copy hint (roadmap step 7): only when nothing was proven; never changes the label.
    if report.matched_video_id is None:
        try:
            hint = copy_search.structure_hint(copy_frames)
        except Exception as exc:
            hint = None
            logger.warning(f"structure hint failed: {str(exc)[:200]}")
        if hint is not None and settings.restyle_proof_enabled and copy_frames:
            h_vid, h_score, h_pairs = hint
            h_video = videos_by_id.get(h_vid) or db.get(Video, h_vid)
            proof = verify_candidate(
                [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR) for f in copy_frames], h_pairs, str(h_vid),
                h_video.raw_file_path if h_video is not None else None, query_times=copy_times,
                matcher="disk_lightglue", require_motion=True, allow_strong_single=False,
            )
            logger.info(f"restyle proof {h_vid}: {proof.note} verified={proof.verified}")
            if proof.verified and h_video is not None:
                row = next((r for r in candidate_rows if r.video_id == h_vid), None)
                if row is None:  # the hint video was not a retrieval candidate: add it
                    row = RetrievalCandidate(query_id=query.query_id, video_id=h_vid, final_score=0.0,
                                             rank=len(candidate_rows) + 1)
                    db.add(row)
                    db.commit()
                    candidate_rows.append(row)
                row.geo_verified = True
                videos_by_id[h_vid] = h_video
                best_candidate, best_video = row, h_video
                prev_warnings, prev_prov = report.warnings, report.provenance
                report = decide(best_candidate, best_video, claim)
                report.provenance = {**prev_prov, "restyle_proof": "disk_lightglue"}
                verified_video = best_video if report.matched_video_id else None
                report.warnings = [w for w in prev_warnings if not w.startswith("visual_only_candidate_rejected")] + report.warnings
                report.geometric = {**proof.to_dict(), "matcher": "disk_lightglue"}
                report.explanation += (
                    f" Restyled copy: the clip looks cartoon/filtered/AI-restyled, but {proof.inliers} learned "
                    f"keypoints (DISK+LightGlue) map onto the archived video by one geometric transform across "
                    f"{proof.pairs_passed} moving, time-consistent frame pairs."
                )
                hint = None  # proven: no need for the unproven-hint warning
            else:
                hint = (h_vid, h_score)
        elif hint is not None:
            hint = hint[:2]
        if hint is not None:
            h_vid, h_score = hint
            h_video = videos_by_id.get(h_vid) or db.get(Video, h_vid)
            title = (h_video.title or str(h_vid))[:80] if h_video is not None else str(h_vid)
            report.warnings.append(
                f"possible_restyled_copy: the scene layout closely matches archived video {title!r} "
                f"(structure score {h_score:.3f}). This may be a cartoon/filtered/AI-restyled version of it, "
                "but it is NOT proven (no pixel or keypoint match). Needs human review."
            )
            report.structure_hint = {"video_id": str(h_vid), "score": round(float(h_score), 4),
                                     "threshold": settings.copy_structure_hint_threshold}
    if best_candidate is not None and best_candidate.video_id in score_breakdowns:
        # How the ranking score of the presented candidate was built. It ranks candidates;
        # the label above still needs same-footage proof and a claim comparison.
        report.retrieval = {
            **score_breakdowns[best_candidate.video_id],
            "rank": best_candidate.rank,
            "video_title": best_video.title if best_video is not None else None,
            "video_url": best_video.source_url if best_video is not None else None,
            "candidates_scored": len(candidate_rows),
            "min_final_score_for_match": settings.min_final_score_for_match,
            "identity_evidence": has_copy_identity_evidence(best_candidate),
            "geo_verified": bool(getattr(best_candidate, "geo_verified", False)),
        }
    report.provenance["audio_fingerprint_ran"] = audio_search._load() is not None and settings.audio_search_enabled
    if best_candidate is not None:
        am = audio_ev.get(str(best_candidate.video_id))
        if am is not None and am.aligned_hashes >= settings.audio_match_threshold:
            report.audio = {"aligned_hashes": am.aligned_hashes, "query_hashes": am.query_hashes,
                            "offset_s": round(am.offset_s, 1), "threshold": settings.audio_match_threshold}
            if verified_video is not None:
                report.explanation += (
                    f" Audio fingerprint: {am.aligned_hashes} sound landmarks line up with the archived "
                    f"video's soundtrack (the clip starts about {max(am.offset_s, 0):.0f} s into it)."
                )
    if best_candidate is not None and getattr(best_candidate, "copy_score", None) is not None:
        ev = copy_ev.get(best_candidate.video_id)
        report.copy = {
            "descriptor": settings.copy_descriptor,
            "score": round(float(best_candidate.copy_score), 4),
            "threshold": ev.threshold if ev else settings.copy_identity_threshold,
            "needs_geometric_confirmation": bool(ev and ev.via_region),
            "scoring": "regions" if ev and ev.via_region else settings.copy_whole_frame_scoring,
            "aligned_segment": ev.segment if ev else None,
            "matched_points": [
                {
                    "query_ts": round(float(copy_times[frame_index]), 3),
                    "archive_ts": round(float(candidate_ts), 3),
                    "source_frame": int(frame_index),
                }
                for frame_index, candidate_ts in (ev.pairs if ev else [])
                if 0 <= int(frame_index) < len(copy_times)
            ],
            "frames_over_threshold": ev.frames_over if ev else 0,
            "matched_via_region": ev.via_region if ev else False,
        }
        if (verified_video is not None and ev is not None and best_candidate.copy_score >= ev.threshold
                and (not ev.via_region or getattr(best_candidate, "geo_verified", False))):
            report.explanation += (
                f" Copy-detection descriptor ({settings.copy_descriptor}): {ev.frames_over if ev else 0} frames "
                f"match the archived video above the calibrated same-footage threshold"
                + (" (found inside a sub-region of the frame, e.g. picture-in-picture)" if ev and ev.via_region else "")
                + (f"; the matching frames run in the same order, query {ev.segment['q_start']:.0f}-{ev.segment['q_end']:.0f} s "
                   f"= archive {ev.segment['c_start']:.0f}-{ev.segment['c_end']:.0f} s" if ev and ev.segment else "")
                + "."
            )
    retrieval_matches = []
    if best_candidate is not None:
        full_signal = track_signals.get("full", {}).get(best_candidate.video_id) or {}
        retrieval_matches = full_signal.get("matched_visual_timestamps", [])
    report.timing = _match_timing(
        verified_match=verified_video is not None,
        copy_evidence=report.copy,
        geometric=report.geometric,
        retrieval_matches=retrieval_matches,
        query_timestamps=query_timestamps,
        geometric_rejected=bool(getattr(best_candidate, "geo_rejected", False)) if best_candidate else False,
    )
    forensics = analyze_forensics(
        claim=claim,
        vlm_analysis=vlm_analysis,
        query_frame_paths=query_frame_paths,
        query_transcript=query_transcript_text,
        query_ocr=query_ocr_text,
        matched_video=verified_video,
        visual_score=float(best_candidate.visual_score or 0.0) if (best_candidate and verified_video) else 0.0,
        transcript_score=float(best_candidate.transcript_score or 0.0) if (best_candidate and verified_video) else 0.0,
        ocr_score=float(best_candidate.ocr_score or 0.0) if (best_candidate and verified_video) else 0.0,
    )
    entailment = evaluate_cross_modal_entailment(
        claim=claim,
        matched_video=verified_video,
        vlm_analysis=vlm_analysis,
        forensics=forensics,
    )
    report.forensics = {
        **forensics.to_dict(),
        "vlm_inferred_category": (
            vlm_analysis.inferred_category.value if vlm_analysis.inferred_category else None
        ),
        "vlm_category_confidence": round(vlm_analysis.category_confidence, 4),
        "vlm_visual_caption_consistency": round(vlm_analysis.visual_caption_consistency, 4),
        "entailment": entailment.to_dict(),
    }
    for flag in forensics.manipulation_flags:
        warning_msg = f"forensic_alert: {flag}"
        if warning_msg not in report.warnings:
            report.warnings.append(warning_msg)
    if forensics.forensic_summary:
        report.explanation = f"{report.explanation} [Forensics: {forensics.forensic_summary}]"
    # Overlay and audio flags are diagnostics. A false claim requires a documented contradiction.
    # NLP parameters presented with the verdict: word/informative-token counts for the
    # caption, ASR transcript and OCR on both sides, shared-token counts and the
    # transcript/OCR similarity scores. Counts describe the closest candidate even
    # when it was rejected (candidate_accepted=False), so a 0.0 text score from an
    # empty transcript is shown as "no evidence", never as divergence.
    report.nlp_evidence = build_nlp_evidence(
        caption_text=query.caption_text or "",
        query_transcript_text=query_transcript_text,
        query_ocr_text=query_ocr_text,
        matched_transcript_text=(
            best_video.transcript.full_text
            if best_video is not None and best_video.transcript is not None
            else ""
        ),
        matched_ocr_text=(
            " ".join(
                (row.cleaned_text or row.raw_text or "") for row in best_video.ocr_results
            )
            if best_video is not None
            else ""
        ),
        query_transcript_language=query_transcript_language,
        matched_transcript_language=(
            best_video.transcript.language
            if best_video is not None and best_video.transcript is not None
            else None
        ),
        transcript_score=(
            float(best_candidate.transcript_score or 0.0) if best_candidate is not None else None
        ),
        ocr_score=float(best_candidate.ocr_score or 0.0) if best_candidate is not None else None,
        candidate_accepted=verified_video is not None,
    )
    db.add(
        Decision(
            query_id=query.query_id,
            matched_video_id=verified_video.video_id if verified_video else None,
            matched_candidate_id=(
                best_candidate.candidate_id
                if (best_candidate and verified_video)
                else None
            ),
            label=report.label,
            confidence_score=report.confidence_score,
            explanation=report.explanation,
            evidence_report={
                **report.to_dict(),
                "claimed_period": [day.isoformat() for day in claim.claimed_period] if claim.claimed_period else None,
                "relative_date_phrase": claim.relative_phrase,
            },
        )
    )
    query.status = ProcessingStatus.indexed
    db.commit()

    logger.success(
        f"Decision for {query.query_id}: {report.label.value} "
        f"({report.confidence_score:.3f})"
    )
    return report


def run_query_pipeline(
    query_id: str | uuid.UUID,
    *,
    pull_index: bool = True,
) -> EvidenceReport | None:
    """Run the full query pipeline for one query row.

    The query row is marked ``failed`` if any stage raises, so the web UI can
    stop polling and show an actionable error instead of hanging forever.
    """
    # The database is remote (Neon). A dropped connection mid-query is retried once on a fresh
    # session; a rerun reuses the stored keyframes/ASR/OCR and clears its own partial rows.
    for attempt in (1, 2):
        db = SessionLocal()
        try:
            query = db.get(QueryPost, uuid.UUID(str(query_id)))
            if query is None:
                raise ValueError(f"No query_posts row with id {query_id}")
            try:
                return _process_query(query, db, pull_index=pull_index and attempt == 1)
            except OperationalError as exc:
                db.rollback()
                if attempt == 1:
                    logger.warning(f"Query {query_id}: database connection lost ({str(exc)[:80]}); retrying once")
                    continue
                _mark_failed(query_id)
                logger.exception(f"Failed to process query {query_id}")
                raise
            except Exception:
                db.rollback()
                _mark_failed(query_id)
                logger.exception(f"Failed to process query {query_id}")
                raise
        finally:
            db.close()
    return None


def _mark_failed(query_id: str | uuid.UUID) -> None:
    """Mark the query failed on a fresh session (the failing one may hold a dead connection)."""
    db = SessionLocal()
    try:
        query = db.get(QueryPost, uuid.UUID(str(query_id)))
        if query is not None:
            query.status = ProcessingStatus.failed
            db.commit()
    except Exception as exc:
        logger.error(f"could not mark query {query_id} failed: {exc}")
    finally:
        db.close()
