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

import numpy as np
from loguru import logger
from sqlalchemy import select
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
from src.features.phash import compute_phash, compute_phash_variants
from src.indexing.faiss_index import (
    INDEX_PATH,
    load_or_create_index,
    reconstruct_vectors,
)
from src.preprocessing import ffmpeg_utils
from src.preprocessing.keyframes import extract_keyframes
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
from src.retrieval.text_similarity import text_similarity, token_set
from src.storage.remote import pull
from src.verification.claim_extraction import extract_claim
from src.verification.decision_logic import EvidenceReport, decide
from src.verification.entailment import evaluate_cross_modal_entailment
from src.verification.forensics import analyze_forensics

MAX_OCR_FRAMES_PER_QUERY = 2


def _reset_query_artifacts(db: Session, query_id: uuid.UUID) -> None:
    """Remove previous decision/candidate rows while keeping extracted keyframes/ASR/OCR."""
    db.query(Decision).filter_by(query_id=query_id).delete(synchronize_session=False)
    db.query(RetrievalCandidate).filter_by(query_id=query_id).delete(
        synchronize_session=False
    )
    db.commit()


def _process_query(
    query: QueryPost,
    db: Session,
    *,
    pull_index: bool = True,
) -> EvidenceReport:
    _reset_query_artifacts(db, query.query_id)

    query.status = ProcessingStatus.normalising
    db.commit()

    raw_path = Path(query.video_file_path)
    normalised_path = raw_path.with_suffix(".norm.mp4")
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
            f"query_{query.query_id}", normalised_path, ensure_dense_coverage=True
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
    else:
        audio_path = raw_path.with_suffix(".wav")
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

    # --- Stage 1: fast candidate generation (Sec 5.10.1) ---
    if pull_index:
        pull(INDEX_PATH)  # search against every teammate's latest indexed vectors
    index = load_or_create_index()
    candidates = stage1_fast_candidates(
        db, index, query_embeddings, query_phash_variants
    )

    # --- Stage 2: multimodal reranking with ViSiL Spatio-Temporal Matrix + DINOv2 (Sec 5.10.2) ---
    weights = get_active_weights(db)
    candidate_rows: list[RetrievalCandidate] = []
    videos_by_id: dict[uuid.UUID, Video] = {}

    if candidates:
        cand_videos = (
            db.execute(
                select(Video)
                .where(Video.video_id.in_(list(candidates.keys())))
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
    query_frame_paths = [kf.frame_path for kf in keyframes]

    for video_id, signal in candidates.items():
        video = videos_by_id.get(video_id)
        if video is None:
            continue

        # 1. Stage-1 baseline frame similarity score
        stage1_visual = visual_similarity_score(
            signal["frame_similarities"],
            len(keyframes),
            settings.visual_similarity_floor,
        )

        # 2. Full Spatio-Temporal Similarity Matrix Alignment (ViSiL Chamfer + Smith-Waterman)
        # Reconstruct all candidate keyframe vectors directly from FAISS in memory (zero Drive I/O)
        ordered_cand_kfs = sorted(video.keyframes, key=lambda k: float(k.timestamp_seconds))
        cand_vec_ids = [
            int(k.faiss_vector_id) for k in ordered_cand_kfs if k.faiss_vector_id is not None
        ]
        cand_timestamps = [
            float(k.timestamp_seconds) for k in ordered_cand_kfs if k.faiss_vector_id is not None
        ]
        query_timestamps = [float(k.timestamp_seconds) for k in keyframes]
        cand_duration = float(video.duration_seconds) if video.duration_seconds else None

        reconstructed = reconstruct_vectors(index, cand_vec_ids)
        if reconstructed and len(query_embeddings) > 0:
            cand_matrix = np.stack(
                [reconstructed[vid] for vid in cand_vec_ids if vid in reconstructed],
                axis=0,
            )
            best_matrix_vis = 0.0
            matrix_temp_align = 0.0
            view_list = [
                q_mat for q_mat in (query_view_matrices or [query_embeddings])
                if len(q_mat) == len(query_embeddings)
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

            # Per-frame view-invariant envelope alignment: handles stitched/mashup
            # clips where some shots are unmirrored and other shots are mirrored/color-graded.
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

        # 3. Optional DINOv2 Structural Reranking when candidate keyframes exist locally
        cand_frame_paths = [Path(k.frame_path) for k in ordered_cand_kfs]
        dino_score = compute_dinov2_structural_similarity(query_frame_paths, cand_frame_paths)
        if dino_score is not None:
            visual_score = float(0.75 * visual_score + 0.25 * dino_score)

        hash_score = soft_hash_similarity_score(
            signal["hash_matches"],
            signal.get("best_hash_distances"),
            max(len(keyframes), 1),
            settings.phash_hamming_threshold,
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
        matched_timestamps = sorted(
            signal.get("matched_visual_timestamps", []), key=lambda item: item[0]
        )
        ordered_ts = [timestamp for _, timestamp in matched_timestamps]
        temp_align = max(temporal_alignment_ratio(ordered_ts), matrix_temp_align)

        rerank_scores = RerankScores(
            visual_score=visual_score,
            hash_score=hash_score,
            transcript_score=transcript_score,
            ocr_score=ocr_score,
            metadata_score=meta_score,
        )
        final_score = rerank_scores.final_score(
            weights,
            has_transcript=has_transcript,
            has_ocr=has_ocr,
            temporal_alignment=temp_align,
        )

        row = RetrievalCandidate(
            query_id=query.query_id,
            video_id=video.video_id,
            hash_matches=signal["hash_matches"],
            visual_frame_matches=signal["visual_frame_matches"],
            visual_score=visual_score,
            hash_score=hash_score,
            transcript_score=transcript_score,
            ocr_score=ocr_score,
            metadata_score=meta_score,
            final_score=final_score,
            temporal_consistent=check_temporal_consistency(ordered_ts) or (temp_align >= 0.70),
        )
        db.add(row)
        candidate_rows.append(row)

    db.commit()

    candidate_rows.sort(key=lambda row: float(row.final_score or 0), reverse=True)
    for rank, row in enumerate(candidate_rows, start=1):
        row.rank = rank
    db.commit()

    best_candidate = candidate_rows[0] if candidate_rows else None
    best_video = (
        videos_by_id.get(best_candidate.video_id) if best_candidate is not None else None
    )

    # --- Claim extraction + VLM Zero-Shot Visual Grounding (Sec 5.11) ---
    reference_time = (
        query.post_timestamp or query.submitted_at or datetime.now(timezone.utc)
    )
    claim = extract_claim(
        caption_text=query.caption_text or "",
        ocr_text=query_ocr_text,
        transcript_text=query_transcript_text,
        post_timestamp=reference_time,
    )
    vlm_analysis = analyze_query_visual_semantics(
        query_embeddings, caption_text=query.caption_text
    )
    # If text-based claim extraction found no explicit event keyword in caption/OCR/ASR,
    # fall back to the VLM's zero-shot visual event classification when high-confidence.
    if (
        claim.claimed_event_category is None
        and vlm_analysis.inferred_category is not None
        and vlm_analysis.category_confidence >= 0.45
    ):
        claim.claimed_event_category = vlm_analysis.inferred_category

    query.claimed_date = claim.claimed_date
    query.claimed_location = claim.claimed_location
    query.claimed_event_category = claim.claimed_event_category
    db.commit()

    # --- Decision + Forensic / AI-Misinformation & Cross-Modal Entailment Analysis (Sec 5.12) ---
    report = decide(best_candidate, best_video, claim)
    verified_video = best_video if report.matched_video_id else None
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
    # If an older historical video (>30 days old) was reposted with detected forensic
    # tampering (added text overlay/banner/subtitle or redubbed audio) and had no
    # explicit date conflict only because the user left the caption blank, reclassify
    # it as old_video_reposted_as_recent so tampered old reposts are never marked authentic.
    if (
        report.label == DecisionLabel.recent_or_correctly_contextualised
        and verified_video is not None
        and (forensics.audio_tampering_suspected or forensics.overlay_tampering_suspected)
        and verified_video.publication_ts is not None
    ):
        pub_utc = (
            verified_video.publication_ts
            if verified_video.publication_ts.tzinfo is not None
            else verified_video.publication_ts.replace(tzinfo=timezone.utc)
        )
        ref_utc = (
            reference_time
            if reference_time.tzinfo is not None
            else reference_time.replace(tzinfo=timezone.utc)
        )
        if abs((ref_utc - pub_utc).total_seconds()) > 30 * 86400:
            report.label = DecisionLabel.old_video_reposted_as_recent
            source_name = (
                verified_video.source.name
                if verified_video.source is not None
                else "an archival source"
            )
            report.explanation = (
                f"Matched an earlier video published {pub_utc.date()} by {source_name}, "
                f"reposted with cross-modal tampering ({', '.join(forensics.manipulation_flags)}). "
                f"[Forensics: {forensics.forensic_summary}]"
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
            evidence_report=report.to_dict(),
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
    db = SessionLocal()
    try:
        query = db.get(QueryPost, uuid.UUID(str(query_id)))
        if query is None:
            raise ValueError(f"No query_posts row with id {query_id}")

        try:
            return _process_query(query, db, pull_index=pull_index)
        except Exception:
            db.rollback()
            query.status = ProcessingStatus.failed
            db.commit()
            logger.exception(f"Failed to process query {query_id}")
            raise
    finally:
        db.close()
