"""Query submission + evidence report endpoints (Figure 6.1: UI/API -> ... -> Evidence Report)."""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from sqlalchemy.orm import Session

from src.api.schemas import (
    CandidateMetricResponse,
    EvidenceReportResponse,
    QueryDiagnosticsResponse,
    QueryStatusResponse,
    QuerySubmitResponse,
)
from src.config import settings
from src.db.models import (
    Decision,
    ProcessingStatus,
    QueryKeyframe,
    QueryOcrResult,
    QueryPost,
    QueryTranscript,
    RetrievalCandidate,
    Video,
)
from src.db.session import get_db
from src.query.pipeline import run_query_pipeline
from src.storage.remote import interactive_reads
from src.retrieval.text_similarity import build_nlp_evidence
from src.verification.claim_extraction import StructuredClaim
from src.verification.decision_logic import _claim_context_assessment

router = APIRouter(prefix="/queries", tags=["queries"])

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MiB; the demo is not a file host


@interactive_reads()
def _run_upload(query_id):
    run_query_pipeline(query_id)


def _parse_query_id(query_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(query_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="query_id must be a UUID") from exc


def _evidence_block(decision: Decision, key: str) -> dict | None:
    """Return an already-computed evidence block from the stored report, if present."""
    report = decision.evidence_report or {}
    value = report.get(key)
    return value if isinstance(value, dict) else None


@router.post("", response_model=QuerySubmitResponse, status_code=202)
async def submit_query(
    background_tasks: BackgroundTasks,
    caption_text: str = Form(""),
    post_url: str | None = Form(None),
    original_post_time: datetime | None = Form(None),
    auto_process: bool = Form(True),
    video: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> QuerySubmitResponse:
    """Accept a query video + caption and (by default) process it in the background.

    Set ``auto_process=false`` to create the row only and run
    ``scripts/run_query_pipeline.py <query_id>`` manually, which is useful for
    debugging or for running the pipeline on a different machine.
    """
    upload_size = getattr(video, "size", None)
    if upload_size is not None and upload_size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Video is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB",
        )

    query_id = uuid.uuid4()
    safe_name = Path(video.filename or "upload.mp4").name
    dest = settings.query_uploads_dir / f"{query_id}_{safe_name}"
    size = 0
    try:
        with open(dest, "xb") as f:
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload exceeds the size limit")
                f.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    query = QueryPost(
        query_id=query_id,
        caption_text=caption_text,
        post_url=post_url,
        post_timestamp=original_post_time,
        video_file_path=str(dest),
        status=ProcessingStatus.pending,
    )
    try:
        db.add(query)
        db.commit()
    except Exception:
        db.rollback()
        dest.unlink(missing_ok=True)
        raise

    if auto_process:
        background_tasks.add_task(_run_upload, str(query_id))

    return QuerySubmitResponse(query_id=str(query_id), status=query.status.value)


@router.get("/{query_id}/status", response_model=QueryStatusResponse)
def get_status(query_id: str, db: Session = Depends(get_db)) -> QueryStatusResponse:
    """Lightweight polling endpoint for the web UI."""
    query = db.get(QueryPost, _parse_query_id(query_id))
    if query is None:
        raise HTTPException(status_code=404, detail="Query not found")

    decision = db.query(Decision).filter_by(query_id=query.query_id).one_or_none()
    return QueryStatusResponse(
        query_id=str(query.query_id),
        status=query.status.value,
        label=decision.label.value if decision is not None else None,
    )


@router.get("/{query_id}/report", response_model=EvidenceReportResponse)
def get_report(query_id: str, db: Session = Depends(get_db)) -> EvidenceReportResponse:
    query_uuid = _parse_query_id(query_id)
    decision = db.query(Decision).filter_by(query_id=query_uuid).one_or_none()
    if decision is None:
        raise HTTPException(
            status_code=404,
            detail="No decision yet for this query (still processing?).",
        )

    matched_video = None
    if decision.matched_video_id:
        matched_video = db.get(Video, decision.matched_video_id)

    query_row = db.get(QueryPost, query_uuid)
    tr_row = db.query(QueryTranscript).filter_by(query_id=query_uuid).one_or_none()
    ocr_rows = (
        db.query(QueryOcrResult)
        .filter_by(query_id=query_uuid)
        .order_by(QueryOcrResult.frame_index)
        .all()
    )
    kf_count = db.query(QueryKeyframe).filter_by(query_id=query_uuid).count()

    cand_rows = (
        db.query(RetrievalCandidate)
        .filter_by(query_id=query_uuid)
        .order_by(RetrievalCandidate.rank)
        .limit(10)
        .all()
    )
    cand_videos = {}
    if cand_rows:
        from sqlalchemy.orm import selectinload

        vids = [c.video_id for c in cand_rows if c.video_id is not None]
        for v in (
            db.query(Video)
            .filter(Video.video_id.in_(vids))
            .options(
                selectinload(Video.source),
                selectinload(Video.transcript),
                selectinload(Video.ocr_results),
            )
            .all()
        ):
            cand_videos[v.video_id] = v

    candidate_metrics: list[CandidateMetricResponse] = []
    for idx, c in enumerate(cand_rows, start=1):
        v = cand_videos.get(c.video_id)
        v_tr = (v.transcript.full_text or "").strip() if (v and v.transcript) else ""
        v_ocr = (
            " | ".join(
                (r.cleaned_text or r.raw_text or "")
                for r in (v.ocr_results if v else [])
                if (r.cleaned_text or r.raw_text)
            ).strip()
        )
        v_loc = (
            " · ".join(
                p
                for p in [
                    v.location_text if v else None,
                    v.district if v else None,
                    v.municipality if v else None,
                    v.province if v else None,
                ]
                if p
            )
            if v
            else None
        )
        candidate_metrics.append(
            CandidateMetricResponse(
                rank=int(c.rank or idx),
                video_id=str(c.video_id),
                title=v.title if v else None,
                source_name=v.source.name if (v and v.source) else None,
                source_url=v.source_url if v else None,
                publication_date=v.publication_ts if v else None,
                location_text=v_loc or None,
                event_category=(
                    v.event_category.value if (v and v.event_category) else None
                ),
                transcript_text=v_tr or None,
                ocr_text=v_ocr or None,
                final_score=round(float(c.final_score or 0.0), 4),
                visual_score=round(float(c.visual_score or 0.0), 4),
                hash_score=round(float(c.hash_score or 0.0), 4),
                transcript_score=round(float(c.transcript_score or 0.0), 4),
                ocr_score=round(float(c.ocr_score or 0.0), 4),
                metadata_score=round(float(c.metadata_score or 0.0), 4),
                hash_matches=int(c.hash_matches or 0),
                visual_frame_matches=int(c.visual_frame_matches or 0),
                temporal_consistent=bool(c.temporal_consistent),
            )
        )

    # Use matched_video if decision accepted it, otherwise show top-1 candidate in comparison card
    compare_video = matched_video or (cand_videos.get(cand_rows[0].video_id) if cand_rows else None)
    comp_tr = (
        (compare_video.transcript.full_text or "").strip()
        if (compare_video and compare_video.transcript)
        else ""
    )
    comp_ocr = (
        " | ".join(
            (r.cleaned_text or r.raw_text or "")
            for r in (compare_video.ocr_results if compare_video else [])
            if (r.cleaned_text or r.raw_text)
        ).strip()
    )
    comp_loc = (
        " · ".join(
            p
            for p in [
                compare_video.location_text if compare_video else None,
                compare_video.district if compare_video else None,
                compare_video.municipality if compare_video else None,
                compare_video.province if compare_video else None,
            ]
            if p
        )
        if compare_video
        else None
    )

    # NLP verdict parameters: use the block stored with the decision when present;
    # otherwise recompute from the stored texts (older Neon decisions predate it),
    # scored against the accepted candidate if any, else the top-1 candidate.
    query_ocr_text = " | ".join(
        (r.cleaned_text or r.raw_text or "") for r in ocr_rows if (r.cleaned_text or r.raw_text)
    )
    scored_candidate = next(
        (c for c in cand_rows if str(c.candidate_id) == str(decision.matched_candidate_id)),
        cand_rows[0] if cand_rows else None,
    )
    nlp_evidence = _evidence_block(decision, "nlp_evidence") or build_nlp_evidence(
        caption_text=query_row.caption_text if query_row else None,
        query_transcript_text=tr_row.full_text if tr_row else None,
        query_ocr_text=query_ocr_text,
        matched_transcript_text=comp_tr,
        matched_ocr_text=comp_ocr,
        query_transcript_language=tr_row.language if tr_row else None,
        matched_transcript_language=(
            compare_video.transcript.language
            if compare_video is not None and compare_video.transcript is not None
            else None
        ),
        transcript_score=float(scored_candidate.transcript_score or 0.0) if scored_candidate else None,
        ocr_score=float(scored_candidate.ocr_score or 0.0) if scored_candidate else None,
        candidate_accepted=decision.matched_video_id is not None,
    )

    diagnostics = QueryDiagnosticsResponse(
        caption_text=query_row.caption_text if query_row else None,
        ocr_text=query_ocr_text,
        transcript_text=tr_row.full_text if tr_row else None,
        transcript_language=tr_row.language if tr_row else None,
        keyframe_count=int(kf_count),
        post_timestamp=query_row.post_timestamp if query_row else None,
        claimed_date=query_row.claimed_date if query_row else None,
        claimed_period=(decision.evidence_report or {}).get("claimed_period"),
        relative_date_phrase=(decision.evidence_report or {}).get("relative_date_phrase"),
        claimed_location=query_row.claimed_location if query_row else None,
        claimed_event_category=(
            query_row.claimed_event_category.value
            if (query_row and query_row.claimed_event_category)
            else None
        ),
        matched_title=compare_video.title if compare_video else None,
        matched_source_name=(
            compare_video.source.name
            if (compare_video and compare_video.source)
            else None
        ),
        matched_source_tier=(
            compare_video.source.reliability_tier
            if (compare_video and compare_video.source)
            else None
        ),
        matched_publication_date=compare_video.publication_ts if compare_video else None,
        matched_location=comp_loc or None,
        matched_event_category=(
            compare_video.event_category.value
            if (compare_video and compare_video.event_category)
            else None
        ),
        matched_transcript_text=comp_tr or None,
        matched_ocr_text=comp_ocr or None,
        caption_word_count=int((nlp_evidence.get("caption") or {}).get("word_count", 0)),
        query_transcript_word_count=int((nlp_evidence.get("query_transcript") or {}).get("word_count", 0)),
        matched_transcript_word_count=int((nlp_evidence.get("matched_transcript") or {}).get("word_count", 0)),
        query_ocr_word_count=int((nlp_evidence.get("query_ocr") or {}).get("word_count", 0)),
        matched_ocr_word_count=int((nlp_evidence.get("matched_ocr") or {}).get("word_count", 0)),
        shared_transcript_tokens=int(nlp_evidence.get("shared_transcript_tokens", 0) or 0),
        shared_ocr_tokens=int(nlp_evidence.get("shared_ocr_tokens", 0) or 0),
        min_final_score_threshold=float(settings.min_final_score_for_match),
        visual_similarity_floor=float(settings.visual_similarity_floor),
    )

    # Older stored decisions rarely carry claim_assessment (1 of 397 in Neon);
    # recompute the same per-facet comparison from the stored claimed facets
    # so the presented verdict always shows date/location/event statuses.
    claim_assessment = _evidence_block(decision, "claim_assessment")
    if claim_assessment is None and compare_video is not None and query_row is not None:
        stored_period = (decision.evidence_report or {}).get("claimed_period")
        period = None
        if isinstance(stored_period, list) and len(stored_period) == 2:
            try:
                from datetime import date as _date

                period = (_date.fromisoformat(str(stored_period[0])), _date.fromisoformat(str(stored_period[1])))
            except ValueError:
                period = None
        claim_assessment = _claim_context_assessment(
            StructuredClaim(
                claimed_date=query_row.claimed_date,
                claimed_location=query_row.claimed_location,
                claimed_event_category=query_row.claimed_event_category,
                claimed_period=period,
                period=period,
                relative_phrase=(decision.evidence_report or {}).get("relative_date_phrase"),
            ),
            compare_video,
        )

    return EvidenceReportResponse(
        query_id=str(decision.query_id),
        label=decision.label.value,
        confidence_score=float(decision.confidence_score or 0),
        matched_video_id=str(matched_video.video_id) if matched_video else None,
        matched_source_name=(
            matched_video.source.name
            if matched_video is not None and matched_video.source is not None
            else None
        ),
        matched_source_url=matched_video.source_url if matched_video else None,
        matched_title=matched_video.title if matched_video else None,
        matched_publication_date=matched_video.publication_ts if matched_video else None,
        explanation=decision.explanation or "",
        warnings=(decision.evidence_report or {}).get("warnings", []),
        forensics=(decision.evidence_report or {}).get("forensics"),
        geometric=_evidence_block(decision, "geometric"),
        copy_evidence=_evidence_block(decision, "copy"),
        audio=_evidence_block(decision, "audio"),
        structure_hint=_evidence_block(decision, "structure_hint"),
        provenance=_evidence_block(decision, "provenance"),
        claim_assessment=claim_assessment,
        timing=_evidence_block(decision, "timing"),
        nlp_evidence=nlp_evidence,
        diagnostics=diagnostics,
        candidates=candidate_metrics,
    )
