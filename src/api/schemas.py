"""Pydantic request/response models for the REST API (Figure 6.1)."""
from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel


class QuerySubmitResponse(BaseModel):
    query_id: str
    status: str


class QueryStatusResponse(BaseModel):
    query_id: str
    status: str
    label: str | None = None


class CandidateMetricResponse(BaseModel):
    rank: int
    video_id: str
    title: str | None = None
    source_name: str | None = None
    source_url: str | None = None
    publication_date: datetime | None = None
    location_text: str | None = None
    event_category: str | None = None
    transcript_text: str | None = None
    ocr_text: str | None = None
    final_score: float = 0.0
    visual_score: float = 0.0
    hash_score: float = 0.0
    transcript_score: float = 0.0
    ocr_score: float = 0.0
    metadata_score: float = 0.0
    hash_matches: int = 0
    visual_frame_matches: int = 0
    temporal_consistent: bool = False


class QueryDiagnosticsResponse(BaseModel):
    caption_text: str | None = None
    ocr_text: str | None = None
    transcript_text: str | None = None
    transcript_language: str | None = None
    keyframe_count: int = 0
    post_timestamp: datetime | None = None
    claimed_date: datetime | None = None
    claimed_period: tuple[date, date] | None = None
    relative_date_phrase: str | None = None
    claimed_location: str | None = None
    claimed_event_category: str | None = None
    matched_title: str | None = None
    matched_source_name: str | None = None
    matched_source_tier: int | None = None
    matched_publication_date: datetime | None = None
    matched_location: str | None = None
    matched_event_category: str | None = None
    matched_transcript_text: str | None = None
    matched_ocr_text: str | None = None
    # NLP verdict parameters (word counts a presenter quotes first): raw word
    # counts per text source plus the shared informative-token overlap.
    caption_word_count: int = 0
    query_transcript_word_count: int = 0
    matched_transcript_word_count: int = 0
    query_ocr_word_count: int = 0
    matched_ocr_word_count: int = 0
    shared_transcript_tokens: int = 0
    shared_ocr_tokens: int = 0
    min_final_score_threshold: float = 0.55
    visual_similarity_floor: float = 0.65


class EvidenceReportResponse(BaseModel):
    query_id: str
    label: str
    confidence_score: float
    matched_video_id: str | None
    matched_source_name: str | None = None
    matched_source_url: str | None = None
    matched_title: str | None = None
    matched_publication_date: datetime | None = None
    explanation: str
    warnings: list[str] = []
    forensics: dict | None = None
    # Already-computed direct-upload evidence blocks (optional/backwards-compatible).
    # These retain the pipeline's native semantics; they are not a second verdict.
    geometric: dict | None = None
    copy_evidence: dict | None = None
    audio: dict | None = None
    structure_hint: dict | None = None
    provenance: dict | None = None
    claim_assessment: dict | None = None
    timing: dict | None = None
    # Full NLP evidence block (per-source word/token stats, shared tokens,
    # transcript/OCR scores, comparability flags); see build_nlp_evidence.
    nlp_evidence: dict | None = None
    diagnostics: QueryDiagnosticsResponse | None = None
    candidates: list[CandidateMetricResponse] = []


class HealthResponse(BaseModel):
    status: str
    database: str
    faiss_index_size: int
