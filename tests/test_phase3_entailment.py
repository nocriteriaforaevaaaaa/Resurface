"""Unit tests for Phase 3: Cross-Modal Entailment Verifier and 5-Class Forensic Taxonomy."""
from datetime import datetime, timezone
import uuid

from src.db.models import EventCategory, Source, Video
from src.features.dinov2_vlm import VLMVisualAnalysis
from src.verification.claim_extraction import StructuredClaim
from src.verification.entailment import evaluate_cross_modal_entailment
from src.verification.forensics import ForensicAnalysis


def _sample_video() -> Video:
    source = Source(
        source_id=uuid.uuid4(),
        name="Kantipur TV",
        reliability_tier=1,
        is_verified=True,
    )
    return Video(
        video_id=uuid.uuid4(),
        source=source,
        title="Melamchi Flood 2021",
        source_url="https://example.com/melamchi",
        publication_ts=datetime(2021, 6, 16, tzinfo=timezone.utc),
        event_category=EventCategory.flood,
        location_text="Melamchi Municipality, Sindhupalchok, Bagmati Province",
        is_verified_subset=True,
    )


def test_entailment_classifies_authentic_context():
    video = _sample_video()
    claim = StructuredClaim(
        claimed_date=datetime(2021, 6, 16, tzinfo=timezone.utc),
        claimed_location="Melamchi",
        claimed_event_category=EventCategory.flood,
    )
    rep = evaluate_cross_modal_entailment(claim, video)
    assert rep.forensic_taxonomy == "AUTHENTIC_CONTEXT"
    assert rep.overall_context_entailment >= 0.95
    assert rep.conflict_dimensions == []


def test_entailment_classifies_geographic_ooc_repost():
    video = _sample_video()
    claim = StructuredClaim(
        claimed_date=datetime(2021, 6, 16, tzinfo=timezone.utc),
        claimed_location="Doti",
        claimed_event_category=EventCategory.flood,
    )
    rep = evaluate_cross_modal_entailment(claim, video)
    assert rep.forensic_taxonomy == "GEOGRAPHIC_OOC_REPOST"
    assert "location_mismatch" in rep.conflict_dimensions
    assert rep.spatial_consistency == 0.0


def test_entailment_classifies_cross_modal_tampered_ooc():
    video = _sample_video()
    claim = StructuredClaim(
        claimed_date=datetime(2026, 11, 24, tzinfo=timezone.utc),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )
    forensics = ForensicAnalysis(
        manipulation_flags=["audio_track_diverges_from_original"],
        audio_tampering_suspected=True,
    )
    rep = evaluate_cross_modal_entailment(claim, video, forensics=forensics)
    assert rep.forensic_taxonomy == "CROSS_MODAL_TAMPERED_OOC"
    assert "date_mismatch" in rep.conflict_dimensions
    assert "location_mismatch" in rep.conflict_dimensions


def test_entailment_ktm_vs_gorkha_is_location_conflict_not_consistent():
    video = _sample_video()
    video.location_text = "Gorkha, Gandaki Province"
    video.district = None
    video.municipality = None
    video.province = None
    claim = StructuredClaim(
        claimed_date=datetime(2021, 6, 16, tzinfo=timezone.utc),
        claimed_location="ktm",
        claimed_event_category=EventCategory.flood,
    )
    rep = evaluate_cross_modal_entailment(claim, video)
    assert rep.location_status == "conflict"
    assert rep.spatial_consistency == 0.0
    assert "location_mismatch" in rep.conflict_dimensions
    assert rep.forensic_taxonomy == "GEOGRAPHIC_OOC_REPOST"


def test_entailment_location_unknown_without_trustworthy_reference():
    video = _sample_video()
    video.location_text = None
    video.district = None
    video.municipality = None
    video.province = None
    video.title = "Historical clip"
    claim = StructuredClaim(
        claimed_date=datetime(2021, 6, 16, tzinfo=timezone.utc),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )
    rep = evaluate_cross_modal_entailment(claim, video)
    assert rep.location_status == "unknown"
    assert "location_mismatch" not in rep.conflict_dimensions
    assert rep.forensic_taxonomy == "UNVERIFIED_CONTEXT"


def test_entailment_classifies_suspected_ai_synthetic_when_unmatched():
    claim = StructuredClaim(
        claimed_date=datetime(2026, 11, 24, tzinfo=timezone.utc),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.earthquake,
    )
    forensics = ForensicAnalysis(synthetic_media_probability=0.72)
    vlm = VLMVisualAnalysis(
        inferred_category=EventCategory.earthquake,
        category_confidence=0.80,
        category_probabilities={"earthquake": 0.80},
        synthetic_visual_probability=0.75,
        visual_caption_consistency=0.65,
    )
    rep = evaluate_cross_modal_entailment(claim, None, vlm_analysis=vlm, forensics=forensics)
    assert rep.forensic_taxonomy == "SUSPECTED_AI_SYNTHETIC"
