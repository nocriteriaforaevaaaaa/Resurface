"""Unit tests for claim extraction and the decision gate.

These tests construct SQLAlchemy model instances without a session, so they do
not touch the shared Postgres database or the FAISS index.
"""
from datetime import datetime, timedelta, timezone
import uuid

from src.db.models import DecisionLabel, EventCategory, RetrievalCandidate, Source, Video
from src.verification.claim_extraction import StructuredClaim, extract_claim
from src.verification.decision_logic import decide, effective_evidence_quality


def _video(
    *,
    tier: int = 1,
    verified: bool = True,
    evidence_quality: float | None = None,
    publication: datetime | None = None,
    category: EventCategory = EventCategory.earthquake,
) -> Video:
    source = Source(
        source_id=uuid.uuid4(),
        name="Test source",
        reliability_tier=tier,
        is_verified=verified,
    )
    return Video(
        video_id=uuid.uuid4(),
        source=source,
        title="Historical clip",
        source_url="https://example.com/video",
        is_verified_subset=verified,
        evidence_quality_score=evidence_quality,
        publication_ts=publication or datetime(2015, 1, 1, tzinfo=timezone.utc),
        event_category=category,
    )


def _candidate(video: Video, score: float = 0.9) -> RetrievalCandidate:
    return RetrievalCandidate(
        candidate_id=uuid.uuid4(),
        video_id=video.video_id,
        final_score=score,
        visual_score=0.8,
        hash_score=0.2,
        hash_matches=1,
    )


def test_naive_claim_date_does_not_raise_and_is_old():
    video = _video(category=EventCategory.earthquake)
    claim = StructuredClaim(
        claimed_date=datetime(2026, 11, 8),  # deliberately naive
        claimed_location=None,
        claimed_event_category=EventCategory.earthquake,
    )

    report = decide(_candidate(video), video, claim)

    assert report.label == DecisionLabel.old_video_reposted_as_recent
    assert report.matched_video_id == str(video.video_id)


def test_category_mismatch_is_old_even_without_a_date():
    video = _video(category=EventCategory.earthquake)
    claim = StructuredClaim(
        claimed_date=None,
        claimed_location=None,
        claimed_event_category=EventCategory.flood,
    )

    report = decide(_candidate(video), video, claim)

    assert report.label == DecisionLabel.old_video_reposted_as_recent


def test_visual_lookalike_without_copy_evidence_is_insufficient():
    """A generic river clip must not be accused of being an old archival video just
    because OpenCLIP gives it high semantic similarity to muddy flood/landslide footage."""
    video = _video(category=EventCategory.landslide)
    candidate = RetrievalCandidate(
        candidate_id=uuid.uuid4(),
        video_id=video.video_id,
        final_score=0.86,
        visual_score=0.82,
        hash_score=0.0,
        transcript_score=0.0,
        ocr_score=0.0,
        hash_matches=0,
    )

    report = decide(
        candidate,
        video,
        StructuredClaim(None, None, EventCategory.flood),
    )

    assert report.label == DecisionLabel.insufficient_evidence
    assert report.matched_video_id is None
    assert any("visual_only_candidate_rejected" in w for w in report.warnings)


def test_insufficient_verdict_still_carries_claim_assessment():
    """Presented insufficient verdicts must still show the per-facet comparison."""
    video = _video(category=EventCategory.earthquake)
    claim = StructuredClaim(
        claimed_date=datetime(2026, 11, 8, tzinfo=timezone.utc),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )

    report = decide(_candidate(video, score=0.1), video, claim)

    assert report.label == DecisionLabel.insufficient_evidence
    assert report.claim_assessment is not None
    assert report.claim_assessment["date"]["status"] == "conflict"
    assert report.claim_assessment["event"]["status"] == "conflict"
    assert "claim_assessment" in report.to_dict()


def test_visual_only_rejection_still_carries_claim_assessment():
    video = _video(category=EventCategory.landslide)
    candidate = RetrievalCandidate(
        candidate_id=uuid.uuid4(),
        video_id=video.video_id,
        final_score=0.86,
        visual_score=0.82,
        hash_score=0.0,
        transcript_score=0.0,
        ocr_score=0.0,
        hash_matches=0,
    )
    claim = StructuredClaim(None, "Kathmandu", EventCategory.flood)

    report = decide(candidate, video, claim)

    assert report.label == DecisionLabel.insufficient_evidence
    assert report.claim_assessment is not None
    assert report.claim_assessment["event"]["status"] == "conflict"
    assert report.claim_assessment["location"]["status"] == "unknown"


def test_no_claim_does_not_fabricate_a_context_mismatch():
    video = _video(category=EventCategory.landslide)

    report = decide(_candidate(video), video, StructuredClaim(None, None, None))

    assert report.label == DecisionLabel.recent_or_correctly_contextualised


def test_consistent_context_is_recent_or_contextualised():
    publication = datetime(2026, 11, 1, tzinfo=timezone.utc)
    video = _video(category=EventCategory.flood, publication=publication)
    claim = StructuredClaim(
        claimed_date=publication + timedelta(hours=2),
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )

    report = decide(_candidate(video), video, claim)

    assert report.label == DecisionLabel.recent_or_correctly_contextualised


def test_below_score_threshold_is_insufficient():
    video = _video()
    claim = StructuredClaim(None, None, None)

    report = decide(_candidate(video, score=0.1), video, claim)

    assert report.label == DecisionLabel.insufficient_evidence
    assert report.matched_video_id is None


def test_missing_evidence_quality_uses_verified_fallback():
    video = _video(tier=5, verified=True, evidence_quality=None)

    assert effective_evidence_quality(video) >= 0.6

    report = decide(
        _candidate(video),
        video,
        StructuredClaim(None, None, EventCategory.flood),
    )
    assert report.label == DecisionLabel.old_video_reposted_as_recent
    assert any("evidence_quality_score" in warning for warning in report.warnings)


def test_unverified_low_tier_source_is_insufficient():
    video = _video(tier=5, verified=False, evidence_quality=None)

    report = decide(
        _candidate(video),
        video,
        StructuredClaim(None, None, EventCategory.flood),
    )

    assert report.label == DecisionLabel.insufficient_evidence


def test_explicit_evidence_quality_overrides_fallback():
    video = _video(tier=5, verified=True, evidence_quality=0.1)

    assert effective_evidence_quality(video) == 0.1


def test_extract_claim_normalises_dates_and_prioritises_caption():
    reference = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)

    claim = extract_claim(
        caption_text="Flood in Kathmandu today",
        ocr_text="earthquake in Nepal",
        transcript_text="an unrelated earthquake report",
        post_timestamp=reference,
    )

    assert claim.claimed_date is not None
    assert claim.claimed_date.tzinfo is not None
    assert claim.claimed_event_category == EventCategory.flood
    assert claim.claimed_location == "Kathmandu"


def test_extract_claim_does_not_match_now_inside_know():
    reference = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)

    claim = extract_claim(
        caption_text="I know this video",
        ocr_text="",
        transcript_text="",
        post_timestamp=reference,
    )

    assert claim.claimed_date is None


def test_missing_post_date_is_not_replaced_by_an_ocr_date_or_a_positive_verdict():
    claim = extract_claim("Happening now in KTM", "2020-01-01", "", None)
    assert claim.claimed_date is None
    video = _video()
    video.location_text = "Kathmandu"
    result = decide(_candidate(video), video, claim)
    assert result.label == DecisionLabel.insufficient_evidence
    assert result.matched_video_id == str(video.video_id)


def test_post_day_and_place_aliases_produce_identical_file_verdicts():
    posted = datetime(2026, 10, 11, 20, tzinfo=timezone.utc)
    for reference_day, expected in [(posted, DecisionLabel.recent_or_correctly_contextualised),
                                    (posted - timedelta(days=10), DecisionLabel.old_video_reposted_as_recent)]:
        video = _video(publication=reference_day, category=EventCategory.flood)
        video.location_text = "Kathmandu"
        for caption in ("KTM flood happening now", "Kathmandu flood happening now", "#KTMFlood happening now"):
            claim = extract_claim(caption, "", "", posted)
            assert claim.claimed_location == "Kathmandu"
            assert claim.claimed_date.date().isoformat() == "2026-10-12"
            assert decide(_candidate(video), video, claim).label == expected


def test_extract_claim_parses_embedded_date_as_aware_utc():
    reference = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)

    claim = extract_claim(
        caption_text="Earthquake in Nepal on 1 January 2015",
        ocr_text="",
        transcript_text="",
        post_timestamp=reference,
    )

    assert claim.claimed_date is not None
    assert claim.claimed_date.tzinfo is not None
    assert claim.claimed_date.year == 2015


def test_location_mismatch_is_flagged_as_old_repost():
    publication = datetime(2026, 10, 11, tzinfo=timezone.utc)
    video = _video(category=EventCategory.flood, publication=publication)
    video.location_text = "Melamchi Municipality, Sindhupalchok, Bagmati Province"

    # Same event category and same date, but false location ("Kathmandu" vs "Melamchi, Sindhupalchok")
    claim = StructuredClaim(
        claimed_date=publication,
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )

    report = decide(_candidate(video), video, claim)
    assert report.label == DecisionLabel.old_video_reposted_as_recent
    assert "location_mismatch" in report.explanation


def test_location_mismatch_from_title_when_location_columns_empty():
    publication = datetime(2024, 6, 26, tzinfo=timezone.utc)
    video = _video(category=EventCategory.flood, publication=publication)
    video.title = "विराटनगरका बस्तीमा पस्यो खोलाको बाढी, ५ सय घर डुबानमा|| Nepal Times"
    video.location_text = None

    claim = StructuredClaim(
        claimed_date=publication,
        claimed_location="Kathmandu",
        claimed_event_category=EventCategory.flood,
    )

    report = decide(_candidate(video), video, claim)
    assert report.label == DecisionLabel.old_video_reposted_as_recent
    assert "location_mismatch" in report.explanation


def test_ktm_caption_conflicts_with_trustworthy_gorkha_reference():
    video = _video(
        category=EventCategory.flood,
        publication=datetime(2024, 6, 26, tzinfo=timezone.utc),
    )
    video.location_text = "Gorkha, Gandaki Province"
    claim = extract_claim(
        caption_text="Floods in ktm lead to rescue operations today",
        ocr_text="Earthquake in Doti",
        transcript_text="",
        post_timestamp=datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
    )

    # The typed caption is the claim: ktm is normalised to Kathmandu and is not
    # silently replaced by OCR.
    assert claim.claimed_location == "Kathmandu"
    assert claim.claimed_event_category == EventCategory.flood

    report = decide(_candidate(video, score=0.9), video, claim)
    assert report.label == DecisionLabel.old_video_reposted_as_recent
    assert report.matched_video_id == str(video.video_id)
    assert report.confidence_score == 0.9
    assert report.claim_assessment["location"]["status"] == "conflict"
    assert "location_mismatch" in report.explanation
    assert "context is consistent" not in report.explanation.lower()


def test_ktm_caption_location_unknown_without_trustworthy_reference():
    video = _video(
        category=EventCategory.flood,
        publication=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    video.location_text = None
    video.district = None
    video.municipality = None
    video.province = None
    claim = extract_claim(
        caption_text="Floods in ktm lead to rescue operations today",
        ocr_text="",
        transcript_text="",
        post_timestamp=datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
    )
    assert claim.claimed_location == "Kathmandu"

    report = decide(_candidate(video, score=0.9), video, claim)
    # Footage identity/score are preserved, but location is explicitly unresolved —
    # it is neither invented as a conflict nor described as consistent.
    assert report.matched_video_id == str(video.video_id)
    assert report.confidence_score == 0.9
    assert report.claim_assessment["location"]["status"] == "unknown"
    assert any("location_comparison_unknown" in warning for warning in report.warnings)
    assert "not fully established" in report.explanation
    assert "consistent with the extracted claim facets" not in report.explanation


def test_today_requires_trustworthy_post_date_anchor():
    caption = "Floods in Kathmandu today"
    assert extract_claim(caption, "", "", None).claimed_date is None
    assert extract_claim(caption, "", "", datetime(2026, 1, 1, 12)).claimed_date is None
    anchored = extract_claim(
        caption, "", "", datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    )
    assert anchored.claimed_date is not None
    assert anchored.claimed_date.date().isoformat() == "2026-01-01"


def test_typed_caption_facets_are_not_replaced_by_ocr():
    claim = extract_claim(
        caption_text="Floods today",
        ocr_text="Earthquake in Gorkha on 2021-01-01",
        transcript_text="Landslide in Doti",
        post_timestamp=datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
    )
    assert claim.claimed_event_category == EventCategory.flood
    assert claim.claimed_location is None


def test_nepali_devanagari_and_romanized_claim_extraction():
    reference = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
    claim = extract_claim(
        caption_text="डोटीमा आज ठूलो भूकम्प गयो",
        ocr_text="",
        transcript_text="",
        post_timestamp=reference,
    )
    assert claim.claimed_event_category == EventCategory.earthquake
    assert claim.claimed_location == "Doti"
    assert claim.claimed_date is not None
