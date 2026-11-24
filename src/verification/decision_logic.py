"""Evidence comparison and 3-class decision (Section 5.12, 5.13)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from src.config import settings
from src.db.models import DecisionLabel, RetrievalCandidate, Video
from src.verification.claim_extraction import StructuredClaim, extract_canonical_locations

SAME_EVENT_DATE_TOLERANCE = timedelta(days=2)


@dataclass
class EvidenceReport:
    label: DecisionLabel
    confidence_score: float
    matched_video_id: str | None
    explanation: str
    warnings: list[str] = field(default_factory=list)
    forensics: dict | None = None

    def to_dict(self) -> dict:
        payload = {
            "label": self.label.value,
            "confidence_score": self.confidence_score,
            "matched_video_id": self.matched_video_id,
            "explanation": self.explanation,
            "warnings": self.warnings,
        }
        if self.forensics is not None:
            payload["forensics"] = self.forensics
        return payload


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def effective_evidence_quality(video: Video) -> float:
    """Return the evidence-quality score used by the decision gate.

    ``videos.evidence_quality_score`` is an optional manual annotation.  When it
    is missing (the current repository state), fall back to the source
    reliability tier.  Videos in the manually verified subset receive a
    conservative floor so that a strong match from a low-tier re-upload channel
    can still be reported as old/reposted; the source tier continues to
    influence the metadata component of the reranking score.
    """
    if video.evidence_quality_score is not None:
        return float(video.evidence_quality_score)

    tier = video.source.reliability_tier if video.source is not None else 3
    tier_score = 1.0 - (tier - 1) / 4.0  # tier 1 -> 1.0, tier 5 -> 0.0

    if video.is_verified_subset:
        return max(0.6, tier_score)
    return tier_score


def _locations_conflict(claimed_location: str | None, matched_video: Video) -> bool:
    """Check whether an explicit specific location claim conflicts with the historical video's location."""
    if not claimed_location:
        return False
    video_loc_parts = [
        matched_video.location_text or "",
        matched_video.district or "",
        matched_video.municipality or "",
        matched_video.province or "",
    ]
    video_loc_str = " ".join(p for p in video_loc_parts if p).strip()
    if not video_loc_str and matched_video.title:
        # Fallback to canonical location extraction from the video title when explicit
        # location metadata columns are blank.
        title_locs = extract_canonical_locations(matched_video.title)
        if title_locs:
            video_loc_str = " ".join(sorted(title_locs))
    if not video_loc_str:
        return False

    # Broad country/nationwide scope does not conflict with a specific district unless
    # both sides specify disjoint specific districts/places.
    broad_terms = {"nepal", "nationwide"}
    if claimed_location.strip().lower() in broad_terms or video_loc_str.lower() in broad_terms:
        return False

    claimed_canon = extract_canonical_locations(claimed_location)
    video_canon = extract_canonical_locations(video_loc_str)
    if claimed_canon and video_canon:
        return claimed_canon.isdisjoint(video_canon)

    # Substring fallback for non-gazetteer place names
    c_low = claimed_location.strip().lower()
    v_low = video_loc_str.lower()
    if c_low in v_low or v_low in c_low:
        return False
    return bool(claimed_canon and not video_canon and "nationwide" not in v_low)


def _contexts_conflict(claim: StructuredClaim, matched_video: Video) -> list[str]:
    conflicts: list[str] = []
    if (
        claim.claimed_event_category
        and matched_video.event_category
        and claim.claimed_event_category != matched_video.event_category
    ):
        conflicts.append("event_category_mismatch")

    claim_date = _as_utc(claim.claimed_date)
    publication_date = _as_utc(matched_video.publication_ts)
    if claim_date and publication_date:
        delta = abs(claim_date - publication_date)
        if delta > SAME_EVENT_DATE_TOLERANCE:
            conflicts.append("date_mismatch")

    if _locations_conflict(claim.claimed_location, matched_video):
        conflicts.append("location_mismatch")

    return conflicts


def decide(
    best_candidate: RetrievalCandidate | None,
    matched_video: Video | None,
    claim: StructuredClaim,
) -> EvidenceReport:
    """Implements the decision diamond in Figure 5.1."""
    if (
        best_candidate is None
        or matched_video is None
        or float(best_candidate.final_score or 0) < settings.min_final_score_for_match
        or effective_evidence_quality(matched_video) < settings.min_source_reliability_for_decision
    ):
        return EvidenceReport(
            label=DecisionLabel.insufficient_evidence,
            confidence_score=float(best_candidate.final_score) if best_candidate else 0.0,
            matched_video_id=None,
            explanation=(
                "No sufficiently reliable historical match was found. This does not prove "
                "the video is new -- only that no confident match exists in the repository."
            ),
        )

    warnings = []
    if matched_video.evidence_quality_score is None:
        warnings.append(
            "evidence_quality_score missing; used the verified-source fallback"
        )

    conflicts = _contexts_conflict(claim, matched_video)
    if conflicts:
        published = (
            matched_video.publication_ts.date()
            if matched_video.publication_ts is not None
            else "an unknown date"
        )
        source_name = (
            matched_video.source.name
            if matched_video.source is not None
            else "an unknown source"
        )
        conflict_desc = ", ".join(conflicts)
        return EvidenceReport(
            label=DecisionLabel.old_video_reposted_as_recent,
            confidence_score=float(best_candidate.final_score),
            matched_video_id=str(matched_video.video_id),
            explanation=(
                f"Matched an earlier video published {published} by {source_name}, "
                f"whose recorded context conflicts with the claim made in the new post ({conflict_desc})."
            ),
            warnings=warnings,
        )

    return EvidenceReport(
        label=DecisionLabel.recent_or_correctly_contextualised,
        confidence_score=float(best_candidate.final_score),
        matched_video_id=str(matched_video.video_id),
        explanation="Matched historical context is consistent with the claim in the new post.",
        warnings=warnings,
    )
