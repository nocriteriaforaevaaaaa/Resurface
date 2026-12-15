"""Phase 3: Cross-Modal Entailment Verifier & Multi-Dimensional Forensic Scorer (SNIFFER / CMIE style).

Moves beyond binary rules by computing a decomposable 4-dimensional verification
vector between the query post (caption, OCR, ASR, and VLM visual grounding) and
the retrieved historical video evidence:
  1. ``temporal_consistency_score`` in [0, 1] (1.0 = consistent, 0.0 = hard date conflict)
  2. ``spatial_consistency_score`` in [0, 1] (1.0 = matching Nepal district/landmark, 0.0 = disjoint location)
  3. ``event_consistency_score`` in [0, 1] (1.0 = matching disaster/event type, 0.0 = mismatched event)
  4. ``internal_visual_claim_score`` in [0, 1] (VLM visual-caption entailment & scene agreement)

Also classifies the detected misinformation into a fine-grained **5-Class
Forensic Taxonomy** for Q1 journal analysis while remaining 100% compatible
with the database's 3-class ``DecisionLabel`` enum:
  * ``AUTHENTIC_CONTEXT``: Historical/recent match with consistent time, location, and event.
  * ``TEMPORAL_OOC_REPOST``: Authentic old footage reposted with a false recent timestamp.
  * ``GEOGRAPHIC_OOC_REPOST``: Authentic footage attributed to the wrong district/municipality.
  * ``CROSS_MODAL_TAMPERED_OOC``: Old footage modified with a diverging audio track (AI voiceover/redub) or fake text overlay.
  * ``UNVERIFIED_OR_SYNTHETIC``: No reliable repository match (with synthetic/CGI forensic probability).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from src.db.models import EventCategory, Video
from src.features.dinov2_vlm import VLMVisualAnalysis
from src.verification.claim_extraction import StructuredClaim
from src.verification.decision_logic import _location_comparison
from src.verification.forensics import ForensicAnalysis

SAME_EVENT_DATE_TOLERANCE = timedelta(days=2)

# Co-occurring monsoon hazards in Nepal (often reported interchangeably in news headlines)
_CO_OCCURRING_EVENTS = {EventCategory.flood, EventCategory.landslide}


@dataclass
class EntailmentReport:
    temporal_consistency: float
    spatial_consistency: float
    event_consistency: float
    visual_claim_entailment: float
    overall_context_entailment: float
    conflict_dimensions: list[str] = field(default_factory=list)
    forensic_taxonomy: str = "UNVERIFIED_OR_SYNTHETIC"
    reasoning_chain: list[str] = field(default_factory=list)
    location_status: str = "unknown"
    date_status: str = "unknown"
    event_status: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "temporal_consistency": round(self.temporal_consistency, 4),
            "spatial_consistency": round(self.spatial_consistency, 4),
            "event_consistency": round(self.event_consistency, 4),
            "visual_claim_entailment": round(self.visual_claim_entailment, 4),
            "overall_context_entailment": round(self.overall_context_entailment, 4),
            "conflict_dimensions": self.conflict_dimensions,
            "forensic_taxonomy": self.forensic_taxonomy,
            "reasoning_chain": self.reasoning_chain,
            "location_consistency": self.location_status,
            "date_consistency": self.date_status,
            "event_status": self.event_status,
        }


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def evaluate_cross_modal_entailment(
    claim: StructuredClaim,
    matched_video: Video | None,
    vlm_analysis: VLMVisualAnalysis | None = None,
    forensics: ForensicAnalysis | None = None,
) -> EntailmentReport:
    """Decomposable NLI-style entailment verification across Time, Space, Event, and Visuals."""
    if matched_video is None:
        synth_p = forensics.synthetic_media_probability if forensics else 0.0
        tax = "SUSPECTED_AI_SYNTHETIC" if synth_p >= 0.55 else "UNVERIFIED_NO_ARCHIVAL_MATCH"
        return EntailmentReport(
            temporal_consistency=0.5,
            spatial_consistency=0.5,
            event_consistency=0.5,
            visual_claim_entailment=vlm_analysis.visual_caption_consistency if vlm_analysis else 0.5,
            overall_context_entailment=0.5,
            conflict_dimensions=[],
            forensic_taxonomy=tax,
            reasoning_chain=[
                "No candidate video in the historical repository exceeded the multimodal verification threshold."
            ],
        )

    conflicts: list[str] = []
    reasons: list[str] = []

    # 1. Temporal Entailment
    claim_date = _as_utc(claim.claimed_date)
    pub_date = _as_utc(matched_video.publication_ts)
    if claim_date is None:
        date_status = "not_claimed"
        temp_score = 0.75
        reasons.append("Temporal check NEUTRAL: no explicit claimed event date was extracted from the submitted caption.")
    elif not (claim_date and pub_date):
        date_status = "unknown"
        temp_score = 0.5
        reasons.append("Temporal check UNRESOLVED: the claimed date cannot be compared without a documented archive publication date.")
    else:
        delta = claim_date - pub_date
        if delta < -SAME_EVENT_DATE_TOLERANCE:
            date_status = "unknown"
            temp_score = 0.5
            reasons.append("Temporal check UNRESOLVED: publication after a claimed event leaves its filming date unresolved.")
        elif delta <= SAME_EVENT_DATE_TOLERANCE:
            date_status = "consistent"
            temp_score = 1.0
            reasons.append(
                f"Temporal check PASSED: claimed date ({claim_date.date()}) aligns with archival publication ({pub_date.date()})."
            )
        else:
            date_status = "conflict"
            # Smooth decay from 2 days to 30 days
            days_off = delta.total_seconds() / 86400.0
            temp_score = max(0.0, 0.25 * (1.0 - min(1.0, (days_off - 2.0) / 30.0)))
            conflicts.append("date_mismatch")
            reasons.append(
                f"Temporal check CONFLICT: post claims {claim_date.date()}, but archival source was published on {pub_date.date()} ({int(days_off)} days difference)."
            )

    # 2. Spatial (Geographic) Entailment across Nepal's 77 Districts & Landmarks.
    # Reuse the decision layer's provenance-aware comparison so a same-footage match
    # never promotes a vague/absent archive location into spatial consistency.
    location_cmp = _location_comparison(claim.claimed_location, matched_video)
    location_status = location_cmp["status"]
    if location_status == "conflict":
        spat_score = 0.0
        conflicts.append("location_mismatch")
        reasons.append(
            f"Spatial check CONFLICT: post claims '{location_cmp['claimed_location']}' "
            f"({location_cmp['claimed_canonical']}), whereas the archive record places it at "
            f"'{location_cmp['reference_location']}' ({location_cmp['reference_canonical']}, "
            f"source: {location_cmp['reference_source']})."
        )
    elif location_status == "consistent":
        broad_claim = (claim.claimed_location or "").strip().lower() in {"nepal", "nationwide"}
        spat_score = 0.85 if broad_claim else 1.0
        reasons.append(
            f"Spatial check PASSED: claimed '{location_cmp['claimed_location']}' is consistent with "
            f"archive location '{location_cmp['reference_location']}' (source: {location_cmp['reference_source']})."
        )
    elif location_status == "not_claimed":
        spat_score = 0.8
        reasons.append("Spatial check NEUTRAL: no claimed location was extracted from the submitted caption.")
    else:
        spat_score = 0.5
        reasons.append(
            "Spatial check UNRESOLVED: "
            f"claimed '{location_cmp['claimed_location']}' cannot be reliably compared with "
            f"archive location '{location_cmp['reference_location'] or 'not documented'}' "
            f"(source: {location_cmp['reference_source']})."
        )

    # 3. Event Category Entailment
    if claim.claimed_event_category and matched_video.event_category:
        if claim.claimed_event_category == matched_video.event_category:
            event_status = "consistent"
            ev_score = 1.0
            reasons.append(
                f"Event check PASSED: claimed event '{claim.claimed_event_category.value}' matches archival category."
            )
        elif (
            claim.claimed_event_category in _CO_OCCURRING_EVENTS
            and matched_video.event_category in _CO_OCCURRING_EVENTS
        ):
            event_status = "conflict"
            ev_score = 0.50
            conflicts.append("event_category_mismatch")
            reasons.append(
                f"Event check CONFLICT: post claims '{claim.claimed_event_category.value}' on archival '{matched_video.event_category.value}' footage."
            )
        else:
            event_status = "conflict"
            ev_score = 0.0
            conflicts.append("event_category_mismatch")
            reasons.append(
                f"Event check CONFLICT: post claims '{claim.claimed_event_category.value}', contradicting archival category '{matched_video.event_category.value}'."
            )
    elif claim.claimed_event_category:
        event_status = "unknown"
        ev_score = 0.5
        reasons.append("Event check UNRESOLVED: the claimed event category cannot be compared without an archive event category.")
    else:
        event_status = "not_claimed"
        ev_score = 0.80

    # 4. Internal VLM Visual-Claim Entailment
    vis_claim_score = vlm_analysis.visual_caption_consistency if vlm_analysis else 0.5
    if forensics and forensics.vlm_claim_contradiction:
        vis_claim_score = min(vis_claim_score, 0.15)
        reasons.append(
            "Internal VLM check ALERT: visual scene semantics directly contradict the event claimed in the caption."
        )

    overall = float(0.40 * temp_score + 0.30 * spat_score + 0.30 * ev_score)

    # Determine fine-grained 5-class forensic taxonomy label
    claimed_statuses = {
        "date": date_status,
        "location": location_status,
        "event": event_status,
    }
    has_unknown_claimed_facet = any(status == "unknown" for status in claimed_statuses.values())
    has_consistent_claimed_facet = any(status == "consistent" for status in claimed_statuses.values())
    if not conflicts and has_unknown_claimed_facet:
        taxonomy = "UNVERIFIED_CONTEXT"
    elif not conflicts and has_consistent_claimed_facet:
        taxonomy = "AUTHENTIC_CONTEXT"
    elif not conflicts:
        taxonomy = "UNVERIFIED_CONTEXT"
    elif forensics and (forensics.audio_tampering_suspected or forensics.overlay_tampering_suspected):
        taxonomy = "CROSS_MODAL_TAMPERED_OOC"
    elif "location_mismatch" in conflicts and "date_mismatch" not in conflicts:
        taxonomy = "GEOGRAPHIC_OOC_REPOST"
    else:
        taxonomy = "TEMPORAL_OOC_REPOST"

    return EntailmentReport(
        temporal_consistency=temp_score,
        spatial_consistency=spat_score,
        event_consistency=ev_score,
        visual_claim_entailment=vis_claim_score,
        overall_context_entailment=overall,
        conflict_dimensions=conflicts,
        forensic_taxonomy=taxonomy,
        reasoning_chain=reasons,
        location_status=location_status,
        date_status=date_status,
        event_status=event_status,
    )
