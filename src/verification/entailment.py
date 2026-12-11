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
from src.verification.claim_extraction import StructuredClaim, extract_canonical_locations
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
    if claim_date and pub_date:
        delta = claim_date - pub_date
        if delta < -SAME_EVENT_DATE_TOLERANCE:
            temp_score = 0.75
            reasons.append("Publication after a claimed event leaves its filming date unresolved.")
        elif delta <= SAME_EVENT_DATE_TOLERANCE:
            temp_score = 1.0
            reasons.append(
                f"Temporal check PASSED: claimed date ({claim_date.date()}) aligns with archival publication ({pub_date.date()})."
            )
        else:
            # Smooth decay from 2 days to 30 days
            days_off = delta.total_seconds() / 86400.0
            temp_score = max(0.0, 0.25 * (1.0 - min(1.0, (days_off - 2.0) / 30.0)))
            conflicts.append("date_mismatch")
            reasons.append(
                f"Temporal check CONFLICT: post claims {claim_date.date()}, but archival source was published on {pub_date.date()} ({int(days_off)} days difference)."
            )
    else:
        temp_score = 0.75
        reasons.append("Temporal check NEUTRAL: no explicit date extracted from query post.")

    # 2. Spatial (Geographic) Entailment across Nepal's 77 Districts & Landmarks
    video_loc_str = " ".join(
        p
        for p in [
            matched_video.location_text or "",
            matched_video.district or "",
            matched_video.municipality or "",
            matched_video.province or "",
        ]
        if p
    ).strip()
    if not video_loc_str and matched_video.title:
        title_locs = extract_canonical_locations(matched_video.title)
        if title_locs:
            video_loc_str = " ".join(sorted(title_locs))

    if claim.claimed_location and video_loc_str:
        broad_terms = {"nepal", "nationwide"}
        c_low = claim.claimed_location.strip().lower()
        v_low = video_loc_str.lower()
        claimed_canon = extract_canonical_locations(claim.claimed_location)
        video_canon = extract_canonical_locations(video_loc_str)

        if c_low in broad_terms or v_low in broad_terms:
            spat_score = 0.85
            reasons.append(
                f"Spatial check COMPATIBLE: broad geographic scope ('{claim.claimed_location}' vs '{video_loc_str}')."
            )
        elif claimed_canon and video_canon:
            if not claimed_canon.isdisjoint(video_canon):
                spat_score = 1.0
                shared_locs = ", ".join(sorted(claimed_canon & video_canon))
                reasons.append(f"Spatial check PASSED: matched canonical Nepal location ({shared_locs}).")
            else:
                spat_score = 0.0
                conflicts.append("location_mismatch")
                reasons.append(
                    f"Spatial check CONFLICT: post claims '{claim.claimed_location}' ({sorted(claimed_canon)}), "
                    f"whereas archival footage is from '{video_loc_str}' ({sorted(video_canon)})."
                )
        elif c_low in v_low or v_low in c_low:
            spat_score = 1.0
            reasons.append(f"Spatial check PASSED: location '{claim.claimed_location}' matches archival record.")
        elif claimed_canon and not video_canon and "nationwide" not in v_low:
            spat_score = 0.0
            conflicts.append("location_mismatch")
            reasons.append(
                f"Spatial check CONFLICT: post claims '{claim.claimed_location}', which is absent from archival location '{video_loc_str}'."
            )
        else:
            spat_score = 0.75
    else:
        spat_score = 0.80
        reasons.append("Spatial check NEUTRAL: specific location not constrained on both sides.")

    # 3. Event Category Entailment
    if claim.claimed_event_category and matched_video.event_category:
        if claim.claimed_event_category == matched_video.event_category:
            ev_score = 1.0
            reasons.append(
                f"Event check PASSED: claimed event '{claim.claimed_event_category.value}' matches archival category."
            )
        elif (
            claim.claimed_event_category in _CO_OCCURRING_EVENTS
            and matched_video.event_category in _CO_OCCURRING_EVENTS
        ):
            ev_score = 0.50
            conflicts.append("event_category_mismatch")
            reasons.append(
                f"Event check CONFLICT: post claims '{claim.claimed_event_category.value}' on archival '{matched_video.event_category.value}' footage."
            )
        else:
            ev_score = 0.0
            conflicts.append("event_category_mismatch")
            reasons.append(
                f"Event check CONFLICT: post claims '{claim.claimed_event_category.value}', contradicting archival category '{matched_video.event_category.value}'."
            )
    else:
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
    if not conflicts:
        taxonomy = "AUTHENTIC_CONTEXT"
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
    )
