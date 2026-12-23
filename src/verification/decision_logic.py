"""Evidence comparison and 3-class decision (Section 5.12, 5.13)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from src.benchmark.consistency import _nepal_geo
from src.config import settings
from src.db.models import DecisionLabel, RetrievalCandidate, Video
from src.verification.calendar_dates import NEPAL_TIME
from src.verification.claim_extraction import StructuredClaim, extract_canonical_locations

SAME_EVENT_DATE_TOLERANCE = timedelta(days=2)

# Copy-identity evidence gates.  A high CLIP/final score is only *semantic*
# similarity: two unrelated muddy-river scenes routinely reach cosine ~0.88.
# An "old video reposted" decision therefore needs at least one signal that is
# specific to the same footage (perceptual hash, DINOv2 structure, or textual
# corroboration), otherwise a normal river clip can be accused of being an old
# flood/landslide video.
MIN_HASH_SCORE_FOR_IDENTITY = 0.12
MIN_DINO_SCORE_FOR_IDENTITY = 0.70
MIN_TEXT_SCORE_FOR_IDENTITY = 0.35
MIN_VISUAL_WITH_TEXT_IDENTITY = 0.55


@dataclass
class EvidenceReport:
    label: DecisionLabel
    confidence_score: float
    matched_video_id: str | None
    explanation: str
    warnings: list[str] = field(default_factory=list)
    forensics: dict | None = None
    geometric: dict | None = None    # same-footage keypoint check on the matched candidate
    provenance: dict | None = None   # index/boilerplate versions + which signals ran (reproducibility)
    copy: dict | None = None         # copy-descriptor (same-footage) evidence for the matched candidate
    audio: dict | None = None        # audio-fingerprint confirmation for the matched candidate
    structure_hint: dict | None = None  # unproven restyled-copy lead for human review (never a label)
    claim_assessment: dict | None = None  # per-facet claim-vs-archive assessment (separate from footage identity)
    timing: dict | None = None       # already-computed submitted/archive timing evidence for an accepted match
    nlp_evidence: dict | None = None  # word/token counts + transcript & OCR similarity for the presented verdict
    retrieval: dict | None = None    # weighted ranking score of the presented candidate, step by step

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
        if self.geometric is not None:
            payload["geometric"] = self.geometric
        if self.provenance is not None:
            payload["provenance"] = self.provenance
        if self.copy is not None:
            payload["copy"] = self.copy
        if self.audio is not None:
            payload["audio"] = self.audio
        if self.structure_hint is not None:
            payload["structure_hint"] = self.structure_hint
        if self.claim_assessment is not None:
            payload["claim_assessment"] = self.claim_assessment
        if self.timing is not None:
            payload["timing"] = self.timing
        if self.nlp_evidence is not None:
            payload["nlp_evidence"] = self.nlp_evidence
        if self.retrieval is not None:
            payload["retrieval"] = self.retrieval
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


def has_copy_identity_evidence(candidate: RetrievalCandidate | None) -> bool:
    """Return True when a candidate carries copy-specific identity evidence.

    ``final_score``/``visual_score`` from OpenCLIP measure *semantic* similarity,
    not whether two clips are the same footage.  A candidate is accepted as a
    real duplicate only when at least one of these is present:

    * a perceptual-hash match (``hash_matches >= 1`` or a soft hash score above
      the identity threshold),
    * a high DINOv2 structural score when that verification ran, or
    * substantial transcript/OCR overlap plus above-moderate visual similarity.

    In-memory candidates created by evaluation scripts with only ``final_score``
    are treated as legacy score-only calls and are not blocked here.
    """
    if candidate is None:
        return False

    evidence_fields = (
        candidate.hash_score,
        candidate.visual_score,
        candidate.transcript_score,
        candidate.ocr_score,
    )
    if all(value is None for value in evidence_fields) and not candidate.hash_matches:
        return True

    hash_matches = int(candidate.hash_matches or 0)
    hash_score = float(candidate.hash_score or 0.0)
    visual_score = float(candidate.visual_score or 0.0)
    transcript_score = float(candidate.transcript_score or 0.0)
    ocr_score = float(candidate.ocr_score or 0.0)
    dino_score = getattr(candidate, "dino_score", None)

    # Geometric verification (SIFT keypoints obeying one rigid transform) is direct evidence that
    # the pixels were copied, robust to crops, borders, mirroring and colour grading.
    if getattr(candidate, "geo_verified", False):
        return True
    # Calibrated copy-detection descriptor score (SSCD/DINOv2, normalised; threshold set on the
    # frozen DEV split so that no impostor or negative clip there clears it). A failed keypoint
    # check overrides it: the descriptor can be fooled by generic scenes, SIFT geometry rarely is.
    copy_score = getattr(candidate, "copy_score", None)
    copy_thr = getattr(candidate, "copy_threshold", None)
    # Audio confirmation: the same soundtrack (time-aligned landmark hashes) plus moderate visual
    # copy evidence. Two independent channels agreeing. Audio alone never counts.
    audio_aligned = int(getattr(candidate, "audio_aligned", 0) or 0)
    if (audio_aligned >= settings.audio_match_threshold and copy_score is not None and copy_thr is not None
            and float(copy_score) >= settings.audio_confirm_visual_fraction * float(copy_thr)
            and not getattr(candidate, "geo_rejected", False)):
        return True
    # A match found only inside a sub-region (picture-in-picture search) needs SIFT confirmation,
    # which is handled by the geo_verified branch above.
    if (copy_score is not None and copy_thr is not None and float(copy_score) >= float(copy_thr)
            and not getattr(candidate, "geo_rejected", False)
            and not getattr(candidate, "copy_needs_geometry", False)):
        return True
    # When the keypoint check examined several frame pairs and found no shared structure at all,
    # a single coincidental pHash hit (64-bit hashes do collide across unrelated scenes) is not
    # proof. Strong hash evidence still counts.
    weak_hash = hash_matches <= 1 and hash_score < MIN_HASH_SCORE_FOR_IDENTITY
    if getattr(candidate, "geo_rejected", False) and weak_hash:
        hash_matches, hash_score = 0, 0.0
    if hash_matches >= 1 or hash_score >= MIN_HASH_SCORE_FOR_IDENTITY:
        return True
    if hash_score >= 0.02 and visual_score >= 0.75 and bool(candidate.temporal_consistent):
        return True
    if dino_score is not None and float(dino_score) >= MIN_DINO_SCORE_FOR_IDENTITY:
        return True
    if visual_score >= MIN_VISUAL_WITH_TEXT_IDENTITY and max(
        transcript_score, ocr_score
    ) >= MIN_TEXT_SCORE_FOR_IDENTITY:
        return True
    return False


def _reference_location(matched_video: Video) -> tuple[str, set[str], str]:
    """Return (recorded location text, canonical places, provenance) for an archive video."""
    explicit_parts = [
        matched_video.location_text or "",
        matched_video.district or "",
        matched_video.municipality or "",
        matched_video.province or "",
    ]
    explicit = " ".join(part for part in explicit_parts if part).strip()
    if explicit:
        return explicit, extract_canonical_locations(explicit), "archive_metadata"
    if matched_video.title:
        title_locs = extract_canonical_locations(matched_video.title)
        if title_locs:
            return " ".join(sorted(title_locs)), title_locs, "archive_title"
    return "", set(), "none"


def _location_comparison(claimed_location: str | None, matched_video: Video) -> dict:
    """Compare an extracted claimed place with the archive record's recorded place.

    Returns a per-facet status instead of a boolean so that vague, absent, or
    unparsable reference locations stay ``unknown`` rather than being promoted to
    either a fabricated conflict or a claim of consistency.
    """
    reference_text, reference_canon, reference_source = _reference_location(matched_video)
    result = {
        "status": "unknown",
        "claimed_location": claimed_location,
        "reference_location": reference_text or None,
        "reference_source": reference_source,
        "claimed_canonical": [],
        "reference_canonical": sorted(reference_canon),
    }
    if not claimed_location:
        result["status"] = "not_claimed"
        return result

    claimed_canon = extract_canonical_locations(claimed_location)
    result["claimed_canonical"] = sorted(claimed_canon)
    claimed_low = claimed_location.strip().lower()
    reference_low = reference_text.strip().lower()
    broad_terms = {"nepal", "nationwide"}

    if claimed_low in broad_terms:
        result["status"] = "consistent" if (reference_canon or reference_low in broad_terms) else "unknown"
        return result
    if reference_low in broad_terms:
        # A country-only reference cannot corroborate (or contradict) a specific district claim.
        result["status"] = "unknown"
        return result
    if not claimed_canon or not reference_canon:
        result["status"] = "unknown"
        return result

    # Reuse the benchmark district/province hierarchy: a broader province is
    # compatible/unknown for a district claim, while disjoint specific districts conflict.
    geo_status = _nepal_geo(claimed_canon, reference_canon, {"unresolved": []})
    result["status"] = "conflict" if geo_status == "contradicted" else geo_status
    return result


def _claim_context_assessment(claim: StructuredClaim, matched_video: Video) -> dict:
    """Per-facet claim-vs-archive assessment, kept separate from footage identity."""
    location = _location_comparison(claim.claimed_location, matched_video)

    claim_date = _as_utc(claim.claimed_date)
    publication_date = _as_utc(matched_video.publication_ts)
    if claim.location_ambiguous:
        location["status"] = "unknown"
    claimed_period = claim.claimed_period or claim.period
    if claimed_period and claimed_period[0] != claimed_period[1]:
        start, end = claimed_period
        date_status = "unknown"
        if publication_date:
            published_day = publication_date.astimezone(NEPAL_TIME).date()
            if published_day < start:
                date_status = (
                    "conflict"
                    if start - published_day > SAME_EVENT_DATE_TOLERANCE
                    else "consistent"
                )
            elif start <= published_day <= end:
                date_status = "consistent"
    elif claim_date is None and (claim.date_text or claim.date_ambiguous or claim.relative_phrase):
        date_status = "unknown"
    elif claim_date is None:
        date_status = "not_claimed"
    elif publication_date is None:
        date_status = "unknown"
    else:
        delta = claim_date - publication_date
        if delta > SAME_EVENT_DATE_TOLERANCE:
            date_status = "conflict"
        elif delta >= -SAME_EVENT_DATE_TOLERANCE:
            date_status = "consistent"
        else:
            date_status = "unknown"

    if claim.claimed_event_category is None or matched_video.event_category is None:
        event_status = "not_claimed" if claim.claimed_event_category is None else "unknown"
    elif claim.claimed_event_category == matched_video.event_category:
        event_status = "consistent"
    else:
        event_status = "conflict"

    return {
        "location": location,
        "date": {
            "status": date_status,
            "date_text": claim.date_text,
            "claimed_period": [d.isoformat() for d in claimed_period] if claimed_period else None,
            "claimed_date": claim_date.isoformat() if claim_date else None,
            "reference_publication_date": publication_date.isoformat() if publication_date else None,
        },
        "event": {
            "status": event_status,
            "claimed_event_category": claim.claimed_event_category.value if claim.claimed_event_category else None,
            "reference_event_category": matched_video.event_category.value if matched_video.event_category else None,
        },
    }


def _locations_conflict(claimed_location: str | None, matched_video: Video) -> bool:
    """Backward-compatible boolean wrapper around the per-facet location status."""
    return _location_comparison(claimed_location, matched_video)["status"] == "conflict"


def _contexts_conflict(claim: StructuredClaim, matched_video: Video) -> list[str]:
    assessment = _claim_context_assessment(claim, matched_video)
    conflicts: list[str] = []
    if assessment["event"]["status"] == "conflict":
        conflicts.append("event_category_mismatch")
    if assessment["date"]["status"] == "conflict":
        conflicts.append("date_mismatch")
    if assessment["location"]["status"] == "conflict":
        conflicts.append("location_mismatch")
    return conflicts


def decide(
    best_candidate: RetrievalCandidate | None,
    matched_video: Video | None,
    claim: StructuredClaim,
    *,
    require_identity_evidence: bool = True,
) -> EvidenceReport:
    """Implements the decision diamond in Figure 5.1."""
    # Per-facet claim-vs-archive assessment is computed whenever a matched video
    # exists, including on the insufficient-evidence exits below, so the
    # presented verdict always shows which facets conflicted/were consistent/
    # could not be compared -- not only on accepted matches.
    claim_assessment = (
        _claim_context_assessment(claim, matched_video) if matched_video is not None else None
    )
    # The final-score floor is a semantic (CLIP-weighted) gate against weak look-alikes. Geometric
    # proof of copied pixels is stronger evidence than that score: a picture-in-picture inset or a
    # small crop scores low on whole-frame CLIP similarity even when SIFT proves it is the same footage.
    geometrically_proven = bool(getattr(best_candidate, "geo_verified", False))
    if (
        best_candidate is None
        or matched_video is None
        or (float(best_candidate.final_score or 0) < settings.min_final_score_for_match
            and not geometrically_proven)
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
            claim_assessment=claim_assessment,
        )

    if require_identity_evidence and not has_copy_identity_evidence(best_candidate):
        candidate_desc = "The closest historical candidate"
        if matched_video.title:
            source_name = (
                matched_video.source.name
                if matched_video.source is not None
                else "an unknown source"
            )
            candidate_desc = (
                f"The closest historical candidate ({matched_video.title!r}, {source_name})"
            )
        return EvidenceReport(
            label=DecisionLabel.insufficient_evidence,
            confidence_score=0.0,
            matched_video_id=None,
            explanation=(
                f"{candidate_desc} is only visually/semantically similar but lacks "
                "copy-specific identity evidence (no perceptual-hash match, no geometric "
                "keypoint match, no copy-descriptor match, no matching transcript/OCR), so it cannot "
                "be reported as the same "
                "footage. This does not prove the video is new."
            ),
            warnings=[
                "visual_only_candidate_rejected: semantic similarity without "
                f"hash/text corroboration (retrieval score {float(best_candidate.final_score or 0.0):.3f})"
            ],
            claim_assessment=claim_assessment,
        )

    warnings = []
    if matched_video.evidence_quality_score is None:
        warnings.append(
            "evidence_quality_score missing; used the verified-source fallback"
        )

    assert claim_assessment is not None  # matched_video is not None past the gates above
    conflicts = _contexts_conflict(claim, matched_video)
    facet_status = {
        "date": claim_assessment["date"]["status"],
        "location": claim_assessment["location"]["status"],
        "event": claim_assessment["event"]["status"],
    }
    present_facets = [name for name, status in facet_status.items() if status != "not_claimed"]
    unknown_facets = [name for name in present_facets if facet_status[name] == "unknown"]
    for facet in unknown_facets:
        warnings.append(f"{facet}_comparison_unknown: claimed {facet} could not be reliably compared with the archive record")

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
        location = claim_assessment["location"]
        facet_detail = (
            f"Location: claimed {location['claimed_location'] or '—'} vs archive "
            f"{location['reference_location'] or '—'} ({location['reference_source']}); "
            f"date: {facet_status['date']}; event: {facet_status['event']}."
        )
        return EvidenceReport(
            label=DecisionLabel.old_video_reposted_as_recent,
            confidence_score=float(best_candidate.final_score),
            matched_video_id=str(matched_video.video_id),
            explanation=(
                f"Matched an earlier video published {published} by {source_name}, "
                f"whose recorded context conflicts with the claim made in the new post ({conflict_desc}). {facet_detail}"
            ),
            warnings=warnings,
            claim_assessment=claim_assessment,
        )

    if present_facets and not unknown_facets:
        explanation = (
            "Matched historical context is consistent with the extracted claim facets "
            f"({', '.join(f'{name}: consistent' for name in present_facets)})."
        )
    elif unknown_facets:
        facet_detail = ", ".join(f"{name}: {facet_status[name]}" for name in present_facets)
        explanation = (
            "Matched archive footage; no established contradiction was found in the compared "
            f"facets, but the caption context is not fully established ({facet_detail}). "
            "A same-footage match alone does not prove the new caption's date/place/context."
        )
    else:
        explanation = (
            "Matched archive footage; no caption claim facets were extracted, so caption "
            "consistency was not established."
        )

    if claim.unresolved_context:
        return EvidenceReport(
            label=DecisionLabel.insufficient_evidence,
            confidence_score=float(best_candidate.final_score or 0),
            matched_video_id=str(matched_video.video_id),
            explanation=claim.unresolved_context,
            warnings=warnings,
            claim_assessment=claim_assessment,
        )
    return EvidenceReport(
        label=DecisionLabel.recent_or_correctly_contextualised,
        confidence_score=float(best_candidate.final_score),
        matched_video_id=str(matched_video.video_id),
        explanation=explanation,
        warnings=warnings,
        claim_assessment=claim_assessment,
    )
