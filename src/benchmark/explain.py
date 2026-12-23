"""Plain-language account of how a link check reached its verdict.

The URL worker does not combine its evidence into one number. It applies two
gates in order: is this the same footage as an archived video (copy descriptor
+ SIFT geometry), and does the caption's place or date contradict that video's
record. This module lays those gates out with the measured values, and adds the
upload detector's weighted ranking score as a second, separately computed view.
"""

from __future__ import annotations

from datetime import date

from src.retrieval.text_similarity import text_similarity
from src.verification.geometric import MIN_INLIERS

FACET_LABELS = {"geographical": "Place", "temporal": "Date", "event": "Event type"}
SIGNAL_LABELS = {
    "visual": "Keyframe look (CLIP)",
    "hash": "Keyframe fingerprint (pHash)",
    "transcript": "Speech transcript",
    "ocr": "On-screen text (OCR)",
    "metadata": "Archive source reliability",
}


def _day(value) -> str:
    """'2021-10-21' -> '21 Oct 2021'; anything else is returned as given."""
    try:
        parsed = date.fromisoformat(str(value)[:10])
    except ValueError:
        return str(value)
    return f"{parsed.day} {parsed:%b %Y}"


def _verified_candidate(report: dict) -> dict | None:
    candidates = (report.get("repository_search") or {}).get("candidates") or []
    return next((c for c in candidates if c.get("verified")), None)


def _footage_step(report: dict, matched: bool, candidate: dict | None) -> dict:
    metrics = []
    if candidate:
        if candidate.get("score") is not None:
            metrics.append({
                "label": "Copy-detection similarity (SSCD)",
                "value": candidate["score"], "threshold": candidate.get("threshold"),
                "kind": "score",
                "note": "How alike the frames are to a model trained to spot copied footage. "
                        "It must clear the calibrated threshold.",
            })
        if candidate.get("geo_inliers") is not None:
            metrics.append({
                "label": "Matching keypoints (SIFT)",
                "value": candidate["geo_inliers"], "threshold": MIN_INLIERS, "kind": "count",
                "note": "Points in the two videos that line up under one geometric transform. "
                        "This is the proof that the pixels were copied.",
            })
        if candidate.get("geo_pairs_tried"):
            metrics.append({
                "label": "Frame pairs confirmed in time order",
                "value": f"{candidate.get('geo_pairs_passed', 0)} of {candidate['geo_pairs_tried']}",
                "kind": "text",
                "note": "At least two pairs must match with the same time gap in both videos.",
            })
    elif report.get("match"):
        match = report["match"]
        if match.get("aligned_inliers") is not None:
            metrics.append({"label": "Matching keypoints (SIFT)", "value": match["aligned_inliers"],
                            "threshold": MIN_INLIERS, "kind": "count"})
    match = report.get("match") or {}
    if matched and (match.get("query_span") or match.get("reference_span")):
        metrics.append({"label": "Matched segment", "kind": "span",
                        "value": {"query": match.get("query_span"), "reference": match.get("reference_span")}})
    if candidate and candidate.get("mirrored"):
        metrics.append({"label": "Edit detected", "value": "Mirrored (flipped left–right)", "kind": "text"})
    return {
        "key": "footage",
        "title": "Same footage found in the archive",
        "status": "pass" if matched else "fail",
        "summary": (
            f"Verified: this clip reuses frames from “{candidate.get('title') or match.get('url')}”."
            if matched and candidate else
            "Verified match to an archived video." if matched else
            "No archived video passed the same-footage checks."
        ),
        "metrics": metrics,
    }


def _facets(report: dict, candidate: dict | None) -> list[dict]:
    facets = []
    place_status = report.get("geographical_consistency") or "unknown"
    if report.get("claimed_location") or place_status != "unknown":
        facets.append({
            "key": "geographical", "label": FACET_LABELS["geographical"],
            "claimed": report.get("claimed_location"),
            "archive": report.get("reference_location"),
            "status": place_status,
        })
    date_status = report.get("temporal_consistency") or "unknown"
    claimed_date = report.get("claimed_date_text") or (
        " – ".join(dict.fromkeys(report["claimed_period"])) if report.get("claimed_period") else None)
    date_note = None
    if not claimed_date and report.get("post_date") and report.get("reference_date"):
        date_note = (f"The caption gives no date. The post went up on {_day(report['post_date'])}; "
                     f"the same footage was online on {_day(report['reference_date'])}.")
    facets.append({
        "key": "temporal", "label": FACET_LABELS["temporal"],
        "claimed": claimed_date,
        "archive": f"published {_day(report['reference_date'])}" if report.get("reference_date") else None,
        "status": date_status if claimed_date else ("not_claimed" if date_status == "unknown" else date_status),
        "note": date_note,
    })
    claimed_event = report.get("claimed_event")
    archive_event = (candidate or {}).get("event_type")
    event_status = report.get("event_consistency") or "unknown"
    if claimed_event or archive_event:
        note = None
        if event_status == "unknown" and claimed_event and archive_event and claimed_event != archive_event:
            event_status = "differs"
            note = "Different wording alone is not counted as a contradiction: one incident can be both."
        facets.append({
            "key": "event", "label": FACET_LABELS["event"],
            "claimed": claimed_event, "archive": archive_event, "status": event_status, "note": note,
        })
    return facets


def _detector(report: dict) -> dict | None:
    detection = report.get("upload_detection") or {}
    retrieval = detection.get("retrieval")
    if not retrieval:
        return None
    signals = []
    for key, label in SIGNAL_LABELS.items():
        score = retrieval["scores"].get(key)
        effective = retrieval.get("effective_visual") if key == "visual" else score
        signals.append({
            "key": key, "label": label,
            "score": score,
            "effective": effective,
            "base_weight": retrieval["base_weights"].get(key),
            "weight": retrieval["weights"].get(key),
            "contribution": retrieval["contributions"].get(key),
        })
    match_url = (report.get("match") or {}).get("url")
    return {
        "label": detection.get("label"),
        "video_title": retrieval.get("video_title"),
        "video_url": retrieval.get("video_url"),
        "same_video_as_match": bool(match_url and retrieval.get("video_url") == match_url),
        "final": retrieval["final"],
        "plain_weighted_sum": retrieval.get("weighted_sum"),
        "method": retrieval.get("method"),
        "rules": retrieval.get("rules") or [],
        "signals": signals,
        "threshold": retrieval.get("min_final_score_for_match"),
        "identity_evidence": retrieval.get("identity_evidence"),
        "geo_verified": retrieval.get("geo_verified"),
        "candidates_scored": retrieval.get("candidates_scored"),
    }


def explain(report: dict) -> dict:
    """Add ``report["decision_breakdown"]``. Never changes the verdict."""
    try:
        report["decision_breakdown"] = _build(report)
    except Exception as exc:  # display aid only: never fail a check over it
        report["decision_breakdown"] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


def _build(report: dict) -> dict:
    verdict = report.get("verdict") or "insufficient_evidence"
    matched = report.get("footage_identity") == "verified footage match"
    reviewed = bool(report.get("review_url"))
    candidate = _verified_candidate(report) if matched else None
    facets = _facets(report, candidate)
    contradicted = [f for f in facets if f["status"] == "contradicted"]
    consistent = [f for f in facets if f["status"] == "consistent"]

    if verdict == "misleading":
        headline = "Misleading"
        if contradicted and matched:
            parts = []
            for facet in contradicted:
                if facet["key"] == "geographical":
                    parts.append(f"the caption places it in {facet['claimed']}, but the footage is from "
                                 f"{facet['archive']}")
                elif facet["key"] == "temporal":
                    parts.append(f"the caption dates it to {facet['claimed']}, but the same footage was "
                                 f"{facet['archive']}")
            when = f" It was already online on {_day(report['reference_date'])}." if report.get("reference_date") else ""
            summary = ("This is old footage shared with a false caption: " + "; ".join(parts) + "." + when)
        else:
            summary = "The caption does not match what is known about this footage."
    elif verdict == "supported":
        headline = "Caption checks out"
        summary = ("The footage matches an archived video, and the caption's "
                   + " and ".join(f["label"].lower() for f in consistent)
                   + " agree with its record." if consistent else
                   "The available evidence supports the caption.")
    elif matched:
        headline = "Same footage found, caption not confirmed"
        summary = ("This clip reuses archived footage, but the caption makes no place or date claim "
                   "that the archive record can confirm or contradict.")
    else:
        headline = "Not enough evidence"
        summary = "No archived video passed the same-footage checks, so the caption could not be tested."

    claim_step = {
        "key": "claim",
        "title": "Caption compared with the archive record",
        "status": "fail" if contradicted else "pass" if consistent else "unknown",
        "summary": (
            "Contradicted: " + ", ".join(f["label"].lower() for f in contradicted) + "."
            if contradicted else
            "Consistent: " + ", ".join(f["label"].lower() for f in consistent) + "."
            if consistent else
            "Nothing in the caption could be confirmed or contradicted."
        ),
        "claim": report.get("claim"),
        "facets": facets,
    } if matched else {
        "key": "claim", "title": "Caption compared with the archive record", "status": "skipped",
        "summary": "Skipped: there is no verified archive video to compare the caption with.",
        "claim": report.get("claim"), "facets": [],
    }

    detection = report.get("upload_detection") or {}
    text = {
        "caption_vs_archive_title": (
            round(text_similarity(report.get("claim"), candidate.get("title")), 4)
            if candidate and report.get("claim") and candidate.get("title") else None),
        "transcript": detection.get("transcript_similarity"),
        "ocr": detection.get("ocr_similarity"),
    }

    return {
        "verdict": verdict,
        "headline": headline,
        "summary": summary,
        "published_fact_check": reviewed,
        "rule": ("Misleading needs both checks: the same footage is verified in the archive, and the "
                 "caption's place or date contradicts that video's record. Caption checks out needs the "
                 "same footage and an agreeing place or date. Anything else is not enough evidence."),
        "checks": [
            {"label": "Same footage verified in the archive", "ok": matched},
            {"label": "Caption's place or date contradicted by the archive record", "ok": bool(contradicted)},
        ],
        "steps": [_footage_step(report, matched, candidate), claim_step],
        "detector": _detector(report),
        "text_overlap": text,
    }
