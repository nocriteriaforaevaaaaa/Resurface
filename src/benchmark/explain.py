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
    "visual": "Frames look alike",
    "hash": "Frame fingerprint",
    "transcript": "Spoken words",
    "ocr": "Text on screen",
    "metadata": "Source trust",
}


def _day(value) -> str:
    """'2021-10-21' -> '21 Oct 2021'; anything else is returned as given."""
    try:
        parsed = date.fromisoformat(str(value)[:10])
    except ValueError:
        return str(value)
    return f"{parsed.day} {parsed:%b %Y}"


def _short_place(text: str | None) -> str | None:
    """'Banke, Bardiya, ... (western Nepal)' -> 'western Nepal'; long lists are cut to two names."""
    if not text:
        return None
    if "(" in text and text.rstrip().endswith(")"):
        return text[text.rindex("(") + 1:-1].strip()
    names = [part.strip() for part in text.split(",") if part.strip()]
    return text if len(names) <= 2 else f"{names[0]}, {names[1]} and nearby"


def _years_between(earlier, later) -> int | None:
    try:
        a, b = date.fromisoformat(str(earlier)[:10]), date.fromisoformat(str(later)[:10])
    except ValueError:
        return None
    years = (b - a).days // 365
    return years if years >= 1 else None


def _short_summary(verdict, matched, contradicted, place_short, report):
    wrong = " and ".join(f["label"].lower() for f in contradicted) or "place or date"
    if verdict == "misleading" and matched and contradicted:
        claimed = report.get("claimed_location")
        bits = []
        if any(f["key"] == "geographical" for f in contradicted) and place_short and claimed:
            bits.append(f"Old video from {place_short}, shared as {claimed}.")
        else:
            bits.append("Old video shared with a wrong caption.")
        return " ".join(bits), wrong
    if verdict == "misleading":
        return "The caption does not match what is known about this video.", wrong
    if verdict == "supported":
        return "The video matches our archive and the caption agrees with it.", wrong
    if matched:
        return "We found this video in our archive, but the caption can't be checked.", wrong
    return "We could not find an older copy, so we can't judge the caption.", wrong


def _verified_candidate(report: dict) -> dict | None:
    candidates = (report.get("repository_search") or {}).get("candidates") or []
    return next((c for c in candidates if c.get("verified")), None)


def _footage_step(report: dict, matched: bool, candidate: dict | None) -> dict:
    metrics = []
    if candidate:
        if candidate.get("score") is not None:
            metrics.append({
                "key": "copy",
                "label": "Picture match",
                "value": candidate["score"], "threshold": candidate.get("threshold"),
                "kind": "score",
                "note": "Copy-detection model (SSCD).",
            })
        if candidate.get("geo_inliers") is not None:
            metrics.append({
                "key": "points",
                "label": "Matching points",
                "value": candidate["geo_inliers"], "threshold": MIN_INLIERS, "kind": "count",
                "note": "Details that line up exactly between the two videos (SIFT).",
            })
        if candidate.get("geo_pairs_tried"):
            metrics.append({
                "key": "order",
                "label": "Frames in the same order",
                "value": f"{candidate.get('geo_pairs_passed', 0)} of {candidate['geo_pairs_tried']}",
                "kind": "text",
            })
    elif report.get("match"):
        match = report["match"]
        if match.get("aligned_inliers") is not None:
            metrics.append({"key": "points", "label": "Matching points", "value": match["aligned_inliers"],
                            "threshold": MIN_INLIERS, "kind": "count"})
    match = report.get("match") or {}
    if matched and (match.get("query_span") or match.get("reference_span")):
        metrics.append({"key": "segment", "label": "Matching part", "kind": "span",
                        "value": {"query": match.get("query_span"), "reference": match.get("reference_span")}})
    if candidate and candidate.get("mirrored"):
        metrics.append({"key": "mirrored", "label": "Edit found", "value": "Flipped left–right", "kind": "text"})
    return {
        "key": "footage",
        "title": "Is it the same video?",
        "status": "pass" if matched else "fail",
        "summary": (
            "Yes. It reuses footage from an older video in our archive." if matched else
            "No older copy was found in our archive."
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
        date_note = f"No date in the caption. Posted {_day(report['post_date'])}."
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
            note = "Not counted: one disaster can be both."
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

    place_short = _short_place(report.get("reference_location"))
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

    short, wrong = _short_summary(verdict, matched, contradicted, place_short, report)

    claim_step = {
        "key": "claim",
        "title": "Does the caption match the original?",
        "status": "fail" if contradicted else "pass" if consistent else "unknown",
        "summary": (
            "No. The " + " and ".join(f["label"].lower() for f in contradicted) + " is wrong."
            if contradicted else
            "Yes. The " + " and ".join(f["label"].lower() for f in consistent) + " agrees."
            if consistent else
            "Can't tell. The caption names no place or date we can check."
        ),
        "claim": report.get("claim"),
        "facets": facets,
    } if matched else {
        "key": "claim", "title": "Does the caption match the original?", "status": "skipped",
        "summary": "Not checked: no original video was found to compare with.",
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
        "short": short,
        "first_online": _day(report["reference_date"]) if matched and report.get("reference_date") else None,
        "posted": _day(report["post_date"]) if report.get("post_date") else None,
        "years_older": _years_between(report.get("reference_date"), report.get("post_date")) if matched else None,
        "place_short": place_short,
        "claimed_place_short": report.get("claimed_location"),
        "published_fact_check": reviewed,
        "rule": ("Misleading needs both checks: the same footage is verified in the archive, and the "
                 "caption's place or date contradicts that video's record. Caption checks out needs the "
                 "same footage and an agreeing place or date. Anything else is not enough evidence."),
        "checks": [
            {"label": "Same video found in our archive" if matched else "No older copy in our archive",
             "ok": matched},
            {"label": f"Caption's {wrong} is wrong" if contradicted else "Caption's place and date not shown wrong",
             "ok": bool(contradicted)},
        ],
        "steps": [_footage_step(report, matched, candidate), claim_step],
        "detector": _detector(report),
        "text_overlap": text,
    }
