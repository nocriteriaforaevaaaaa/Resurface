"""Retrospective evidence lookup and independent partial-footage comparison."""

import json
import sys
import subprocess
from contextlib import closing
from src.benchmark.consistency import compare
from src.benchmark.copy_search import suggestions
from pathlib import Path

from src.benchmark.catalog import connect
from src.benchmark.matching import active_references, features, rank, frame_uri
from src.ingestion.social import identify, metadata, resolve_share


def assess(url, caption="", uploaded=None, progress=lambda stage: None):
    platform, url = identify(url)
    progress("Looking up the post and its publication evidence")
    with closing(connect()) as db:
        if not db.execute("SELECT 1 FROM assets WHERE source_url=?", (url,)).fetchone():
            url = resolve_share(url)
        items = db.execute(
            """SELECT c.normalized_claim,c.claimed_location,p.original_post_date,
              a.verdict,a.subtypes,e.investigation,i.publication_date AS review_date,
              ref.source_url AS earlier_url,r.location,r.publication_date,ev.start_date AS event_start,ev.verification_url AS event_source
              FROM posts p JOIN claims c ON c.post_id=p.id JOIN evidence e ON e.sample_id=c.sample_id
              JOIN investigations i ON i.url=e.investigation
              JOIN annotations a ON a.sample_id=c.sample_id AND a.origin='published_fact_check'
              LEFT JOIN reference_assets r ON r.id=e.reference_id LEFT JOIN assets ref ON r.id=ref.id
              LEFT JOIN footage_events fe ON fe.family_id=c.family_id LEFT JOIN events ev ON ev.id=fe.event_id
              WHERE p.canonical_url=? ORDER BY c.sample_id""",
            (url,),
        ).fetchall()
        item = items[0] if len(items) == 1 else None
        stored = db.execute(
            "SELECT * FROM assets WHERE source_url=?", (url,)
        ).fetchone()
        manual = db.execute(
            "SELECT caption,original_post_date,metadata_json FROM posts WHERE canonical_url=?",
            (url,),
        ).fetchone()
        observations = {}
        if stored and not uploaded:
            for record in db.execute(
                "SELECT extractor,value_json FROM machine_features WHERE asset_id=?",
                (stored["id"],),
            ):
                observations[record["extractor"]] = json.loads(record["value_json"])
        refs = active_references(db)
    # A new claim or replacement file must never inherit the previous post's verdict.
    reviewed = (
        item is not None
        and not uploaded
        and not caption.strip()
        and not (manual and manual["metadata_json"])
    )
    post_date = manual["original_post_date"] if manual else None
    claim = (
        caption.strip()
        or (
            item["normalized_claim"]
            if reviewed
            else (manual["caption"] if manual else "")
        )
        or ""
    )
    path = uploaded or (stored["local_path"] if stored else None)
    if path and not Path(path).is_file():
        path = None
    acquired = (
        "authorized_upload"
        if uploaded
        else "local_archive"
        if path
        else "documented_post"
        if item
        else None
    )
    preview = {}
    if acquired is None or (
        path and not reviewed and not claim and not uploaded and not observations
    ):
        progress("Checking the platform preview")
        preview = metadata(url)
        acquired = acquired or preview["status"]
        claim = claim or preview.get("title", "")
    report = dict(
        platform=platform,
        canonical_url=url,
        acquisition=acquired,
        claim=claim or None,
        claim_source="user"
        if caption.strip()
        else "investigation paraphrase"
        if reviewed
        else "available metadata",
        post_date=post_date,
        verdict="insufficient_evidence",
        mode="abstention",
        reason="The available evidence does not establish the claim.",
        subtypes=[],
        references=[],
        evidence_sufficiency="insufficient",
        visual_status="unavailable",
        frames=[],
        review_url=None,
        preview_status=preview.get("status"),
        claimed_location=None,
        reference_location=None,
        reference_date=None,
        review_date=None,
    )
    if observations:
        report["machine_observations"] = {
            "ocr": observations.get("EasyOCR") or None,
            "transcript": (observations.get("Whisper") or {}).get("full_text") or None,
            "transcript_language": (observations.get("Whisper") or {}).get("language"),
        }
    if not claim and observations.get("EasyOCR"):
        claim = observations["EasyOCR"]
        report.update(claim=claim, claim_source="unreviewed on-screen OCR")
    if reviewed:
        report.update(
            verdict=item["verdict"],
            mode="published investigation",
            subtypes=json.loads(item["subtypes"]),
            evidence_sufficiency="attributed publisher finding",
            review_url=item["investigation"],
            review_date=item["review_date"],
            event_start=item["event_start"],
            event_source=item["event_source"],
            claimed_location=item["claimed_location"],
            reference_location=item["location"],
            reference_date=item["publication_date"],
            reason="The linked investigation assessed this version of the post. The displayed claim is a paraphrase of the post it reviewed.",
            references=[item["earlier_url"]] if item["earlier_url"] else [],
        )
    if not path:
        if not reviewed:
            report["reason"] = (
                f"Video unavailable for analysis ({acquired}). Supply an authorized clip or check back with a dated source."
            )
        return report
    progress("Extracting frames and searching the reference archive")
    try:
        query = features(path, None if uploaded else stored["sha256"])
    except (OSError, ValueError, subprocess.SubprocessError):
        report["visual_status"] = "decode_failed"
        if not reviewed:
            report["reason"] = (
                "The supplied clip could not be decoded within the media limits."
            )
        return report
    report["preview_frame"] = frame_uri(query.frames[0])
    indexed = []
    for reference in refs:
        try:
            if Path(reference["local_path"]).is_file():
                indexed.append(
                    (reference, features(reference["local_path"], reference["sha256"]))
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    report["candidate_sources"] = suggestions(
        query, None if uploaded else stored["sha256"], indexed
    )
    ranked = rank(query, indexed)
    report["visual_status"] = "searched"
    report["searched_references"] = len(indexed)
    if not ranked or not ranked[0]["verified"]:
        if not reviewed:
            report["reason"] = (
                "No time-aligned footage match passed the geometric checks."
            )
        return report
    top = ranked[0]
    progress("Comparing the claim with the dated reference")
    ref = next(v for r, v in indexed if r["id"] == top["reference_id"])
    i, j = top["frame_indices"]
    report.update(
        visual_status="time-aligned match",
        match=top,
        frames=[frame_uri(query.frames[i]), frame_uri(ref.frames[j])],
    )
    if reviewed:
        return report
    report.update(
        mode="footage and claim comparison",
        references=[top["url"]],
        reference_location=top["location"],
        reference_date=top["published"],
    )
    checks = compare(claim, post_date, top)
    report.update(checks)
    conflicts = [
        name
        for name in ("temporal", "geographical")
        if checks[name + "_consistency"] == "contradicted"
    ]
    if conflicts:
        reason = []
        if "temporal" in conflicts:
            reason.append(
                f"Matched footage was public by {top['published']}, before the claimed period starting {checks['claimed_period'][0]}."
            )
        if "geographical" in conflicts:
            reason.append(
                f"The caption places this footage in {checks['claimed_location']}. The documented reference places it in {top['location']}."
            )
        report.update(
            verdict="misleading",
            subtypes=conflicts + ["out_of_context"],
            evidence_sufficiency="corroborated discrepancy",
            reason=" ".join(reason),
        )
    else:
        report["reason"] = (
            "Footage matched, but the available evidence does not establish whether this claim is accurate."
        )
    return report


if __name__ == "__main__":
    payload = json.load(sys.stdin)

    def progress(stage):
        print(json.dumps({"stage": stage}), flush=True)

    print(
        json.dumps(
            {"report": assess(**payload, progress=progress)}, ensure_ascii=False
        ),
        flush=True,
    )
