"""Retrospective evidence lookup and independent partial-footage comparison."""

import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from src.benchmark.catalog import connect, locate_post, observed_references
from src.benchmark.consistency import compare
from src.benchmark.copy_search import suggestions
from src.benchmark.matching import active_references, features, frame_uri, rank
from src.ingestion.downloader import AcquisitionError, download_facebook_video
from src.ingestion.social import identify, metadata

MAX_BYTES = 100 * 1024 * 1024
MAX_DURATION = 600
DOWNLOAD_DEADLINE = 90


def _value(field):
    return field.get("value") if field else None


def _existing_copy(stored):
    if stored and stored["local_path"] and Path(stored["local_path"]).is_file():
        return stored["local_path"]
    return None


def _frame_list(*candidates):
    return [uri for uri in candidates if uri]


def assess(
    url,
    caption="",
    uploaded=None,
    progress=lambda stage: None,
    tab_capture=False,
    scratch=None,
):
    platform, submitted = identify(url)
    temp_dir = None
    try:
        progress("Resolving the post URL and publication evidence")
        with closing(connect()) as db:
            located = locate_post(db, submitted)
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
                (located,),
            ).fetchall()
            item = items[0] if len(items) == 1 else None
            stored = db.execute(
                "SELECT * FROM assets WHERE source_url=?", (located,)
            ).fetchone()
            manual = db.execute(
                "SELECT caption,original_post_date,metadata_json FROM posts WHERE canonical_url=?",
                (located,),
            ).fetchone()
            observations = {}
            if stored and not uploaded:
                for record in db.execute(
                    "SELECT extractor,value_json FROM machine_features WHERE asset_id=?",
                    (stored["id"],),
                ):
                    observations[record["extractor"]] = json.loads(record["value_json"])
            refs = active_references(db)
            viewing_notes = observed_references(db, located) if not uploaded else []

        # A new claim or replacement file must never inherit the previous post's verdict.
        reviewed = (
            item is not None
            and not uploaded
            and not caption.strip()
            and not (manual and manual["metadata_json"])
        )
        post_date = manual["original_post_date"] if manual else None
        post_date_source = "stored post record" if post_date else None
        claim = (
            caption.strip()
            or (
                item["normalized_claim"]
                if reviewed
                else (manual["caption"] if manual else "")
            )
            or ""
        )
        claim_source = (
            "user"
            if caption.strip()
            else "investigation paraphrase"
            if reviewed
            else "stored post caption"
            if manual and manual["caption"]
            else None
        )

        path = None
        downloaded = None
        downloaded_fields = {}
        acquisition_attempt = None
        acquisition_detail = None

        if uploaded:
            # The explicitly authorized file wins over any network acquisition.
            path = uploaded
            acquisition = "authorized_tab_clip" if tab_capture else "authorized_upload"
            acquisition_detail = {"origin": "authorized copy supplied with the request"}
        else:
            local_copy = _existing_copy(stored)
            if local_copy:
                path = local_copy
                acquisition = "local_archive"
                acquisition_detail = {
                    "origin": "existing playable copy already in the repository",
                    "reused_local_copy": True,
                }
            elif platform == "Facebook":
                progress("Downloading a temporary playable copy with yt-dlp")
                if scratch:
                    Path(scratch).mkdir(parents=True, exist_ok=True)
                temp_dir = tempfile.mkdtemp(prefix="resurface-facebook-", dir=scratch)
                try:
                    downloaded = download_facebook_video(
                        submitted,
                        Path(temp_dir),
                        max_bytes=MAX_BYTES,
                        max_duration=MAX_DURATION,
                        deadline_seconds=DOWNLOAD_DEADLINE,
                    )
                except AcquisitionError as exc:
                    acquisition_attempt = {
                        "route": "yt-dlp Facebook extractor",
                        "status": "failed",
                        "submitted_url": submitted,
                        "category": exc.category,
                    }
                    acquisition = exc.category
                else:
                    path = downloaded.path
                    downloaded_fields = downloaded.fields
                    acquisition = "facebook_download"
                    acquisition_attempt = {
                        "route": "yt-dlp Facebook extractor",
                        "status": "succeeded",
                        "submitted_url": submitted,
                        "canonical_video_id": downloaded.canonical_id,
                        "resolved_url": downloaded.resolved_url,
                    }
                    acquisition_detail = {
                        "origin": "temporary download from the submitted Facebook post",
                        "bytes": downloaded.size_bytes,
                        "duration_seconds": round(downloaded.duration, 2),
                        "width": downloaded.width,
                        "height": downloaded.height,
                        "codec": downloaded.codec,
                        "has_audio": downloaded.has_audio,
                        "extractor": downloaded.extractor,
                        "format_id": downloaded.format_id,
                    }
                    downloaded_date = _value(downloaded_fields.get("published"))
                    if not post_date and downloaded_date:
                        post_date = downloaded_date
                        post_date_source = downloaded_fields["published"]["source"]
                    if not claim:
                        description = _value(downloaded_fields.get("description"))
                        title = _value(downloaded_fields.get("title"))
                        if description:
                            claim, claim_source = description, "yt-dlp post description"
                        elif title:
                            claim, claim_source = title, "yt-dlp title"

        preview = {}
        if not path:
            # An embed is a fallback only after the real download attempt. It never
            # supplies frames, so it cannot stand in for a visual comparison.
            progress("Checking the platform preview embed")
            preview = metadata(submitted)
            acquisition = preview.get("status") or acquisition or "unavailable"
            if not claim:
                if preview.get("caption"):
                    claim, claim_source = preview["caption"], "Facebook embed text"
                elif preview.get("title"):
                    claim, claim_source = preview["title"], "available metadata"

        report = dict(
            platform=platform,
            submitted_url=url,
            canonical_url=submitted,
            located_url=located,
            acquisition=acquisition,
            acquisition_attempt=acquisition_attempt,
            acquisition_detail=acquisition_detail,
            post_metadata=downloaded_fields or None,
            viewing_notes=viewing_notes,
            claim=claim or None,
            claim_source=claim_source,
            post_date=post_date,
            post_date_source=post_date_source,
            verdict="insufficient_evidence",
            mode="abstention",
            reason="The available evidence does not establish the claim.",
            subtypes=[],
            references=[],
            evidence_sufficiency="insufficient",
            visual_status="unavailable",
            footage_identity="not searched",
            claim_assessment="unknown",
            frames=[],
            decoded_frames=0,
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
            report.update(
                visual_status="not_compared",
                footage_identity="not compared",
                claim_assessment="unknown",
            )
            if acquisition == "preview_only":
                report["reason"] = (
                    "Video could not be retrieved; no frames were compared. "
                    "Facebook supplied only a player embed for this link."
                )
            else:
                report["reason"] = (
                    f"Video could not be retrieved; no frames were compared ({acquisition}). "
                    "No visual search of the repository was run."
                )
            # A manually recorded viewing note is attributed separately. It is not an
            # automated match and never implies that the downloader or detector ran.
            if viewing_notes:
                report["mode"] = "recorded viewing note (not an automated frame comparison)"
            return report

        progress("Decoding the submitted video and extracting frames")
        try:
            if tab_capture:
                # Live WebM containers often omit a seekable duration. Remux only video
                # from the local recording into a bounded, seekable container.
                dest = Path(uploaded).with_name("tab-clip.mkv")
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                                "-format_whitelist", "mov,matroska,webm", "-i", str(uploaded),
                                "-map", "0:v:0", "-an", "-c:v", "copy", "-t", "20", "-fs", "104857600",
                                "-y", str(dest)], check=True, timeout=12, stderr=subprocess.DEVNULL)
                path = dest
            cache_key = stored["sha256"] if stored and not uploaded and not downloaded else None
            query = features(path, cache_key)
        except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
            report["visual_status"] = "decode_failed"
            report["footage_identity"] = "not compared"
            if not reviewed:
                report["reason"] = (
                    "The retrieved video could not be decoded within the media limits."
                    if downloaded
                    else "The supplied clip could not be decoded within the media limits."
                )
            return report
        report["decoded_frames"] = len(query.frames)
        report["preview_frame"] = frame_uri(query.frames[0])
        if tab_capture and not caption.strip():
            progress("Reading visible text from the shared clip")
            try:
                import easyocr
                from src.config import settings
                from src.features.ocr import clean_text
                reader = easyocr.Reader(settings.ocr_languages, gpu=False, download_enabled=False, verbose=False)
                text = reader.readtext(query.frames[len(query.frames) // 2], detail=0, canvas_size=640)
                report["tab_text"] = clean_text(" ".join(text))[:1500]
            except (ImportError, OSError, ValueError, RuntimeError):
                report["tab_text"] = None

        progress("Searching the pilot references and the installed repository index")
        indexed = []
        for reference in refs:
            try:
                if Path(reference["local_path"]).is_file():
                    indexed.append(
                        (reference, features(reference["local_path"], reference["sha256"]))
                    )
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
        report["candidate_sources"] = suggestions(query, cache_key, indexed)
        report["searched_references"] = len(indexed)

        from src.benchmark.repository import search

        archive = search(query)
        report["repository_search"] = archive
        report["search_scope"] = {
            "pilot_references": len(indexed),
            "pilot_reference_frames": sum(len(feat.frames) for _, feat in indexed),
            "repository_index": archive.get("index_name"),
            "repository_status": archive["status"],
            "repository_keyframes": archive.get("indexed_keyframes", 0),
        }

        ranked = rank(query, indexed)
        pilot_top = ranked[0] if ranked and ranked[0]["verified"] else None
        repository_matches = [hit for hit in archive["candidates"] if hit["verified"]]
        repository_top = repository_matches[0] if repository_matches else None

        if repository_top:
            progress("Comparing the footage and claim with the dated reference")
            report["visual_status"] = "time-aligned repository match"
            report["footage_identity"] = "verified footage match"
            report["match"] = {
                "url": repository_top["url"],
                "query_ts": repository_top.get("query_ts"),
                "reference_ts": repository_top.get("reference_ts"),
                "match_rule": repository_top.get("match_rule"),
            }
            report["frames"] = _frame_list(
                repository_top.get("query_frame"), repository_top.get("reference_frame")
            )
            if reviewed:
                return report
            report.update(
                mode="footage and claim comparison",
                references=[repository_top["url"]],
                reference_location=repository_top.get("location"),
                reference_date=repository_top.get("published"),
            )
            checks = compare(
                claim,
                post_date,
                dict(
                    published=repository_top.get("published"),
                    location=repository_top.get("location"),
                    source_dataset="existing_postgres",
                ),
            )
            report.update(checks)
            conflicts = [
                name
                for name in ("temporal", "geographical")
                if checks[name + "_consistency"] == "contradicted"
            ]
            if conflicts:
                report.update(
                    verdict="misleading",
                    subtypes=conflicts + ["out_of_context"],
                    evidence_sufficiency="corroborated discrepancy",
                    claim_assessment="contradicted",
                )
                reasons = []
                if "temporal" in conflicts:
                    reasons.append(
                        f"Matching footage was public by {repository_top['published']}, before the claimed period starting {checks['claimed_period'][0]}."
                    )
                if "geographical" in conflicts:
                    reasons.append(
                        f"The caption places this footage in {checks['claimed_location']}. The dated reference places it in {repository_top.get('location')}."
                    )
                report["reason"] = " ".join(reasons)
            else:
                report["claim_assessment"] = "unknown"
                report["reason"] = (
                    "Matching footage found in the dated repository. "
                    + (
                        "The post's publication date is not available, so the claim's timing cannot be checked."
                        if not post_date
                        else "The available caption does not contradict the dated reference, so misleading reuse is not established."
                    )
                )
            return report

        if pilot_top:
            progress("Comparing the claim with the dated pilot reference")
            ref = next(v for r, v in indexed if r["id"] == pilot_top["reference_id"])
            i, j = pilot_top["frame_indices"]
            report.update(
                visual_status="time-aligned match",
                footage_identity="verified footage match",
                match=pilot_top,
                frames=[frame_uri(query.frames[i]), frame_uri(ref.frames[j])],
            )
            if reviewed:
                return report
            report.update(
                mode="footage and claim comparison",
                references=[pilot_top["url"]],
                reference_location=pilot_top["location"],
                reference_date=pilot_top["published"],
            )
            checks = compare(claim, post_date, pilot_top)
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
                        f"Matched footage was public by {pilot_top['published']}, before the claimed period starting {checks['claimed_period'][0]}."
                    )
                if "geographical" in conflicts:
                    reason.append(
                        f"The caption places this footage in {checks['claimed_location']}. The documented reference places it in {pilot_top['location']}."
                    )
                report.update(
                    verdict="misleading",
                    subtypes=conflicts + ["out_of_context"],
                    evidence_sufficiency="corroborated discrepancy",
                    claim_assessment="contradicted",
                    reason=" ".join(reason),
                )
            else:
                report["claim_assessment"] = "unknown"
                report["reason"] = (
                    "Matching footage found in the dated references. "
                    + (
                        "The post's publication date is not available, so the claim's timing cannot be checked."
                        if not post_date
                        else "The available caption does not contradict the dated reference, so misleading reuse is not established."
                    )
                )
            return report

        report.update(
            visual_status="searched",
            footage_identity="no verified match",
            claim_assessment="unknown",
        )
        similar = [hit for hit in archive["candidates"] if not hit["verified"]]
        if similar:
            report["similar_candidates"] = similar
        if archive["status"] == "searched":
            report["reason"] = (
                f"Searched {len(indexed)} pilot references and the installed repository index "
                f"({archive.get('index_name')}, {archive.get('indexed_keyframes', 0)} keyframes); "
                "no time-aligned footage match passed the geometric checks."
            )
        else:
            report["reason"] = (
                f"Searched {len(indexed)} pilot references. The full repository index was "
                "unavailable, so no verified footage match was found."
            )
        if reviewed:
            report["reason"] = (
                report["reason"] + " The published investigation's finding is shown separately."
            )
        return report
    finally:
        if temp_dir:
            # Success, error or timeout: never leave downloaded media behind.
            shutil.rmtree(temp_dir, ignore_errors=True)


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
