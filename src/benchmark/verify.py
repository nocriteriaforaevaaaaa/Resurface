"""Retrospective evidence lookup and independent partial-footage comparison."""

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from contextlib import closing, redirect_stdout
from pathlib import Path

from src.benchmark.catalog import connect, locate_post, observed_references
from src.benchmark.consistency import claim_outcome, compare, interpret_caption
from src.benchmark.copy_search import suggestions
from src.benchmark.matching import (
    active_references,
    coarse_subset,
    dense_frames,
    features,
    frame_uri,
    rank,
)
from src.ingestion.downloader import AcquisitionError, download_social_video
from src.ingestion.social import (
    SHORT_VIDEO_SECONDS, UPLOAD_DETECTION_SECONDS, download_deadline_seconds, identify, metadata,
)

# Back-compatible dispatch point: existing callers/tests patch
# ``download_facebook_video``; assess() calls through this name for every
# supported platform, so patching it intercepts Facebook and TikTok alike.
download_facebook_video = download_social_video

MAX_BYTES = 100 * 1024 * 1024
YOUTUBE_MAX_BYTES = 512 * 1024 * 1024
logger = logging.getLogger(__name__)


def _run_clip_checks(path, claim, post_date, scratch):
    if scratch:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="upload-detection-", dir=scratch) as folder:
        try:
            subprocess.run(
                [sys.executable, "-m", "src.query.social_clip", folder],
                input=json.dumps(dict(path=str(path), caption=claim, post_date=post_date)).encode(),
                stdout=sys.stderr, check=True, timeout=UPLOAD_DETECTION_SECONDS,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.warning("URL analysis worker did not finish: %s", exc)
        # If the second pass failed or timed out, retain any completed upload
        # detection and let the caller run the independent frame check.
        def result(name, fallback):
            try:
                return json.loads((Path(folder) / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return fallback

        return result("detection.json", {"status": "unavailable"}), result("archive.json", None)


def _screen_caption(frames):
    from src.features.ocr import read_frame

    lines = []
    for index in dict.fromkeys(round((len(frames) - 1) * i / 3) for i in range(4)):
        try:
            text, confidence = read_frame(frames[index])
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            logger.warning("Caption OCR unavailable: %s", exc)
            break
        if text and confidence >= 0.5 and text not in lines:
            lines.append(text)
    return " ".join(lines)[:4000]


def _archive_check(path, query, detection, claim, *, local_only=False):
    from src.benchmark.repository import search

    try:
        dense, times = dense_frames(path)
        sampling = "dense"
    except (OSError, ValueError, subprocess.SubprocessError):
        if query is None:
            raise  # The caller retains the original decoded pilot frames.
        dense, times = list(query.frames), query.times.tolist()
        sampling = "pilot_fallback"
    ocr = None if claim else detection.get("ocr") or _screen_caption(dense)
    archive = search(query, dense_frames=dense, dense_times=times,
                     upload_detection=detection, local_only=local_only)
    return dict(archive=archive, ocr=ocr, sampling=sampling, count=len(dense))


def _value(field):
    return field.get("value") if field else None


def _existing_copy(stored):
    if stored and stored["local_path"] and Path(stored["local_path"]).is_file():
        return stored["local_path"]
    return None


def _frame_list(*candidates):
    return [uri for uri in candidates if uri]


def _outcome_updates(checks, outcome, ref_date, ref_location, scope_text="", post_date=None):
    """Translate per-assertion consistency into the three claim outcomes."""
    updates = dict(checks)
    suffix = f" {scope_text}" if scope_text else ""
    if outcome["verdict"] == "misleading":
        conflicts = outcome["conflicts"]
        reasons = []
        if "temporal" in conflicts and checks.get("claimed_period"):
            reasons.append(
                f"Matching footage was public by {ref_date}, before the claimed "
                f"period starting {checks['claimed_period'][0]}."
            )
        if "geographical" in conflicts:
            reasons.append(
                f"The caption places this footage in {checks.get('claimed_location')}. "
                f"The dated reference places it in {ref_location}."
            )
        updates.update(
            verdict="misleading",
            subtypes=conflicts + ["out_of_context"],
            evidence_sufficiency="corroborated discrepancy",
            claim_assessment="contradicted",
            reason=" ".join(reasons) + suffix,
        )
    elif outcome["verdict"] == "supported":
        bits = []
        if "temporal" in outcome.get("corroborated", []) and checks.get("claimed_period"):
            bits.append(
                f"the claimed period {checks['claimed_period'][0]}"
                + (f" to {checks['claimed_period'][1]}" if checks["claimed_period"][1] != checks["claimed_period"][0] else "")
                + f" matches the reference date {ref_date}"
            )
        if "geographical" in outcome.get("corroborated", []):
            bits.append(f"the claimed place matches the documented reference place {ref_location}")
        updates.update(
            verdict="supported",
            subtypes=[],
            evidence_sufficiency="corroborated by dated reference",
            claim_assessment="supported",
            reason=(
                "Matching footage found, and " + "; ".join(bits) + ", so the caption is "
                "supported for the assessed segment." + suffix
            ),
        )
    else:
        unresolved = list(checks.get("unresolved", []))
        if not post_date and not any("missing post date" in u for u in unresolved):
            unresolved.append(
                "the post's publication date is not available, so the claim's timing cannot be checked"
            )
        detail = (
            " Unresolved: " + "; ".join(unresolved) + "."
            if unresolved
            else " The available caption does not contradict the dated reference, "
                 "so neither misleading reuse nor support is established."
        )
        updates.update(
            verdict="insufficient_evidence",
            subtypes=[],
            evidence_sufficiency="insufficient",
            claim_assessment="unknown",
            reason=(
                "Matching footage found in the dated repository, but claim accuracy "
                "is not established." + detail + suffix
            ),
        )
    return updates


def assess(url, *args, **kwargs):
    """Run a link check and add a plain-language account of how it was decided."""
    from src.benchmark.explain import explain

    return explain(_assess(url, *args, **kwargs))


def _assess(
    url,
    caption="",
    uploaded=None,
    progress=lambda stage: None,
    tab_capture=False,
    scratch=None,
    caption_autofilled=False,
    original_post_date=None,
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
            and original_post_date is None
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
        if caption.strip() and caption_autofilled:
            claim_source = "post description from link preview"

        path = None
        downloaded = None
        downloaded_fields = {}
        acquisition_attempt = None
        acquisition_detail = None
        acquisition_failure_category = None
        media_tie = "unverified"
        provider_metadata = {}

        def _fill_from_platform_fields(fields):
            """Caption/date from the platform, with field-level origins kept.

            A generic title is metadata only — it never becomes the claim.
            """
            nonlocal claim, claim_source, post_date, post_date_source
            if not post_date:
                published = _value(fields.get("published"))
                if published:
                    post_date = published
                    post_date_source = fields["published"]["source"]
            if not claim:
                description = (_value(fields.get("description")) or "").strip()
                if description:
                    claim, claim_source = description, fields["description"]["source"]

        if uploaded:
            # The explicitly authorized file wins over any network acquisition,
            # but its association with the URL is unverified: evaluate the
            # supplied clip as such, and still record platform metadata.
            path = uploaded
            acquisition = "authorized_tab_clip" if tab_capture else "authorized_upload"
            acquisition_detail = {"origin": "authorized copy supplied with the request"}
            media_tie = "unverified_supplied_clip"
            if not tab_capture:
                try:
                    provider_metadata = metadata(submitted)
                except Exception:  # noqa: BLE001 - metadata is optional evidence
                    provider_metadata = {}
                if provider_metadata.get("caption") and not caption.strip():
                    if not claim:
                        claim, claim_source = (
                            provider_metadata["caption"],
                            f"{platform} embed text",
                        )
        else:
            local_copy = _existing_copy(stored)
            if local_copy:
                path = local_copy
                acquisition = "local_archive"
                media_tie = "stored_archive_copy_of_located_url"
                acquisition_detail = {
                    "origin": "existing playable copy already in the repository",
                    "reused_local_copy": True,
                }
            elif platform in ("Facebook", "TikTok", "YouTube", "X"):
                progress(f"Downloading a temporary playable copy with yt-dlp ({platform})")
                if scratch:
                    Path(scratch).mkdir(parents=True, exist_ok=True)
                temp_dir = tempfile.mkdtemp(prefix="resurface-social-", dir=scratch)
                try:
                    downloaded = download_facebook_video(
                        submitted,
                        Path(temp_dir),
                        max_bytes=YOUTUBE_MAX_BYTES if platform == "YouTube" else MAX_BYTES,
                        deadline_seconds=download_deadline_seconds(platform),
                    )
                except AcquisitionError as exc:
                    acquisition_attempt = {
                        "route": f"yt-dlp {platform} extractor",
                        "status": "failed",
                        "submitted_url": submitted,
                        "category": exc.category,
                    }
                    acquisition = exc.category
                    acquisition_failure_category = exc.category
                else:
                    path = downloaded.path
                    downloaded_fields = downloaded.fields
                    acquisition = f"{platform.lower()}_download"
                    media_tie = "downloaded_from_submitted_url"
                    acquisition_attempt = {
                        "route": f"yt-dlp {platform} extractor",
                        "status": "succeeded",
                        "submitted_url": submitted,
                        "canonical_video_id": downloaded.canonical_id,
                        "resolved_url": downloaded.resolved_url,
                    }
                    acquisition_detail = {
                        "origin": f"temporary download from the submitted {platform} post",
                        "bytes": downloaded.size_bytes,
                        "duration_seconds": round(downloaded.duration, 2),
                        "width": downloaded.width,
                        "height": downloaded.height,
                        "codec": downloaded.codec,
                        "has_audio": downloaded.has_audio,
                        "extractor": downloaded.extractor,
                        "format_id": downloaded.format_id,
                    }
                    _fill_from_platform_fields(downloaded_fields)

        preview = {}
        if not path:
            # An embed is a fallback only after the real download attempt. It never
            # supplies frames, so it cannot stand in for a visual comparison.
            progress("Checking the platform preview embed")
            preview = metadata(submitted)
            provider_metadata = preview
            acquisition = preview.get("status") or acquisition or "unavailable"
            if not claim:
                if preview.get("caption"):
                    claim, claim_source = preview["caption"], f"{platform} embed text"
                # A bare metadata title stays metadata; it is not a claim.

        if uploaded:
            visual_access = "authorized_tab_capture" if tab_capture else "authorized_supplied_clip"
            visual_access_note = (
                "Visual comparison used a user-recorded tab clip; its tie to the linked post is unverified."
                if tab_capture
                else "Visual comparison used an authorized supplied clip; its tie to the linked post is unverified."
            )
        elif downloaded:
            visual_access = "downloaded_from_url"
            visual_access_note = f"Visual comparison used a temporary copy downloaded from the submitted {platform} post."
        elif path:
            visual_access = "stored_archive_copy"
            visual_access_note = "Visual comparison used an existing stored archive copy for the located URL; no new media download was attempted."
        elif platform == "YouTube":
            visual_access = "metadata_only"
            visual_access_note = (
                "Automatic YouTube acquisition was attempted but no playable video was available, "
                "so no frames were compared. Attach an authorized copy or use tab capture for a "
                "visual comparison; a supplied clip's tie to this link remains unverified."
            )
        else:
            visual_access = "metadata_only"
            visual_access_note = "No playable media was available for visual comparison; only metadata/preview evidence was used."
        if not post_date and original_post_date:
            post_date = original_post_date
            post_date_source = "user-supplied original post date"

        report = dict(
            platform=platform,
            submitted_url=url,
            canonical_url=submitted,
            located_url=located,
            acquisition=acquisition,
            acquisition_attempt=acquisition_attempt,
            acquisition_failure_category=acquisition_failure_category,
            acquisition_detail=acquisition_detail,
            media_tie=media_tie,
            visual_access=visual_access,
            visual_access_note=visual_access_note,
            provider_metadata=provider_metadata or None,
            segments=[],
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
        if claim and not reviewed:
            report.update(interpret_caption(claim, post_date))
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
            if platform == "YouTube":
                report["reason"] = (
                    "YouTube link accepted, but automatic acquisition did not provide a playable "
                    f"video and no frames were compared ({acquisition_failure_category or acquisition}). "
                    "Attach an authorized video copy or use tab capture for a visual comparison; "
                    "a supplied clip's tie to this link remains unverified."
                )
            elif acquisition == "preview_only":
                cause = (
                    f" Download failed ({acquisition_failure_category})."
                    if acquisition_failure_category
                    else ""
                )
                report["reason"] = (
                    "Video could not be retrieved; no frames were compared."
                    + cause
                    + f" {platform} supplied only a player embed for this link."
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
        report["candidate_sources"] = suggestions(coarse_subset(query), cache_key, indexed)
        report["searched_references"] = len(indexed)

        if uploaded:
            progress("Checking the supplied clip and comparing time-aligned archive frames")
            detection, checked = _run_clip_checks(path, claim, post_date, scratch)
            if checked is None:
                progress("Checking time-aligned frames against the archive")
                checked = _archive_check(path, query, detection, claim, local_only=True)
            report["upload_detection"] = detection
        else:
            # Link checks use the dedicated frame matcher directly. The upload
            # pipeline repeats retrieval and also runs ASR and full-frame OCR.
            progress("Comparing time-aligned frames against the archive")
            checked = _archive_check(path, query, {}, claim)
        progress("Checking the clip and comparing time-aligned archive frames")
        if downloaded and platform == "YouTube" and downloaded.duration > SHORT_VIDEO_SECONDS:
            # The upload pipeline transcodes and transcribes the entire recording.
            # Search the archive directly with timestamped frames for long URL media.
            detection, checked = {"status": "skipped_long_video"}, None
        else:
            detection, checked = _run_clip_checks(path, claim, post_date, scratch)
        report["upload_detection"] = detection
        if checked is None:
            progress("Checking time-aligned frames against the archive")
            checked = _archive_check(path, query, detection, claim)
        dense_count = checked["count"]
        report["decoded_frames"] = max(len(query.frames), dense_count)
        if not claim and checked["ocr"]:
            claim = checked["ocr"]
            report.update(claim=claim, claim_source="unreviewed on-screen OCR")
            report.setdefault("machine_observations", {})["ocr"] = claim
            if tab_capture:
                report["tab_text"] = claim

        archive = checked["archive"]
        report["repository_search"] = archive
        report["search_scope"] = {
            "pilot_references": len(indexed),
            "pilot_reference_frames": sum(len(feat.frames) for _, feat in indexed),
            "pilot_fallback": True,
            "dense_frames": dense_count,
            "sampling": checked["sampling"],
            "repository_index": archive.get("index_name"),
            "repository_status": archive["status"],
            "repository_keyframes": archive.get("indexed_keyframes", 0),
            "uncheckable_candidates": archive.get("uncheckable_candidates", 0),
        }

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
                "query_span": repository_top.get("query_span"),
                "reference_span": repository_top.get("reference_span"),
                "segment": repository_top.get("segment"),
                "match_rule": repository_top.get("match_rule"),
                "via_region": repository_top.get("via_region"),
                "method": repository_top.get("method", "copy-descriptor + geometric (SIFT, motion-required)"),
            }
            report["segments"] = [
                {
                    "url": hit["url"],
                    "query_span": hit.get("query_span"),
                    "reference_span": hit.get("reference_span"),
                    "query_ts": hit.get("query_ts"),
                    "reference_ts": hit.get("reference_ts"),
                    "method": hit.get("match_rule"),
                    "via_region": hit.get("via_region"),
                }
                for hit in repository_matches
            ]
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
                reference_date_source=repository_top.get("published_provenance"),
                reference_location_source=repository_top.get("location_source"),
            )
            checks = compare(
                claim,
                post_date,
                dict(
                    published=repository_top.get("published"),
                    published_provenance=repository_top.get("published_provenance"),
                    location=repository_top.get("location"),
                    location_source=repository_top.get("location_source"),
                    event_type=repository_top.get("event_type"),
                    source_dataset="existing_postgres",
                ),
            )
            span_text = ""
            if repository_top.get("query_span") and repository_top.get("reference_span"):
                span_text = (
                    f"Assessed segment only: submitted {repository_top['query_span'][0]}–"
                    f"{repository_top['query_span'][1]} s matches reference "
                    f"{repository_top['reference_span'][0]}–{repository_top['reference_span'][1]} s; "
                    "other segments remain unassessed."
                )
            report.update(
                _outcome_updates(
                    checks,
                    claim_outcome(checks),
                    repository_top.get("published"),
                    repository_top.get("location"),
                    scope_text=span_text,
                    post_date=post_date,
                )
            )
            return report

        ranked = rank(coarse_subset(query), indexed)
        pilot_top = ranked[0] if ranked and ranked[0]["verified"] else None
        if pilot_top:
            progress("Comparing the claim with the dated pilot reference")
            ref = next(v for r, v in indexed if r["id"] == pilot_top["reference_id"])
            i, j = pilot_top["frame_indices"]
            pilot_match = dict(pilot_top)
            pilot_match.setdefault("method", "pilot SIFT + motion (fallback)")
            report.update(
                visual_status="time-aligned match",
                footage_identity="verified footage match",
                match=pilot_match,
                frames=[frame_uri(query.frames[i]), frame_uri(ref.frames[j])],
            )
            report["segments"] = [
                {
                    "url": pilot_top["url"],
                    "query_span": pilot_top.get("query_span"),
                    "reference_span": pilot_top.get("reference_span"),
                    "method": "pilot SIFT + motion (fallback)",
                }
            ]
            if reviewed:
                return report
            report.update(
                mode="footage and claim comparison",
                references=[pilot_top["url"]],
                reference_location=pilot_top["location"],
                reference_date=pilot_top["published"],
            )
            checks = compare(claim, post_date, pilot_top)
            span_text = ""
            if pilot_top.get("query_span") and pilot_top.get("reference_span"):
                span_text = (
                    f"Assessed segment only: submitted {pilot_top['query_span'][0]}–"
                    f"{pilot_top['query_span'][1]} s matches reference "
                    f"{pilot_top['reference_span'][0]}–{pilot_top['reference_span'][1]} s; "
                    "other segments remain unassessed."
                )
            report.update(
                _outcome_updates(
                    checks,
                    claim_outcome(checks),
                    pilot_top.get("published"),
                    pilot_top.get("location"),
                    scope_text=span_text,
                    post_date=post_date,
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
            uncheckable = archive.get("uncheckable_candidates", 0)
            extra = (
                f" {uncheckable} archive candidate(s) were unavailable for frame comparison."
                if uncheckable
                else ""
            )
            report["reason"] = (
                f"Searched {len(indexed)} pilot references and the installed repository index "
                f"({archive.get('index_name')}, {archive.get('indexed_keyframes', 0)} keyframes, "
                f"{dense_count} sampled query frames); "
                "no time-aligned footage match passed the geometric checks." + extra
            )
        else:
            report["reason"] = (
                f"Searched {len(indexed)} pilot references. The full repository index was "
                "unavailable (index unavailable), so no verified footage match was found."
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


def _encode_json_line(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    output = sys.stdout.buffer

    def progress(stage):
        output.write(_encode_json_line({"stage": stage}))
        output.flush()

    from src.storage.remote import interactive_reads

    with redirect_stdout(sys.stderr), interactive_reads(seconds=0 if payload.get("uploaded") else 15):
        if sys.platform == "linux" and not payload.get("uploaded"):
            # This is a dedicated process. Leave the API and macOS single-threaded.
            import os
            from src.indexing import faiss_index  # initialise OpenMP before tuning torch
            import torch

            torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
        report = assess(**payload, progress=progress)
    output.write(_encode_json_line({"report": report}))
    output.flush()
