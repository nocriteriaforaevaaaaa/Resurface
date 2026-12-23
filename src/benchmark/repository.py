"""Read-only footage search over the installed full-repository copy index.

Distinct outcomes are kept distinct: the index may be unavailable, may
nominate a candidate whose local proof media cannot be opened
(``uncheckable_index_only``), or may be searched with no verified match.
A later publication never proves footage was public before the post; the
``published_provenance`` field records how much weight a date can bear, and
legacy rows whose publication timestamp merely copies ingestion time are
marked ``unknown_legacy_ingestion``.
"""

from datetime import timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from src.config import settings

TOP_N = 8


def _local_video(video_id, raw_file_path):
    from src.verification.geometric import reference_video_path

    return reference_video_path(video_id, raw_file_path, local_only=True)


def _frame_image(path, timestamp):
    """Return a small comparison JPEG from a local reference video, or None."""
    import cv2

    from src.benchmark.matching import frame_uri

    try:
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp)) * 1000)
            ok, frame = cap.read()
        finally:
            cap.release()
        return frame_uri(frame) if ok else None
    except Exception:  # noqa: BLE001 - a thumbnail must never break the search
        return None


def _date_provenance(video):
    """Legacy undated imports copied ingestion time into publication_ts."""
    pub = getattr(video, "publication_ts", None)
    collected = getattr(video, "collected_at", None)
    if pub is not None and collected is not None:
        try:
            if abs((pub.astimezone(timezone.utc) - collected.astimezone(timezone.utc)).total_seconds()) <= 2:
                return "unknown_legacy_ingestion"
        except (TypeError, ValueError, OverflowError):
            pass
    return "archive_record"


def proof_coverage(db=None):
    """Stage counts: DB assets -> indexed/usable -> local proof -> trusted link.

    ``db`` is a SQLAlchemy session; when omitted a fresh session is opened.
    Counts measure file presence and documented fields only — not remote
    storage availability or decodability.
    """
    from src.db.models import Video

    own = db is None
    if own:
        from src.db.session import SessionLocal

        db = SessionLocal()
    try:
        videos = db.query(Video).all()
        proof = 0
        trusted = 0
        for video in videos:
            if _local_video(video.video_id, video.raw_file_path) is not None:
                proof += 1
                if video.location_text and _date_provenance(video) != "unknown_legacy_ingestion":
                    trusted += 1
        return {
            "database_videos": len(videos),
            "with_local_proof_media": proof,
            "missing_local_proof_media": len(videos) - proof,
            "with_proof_and_documented_place_date": trusted,
        }
    finally:
        if own:
            db.close()


def search(query, dense_frames=None, dense_times=None, upload_detection=None, *, local_only=False):
    """Search the copy index with dense frames when supplied.

    ``query`` is the pilot Features object (kept for the fallback path);
    ``dense_frames``/``dense_times`` are the bounded colour coverage used
    for the full-index search and geometric proof.
    """
    from src.features.copy_descriptor import copy_index_path
    from src.db.models import Video
    from src.db.session import SessionLocal
    from src.retrieval import copy_search
    from src.verification.geometric import reference_video_path, verify_candidate

    result = dict(status="unavailable", indexed_keyframes=0, index_name=None, candidates=[])
    path = copy_index_path()
    result["index_name"] = path.name
    frames = list(dense_frames) if dense_frames else list(query.frames)
    times = list(dense_times) if dense_times else query.times.tolist()
    upload = upload_detection or {}
    matched = UUID(upload["matched_video_id"]) if upload.get("matched_video_id") else None
    # Upload retrieval samples at different times. Use its paired timestamps as
    # leads only; verify actual pixels and motion on the URL clip before acceptance.
    upload_pairs = list(dict.fromkeys(
        (min(range(len(times)), key=lambda i: abs(times[i] - point["query_ts"])), point["archive_ts"])
        for point in upload.get("timing_points", []) if times
    ))
    try:
        evidence = {}
        result["status"] = "index_unavailable"
        if settings.copy_search_enabled and path.is_file():
            from src.indexing.faiss_index import load_or_create_index

            index = load_or_create_index(path)
            result["indexed_keyframes"] = int(index.ntotal)
            from src.benchmark.frame_lookup import frame_lookup

            # The upload worker already has its lookup in memory.
            lookup = None if upload else frame_lookup(path)
            evidence = copy_search.score_videos(frames, times, index=index, by_vec_id=lookup)
            result["status"] = "searched"
        result["dense_frames"] = len(frames)
        keys = copy_search.top_videos(evidence, TOP_N)
        leads = set(upload.get("candidate_ids", []))
        keys.extend(key for key in evidence if str(key) in leads and key not in keys)
        if matched and upload_pairs and matched not in keys:
            keys.append(matched)
        with SessionLocal() as db:
            videos = {v.video_id: v for v in db.scalars(select(Video).where(Video.video_id.in_(keys)))} if keys else {}
            for key in keys:
                hit = evidence.get(key)
                original_pairs = hit.pairs if hit and hit.score > 0 else []
                extra_pairs = upload_pairs if key == matched else []
                if not extra_pairs and (hit is None or hit.score <= 0):
                    continue
                video = videos.get(key)
                if not video:
                    continue
                candidate = dict(
                    url=video.source_url, title=video.title,
                    score=round(float(hit.score), 4) if hit else None,
                    threshold=round(float(hit.threshold), 4) if hit else None,
                    frames_over=int(hit.frames_over) if hit else None,
                    segment=hit.segment if hit else None,
                    via_region=bool(hit and hit.via_region),
                    published=video.publication_ts.date().isoformat() if video.publication_ts else None,
                    published_provenance=_date_provenance(video),
                    location=video.location_text,
                    location_source="archive record location_text" if video.location_text else None,
                    event_type=getattr(video.event_category, "value", None) if video.event_category else None,
                    verified=False,
                    proof_status="uncheckable_index_only",
                    query_ts=None, reference_ts=None,
                    query_span=None, reference_span=None,
                    match_rule=None,
                    query_frame=None, reference_frame=None,
                )
                if not original_pairs and not extra_pairs:
                    candidate["proof_issue"] = "no_frame_pairs"
                    result["candidates"].append(candidate)
                    continue
                local = (
                    _local_video(str(key), video.raw_file_path) if local_only
                    else reference_video_path(str(key), video.raw_file_path)
                )
                if local is None:
                    candidate["proof_issue"] = "missing_reference_video"
                    result["candidates"].append(candidate)
                    continue
                proof = None
                for method, pairs in (("copy-descriptor", original_pairs), ("upload detector", extra_pairs)):
                    if not pairs:
                        continue
                    attempt = verify_candidate(
                        frames, pairs, str(key), str(local), query_times=times,
                        matcher="sift", require_motion=True, allow_strong_single=False, local_only=True,
                    )
                    if proof is None or attempt.pairs_tried:
                        proof = attempt
                    if attempt.verified:
                        candidate["method"] = f"{method} + geometric (SIFT, motion-required)"
                        break
                candidate["proof_status"] = "checked" if proof.pairs_tried else "uncheckable_index_only"
                if not proof.pairs_tried:
                    candidate["proof_issue"] = "no_comparable_frames"
                candidate["geo_inliers"] = proof.inliers
                candidate["geo_pairs_tried"] = proof.pairs_tried
                candidate["geo_pairs_passed"] = proof.pairs_passed
                candidate["geo_note"] = proof.note
                if proof.verified:
                    candidate["verified"] = True
                    candidate["proof_status"] = "verified"
                    candidate["reference_ts"] = proof.best_pair.get("candidate_ts")
                    qidx = proof.best_pair["query_frame"]
                    candidate["query_ts"] = times[qidx] if qidx < len(times) else None
                    candidate["match_rule"] = proof.rule or None
                    candidate["mirrored"] = bool(proof.mirrored)
                    if proof.passed_pairs:
                        candidate["query_span"] = [
                            round(min(p["query_ts"] for p in proof.passed_pairs), 2),
                            round(max(p["query_ts"] for p in proof.passed_pairs), 2),
                        ]
                        candidate["reference_span"] = [
                            round(min(p["candidate_ts"] for p in proof.passed_pairs), 2),
                            round(max(p["candidate_ts"] for p in proof.passed_pairs), 2),
                        ]
                    elif hit and hit.segment:
                        candidate["query_span"] = [hit.segment.get("q_start"), hit.segment.get("q_end")]
                        candidate["reference_span"] = [hit.segment.get("c_start"), hit.segment.get("c_end")]
                    from src.benchmark.matching import frame_uri

                    candidate["query_frame"] = frame_uri(frames[qidx])
                    candidate["reference_frame"] = _frame_image(local, candidate["reference_ts"])
                result["candidates"].append(candidate)
        result["uncheckable_candidates"] = sum(
            1 for c in result["candidates"] if c.get("proof_status") == "uncheckable_index_only"
        )
    except (ImportError, OSError, ValueError, RuntimeError, SQLAlchemyError):
        result["status"] = "index_unavailable"
    return result
