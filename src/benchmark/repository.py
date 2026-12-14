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
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from src.config import settings

TOP_N = 8


def _local_video(video_id, raw_file_path):
    """Only local bytes may be used for geometric proof (same rule as verify_candidate)."""
    options = [settings.raw_videos_dir / f"{video_id}_norm.mp4"]
    if raw_file_path:
        options.append(Path(raw_file_path))
        options.append(settings.raw_videos_dir / Path(raw_file_path).name)
    return next((p for p in options if p.is_file()), None)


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


def search(query, dense_frames=None, dense_times=None):
    """Search the copy index with dense frames when supplied.

    ``query`` is the pilot Features object (kept for the fallback path);
    ``dense_frames``/``dense_times`` are the bounded colour coverage used
    for the full-index search and geometric proof.
    """
    from src.features.copy_descriptor import copy_index_path
    from src.indexing.faiss_index import load_or_create_index
    from src.db.models import Video
    from src.db.session import SessionLocal
    from src.retrieval import copy_search
    from src.verification.geometric import verify_candidate

    result = dict(status="unavailable", indexed_keyframes=0, index_name=None, candidates=[])
    path = copy_index_path()
    result["index_name"] = path.name
    if not settings.copy_search_enabled or not path.is_file():
        result["status"] = "index_unavailable"
        return result
    frames = list(dense_frames) if dense_frames else list(query.frames)
    times = list(dense_times) if dense_times else query.times.tolist()
    try:
        index = load_or_create_index(path)
        result["indexed_keyframes"] = int(index.ntotal)
        evidence = copy_search.score_videos(frames, times, index=index)
        result["dense_frames"] = len(frames)
        with SessionLocal() as db:
            for key in copy_search.top_videos(evidence, TOP_N):
                hit = evidence[key]
                if hit.score <= 0:
                    continue
                video = db.get(Video, key)
                if not video:
                    continue
                candidate = dict(
                    url=video.source_url, title=video.title,
                    score=round(float(hit.score), 4),
                    segment=hit.segment,
                    via_region=bool(hit.via_region),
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
                local = _local_video(key, video.raw_file_path)
                if local is None or not hit.pairs:
                    # The index nominated this source but there is nothing to
                    # geometrically prove it with on this installation.
                    candidate["proof_issue"] = "missing_reference_video" if local is None else "no_frame_pairs"
                    result["candidates"].append(candidate)
                    continue
                proof = verify_candidate(
                    frames, hit.pairs, str(key), video.raw_file_path,
                    query_times=times, matcher="sift", require_motion=True,
                    allow_strong_single=False, local_only=True,
                )
                candidate["proof_status"] = "checked" if proof.pairs_tried else "uncheckable_index_only"
                if not proof.pairs_tried:
                    candidate["proof_issue"] = "no_comparable_frames"
                candidate["geo_inliers"] = proof.inliers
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
                    elif hit.segment:
                        candidate["query_span"] = [hit.segment.get("q_start"), hit.segment.get("q_end")]
                        candidate["reference_span"] = [hit.segment.get("c_start"), hit.segment.get("c_end")]
                    from src.benchmark.matching import frame_uri

                    candidate["query_frame"] = frame_uri(frames[qidx])
                    candidate["reference_frame"] = _frame_image(local, candidate["reference_ts"])
                result["candidates"].append(candidate)
        result["status"] = "searched"
        result["uncheckable_candidates"] = sum(
            1 for c in result["candidates"] if c.get("proof_status") == "uncheckable_index_only"
        )
    except (OSError, ValueError, RuntimeError, SQLAlchemyError):
        result["status"] = "index_unavailable"
    return result
