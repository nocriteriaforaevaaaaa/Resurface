"""Read-only footage search over the installed full-repository copy index."""

from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from src.config import settings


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


def search(query):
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
        return result
    # Use the already validated, locally decoded frames. Never pass the submitted URL
    # to a media decoder or fetch reference recordings from remote storage here.
    times = query.times.tolist()
    frames = list(query.frames)
    try:
        index = load_or_create_index(path)
        result["indexed_keyframes"] = int(index.ntotal)
        evidence = copy_search.score_videos(frames, times, index=index)
        with SessionLocal() as db:
            for key in copy_search.top_videos(evidence, 3):
                hit = evidence[key]
                if hit.score <= 0 or not hit.segment:
                    continue
                video = db.get(Video, key)
                if not video:
                    continue
                proof = verify_candidate(frames, hit.pairs, str(key), video.raw_file_path,
                                         times, matcher="sift", require_motion=True,
                                         allow_strong_single=False, local_only=True)
                candidate = dict(
                    url=video.source_url, title=video.title, published=video.publication_ts.date().isoformat(),
                    location=video.location_text, verified=proof.verified,
                    reference_ts=proof.best_pair.get("candidate_ts") if proof.verified else None,
                    query_ts=times[proof.best_pair["query_frame"]] if proof.verified else None,
                    match_rule=proof.rule or None,
                    query_frame=None,
                    reference_frame=None,
                )
                if proof.verified:
                    from src.benchmark.matching import frame_uri

                    query_index = proof.best_pair["query_frame"]
                    candidate["query_frame"] = frame_uri(frames[query_index])
                    local = _local_video(key, video.raw_file_path)
                    if local:
                        candidate["reference_frame"] = _frame_image(local, candidate["reference_ts"])
                result["candidates"].append(candidate)
        result["status"] = "searched"
    except (OSError, ValueError, RuntimeError, SQLAlchemyError):
        result["status"] = "unavailable"
    return result
