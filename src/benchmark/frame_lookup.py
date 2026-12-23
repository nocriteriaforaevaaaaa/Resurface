"""Share the archive's vector-to-frame lookup across short-lived link workers."""

import hashlib
import json
import os
import tempfile
import time
from uuid import UUID

from sqlalchemy import func, select

from src.benchmark.catalog import PRIVATE
from src.config import settings
from src.db.models import Keyframe
from src.db.session import SessionLocal
from src.retrieval.boilerplate import boilerplate_vector_ids

CACHE = PRIVATE / "features" / "frame-lookup"
MAX_AGE = 24 * 3600


def _fetch():
    # Group timestamps by video so we transmit each UUID only once. The link
    # matcher does not use the perceptual hashes needed by the upload pipeline.
    statement = (
        select(Keyframe.video_id, func.json_object_agg(Keyframe.faiss_vector_id, Keyframe.timestamp_seconds))
        .where(Keyframe.faiss_vector_id.is_not(None))
        .group_by(Keyframe.video_id)
    )
    with SessionLocal() as db:
        return {str(video): frames for video, frames in db.execute(statement)}


def _unpack(groups, excluded):
    lookup = {}
    for video, frames in groups.items():
        video_id = UUID(video)
        for vector, timestamp in frames.items():
            key = int(vector)
            if key not in excluded:
                lookup[key] = (video_id, float(timestamp))
    return lookup


def frame_lookup(index_path):
    # A changed index or database must never silently reuse the old mapping.
    stat = index_path.stat()
    identity = (settings.database_url, str(index_path.resolve()), stat.st_size, stat.st_mtime_ns)
    key = hashlib.sha256(repr(identity).encode()).hexdigest()
    target = CACHE / (index_path.name + ".json")
    excluded = boilerplate_vector_ids()
    try:
        if time.time() - target.stat().st_mtime < MAX_AGE:
            saved = json.loads(target.read_bytes())
            if saved["key"] == key:
                return _unpack(saved["groups"], excluded)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass

    groups = _fetch()
    lookup = _unpack(groups, excluded)
    if lookup:
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=CACHE, delete=False) as tmp:
                json.dump({"key": key, "groups": groups}, tmp)
            os.replace(tmp.name, target)
        except OSError:
            pass  # A read-only cache must not prevent a live comparison.
    return lookup
