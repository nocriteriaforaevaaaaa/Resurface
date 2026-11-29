#!/usr/bin/env python
"""Snapshot the keyframe -> video mapping from Postgres into a local CSV.

The copy-descriptor index and the offline benchmark need, for every archived keyframe,
its ``faiss_vector_id``, video, timestamp and image path. Reading that once into a CSV
keeps index building and benchmarking off the (flaky) Neon connection and makes the
benchmark reproducible: the CSV is the exact archive snapshot the numbers refer to.

    python scripts/export_keyframe_map.py            # -> data/eval/keyframe_map.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from src.db.models import Keyframe, Video
from src.db.session import SessionLocal

OUT = Path(__file__).resolve().parent.parent / "data" / "eval" / "keyframe_map.csv"


def main() -> None:
    s = SessionLocal()
    try:
        rows = s.execute(
            select(
                Keyframe.faiss_vector_id,
                Keyframe.video_id,
                Keyframe.frame_index,
                Keyframe.timestamp_seconds,
                Keyframe.frame_path,
                Keyframe.phash,
                Video.source_url,
            ).join(Video, Video.video_id == Keyframe.video_id)
        ).all()
    finally:
        s.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["faiss_vector_id", "video_id", "frame_index", "timestamp_seconds", "frame_path", "phash", "source_url"])
        for fvid, vid, fi, ts, fp, ph, url in sorted(rows, key=lambda r: (str(r[1]), r[2])):
            w.writerow([fvid if fvid is not None else "", vid, fi, float(ts), fp, ph or "", url])
    print(f"wrote {len(rows)} keyframes -> {OUT}")


if __name__ == "__main__":
    main()
