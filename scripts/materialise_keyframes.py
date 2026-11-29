#!/usr/bin/env python
"""Recreate archived keyframe JPGs locally by cutting them from the normalised videos.

``rclone copy`` of ``EvidenceProject/keyframes`` is very slow (Drive throttles ~14k small
files to ~45/min). Downloading each ``<video_id>_norm.mp4`` (one large file) and cutting the
frames at the timestamps recorded in Postgres is ~50x faster. Videos that were not already on
disk are deleted after cutting, so peak extra disk use is a few videos.

    python scripts/export_keyframe_map.py
    python scripts/materialise_keyframes.py --workers 4
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.config import settings  # noqa: E402
from src.storage.remote import _remote_target as _remote  # noqa: E402

MAP = ROOT / "data" / "eval" / "keyframe_map.csv"


def process(video_id: str, rows: list[dict]) -> tuple[str, int, int]:
    video = settings.raw_videos_dir / f"{video_id}_norm.mp4"
    was_local = video.exists()
    if not was_local:
        r = subprocess.run(["rclone", "copyto", _remote(video), str(video)], capture_output=True, text=True)
        if r.returncode != 0 or not video.exists():
            return video_id, 0, len(rows)
    out_dir = settings.keyframes_dir / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    ok_n = 0
    for r in sorted(rows, key=lambda r: float(r["timestamp_seconds"])):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(r["timestamp_seconds"]) * 1000)
        ok, fr = cap.read()
        if ok and cv2.imwrite(str(out_dir / Path(r["frame_path"]).name), fr):
            ok_n += 1
    cap.release()
    if not was_local:
        video.unlink(missing_ok=True)
    return video_id, ok_n, len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    todo: dict[str, list[dict]] = defaultdict(list)
    for r in csv.DictReader(MAP.open()):
        if not (settings.keyframes_dir / r["video_id"] / Path(r["frame_path"]).name).exists():
            todo[r["video_id"]].append(r)
    total = sum(len(v) for v in todo.values())
    print(f"{total} frames missing across {len(todo)} videos", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, v, rs) for v, rs in todo.items()]
        for i, f in enumerate(as_completed(futs), 1):
            vid, ok_n, n = f.result()
            done += ok_n
            failed += n - ok_n
            print(f"[{i}/{len(todo)}] {vid}: {ok_n}/{n}", flush=True)
    print(f"done: {done} frames written, {failed} failed")


if __name__ == "__main__":
    main()
