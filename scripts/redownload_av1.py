#!/usr/bin/env python
"""Re-download non-indexed repository videos that were saved as AV1 (ffmpeg 4.x cannot decode AV1,
so build_repository_index.py fails on them at the normalise step).

For each affected video: download a non-AV1 version to a temp folder, verify its codec with ffprobe,
and only then replace data/raw_videos/<id>.mp4 and update checksum_sha256 / video_format in the DB.
Videos that are already indexed are never touched. Dry run by default.

    python scripts/redownload_av1.py                # list affected videos
    python scripts/redownload_av1.py --execute [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from sqlalchemy import select

from src.config import settings
from src.db.models import ProcessingStatus, Video
from src.db.session import SessionLocal
from src.ingestion.downloader import download_video


def codec(path: Path) -> str:
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=codec_name", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_file(video: Video) -> Path:
    return settings.raw_videos_dir / Path(str(video.raw_file_path).replace("\\", "/")).name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    with SessionLocal() as db:
        vids = db.execute(select(Video.video_id, Video.source_url, Video.raw_file_path)
                          .where(Video.status != ProcessingStatus.indexed)).all()
    todo = []
    for vid, url, rawp in vids:
        f = settings.raw_videos_dir / Path(str(rawp).replace("\\", "/")).name
        if f.exists() and codec(f) == "av1":
            todo.append((vid, url, f))
    logger.info(f"{len(todo)} non-indexed video(s) saved as AV1")
    if not args.execute:
        return 0

    ok = fail = 0
    for vid, url, f in todo[: args.limit]:
        tmp = Path(tempfile.mkdtemp(prefix="redl_"))
        try:
            info = download_video(url, tmp)
            new = next(tmp.glob("*.mp4"), None)
            c = codec(new) if new else None
            if not new or c in (None, "", "av1"):
                logger.warning(f"{url}: no non-AV1 version available (got {c}); left unchanged")
                fail += 1
                continue
            shutil.move(str(new), str(f))  # replace only after the new file is verified
            with SessionLocal() as db:
                v = db.get(Video, vid)
                v.checksum_sha256 = sha256(f)
                v.video_format = "mp4"
                db.commit()
            logger.success(f"{url}: replaced with {c}")
            ok += 1
        except Exception as exc:
            logger.warning(f"{url}: download failed: {str(exc)[:140]}")
            fail += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        time.sleep(1.5)
    logger.info(f"done: {ok} replaced, {fail} failed/unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
