"""Prepare local proof media for indexed videos missing a local file.

Priority: videos tied to documented events (research/release/
archive_event_links.csv), then the verified subset, then the rest.
Each recovered file is verified decodable with ffprobe and recorded with
its stable video id, size and sha256. Run offline with a bounded --limit:

    .venv/bin/python scripts/backfill_proof_media.py --limit 8
    .venv/bin/python scripts/backfill_proof_media.py --dry-run

Exit code is non-zero when any prioritized item remains missing or
undecodable, so residual gaps are visible in automation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="0 = all missing")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from src.benchmark.repository import _local_video
    from src.config import PROJECT_ROOT, settings
    from src.db.models import Video
    from src.db.session import SessionLocal
    from src.ingestion.downloader import _probe_video
    from src.storage.remote import ensure_local

    links_path = PROJECT_ROOT / "research/release/archive_event_links.csv"
    event_linked = set()
    if links_path.is_file():
        with links_path.open(encoding="utf-8-sig") as f:
            event_linked = {r["source_url"] for r in csv.DictReader(f)}

    results = []
    with SessionLocal() as db:
        videos = db.query(Video).all()
        missing = [v for v in videos if _local_video(v.video_id, v.raw_file_path) is None]
        missing.sort(
            key=lambda v: (
                0 if v.source_url in event_linked else 1 if v.is_verified_subset else 2,
                str(v.video_id),
            )
        )
        if args.limit:
            missing = missing[: args.limit]
        for video in missing:
            entry = {
                "video_id": str(video.video_id),
                "source_url": video.source_url,
                "event_linked": video.source_url in event_linked,
                "status": "missing",
            }
            if not args.dry_run:
                raw = video.raw_file_path or ""
                name = Path(raw.replace("\\", "/")).name or f"{video.video_id}_norm.mp4"
                target = settings.raw_videos_dir / name
                try:
                    ensure_local(target)
                except Exception as exc:  # noqa: BLE001 - record and continue
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                if target.is_file():
                    try:
                        _probe_video(target)
                        entry.update(
                            status="recovered",
                            path=str(target),
                            bytes=target.stat().st_size,
                            sha256=_sha256(target),
                        )
                    except Exception as exc:  # noqa: BLE001
                        entry.update(status="undecodable", error=f"{type(exc).__name__}: {exc}")
            results.append(entry)

    print(json.dumps({"missing_considered": len(results), "results": results}, indent=2))
    failures = [r for r in results if r["status"] != "recovered"] if not args.dry_run else []
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
