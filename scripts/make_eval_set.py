#!/usr/bin/env python
"""Build a starter test set for scripts/evaluate.py.

Usage:
    python scripts/make_eval_set.py              # -> data/eval/
    python scripts/make_eval_set.py --n 20 --seed 7

What it generates (all under data/eval/):

* ``videos/``                 modified copies of repository videos (crop / trim /
                              re-encode / border) that mimic how reposts differ from
                              the original file.  Only repository videos whose raw
                              file exists locally in data/raw_videos are used.
* ``test_set.csv``            two rows per selected video, with ground truth known
                              because we picked the source ourselves:
                                - old_video_reposted_as_recent  (caption says "today")
                                - recent_or_correctly_contextualised (caption carries
                                  the true date, post_timestamp = original date)
* ``repository_reference.csv`` every repository video with its video_id, so you can
                              look up ``expected_video_id`` for hand-added rows.

IMPORTANT LIMITS -- read before trusting the score:

1. These are *synthetic* reposts of videos already in the index.  They are easier
   than real-world reposts (different upload, heavier edits, mixed footage), so the
   accuracy here is an optimistic upper bound.  Add real examples by hand.
2. It cannot create ``insufficient_evidence`` rows: those need real videos that are
   NOT in the repository (unrelated events, or genuinely new footage).  Add at least
   10-15 by hand, with ``expected_label=insufficient_evidence`` and an empty
   ``expected_video_id``.  Without them the false-match rate is unmeasured.
3. If you tune weights/thresholds on this file, the final number is inflated.  Keep
   some rows aside (e.g. copy half into a separate ``holdout.csv``) and only evaluate
   on them once at the end.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from sqlalchemy import select

from src.config import settings
from src.db.models import EventCategory, Video
from src.db.session import SessionLocal
from src.verification.claim_extraction import _EVENT_KEYWORDS

MAX_CLIP_SECONDS = 30  # keeps each evaluation query fast

# name -> ffmpeg -vf filter chain
TRANSFORMS = {
    "crop": "crop=iw*0.85:ih*0.85,scale=480:-2",
    "recompress": "scale=360:-2",
    "border": "pad=iw+80:ih+80:40:40:black,scale=480:-2",
    "wide": "scale=640:-2",
}


def _ffmpeg_variant(src: Path, dst: Path, vf: str, start: float) -> bool:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.2f}", "-i", str(src), "-t", str(MAX_CLIP_SECONDS),
        "-vf", vf, "-c:v", "libx264", "-crf", "32", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "64k", str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"ffmpeg failed for {src.name}: {result.stderr.strip()[:200]}")
        dst.unlink(missing_ok=True)  # don't leave an empty file that looks "done" next run
        return False
    return dst.exists() and dst.stat().st_size > 0


def _place(location: str | None) -> str:
    """First plain place name from a free-text location (the claim extractor wants 'in <Place>')."""
    if not location:
        return "Nepal"
    first = re.split(r"[,(;]", location)[0].strip()
    first = re.sub(r"[^A-Za-z ]", "", first).strip()
    return first.title() if first else "Nepal"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=24, help="repository videos to sample (2 rows each)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval"))
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        videos = db.execute(select(Video).order_by(Video.video_id)).scalars().all()
        ref_rows, usable = [], []
        raw_dir = settings.raw_videos_dir
        for v in videos:
            local = raw_dir / Path((v.raw_file_path or "").replace("\\", "/")).name
            has_local = local.exists()
            ref_rows.append(
                {
                    "video_id": str(v.video_id),
                    "event_category": v.event_category.value,
                    "publication_date": v.publication_ts.date().isoformat(),
                    "location": (v.location_text or "")[:80],
                    "title": (v.title or "")[:100],
                    "local_file": str(local) if has_local else "",
                }
            )
            # Only categories the rule-based claim extractor can recognise from a caption.
            if has_local and v.event_category in _EVENT_KEYWORDS:
                usable.append((v, local))

        with open(out_dir / "repository_reference.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ref_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ref_rows)

        if not usable:
            raise SystemExit(
                f"No repository videos found locally in {raw_dir}. Archived files can be "
                "restored with rclone, or place raw videos there and re-run."
            )

        rng = random.Random(args.seed)
        rng.shuffle(usable)
        chosen = usable[: args.n]
        names = list(TRANSFORMS)
        now = datetime.now(timezone.utc)

        test_rows = []
        for i, (v, local) in enumerate(chosen):
            category = v.event_category.value
            place = _place(v.location_text)
            pub = v.publication_ts.astimezone(timezone.utc)
            duration = float(v.duration_seconds or 0)
            start = max(0.0, duration * 0.2) if duration > MAX_CLIP_SECONDS * 2 else 0.0

            # Two *different* transforms per video so the two rows aren't identical files.
            t_repost, t_ctx = names[i % len(names)], names[(i + 1) % len(names)]
            cases = [
                (
                    "repost", t_repost, "old_video_reposted_as_recent",
                    f"{category.replace('_', ' ').title()} in {place} today",
                    now.isoformat(timespec="seconds"),
                ),
                (
                    "ctx", t_ctx, "recent_or_correctly_contextualised",
                    f"{category.replace('_', ' ').title()} in {place} on {pub.strftime('%d %B %Y')}",
                    pub.isoformat(timespec="seconds"),
                ),
            ]
            for tag, transform, label, caption, post_ts in cases:
                dst = vid_dir / f"{v.video_id}_{tag}_{transform}.mp4"
                if not (dst.exists() and dst.stat().st_size > 0) and not _ffmpeg_variant(local, dst, TRANSFORMS[transform], start):
                    continue
                test_rows.append(
                    {
                        "video_path": str(dst.relative_to(out_dir)),
                        "caption": caption,
                        "expected_label": label,
                        "expected_video_id": str(v.video_id),
                        "post_timestamp": post_ts,
                    }
                )
            logger.info(f"[{i + 1}/{len(chosen)}] {local.name}")

        with open(out_dir / "test_set.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["video_path", "caption", "expected_label", "expected_video_id", "post_timestamp"],
            )
            writer.writeheader()
            writer.writerows(test_rows)
    finally:
        db.close()

    print(f"\nWrote {len(test_rows)} rows to {out_dir / 'test_set.csv'}")
    print(f"Repository lookup table: {out_dir / 'repository_reference.csv'} ({len(ref_rows)} videos)")
    print(
        "\nNEXT: append hand-made rows to test_set.csv -- especially 10-15 "
        "'insufficient_evidence' rows (videos NOT in the repository, blank expected_video_id)."
    )


if __name__ == "__main__":
    main()
