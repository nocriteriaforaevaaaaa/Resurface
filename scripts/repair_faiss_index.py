#!/usr/bin/env python
"""Reconcile the FAISS index with the `keyframes` table -- SAFELY, into a separate file.

Problem this fixes: keyframe rows in Postgres reference `faiss_vector_id`s that are missing from
visual_index.faiss (a dense-keyframe reindex updated the DB, but its vectors never reached the index
and its .jpg files were deleted without being uploaded), and the index holds orphan vectors from the
old sparse keyframes that no row points to any more.

How it recovers the frames
  The frame images are gone, but the normalised video `raw_videos/<video_id>_norm.mp4` is on Drive and
  the DB stores each keyframe's exact `timestamp_seconds`. The script re-cuts every missing frame from
  that video with the same OpenCV seek the pipeline uses, embeds it with `embed_images`, and adds it
  under the faiss_vector_id the DB already holds.

  It NEVER trusts existing .jpg files for affected videos: the files on Drive under the same names
  (frame_00000.jpg, ...) are the OLD sparse frames, not the new dense ones.

Safety
  * DB is read-only. The live index is never overwritten (output is a separate file). No Drive writes
    unless --archive-keyframes is given.
  * Gate: before adding anything it re-cuts and re-embeds frames whose vectors ARE in the index (from
    unaffected videos) and compares them with the stored vectors. If they don't match, it aborts.
  * Re-cut frames are kept in data/keyframes_repair/<video_id>/ so they can't be lost again.

Usage
    python scripts/repair_faiss_index.py                      # dry run: what is missing, what is recoverable
    python scripts/repair_faiss_index.py --execute            # build data/faiss_index/visual_index.repaired.faiss
    python scripts/repair_faiss_index.py --execute --drop-orphans --archive-keyframes

Do not run while someone else runs build_repository_index.py or reindex_keyframes_only.py, and do not
run the query pipeline first: it pulls the Drive index over the local one.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# torch (via OpenCLIP) MUST be imported before faiss on macOS: the reverse order segfaults (exit 139)
# when the model loads. The other pipeline scripts import in this order too.
from src.features.openclip_embed import _load_model, embed_images  # noqa: E402  isort:skip

import cv2
import faiss
import numpy as np
from loguru import logger
from sqlalchemy import select

from src.config import settings
from src.db.models import Keyframe
from src.db.session import SessionLocal
from src.indexing.faiss_index import INDEX_PATH
from src.preprocessing.keyframes import _save_frame_at
from src.storage.remote import RemoteStorageError, _remote_target, ensure_local, is_configured

DEFAULT_OUT = INDEX_PATH.with_name("visual_index.repaired.faiss")
STAGING = settings.data_dir / "keyframes_repair"
# Gate on re-cut frames vs the vectors already in the index. Yardstick measured on the index itself:
# two DIFFERENT keyframes of the same video have median cosine 0.78 (95th percentile 0.948); random frames
# from different videos have median 0.48 (95th percentile 0.70). Re-cut frames reproduce their stored
# vector with median ~0.98 and worst ~0.87 (fast-motion frames where the seek lands a frame or two off),
# i.e. far closer than any neighbouring keyframe. The gate therefore requires the median to exceed the
# 95th percentile of same-video neighbours and nearly all frames to stay well above it. A wrong model
# or wrong video would fail this by a wide margin.
GATE_MEDIAN_COS = 0.95
GATE_GOOD_COS = 0.90
GATE_GOOD_FRACTION = 0.90


class Row(NamedTuple):
    vec_id: int
    video_id: str
    frame_index: int
    ts: float
    path: str


def localize(path: str) -> str:
    """DB rows written on another machine hold that machine's absolute path; re-root under this data dir."""
    marker = "/data/"
    if path.startswith(str(settings.data_dir)) or marker not in path:
        return path
    return str(settings.data_dir / path.rsplit(marker, 1)[1])


def load_db_rows() -> list[Row]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Keyframe.faiss_vector_id, Keyframe.video_id, Keyframe.frame_index,
                   Keyframe.timestamp_seconds, Keyframe.frame_path)
            .where(Keyframe.faiss_vector_id.is_not(None))
        ).all()
    return [Row(int(v), str(vid), int(fi), float(ts), localize(str(p))) for v, vid, fi, ts, p in rows]


def norm_path(video_id: str) -> Path:
    return settings.raw_videos_dir / f"{video_id}_norm.mp4"


def drive_norm_names() -> set[str]:
    if not is_configured():
        return set()
    try:
        remote = _remote_target(settings.raw_videos_dir)
        out = subprocess.run(["rclone", "lsf", remote], check=True, capture_output=True, text=True, timeout=300).stdout
    except (subprocess.CalledProcessError, ValueError):
        return set()
    return {line.strip() for line in out.splitlines() if line.strip().endswith("_norm.mp4")}


def recut_video(video_id: str, items: list[Row], out_dir: Path) -> dict[int, Path]:
    """Re-cut each row's frame from the normalised video at its DB timestamp. Returns vec_id -> image."""
    path = norm_path(video_id)
    fetched = not path.exists()
    try:
        ensure_local(path)
    except RemoteStorageError as exc:
        logger.warning(f"{video_id}: cannot get normalised video: {str(exc)[:120]}")
        return {}
    if not path.exists():
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    done: dict[int, Path] = {}
    try:
        for r in items:
            dest = out_dir / f"frame_{r.frame_index:05d}.jpg"
            if _save_frame_at(cap, r.ts, dest):
                done[r.vec_id] = dest
    finally:
        cap.release()
        if fetched:  # we downloaded it only for this run
            path.unlink(missing_ok=True)
    return done


def archive_keyframes(video_id: str, staging_dir: Path) -> bool:
    """Upload re-cut frames to Drive under keyframes/<video_id>/ (overwrites the stale sparse frames)."""
    try:
        target = _remote_target(settings.keyframes_dir / video_id)
        subprocess.run(["rclone", "copy", str(staging_dir), target], check=True, capture_output=True,
                       text=True, timeout=1800)
        return True
    except (subprocess.CalledProcessError, ValueError) as exc:
        logger.warning(f"{video_id}: archive failed: {str(getattr(exc, 'stderr', exc))[-160:]}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="re-cut, re-embed and write the repaired index")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--drop-orphans", action="store_true", help="remove index vectors that no keyframe row references")
    ap.add_argument("--archive-keyframes", action="store_true", help="upload re-cut frames to Drive (writes to Drive)")
    ap.add_argument("--verify-sample", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    if args.out.resolve() == INDEX_PATH.resolve():
        logger.error("--out must not be the live index file")
        return 2

    index = faiss.read_index(str(INDEX_PATH))
    in_index = {int(i) for i in faiss.vector_to_array(index.id_map)}
    rows = load_db_rows()
    db_ids = {r.vec_id for r in rows}
    missing = [r for r in rows if r.vec_id not in in_index]
    orphans = sorted(in_index - db_ids)
    by_video: dict[str, list[Row]] = defaultdict(list)
    for r in missing:
        by_video[r.video_id].append(r)

    logger.info(f"index vectors: {len(in_index)} | DB keyframes with vector id: {len(rows)}")
    logger.info(f"missing from index: {len(missing)} keyframes in {len(by_video)} videos | orphan vectors: {len(orphans)}")

    on_drive = drive_norm_names()
    recoverable_videos = [v for v in by_video if norm_path(v).exists() or f"{v}_norm.mp4" in on_drive]
    recoverable = sum(len(by_video[v]) for v in recoverable_videos)
    logger.info(f"recoverable by re-cutting from the normalised video: {recoverable} of {len(missing)} keyframes "
                f"({len(recoverable_videos)} of {len(by_video)} videos have _norm.mp4 locally or on Drive)")

    if not args.execute:
        logger.info("Dry run only. Re-run with --execute to build the repaired index (separate file).")
        return 0
    if not missing and not (args.drop_orphans and orphans):
        logger.info("Nothing to repair.")
        return 0

    _load_model()

    # ---- Gate: the re-cut + embed path must reproduce vectors that are already in the index.
    affected = set(by_video)
    pool: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        if r.vec_id in in_index and r.video_id not in affected:
            pool[r.video_id].append(r)
    cands = [v for v in pool if norm_path(v).exists() or f"{v}_norm.mp4" in on_drive][:4]
    per = max(1, args.verify_sample // max(len(cands), 1))
    sims: list[float] = []
    for v in cands:
        picks = pool[v][:: max(1, len(pool[v]) // per)][:per]
        got = recut_video(v, picks, STAGING / "_gate" / v)
        for r in picks:
            if r.vec_id in got:
                vec = embed_images([got[r.vec_id]])[0]
                sims.append(float(vec @ np.asarray(index.reconstruct(r.vec_id), dtype=np.float32)))
    if not sims:
        logger.error("Could not re-cut any already-indexed frame, so the method cannot be validated. Aborting.")
        return 3
    arr = np.array(sims)
    good = float((arr >= GATE_GOOD_COS).mean())
    logger.info(f"gate: {len(arr)} indexed frames re-cut and re-embedded vs stored vectors: median cosine={np.median(arr):.4f}, "
                f"min={arr.min():.4f}, share >= {GATE_GOOD_COS}: {good:.0%}")
    if np.median(arr) < GATE_MEDIAN_COS or good < GATE_GOOD_FRACTION:
        logger.error(f"Gate failed (need median>={GATE_MEDIAN_COS} and >={GATE_GOOD_FRACTION:.0%} of frames >= {GATE_GOOD_COS}): "
                     "the re-cut frames do not reproduce the stored vectors (model, preprocessing or timestamps "
                     "differ). Nothing written.")
        return 3
    logger.warning("Re-cut vectors are near-copies of the lost originals (typically cosine ~0.99, some fast-motion "
                   "frames lower), not identical. Acceptable for retrieval; report this in any write-up.")

    # ---- Re-cut and embed the missing frames, video by video.
    new_ids: list[int] = []
    new_vecs: list[np.ndarray] = []
    for n, (video, items) in enumerate(by_video.items(), 1):
        out_dir = STAGING / video
        got = recut_video(video, items, out_dir)
        ok = [(r.vec_id, got[r.vec_id]) for r in items if r.vec_id in got]
        for s in range(0, len(ok), args.batch):
            chunk = ok[s:s + args.batch]
            new_vecs.append(embed_images([p for _, p in chunk]))
            new_ids += [i for i, _ in chunk]
        archived = archive_keyframes(video, out_dir) if (args.archive_keyframes and ok) else None
        logger.info(f"[{n}/{len(by_video)}] {video}: re-cut+embedded {len(ok)}/{len(items)}"
                    + ("" if archived is None else f" | archived={archived}"))

    # ---- Build the repaired index and write it to the new file.
    if new_ids:
        index.add_with_ids(np.vstack(new_vecs).astype("float32"), np.array(new_ids, dtype="int64"))
    if args.drop_orphans and orphans:
        index.remove_ids(np.array(orphans, dtype="int64"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out))

    # ---- Verify the written file against the DB.
    check = faiss.read_index(str(args.out))
    got_ids = {int(i) for i in faiss.vector_to_array(check.id_map)}
    still_missing = db_ids - got_ids
    extra = got_ids - db_ids
    logger.success(f"wrote {args.out} | vectors: {check.ntotal}")
    logger.info(f"DB keyframes still missing from repaired index: {len(still_missing)} | orphan vectors left: {len(extra)}")
    logger.info(f"re-cut frames kept in {STAGING}/<video_id>/ (not deleted)")

    print("\nNext steps (one person only):")
    print(f"  1. Backup:   cp {INDEX_PATH} {INDEX_PATH}.bak")
    print(f"  2. Swap in:  mv {args.out} {INDEX_PATH}")
    print("  3. Push:     python -c \"from src.storage.remote import push; from src.indexing.faiss_index import INDEX_PATH; push(INDEX_PATH)\"")
    print("  4. Tell the team, so nobody keeps working from the old Drive index.")
    return 0 if not still_missing else 4


if __name__ == "__main__":
    raise SystemExit(main())
