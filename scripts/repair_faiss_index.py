#!/usr/bin/env python
"""Reconcile the FAISS index with the `keyframes` table -- SAFELY, into a separate file.

Problem this fixes: keyframe rows in Postgres reference `faiss_vector_id`s that are missing from
visual_index.faiss (e.g. after a dense-keyframe reindex that updated the DB but whose index was never
saved/pushed), and the index may hold orphan vectors that no keyframe row points to.

What it does
  * Reads the DB (read-only) and the local index file.
  * Re-embeds ONLY the missing keyframes with the same call the pipeline uses
    (`embed_images(paths)`, ViT-B-32 laion2b), under the vector ids the DB already has.
  * Writes a NEW index file. It refuses to overwrite the live index, never pulls from or
    pushes to Drive, and never writes to the database.

Safety gate: before adding anything it re-embeds a sample of frames that ARE in the index and
compares them with the stored vectors. If they don't match (different model/preprocessing), it aborts.

Usage
    python scripts/repair_faiss_index.py                   # dry run: counts + what is on Drive
    python scripts/repair_faiss_index.py --execute         # build data/faiss_index/visual_index.repaired.faiss
    python scripts/repair_faiss_index.py --execute --drop-orphans   # also remove vectors with no DB row

After a successful run, ONE person compares the result, swaps it in and pushes it
(see the printed "next steps"). Do not run this while someone else is running
build_repository_index.py or reindex_keyframes_only.py.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
from loguru import logger
from sqlalchemy import select

from src.config import settings
from src.db.models import Keyframe
from src.db.session import SessionLocal
from src.indexing.faiss_index import INDEX_PATH
from src.storage.remote import _remote_target, is_configured

DEFAULT_OUT = INDEX_PATH.with_name("visual_index.repaired.faiss")
MATCH_COS = 0.995   # re-embedded vs stored vector must be at least this similar


def localize(path: str) -> str:
    """DB rows written on another machine hold that machine's absolute path (e.g.
    /home/<user>/.../data/keyframes/<video>/<frame>.jpg). Re-root it under this machine's data dir."""
    marker = "/data/"
    if path.startswith(str(settings.data_dir)) or marker not in path:
        return path
    return str(settings.data_dir / path.rsplit(marker, 1)[1])


def load_db_rows() -> list[tuple[int, str, str]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Keyframe.faiss_vector_id, Keyframe.frame_path, Keyframe.video_id)
            .where(Keyframe.faiss_vector_id.is_not(None))
        ).all()
    return [(int(v), localize(str(p)), str(vid)) for v, p, vid in rows]


def fetch_dir(video_dir: Path) -> bool:
    """Copy one video's keyframe folder from Drive (one rclone call per video, not per frame)."""
    video_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["rclone", "copy", _remote_target(video_dir), str(video_dir)],
                       check=True, capture_output=True, text=True, timeout=1800)
        return True
    except subprocess.CalledProcessError as exc:
        logger.warning(f"rclone failed for {video_dir.name}: {exc.stderr[-160:]}")
        return False


def remote_listing(video_dir: Path) -> set[str]:
    try:
        out = subprocess.run(["rclone", "lsf", _remote_target(video_dir)],
                             check=True, capture_output=True, text=True, timeout=120).stdout
    except subprocess.CalledProcessError:
        return set()
    return {line.strip() for line in out.splitlines() if line.strip()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="re-embed and write the repaired index")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--drop-orphans", action="store_true", help="remove index vectors that no keyframe row references")
    ap.add_argument("--verify-sample", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    if args.out.resolve() == INDEX_PATH.resolve():
        logger.error("--out must not be the live index file")
        return 2

    index = faiss.read_index(str(INDEX_PATH))
    in_index = {int(i) for i in faiss.vector_to_array(index.id_map)}
    rows = load_db_rows()
    db_ids = {v for v, _, _ in rows}
    missing = [r for r in rows if r[0] not in in_index]
    orphans = sorted(in_index - db_ids)
    by_video: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for vid_id, path, video in missing:
        by_video[video].append((vid_id, path))

    logger.info(f"index vectors: {len(in_index)} | DB keyframes with vector id: {len(rows)}")
    logger.info(f"missing from index: {len(missing)} keyframes in {len(by_video)} videos | orphan vectors: {len(orphans)}")

    # Which missing frames can actually be found (locally or on Drive)?
    drive_ok = is_configured()
    found = 0
    for video, items in by_video.items():
        vdir = Path(items[0][1]).parent
        remote = remote_listing(vdir) if drive_ok else set()
        found += sum(1 for _, p in items if Path(p).exists() or Path(p).name in remote)
    logger.info(f"missing keyframes whose image file is available (local or Drive): {found} of {len(missing)}")

    if not args.execute:
        logger.info("Dry run only. Re-run with --execute to build the repaired index (separate file).")
        return 0
    if not missing and not (args.drop_orphans and orphans):
        logger.info("Nothing to repair.")
        return 0
    if found < len(missing):
        logger.warning(f"{len(missing) - found} frame(s) cannot be found; they will stay missing from the repaired index.")

    from src.features.openclip_embed import _load_model, embed_images

    _load_model()
    fetched_dirs: list[Path] = []

    # ---- Safety gate: re-embed frames that are already indexed and compare with stored vectors.
    sample = [r for r in rows if r[0] in in_index and r[2] not in by_video][: args.verify_sample]
    sims = []
    for vid_id, path, video in sample:
        p = Path(path)
        if not p.exists():
            d = p.parent
            if d not in fetched_dirs and fetch_dir(d):
                fetched_dirs.append(d)
        if p.exists():
            vec = embed_images([p])[0]
            stored = np.asarray(index.reconstruct(vid_id), dtype=np.float32)
            sims.append(float(vec @ stored))
        if len(sims) >= args.verify_sample:
            break
    if not sims:
        logger.error("Could not re-embed any already-indexed frame, so the embedding cannot be validated. Aborting.")
        return 3
    logger.info(f"verification: {len(sims)} indexed frames re-embedded, cosine min={min(sims):.4f} mean={np.mean(sims):.4f}")
    if min(sims) < MATCH_COS:
        logger.error(f"Re-embedded vectors differ from the stored ones (min cosine {min(sims):.4f} < {MATCH_COS}). "
                     "Model or preprocessing changed since the index was built. Aborting; nothing written.")
        return 3

    # ---- Re-embed the missing keyframes, video by video.
    new_ids: list[int] = []
    new_vecs: list[np.ndarray] = []
    for n, (video, items) in enumerate(by_video.items(), 1):
        vdir = Path(items[0][1]).parent
        had_local = vdir.exists()
        if not all(Path(p).exists() for _, p in items) and fetch_dir(vdir) and not had_local:
            fetched_dirs.append(vdir)
        ok = [(i, Path(p)) for i, p in items if Path(p).exists()]
        for s in range(0, len(ok), args.batch):
            chunk = ok[s:s + args.batch]
            vecs = embed_images([p for _, p in chunk])
            new_ids += [i for i, _ in chunk]
            new_vecs.append(vecs)
        logger.info(f"[{n}/{len(by_video)}] {video}: embedded {len(ok)}/{len(items)}")

    # ---- Build the repaired index in memory, then write it to the new file.
    if new_ids:
        index.add_with_ids(np.vstack(new_vecs).astype("float32"), np.array(new_ids, dtype="int64"))
    if args.drop_orphans and orphans:
        index.remove_ids(np.array(orphans, dtype="int64"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out))

    # ---- Verify the written file against the DB.
    check = faiss.read_index(str(args.out))
    got = {int(i) for i in faiss.vector_to_array(check.id_map)}
    still_missing = db_ids - got
    extra = got - db_ids
    logger.success(f"wrote {args.out} | vectors: {check.ntotal}")
    logger.info(f"DB keyframes still missing from repaired index: {len(still_missing)} | orphan vectors left: {len(extra)}")

    for d in fetched_dirs:  # keep disk free: only folders this script downloaded
        shutil.rmtree(d, ignore_errors=True)

    print("\nNext steps (one person only):")
    print(f"  1. Compare: python -c \"import faiss;print(faiss.read_index('{args.out}').ntotal)\"")
    print(f"  2. Keep a backup:  cp {INDEX_PATH} {INDEX_PATH}.bak")
    print(f"  3. Swap in:        mv {args.out} {INDEX_PATH}")
    print("  4. Push to Drive:  python -c \"from src.storage.remote import push; from src.indexing.faiss_index import INDEX_PATH; push(INDEX_PATH)\"")
    print("  5. Tell the team to restart so they pull the repaired index.")
    return 0 if not still_missing else 4


if __name__ == "__main__":
    raise SystemExit(main())
