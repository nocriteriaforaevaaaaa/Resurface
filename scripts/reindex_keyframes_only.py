#!/usr/bin/env python
"""Densify keyframes and backfill missing location metadata across repository videos.

Closes Issue #1:
  1. Backfills missing ``location_text``, ``district``, ``municipality``, and ``province``
     across all indexed repository videos using ``data/candidate_videos_merged.xlsx`` and
     the 77-district Nepal gazetteer on ``video.title``.
  2. Finds all sparse repository videos (where ``n_keyframes <= 3`` or the average keyframe
     interval ``duration / n_keyframes > 8.0s``) and re-extracts dense keyframes using
     ``extract_keyframes(..., ensure_dense_coverage=True)`` without touching existing
     Whisper ``transcripts`` or EasyOCR ``ocr_results`` rows.
  3. Appends the new OpenCLIP keyframe embeddings to ``visual_index.faiss``, updates the
     ``keyframes`` table in PostgreSQL, and syncs the updated FAISS index to Google Drive.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import openpyxl
from loguru import logger
from sqlalchemy import func, select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.db.models import Keyframe, ProcessingStatus, Video
from src.db.session import SessionLocal
from src.features import phash as phash_module
from src.features.openclip_embed import embed_images
from src.indexing.faiss_index import (
    INDEX_PATH,
    add_vectors,
    load_or_create_index,
    next_vector_id,
    save_index,
)
from src.preprocessing.keyframes import extract_keyframes
from src.retrieval.candidate_retrieval import _cached_repository_keyframes
from src.storage.remote import ensure_local, pull, push
from src.verification.claim_extraction import extract_canonical_locations


def backfill_locations(db) -> int:
    """Backfill blank location_text/district columns from candidate_videos_merged.xlsx and title gazetteer."""
    merged_path = settings.data_dir / "candidate_videos_merged.xlsx"
    sheet_loc_by_url: dict[str, str] = {}
    if merged_path.exists():
        wb = openpyxl.load_workbook(merged_path, read_only=True)
        rows = list(wb.active.iter_rows(values_only=True))
        if rows:
            header = rows[0]
            for r in rows[1:]:
                if not r or not r[0]:
                    continue
                rec = dict(zip(header, r))
                url = str(rec.get("video_url") or "").strip()
                loc = str(rec.get("location") or "").strip()
                if url and loc and loc.lower() != "none":
                    sheet_loc_by_url[url] = loc

    videos = db.execute(select(Video)).scalars().all()
    updated = 0
    for v in videos:
        has_loc = bool((v.location_text and v.location_text.strip()) or (v.district and v.district.strip()))
        if has_loc:
            continue

        # 1. Try exact URL match from candidate_videos_merged.xlsx
        sheet_loc = sheet_loc_by_url.get((v.source_url or "").strip())
        if sheet_loc:
            v.location_text = sheet_loc
            canon = extract_canonical_locations(sheet_loc)
            if canon:
                v.district = sorted(canon)[0]
            updated += 1
            continue

        # 2. Extract canonical location from title
        title_locs = extract_canonical_locations(v.title or "")
        if title_locs:
            v.location_text = ", ".join(sorted(title_locs))
            v.district = sorted(title_locs)[0]
            updated += 1
        else:
            v.location_text = "Nationwide"
            updated += 1

    db.commit()
    logger.info(f"Backfilled location metadata on {updated} video(s).")
    return updated


def densify_sparse_videos() -> None:
    db = SessionLocal()
    try:
        backfill_locations(db)

        rows = db.execute(
            select(
                Video.video_id,
                Video.title,
                Video.duration_seconds,
                func.count(Keyframe.keyframe_id).label("n_kfs"),
            )
            .outerjoin(Keyframe, Video.video_id == Keyframe.video_id)
            .where(Video.status == ProcessingStatus.indexed)
            .group_by(Video.video_id)
        ).all()

        sparse_targets = []
        for vid, title, dur, n_kfs in rows:
            dur_f = float(dur or 0.0)
            avg_gap = dur_f / max(n_kfs, 1)
            if (n_kfs <= 3 or avg_gap > 8.0) and dur_f > 8.0:
                sparse_targets.append((vid, title, dur_f, n_kfs))

        logger.info(f"Found {len(sparse_targets)} sparse repository video(s) to densify.")
        if not sparse_targets:
            return

        # Pre-load OpenCLIP model once so we don't pay load time inside the loop
        from src.features.openclip_embed import _load_model
        _load_model()

        pull(INDEX_PATH)
        index = load_or_create_index()
        densified = 0

        for idx, (vid, title, dur_f, old_n_kfs) in enumerate(sparse_targets, start=1):
            vid_str = str(vid)
            norm_path = settings.raw_videos_dir / f"{vid_str}_norm.mp4"
            logger.info(f"[{idx}/{len(sparse_targets)}] Densifying {vid_str} (dur={dur_f:.1f}s, old_kfs={old_n_kfs}): {title[:55]!r}")
            try:
                local_norm = ensure_local(norm_path)
                if not local_norm.exists():
                    logger.warning(f"Skipping {vid_str}: {norm_path} not found locally or on Drive")
                    continue

                kfs = extract_keyframes(vid_str, local_norm, ensure_dense_coverage=True)
                # Cap max keyframes per video at 60 (uniformly subsampled if > 60) so 15-minute
                # documentaries don't take minutes on CPU
                if len(kfs) > 60:
                    step_idx = np.linspace(0, len(kfs) - 1, 60, dtype=int)
                    kfs = [kfs[i] for i in step_idx]
                    for new_i, kf in enumerate(kfs):
                        kf.frame_index = new_i

                if len(kfs) <= old_n_kfs:
                    logger.info(f"  {vid_str} yielded {len(kfs)} keyframes (unchanged); cleaning up local copy.")
                    local_norm.unlink(missing_ok=True)
                    shutil.rmtree(settings.keyframes_dir / vid_str, ignore_errors=True)
                    continue

                embeddings = embed_images([kf.frame_path for kf in kfs])
                s = SessionLocal()
                try:
                    db_max = s.scalar(select(func.max(Keyframe.faiss_vector_id)))
                finally:
                    s.close()
                start_id = next_vector_id(index, db_max_id=db_max)
                ids = np.array([start_id + i for i in range(len(kfs))], dtype="int64")

                # Replace keyframe rows for this video in a clean DB transaction FIRST,
                # then commit vectors to FAISS only after DB succeeds
                s = SessionLocal()
                try:
                    s.query(Keyframe).filter_by(video_id=vid).delete(synchronize_session=False)
                    for kf, vec_id in zip(kfs, ids):
                        s.add(
                            Keyframe(
                                video_id=vid,
                                frame_index=kf.frame_index,
                                timestamp_seconds=kf.timestamp_seconds,
                                scene_index=kf.scene_index,
                                frame_path=str(kf.frame_path),
                                phash=phash_module.compute_phash(kf.frame_path),
                                faiss_vector_id=int(vec_id),
                                embedding_model=f"{settings.open_clip_model_name}/{settings.open_clip_pretrained}",
                            )
                        )
                    s.commit()
                finally:
                    s.close()

                add_vectors(index, ids, embeddings)
                save_index(index)

                densified += 1
                logger.success(f"  Updated {vid_str}: {old_n_kfs} -> {len(kfs)} keyframes (FAISS ntotal={index.ntotal})")

                # Push to Drive every 10 videos and at the end
                if densified % 10 == 0:
                    push(INDEX_PATH)

                # Clean up local temporary media to keep disk free
                local_norm.unlink(missing_ok=True)
                shutil.rmtree(settings.keyframes_dir / vid_str, ignore_errors=True)
            except Exception as exc:
                logger.error(f"  Failed to densify {vid_str}: {exc}")

        if densified > 0:
            save_index(index)
            push(INDEX_PATH)
            _cached_repository_keyframes.cache_clear()
            logger.success(f"Densified {densified}/{len(sparse_targets)} sparse videos and synced FAISS index (ntotal={index.ntotal}).")
    finally:
        db.close()


if __name__ == "__main__":
    densify_sparse_videos()
