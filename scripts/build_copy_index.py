#!/usr/bin/env python
"""Build the copy-detection FAISS index for every archived keyframe (roadmap step 1).

Writes ``data/faiss_index/copy_index_<backend>.faiss`` -- a separate file next to the CLIP
``visual_index.faiss`` (which is not touched). Vector ids are the same ``faiss_vector_id``
values, so a hit maps back to (video, timestamp) exactly like the CLIP index.

Keyframe images come from ``data/keyframes/<video_id>/`` (pull them first with
``rclone copy gdrive:EvidenceProject/keyframes data/keyframes``). Frames missing there are cut
from the stored normalised video at the recorded timestamp.

    python scripts/export_keyframe_map.py
    python scripts/build_copy_index.py --backend dinov2_b
    python scripts/build_copy_index.py --backend sscd      # research comparator
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import settings  # noqa: E402
from src.features.copy_descriptor import BACKENDS, copy_index_path, embed  # noqa: E402  (torch before faiss)

import faiss  # noqa: E402

faiss.omp_set_num_threads(1)

MAP = settings.data_dir / "eval" / "keyframe_map.csv"


def local_frame(row: dict) -> Path:
    return settings.keyframes_dir / row["video_id"] / Path(row["frame_path"]).name


def frames_from_video(video_id: str, timestamps: list[float]) -> list[Image.Image | None]:
    from src.storage.remote import ensure_local

    out: list[Image.Image | None] = [None] * len(timestamps)
    try:
        path = ensure_local(settings.raw_videos_dir / f"{video_id}_norm.mp4")
    except Exception as exc:
        print(f"  cannot fetch video {video_id}: {str(exc)[:80]}")
        return out
    cap = cv2.VideoCapture(str(path))
    for i, ts in enumerate(timestamps):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, fr = cap.read()
        if ok:
            out[i] = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=settings.copy_descriptor, choices=sorted(BACKENDS))
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    info = BACKENDS[args.backend]
    if not info.deployable:
        print(f"NOTE: {args.backend} weights are {info.licence}; use for research comparison only.")

    rows = [r for r in csv.DictReader(MAP.open()) if r["faiss_vector_id"]]
    have = [r for r in rows if local_frame(r).exists()]
    missing = [r for r in rows if not local_frame(r).exists()]
    print(f"{len(rows)} keyframes: {len(have)} on disk, {len(missing)} to cut from videos")

    ids: list[int] = []
    feats: list[np.ndarray] = []
    t0 = time.time()
    for i in range(0, len(have), 512):
        chunk = have[i : i + 512]
        feats.append(embed([local_frame(r) for r in chunk], args.backend, args.batch))
        ids += [int(r["faiss_vector_id"]) for r in chunk]
        done = i + len(chunk)
        rate = done / (time.time() - t0)
        print(f"  {done}/{len(have)}  {rate:.1f} img/s  eta {(len(have) - done) / rate / 60:.1f} min", flush=True)

    by_video: dict[str, list[dict]] = defaultdict(list)
    for r in missing:
        by_video[r["video_id"]].append(r)
    unresolved = 0
    for vid, rs in by_video.items():
        imgs = frames_from_video(vid, [float(r["timestamp_seconds"]) for r in rs])
        ok = [(r, im) for r, im in zip(rs, imgs) if im is not None]
        unresolved += len(rs) - len(ok)
        if ok:
            feats.append(embed([im for _, im in ok], args.backend, args.batch))
            ids += [int(r["faiss_vector_id"]) for r, _ in ok]
        print(f"  cut {len(ok)}/{len(rs)} frames from {vid}", flush=True)

    X = np.concatenate(feats).astype(np.float32)
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(X.shape[1]))
    index.add_with_ids(X, np.asarray(ids, dtype=np.int64))
    out = copy_index_path(args.backend)
    out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out))
    print(f"wrote {index.ntotal} vectors (dim {X.shape[1]}) -> {out}; unresolved {unresolved}; "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
