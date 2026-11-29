#!/usr/bin/env python
"""Build the audio fingerprint index for the archive (roadmap step 6).

For each archived video: use data/audio/<video_id>.wav, else fetch it from Drive, else decode
the audio of the stored normalised video. Downloaded files are deleted after fingerprinting.
Writes data/faiss_index/audio_index.npz (+ a coverage line: some archive videos have no audio).

    python scripts/build_audio_index.py --workers 4
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.features.audio_fingerprint import AudioIndex, fingerprint, load_audio  # noqa: E402
from src.storage.remote import _remote_target  # noqa: E402

OUT = settings.faiss_index_dir / "audio_index.npz"


def _fetch(local: Path) -> bool:
    r = subprocess.run(["rclone", "copyto", _remote_target(local), str(local)], capture_output=True, text=True)
    return r.returncode == 0 and local.exists() and local.stat().st_size > 0


def process(video_id: str):
    wav = settings.audio_dir / f"{video_id}.wav"
    vid = settings.raw_videos_dir / f"{video_id}_norm.mp4"
    cleanup = []
    src = None
    if wav.exists():
        src = wav
    elif _fetch(wav):
        src, cleanup = wav, [wav]
    elif vid.exists():
        src = vid
    elif _fetch(vid):
        src, cleanup = vid, [vid]
    if src is None:
        return video_id, None, None, "no audio source"
    try:
        y = load_audio(src)
        if len(y) == 0:
            return video_id, None, None, "no audio stream"
        h, t = fingerprint(y)
        return video_id, h, t, f"{len(y) / 8000:.0f}s, {len(h)} hashes"
    finally:
        for p in cleanup:
            p.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ids = sorted({r["video_id"] for r in csv.DictReader((ROOT / "data/eval/keyframe_map.csv").open())})
    t0 = time.time()
    items, missing = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for k, (vid, h, t, note) in enumerate(ex.map(process, ids), 1):
            if h is None or len(h) == 0:
                missing.append(vid)
            else:
                items.append((vid, h, t))
            print(f"[{k}/{len(ids)}] {vid}: {note}", flush=True)
    idx = AudioIndex.build(items)
    idx.save(OUT)
    print(f"wrote {OUT}: {len(items)} videos, {len(idx.hashes)} hashes; "
          f"{len(missing)} without audio; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
