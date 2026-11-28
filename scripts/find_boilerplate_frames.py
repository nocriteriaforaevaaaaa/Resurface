#!/usr/bin/env python
"""Find repository keyframes that are graphic cards (outlet logos, end cards, title cards) rather than
scene footage, and write data/faiss_index/boilerplate_ids.json for src/retrieval/boilerplate.py.

Uses only the stored OpenCLIP vectors (no video files needed): a frame's "graphic score" is
100 * (best match to graphic-card text prompts - best match to scene-footage text prompts).

Rule (chosen on this repository, see the PR notes): graphic score >= 8, OR graphic score >= 3 and the
frame sits in the first 5% / last 7% of its video, where title and end cards live.

    python scripts/find_boilerplate_frames.py            # report only
    python scripts/find_boilerplate_frames.py --write [--push]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# torch (via OpenCLIP) must be imported before faiss on macOS (reverse order segfaults).
from src.features.openclip_embed import _load_model  # noqa: E402  isort:skip

import faiss
import numpy as np
import open_clip
import torch
from loguru import logger
from sqlalchemy import select

from src.config import settings
from src.db.models import Keyframe, Video
from src.db.session import SessionLocal
from src.indexing.faiss_index import INDEX_PATH
from src.retrieval.boilerplate import BOILERPLATE_PATH

GRAPHIC = ["a news channel logo on a plain background", "a title card with text and a logo",
           "an end screen with a subscribe button and logo", "a graphic with text overlay on a solid background",
           "a lower-third news banner graphic"]
SCENE = ["a photo of a flood", "a photo of a landslide", "a photo of a fire", "a photo of damaged buildings",
         "a video frame of people and a street", "a news anchor in a studio"]
HARD_T, SOFT_T, START_FRAC, END_FRAC = 8.0, 3.0, 0.05, 0.93


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--push", action="store_true", help="also upload the list to Drive")
    args = ap.parse_args()

    with SessionLocal() as db:
        rows = db.execute(select(Keyframe.faiss_vector_id, Keyframe.timestamp_seconds, Video.duration_seconds)
                          .join(Video, Video.video_id == Keyframe.video_id)
                          .where(Keyframe.faiss_vector_id.is_not(None))).all()
    index = faiss.read_index(str(INDEX_PATH))
    have = {int(i) for i in faiss.vector_to_array(index.id_map)}
    rows = [r for r in rows if int(r[0]) in have]
    ids = np.array([int(r[0]) for r in rows])
    V = np.vstack([index.reconstruct(int(i)) for i in ids]).astype("float32")
    rel = np.array([float(r[1]) / max(float(r[2] or 0), 1.0) for r in rows])

    model, _, dev = _load_model()
    tok = open_clip.get_tokenizer(settings.open_clip_model_name)

    def enc(texts):
        with torch.no_grad():
            t = model.encode_text(tok(texts).to(dev))
            return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()

    score = 100 * ((V @ enc(GRAPHIC).T).max(1) - (V @ enc(SCENE).T).max(1))
    flag = (score >= HARD_T) | ((score >= SOFT_T) & ((rel < START_FRAC) | (rel > END_FRAC)))
    logger.info(f"{len(ids)} frames scored; boilerplate: {int(flag.sum())} ({flag.mean():.1%})")

    if args.write:
        BOILERPLATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BOILERPLATE_PATH.write_text(json.dumps({
            "rule": {"hard": HARD_T, "soft": SOFT_T, "start_frac": START_FRAC, "end_frac": END_FRAC},
            "index_ntotal": int(index.ntotal), "vector_ids": sorted(int(i) for i in ids[flag])}))
        logger.success(f"wrote {BOILERPLATE_PATH}")
        if args.push:
            from src.storage.remote import push
            logger.info(f"pushed -> {push(BOILERPLATE_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
