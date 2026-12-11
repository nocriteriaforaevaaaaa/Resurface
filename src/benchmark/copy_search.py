"""Research-only copy descriptors for ranking candidate sources. Similarity is not a verdict."""

import os
import tempfile

import numpy as np

from src.benchmark.catalog import PRIVATE
from src.config import settings

CACHE = PRIVATE / "features" / "sscd-gray6-v1"


def vectors(frames, key=None):
    target = CACHE / (key + ".npy") if key else None
    if target and target.exists():
        return np.load(target, allow_pickle=False)
    from src.features.copy_descriptor import embed

    if not (settings.data_dir / "models/sscd_disc_mixup.torchscript.pt").is_file():
        raise FileNotFoundError(
            "Install the licensed research SSCD weights to use copy ranking"
        )
    values = embed(list(frames[::2]), backend="sscd", batch_size=4)
    if target:
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            np.save(out, values)
        os.replace(out.name, target)
    return values


def suggestions(query, key, gallery):
    if not gallery or not all(
        (CACHE / (r["sha256"] + ".npy")).is_file() for r, _ in gallery
    ):
        return []
    if not (settings.data_dir / "models/sscd_disc_mixup.torchscript.pt").is_file():
        return []
    q = vectors(query.frames, key)
    scores = []
    for ref, feat in gallery:
        if key and key == ref["sha256"]:
            continue
        scores.append(
            (
                float((q @ vectors(feat.frames, ref["sha256"]).T).max(axis=1).mean()),
                ref["source_url"],
            )
        )
    return [url for _, url in sorted(scores, reverse=True)[:3]]
