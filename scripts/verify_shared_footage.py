#!/usr/bin/env python
"""Find archive videos that share footage, and confirm each pair with SIFT geometry.

1. Every archived keyframe is searched against the copy index (SSCD by default); video pairs
   with >= 3 strong normalised matches become candidates.
2. For each candidate pair the 4 best frame pairs are checked with the same SIFT + RANSAC test
   the query pipeline uses (src/verification/geometric.py). A pair is ``confirmed`` when one
   frame pair passes the strong rule or two pass the normal rule.
3. Pairs whose matched frames are boilerplate-like (low texture, e.g. title cards) are marked.

Output: data/eval/shared_footage_pairs.csv -- the review list for merging duplicate incident
ids and for the footage-lineage list (re-uploads of the same footage count as correct matches).

    python scripts/verify_shared_footage.py --backend sscd
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402,F401  (before faiss on macOS)

from src.config import settings  # noqa: E402
from src.features.copy_descriptor import copy_index_path  # noqa: E402
from src.verification import geometric as geo  # noqa: E402

import faiss  # noqa: E402

faiss.omp_set_num_threads(1)
EVAL = ROOT / "data" / "eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sscd")
    ap.add_argument("--min-score", type=float, default=0.45)
    args = ap.parse_args()

    ix = faiss.read_index(str(copy_index_path(args.backend)))
    ids = faiss.vector_to_array(ix.id_map)
    X = np.vstack([ix.reconstruct(int(i)) for i in ids]).astype(np.float32)
    rows = list(csv.DictReader((EVAL / "keyframe_map.csv").open()))
    meta = {int(r["faiss_vector_id"]): r for r in rows}
    v2u = {r["video_id"]: r["source_url"] for r in rows}
    bp = set(json.loads((settings.faiss_index_dir / "boilerplate_ids.json").read_text())["vector_ids"])
    inc, lab, ch = {}, {}, {}
    for r in csv.DictReader((ROOT / "data" / "incident_groups_draft.csv").open()):
        inc[r["video_url"]] = r["incident_id"]
        lab[r["incident_id"]] = r["incident_label"]
        ch[r["video_url"]] = r["channel_name"]

    S, I = ix.search(X, 30)
    bg = S[:, 15:30].mean(1)
    pairs: dict[tuple, list] = defaultdict(list)  # (a,b) -> [(score, vec_a, vec_b)]
    for qi, q in enumerate(ids):
        q = int(q)
        if q in bp:
            continue
        a = meta[q]["video_id"]
        best: dict[str, tuple] = {}
        for s, j in zip(S[qi], I[qi]):
            j = int(j)
            if j < 0 or j in bp or meta[j]["video_id"] == a:
                continue
            b = meta[j]["video_id"]
            sc = float(s - bg[qi])
            if sc > best.get(b, (-1,))[0]:
                best[b] = (sc, q, j)
        for b, (sc, q_, j) in best.items():
            key = tuple(sorted((a, b)))
            pairs[key].append((sc, q_, j) if a == key[0] else (sc, j, q_))

    cands = []
    for key, lst in pairs.items():
        lst.sort(reverse=True)
        if len(lst) >= 3 and np.mean([x[0] for x in lst[:3]]) > args.min_score:
            cands.append((key, lst))
    print(f"{len(cands)} candidate pairs; SIFT-checking...", flush=True)

    def img(vec_id):
        r = meta[vec_id]
        return cv2.imread(str(settings.keyframes_dir / r["video_id"] / Path(r["frame_path"]).name))

    out = []
    for n, ((a, b), lst) in enumerate(cands, 1):
        strong = passed = best_inl = 0
        textures = []
        for sc, va, vb in lst[:4]:
            ia, ib = img(va), img(vb)
            if ia is None or ib is None:
                continue
            textures.append(float(cv2.cvtColor(ia, cv2.COLOR_BGR2GRAY).std()))
            inl, ratio, _mir, _s = geo.compare_frames(ia, ib)
            best_inl = max(best_inl, inl)
            strong += inl >= geo.STRONG_SINGLE_INLIERS and ratio >= geo.STRONG_SINGLE_RATIO
            passed += inl >= geo.MIN_INLIERS and ratio >= geo.MIN_INLIER_RATIO
        confirmed = strong >= 1 or passed >= 2
        title_card = bool(textures) and np.median(textures) < 30 and len(lst) <= 4
        ia_, ib_ = inc.get(v2u[a]), inc.get(v2u[b])
        verdict = ("title_card?" if title_card else "") or ("confirmed" if confirmed else "unconfirmed")
        out.append({
            "verdict": verdict, "sift_best_inliers": best_inl, "sift_pairs_passed": passed,
            "copy_score": round(float(np.mean([x[0] for x in lst[:3]])), 3), "n_matching_frames": len(lst),
            "same_incident_id": ia_ == ib_, "incident_a": ia_, "incident_b": ib_,
            "label_a": lab.get(ia_, ""), "label_b": lab.get(ib_, ""),
            "channel_a": ch.get(v2u[a], ""), "channel_b": ch.get(v2u[b], ""),
            "video_a": a, "video_b": b, "url_a": v2u[a], "url_b": v2u[b],
            "example_ts_a": meta[lst[0][1]]["timestamp_seconds"], "example_ts_b": meta[lst[0][2]]["timestamp_seconds"],
            "team_decision": "",  # merge_incident | reused_footage | title_card | not_same
        })
        if n % 10 == 0:
            print(f"  {n}/{len(cands)}", flush=True)
    out.sort(key=lambda r: (r["same_incident_id"], r["verdict"] != "confirmed", -r["copy_score"]))
    dst = EVAL / "shared_footage_pairs.csv"
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(Counter((r["same_incident_id"], r["verdict"]) for r in out))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
