#!/usr/bin/env python
"""Benchmark the same-footage keypoint check (roadmap step 4) on the frozen DEV split.

For each dev clip (selected edits) the live copy search proposes frame pairs; the geometric check
is then run against
  * the true source video                      -> should verify
  * the best SAME-incident other video         -> "same place, different camera": must NOT verify
  * the best OTHER-incident video              -> must NOT verify
(videos proven to share footage with the source are excluded from the impostors)

Variants: sift | sift + overlay masks | disk_lightglue + overlay masks.

    python scripts/bench_geometric.py --edits recompress crop_70 text_overlay screen_record pip_studio cartoon
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402,F401

from src.config import settings  # noqa: E402
from src.retrieval import copy_search  # noqa: E402
from src.verification import geometric as geo  # noqa: E402

EVAL = ROOT / "data" / "eval"
VARIANTS = [("sift", False), ("sift", True), ("disk_lightglue", True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edits", nargs="+",
                    default=["recompress", "crop_70", "text_overlay", "screen_record", "pip_studio", "cartoon"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-pairs", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "reports" / "geometric_bench"))
    args = ap.parse_args()
    geo.MAX_PAIRS = args.max_pairs

    import bench_copy_descriptors as bench

    _rows, _v2v, _bp, incident, lineage = bench.load_archive()
    manifest = [r for r in csv.DictReader((EVAL / "frozen_v1" / "manifest.csv").open())
                if r["split"] == args.split and r["edit"] in args.edits]
    print(f"{len(manifest)} {args.split} clips", flush=True)

    results = []
    for k, r in enumerate(manifest, 1):
        frames, times = copy_search.sample_frames(EVAL / "frozen_v1" / r["video_path"])
        ev = copy_search.score_videos(frames, times)
        imgs = [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR) for f in frames]
        truth = r["expected_video_id"]
        ok = {truth} | lineage.get(truth, set()) | ({r["other_video_id"]} if r.get("other_video_id") else set())
        by_score = sorted(ev, key=lambda v: ev[v].score, reverse=True)
        same_inc = next((v for v in by_score if str(v) not in ok and incident.get(str(v)) == r["incident_id"]), None)
        other_inc = next((v for v in by_score if str(v) not in ok and incident.get(str(v)) != r["incident_id"]), None)
        targets = [("truth", next((v for v in ev if str(v) == truth), None)), ("same_incident", same_inc),
                   ("other_incident", other_inc)]
        fetched = []
        for role, vid in targets:
            if vid is None:
                continue
            local = settings.raw_videos_dir / f"{vid}_norm.mp4"
            if not local.exists():
                fetched.append(local)
            for matcher, masks in VARIANTS:
                settings.geometric_matcher, settings.geometric_overlay_masks = matcher, masks
                t0 = time.time()
                res = geo.verify_candidate(imgs, ev[vid].pairs, str(vid), None, query_times=times)
                results.append({"clip": r["video_path"], "edit": r["edit"], "role": role,
                                "variant": f"{matcher}{'+mask' if masks else ''}", "verified": res.verified,
                                "inliers": res.inliers, "pairs_tried": res.pairs_tried, "secs": round(time.time() - t0, 2)})
        for p in fetched:  # keep disk use bounded: drop videos this benchmark downloaded
            if p.exists() and str(p.stem).replace("_norm", "") != truth:
                p.unlink(missing_ok=True)
        print(f"[{k}/{len(manifest)}] {r['video_path']}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    table = defaultdict(list)
    for x in results:
        table[(x["variant"], x["role"], x["edit"])].append(x)
    lines = ["# Geometric verification benchmark (frozen dev split)", "",
             "Verified rate. truth should be high; same_incident / other_incident are impostors (must be 0).", ""]
    variants = [f"{m}{'+mask' if k else ''}" for m, k in VARIANTS]
    for role in ("truth", "same_incident", "other_incident"):
        lines += [f"## {role}", "", "| Edit | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
        for e in args.edits:
            cells = []
            for v in variants:
                xs = table.get((v, role, e), [])
                cells.append(f"{np.mean([x['verified'] for x in xs]):.2f} (n={len(xs)})" if xs else "-")
            lines.append(f"| {e} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Mean seconds per candidate check", ""]
    for v in variants:
        xs = [x["secs"] for x in results if x["variant"] == v]
        lines.append(f"- {v}: {np.mean(xs):.1f} s")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
