#!/usr/bin/env python
"""Calibrate settings.copy_identity_threshold on the frozen DEV split (roadmap step 0 discipline).

Uses the per-clip scores cached by scripts/bench_copy_descriptors.py (no re-embedding). The
threshold is the smallest value above every DEV impostor score (best archived video from an
incident not present in the clip) and every DEV negative clip, plus a small margin. Test-split
clips are never used to choose it; their catch rate at that threshold is printed for reference.

    python scripts/calibrate_copy_threshold.py --backend sscd
    python scripts/calibrate_copy_threshold.py --backend dinov2_b --bench-dir reports/copy_bench_regions
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import bench_copy_descriptors as bench  # noqa: E402
from bench_copy_descriptors import EVAL, load_archive  # noqa: E402

MARGIN = 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sscd")
    ap.add_argument("--bench-dir", default=str(ROOT / "reports" / "copy_bench"))
    ap.add_argument("--scoring", default="top3", choices=["top3", "tn"])
    args = ap.parse_args()
    bench.SCORING = args.scoring
    cache = pickle.loads((Path(args.bench_dir) / f"cache_{args.backend}.pkl").read_bytes())
    _rows, _v2v, _bp, incident, lineage = load_archive()

    pos = {"dev": [], "test": []}
    imp = {"dev": [], "test": []}
    neg = {"dev": [], "test": []}
    for r in csv.DictReader((EVAL / "frozen_v1" / "manifest.csv").open()):
        key = f"frozen_v1/{r['video_path']}" if r["expected_video_id"] else r["video_path"].replace("../", "")
        if key not in cache:
            continue
        vs = bench.clip_video_scores(cache, key, 1)  # normalised scores
        split = r["split"]
        if not r["expected_video_id"]:
            neg[split].append(max(vs.values()) if vs else -1.0)
            continue
        present = {v for v in (r["expected_video_id"], r.get("other_video_id", "")) if v}
        ok = present | {r["also_correct_video_id"]} - {""}
        excl = ok | {o for v in present for o in lineage.get(v, set())}
        incs = {incident.get(v) for v in present} - {None}
        imp[split].append(max([s for v, s in vs.items() if v not in excl and incident.get(v) not in incs], default=-1.0))
        pos[split].append(max(vs.get(v, -1.0) for v in ok))

    thr = max(imp["dev"] + neg["dev"]) + MARGIN
    print(f"{args.backend}: dev impostors max {max(imp['dev']):.3f}, dev negatives max {max(neg['dev']):.3f}")
    print(f"  -> copy_identity_threshold = {thr:.3f}")
    for split in ("dev", "test"):
        p = np.asarray(pos[split])
        fa = sum(s >= thr for s in imp[split] + neg[split])
        print(f"  {split}: caught {np.mean(p >= thr):.3f} of {len(p)} reposts; "
              f"{fa}/{len(imp[split]) + len(neg[split])} impostor/negative scores at or above threshold")


if __name__ == "__main__":
    main()
