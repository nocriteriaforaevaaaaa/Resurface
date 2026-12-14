"""Inventory which archive assets can actually prove an event or date.

Stages (counts are distinct assets/videos at each stage):
  1. database videos
  2. assets mapped to the served copy index (usable vectors after
     boilerplate filtering, intersected from the keyframe map)
  3. accessible local proof media the geometric verifier checks
  4. proof media with a documented place + non-ingestion date

Run: .venv/bin/python scripts/audit_reference_proof.py
File presence is measured on this installation only; it says nothing about
remote-storage availability or decodability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    from src.benchmark.repository import proof_coverage
    from src.db.session import SessionLocal

    with SessionLocal() as db:
        from src.db.models import Video

        db_total = db.query(Video).count()
        coverage = proof_coverage(db)

    indexed = {"usable_index_vectors": None, "distinct_indexed_videos": None}
    try:
        from src.features.copy_descriptor import copy_index_path
        from src.retrieval.candidate_retrieval import _cached_repository_keyframes

        by_vec, _ = _cached_repository_keyframes()
        index_path = copy_index_path()
        indexed = {
            "index_file": index_path.name,
            "index_present": index_path.is_file(),
            "usable_index_vectors": len(by_vec),
            "distinct_indexed_videos": len({vid for vid, _ts in by_vec.values()}),
        }
    except Exception as exc:  # noqa: BLE001 - audit must report, not crash
        indexed["error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps({"database_videos": db_total, **coverage, **indexed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
