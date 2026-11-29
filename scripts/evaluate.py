#!/usr/bin/env python
"""Evaluate the query pipeline against a labelled test set.

Usage:
    python scripts/evaluate.py data/eval/test_set.csv
    python scripts/evaluate.py data/eval/test_set.csv --out data/eval/results.csv --top-k 5

CSV columns (header required):
    video_path          path to the query video (absolute, or relative to the CSV)
    caption             caption the video is "circulating" with (may be empty)
    expected_label      old_video_reposted_as_recent |
                        recent_or_correctly_contextualised | insufficient_evidence
    expected_video_id   (optional) video_id of the true historical source, for
                        retrieval recall.  Leave blank when no source exists.
    post_timestamp      (optional) ISO date the post claims to be made, default now

Each row is submitted as a new ``query_posts`` row and run through the real
pipeline.  The report separates *why* a query failed, so you know whether to
collect more data or tune scoring:

    retrieval_miss      true source video not in the top-k candidates
                        -> repository/feature problem (more data, better features)
    threshold_too_strict  source retrieved, but score under the match threshold
                        -> tune weights / min_final_score_for_match
    decision_error      source retrieved and accepted, but the label is wrong
                        -> claim extraction / context-conflict logic
    false_match         predicted a match where none should exist
                        -> threshold too loose / visual floor too low
"""
from __future__ import annotations

import argparse
import csv
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.config import settings
from src.db.models import (
    DecisionLabel,
    ProcessingStatus,
    QueryPost,
    RetrievalCandidate,
)
from src.db.session import SessionLocal
from src.indexing.faiss_index import INDEX_PATH
from src.query.pipeline import run_query_pipeline
from src.storage.remote import pull

LABELS = [label.value for label in DecisionLabel]


def _load_rows(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for lineno, row in enumerate(csv.DictReader(f), start=2):
            label = (row.get("expected_label") or "").strip()
            if label not in LABELS:
                raise SystemExit(
                    f"{csv_path}:{lineno}: expected_label {label!r} must be one of {LABELS}"
                )
            video = Path((row.get("video_path") or "").strip())
            if not video.is_absolute():
                video = (csv_path.parent / video).resolve()
            if not video.exists():
                raise SystemExit(f"{csv_path}:{lineno}: video not found: {video}")
            rows.append(
                {
                    "video_path": video,
                    "caption": (row.get("caption") or "").strip(),
                    "expected_label": label,
                    "expected_video_id": (row.get("expected_video_id") or "").strip(),
                    "post_timestamp": (row.get("post_timestamp") or "").strip(),
                }
            )
    if not rows:
        raise SystemExit(f"{csv_path} has no data rows")
    return rows


def _run_one(row: dict, top_k: int) -> dict:
    query_id = uuid.uuid4()
    post_ts = (
        datetime.fromisoformat(row["post_timestamp"]).replace(tzinfo=timezone.utc)
        if row["post_timestamp"]
        else datetime.now(timezone.utc)
    )
    db = SessionLocal()
    try:
        db.add(
            QueryPost(
                query_id=query_id,
                caption_text=row["caption"],
                post_timestamp=post_ts,
                video_file_path=str(row["video_path"]),
                submitted_by="evaluate.py",
                status=ProcessingStatus.pending,
            )
        )
        db.commit()
    finally:
        db.close()

    result = {
        "query_id": str(query_id),
        "video_path": str(row["video_path"]),
        "expected_label": row["expected_label"],
        "expected_video_id": row["expected_video_id"],
        "predicted_label": "failed",
        "confidence": 0.0,
        "matched_video_id": "",
        "expected_rank": "",
        "top_visual": 0.0,
        "top_final": 0.0,
    }
    try:
        report = run_query_pipeline(query_id, pull_index=False)
    except Exception as exc:  # pipeline already logged + marked the row failed
        logger.error(f"{row['video_path'].name}: pipeline failed: {exc}")
        return result

    result["predicted_label"] = report.label.value
    result["confidence"] = round(report.confidence_score, 4)
    result["matched_video_id"] = report.matched_video_id or ""

    db = SessionLocal()
    try:
        cands = (
            db.query(RetrievalCandidate)
            .filter_by(query_id=query_id)
            .order_by(RetrievalCandidate.rank)
            .all()
        )
        if cands:
            result["top_visual"] = round(float(cands[0].visual_score or 0), 4)
            result["top_final"] = round(float(cands[0].final_score or 0), 4)
        if row["expected_video_id"]:
            for cand in cands:
                if str(cand.video_id) == row["expected_video_id"]:
                    result["expected_rank"] = cand.rank
                    break
    finally:
        db.close()
    return result


def _failure_reason(r: dict, top_k: int) -> str | None:
    if r["predicted_label"] == r["expected_label"]:
        if r["expected_video_id"] and r["expected_label"] != "insufficient_evidence":
            if r["matched_video_id"] != r["expected_video_id"]:
                return "wrong_source"  # right label, but matched the wrong video
        return None
    if r["predicted_label"] == "failed":
        return "pipeline_failed"

    expects_match = r["expected_label"] != "insufficient_evidence"
    if not expects_match:
        return "false_match"
    if r["expected_video_id"]:
        rank = r["expected_rank"]
        if rank == "" or int(rank) > top_k:
            return "retrieval_miss"
    if r["predicted_label"] == "insufficient_evidence":
        return "threshold_too_strict"
    return "decision_error"


def _report(results: list[dict], top_k: int) -> None:
    n = len(results)
    correct = sum(r["predicted_label"] == r["expected_label"] for r in results)
    print("\n" + "=" * 64)
    print(f"Decision accuracy: {correct}/{n} = {correct / n:.1%}")

    # Confusion matrix (rows = expected, cols = predicted)
    cols = LABELS + ["failed"]
    matrix: dict[str, Counter] = defaultdict(Counter)
    for r in results:
        matrix[r["expected_label"]][r["predicted_label"]] += 1
    short = {
        "old_video_reposted_as_recent": "old",
        "recent_or_correctly_contextualised": "recent",
        "insufficient_evidence": "insuff",
        "failed": "failed",
    }
    print("\nConfusion matrix (rows = expected, cols = predicted)")
    print(f"{'':>10}" + "".join(f"{short[c]:>9}" for c in cols))
    for exp in LABELS:
        print(f"{short[exp]:>10}" + "".join(f"{matrix[exp][c]:>9}" for c in cols))

    print("\nPer-class recall")
    for exp in LABELS:
        total = sum(matrix[exp].values())
        if total:
            print(f"  {short[exp]:>7}: {matrix[exp][exp]}/{total} = {matrix[exp][exp] / total:.1%}")

    with_source = [r for r in results if r["expected_video_id"]]
    if with_source:
        print(f"\nRetrieval recall (queries with a known source, n={len(with_source)})")
        for k in sorted({1, 3, top_k}):
            hit = sum(
                1 for r in with_source if r["expected_rank"] != "" and int(r["expected_rank"]) <= k
            )
            print(f"  recall@{k}: {hit}/{len(with_source)} = {hit / len(with_source):.1%}")

    reasons = Counter(
        reason for r in results if (reason := _failure_reason(r, top_k)) is not None
    )
    print("\nFailure breakdown")
    if not reasons:
        print("  none")
    for reason, count in reasons.most_common():
        print(f"  {reason:<22} {count}")

    print("\nCurrent settings")
    print(
        f"  min_final_score_for_match={settings.min_final_score_for_match}  "
        f"visual_similarity_floor={settings.visual_similarity_floor}  faiss_top_k={settings.faiss_top_k}"
    )
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="write per-query results CSV here")
    parser.add_argument("--top-k", type=int, default=5, help="k for recall@k / retrieval_miss (default 5)")
    args = parser.parse_args()

    rows = _load_rows(args.test_csv.resolve())
    logger.info(f"Evaluating {len(rows)} queries (each runs the full pipeline)")
    pull(INDEX_PATH, tolerate_failure=True)

    results = []
    out_file = writer = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_file = open(args.out, "w", newline="", encoding="utf-8")
    try:
        for i, row in enumerate(rows, start=1):
            logger.info(f"[{i}/{len(rows)}] {row['video_path'].name}")
            r = _run_one(row, args.top_k)
            r["failure_reason"] = _failure_reason(r, args.top_k) or ""
            results.append(r)
            if out_file is not None:  # written as we go: an interrupted run keeps its finished rows
                if writer is None:
                    writer = csv.DictWriter(out_file, fieldnames=list(r.keys()))
                    writer.writeheader()
                writer.writerow(r)
                out_file.flush()
    finally:
        if out_file is not None:
            out_file.close()

    _report(results, args.top_k)
    if args.out:
        print(f"Per-query results written to {args.out}")


if __name__ == "__main__":
    main()
