"""Run upload detection on temporary URL media without retaining an upload record."""

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from src.db.models import QueryPost, RetrievalCandidate
from src.db.session import engine
from src.query.pipeline import _process_query


def detect(path, caption, post_date, work_dir):
    # The outer transaction owns the temporary rows. Progress commits flush
    # them without committing that transaction or expiring every ranked row.
    with engine.connect() as connection:
        connection.begin()
        with Session(bind=connection, join_transaction_mode="rollback_only", expire_on_commit=False) as db:
            query = QueryPost(query_id=uuid.uuid4(), video_file_path=path, caption_text=caption,
                              post_timestamp=datetime.fromisoformat(post_date) if post_date else None)
            db.add(query)
            db.flush()
            decision = _process_query(query, db, pull_index=False, work_dir=work_dir)
            ranked = db.query(RetrievalCandidate).filter_by(query_id=query.query_id).order_by(
                RetrievalCandidate.rank
            ).limit(3)
            rows = sorted(query.ocr_results, key=lambda row: row.frame_index)
            return {
                "label": decision.label.value,
                "matched_video_id": decision.matched_video_id,
                "timing_points": (decision.timing or {}).get("points", []),
                "candidate_ids": [str(row.video_id) for row in ranked],
                "ocr": " ".join(dict.fromkeys(row.cleaned_text for row in rows if row.cleaned_text)),
                # Shown on the result page: how the detector scored its best candidate.
                "retrieval": decision.retrieval,
                "copy": {k: v for k, v in (decision.copy or {}).items() if k != "matched_points"} or None,
                "geometric": {k: v for k, v in (decision.geometric or {}).items()
                              if k not in {"passed_pairs", "best_pair"}} or None,
                "audio": decision.audio,
                "transcript_similarity": (decision.nlp_evidence or {}).get("transcript_score"),
                "ocr_similarity": (decision.nlp_evidence or {}).get("ocr_score"),
            }


if __name__ == "__main__":
    from src.storage.remote import interactive_reads

    folder = Path(sys.argv[1])
    payload = json.load(sys.stdin)
    with interactive_reads():
        result = detect(**payload, work_dir=folder)
        (folder / "detection.json").write_text(json.dumps(result), encoding="utf-8")
        # The detector has already loaded the copy model and repository keyframe
        # mapping. Keep those in memory for the independently sampled frame check.
        from src.benchmark.verify import _archive_check

        checked = _archive_check(payload["path"], None, result, payload["caption"])
        (folder / "archive.json").write_text(json.dumps(checked), encoding="utf-8")
