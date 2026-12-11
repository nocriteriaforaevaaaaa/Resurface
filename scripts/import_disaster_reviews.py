"""Import independently completed private reviewer forms; preserve locked decisions."""

import argparse
import csv
import json
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from src.benchmark.catalog import connect, ensure_catalog

FIELDS = (
    "sample_id",
    "reviewer_code",
    "round",
    "claim_span",
    "verdict",
    "subtype",
    "reference_url",
    "evidence_note",
    "query_start",
    "query_end",
    "reference_start",
    "reference_end",
    "created_at",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("form", type=Path)
    args = parser.parse_args()
    ensure_catalog()
    with args.form.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Use the header in annotation_form.csv")
        reviews = list(reader)
    with closing(connect()) as db, db:
        for row in reviews:
            if row["round"] not in {"independent", "adjudication"} or row[
                "verdict"
            ] not in {"supported", "misleading", "insufficient_evidence"}:
                raise ValueError("Invalid review round or verdict")
            if not row["evidence_note"].strip() or not row["reviewer_code"].strip():
                raise ValueError("Missing reviewer or evidence note")
            datetime.fromisoformat(row["created_at"])
            for a, b in [
                ("query_start", "query_end"),
                ("reference_start", "reference_end"),
            ]:
                if row[a] or row[b]:
                    if not 0 <= float(row[a]) <= float(row[b]):
                        raise ValueError("Invalid interval")
            if row["round"] == "adjudication":
                previous = {
                    r[0]
                    for r in db.execute(
                        "SELECT reviewer_code FROM human_reviews WHERE sample_id=? AND round='independent'",
                        (row["sample_id"],),
                    )
                }
                if len(previous) < 2 or row["reviewer_code"] in previous:
                    raise ValueError(
                        "Require two independent reviews and a separate adjudicator"
                    )
            db.execute(
                "INSERT INTO human_reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                tuple(row[k] or None for k in FIELDS),
            )
        # Agreement is specific to a reviewer pair. Mixing reviewer pairs changes the statistic.
        labels = {}
        for sample, code, verdict in db.execute(
            "SELECT sample_id,reviewer_code,verdict FROM human_reviews WHERE round='independent'"
        ):
            labels.setdefault(code, {})[sample] = verdict
        from itertools import combinations

        for a, b in combinations(sorted(labels), 2):
            shared = sorted(labels[a].keys() & labels[b].keys())
            if not shared:
                continue
            left, right = ([labels[k][s] for s in shared] for k in (a, b))
            n = len(shared)
            agreement = sum(x == y for x, y in zip(left, right)) / n
            expected = (
                sum(
                    Counter(left)[k] * Counter(right)[k] for k in set(left) | set(right)
                )
                / n**2
            )
            print(
                json.dumps(
                    dict(
                        reviewers=[a, b],
                        common_samples=n,
                        observed_agreement=agreement,
                        kappa=(agreement - expected) / (1 - expected)
                        if expected < 1
                        else None,
                    )
                )
            )


if __name__ == "__main__":
    main()
