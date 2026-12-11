"""Blind verification with original caption or private OCR only, plus separately marked ablations."""

import csv
import json
from datetime import date
from dateutil.relativedelta import relativedelta
from collections import Counter
from contextlib import closing
from pathlib import Path

from src.benchmark.catalog import connect
from src.benchmark.consistency import compare
from src.benchmark.matching import active_references, features, rank

UNKNOWN = "insufficient_evidence"
LABELS = ["supported", "misleading"]
OUT = Path("research/experiments")


def metrics(rows, col):
    matrix = Counter((r["truth"], r[col]) for r in rows)
    counts = Counter(r["truth"] for r in rows)
    decided = [r for r in rows if r[col] != UNKNOWN]
    per = {}
    for label in LABELS:
        tp = matrix[label, label]
        n = sum(n for (true, pred), n in matrix.items() if pred == label)
        recall = tp / counts[label] if counts[label] else None
        precision = tp / n if n else None
        denom = counts[label] + n
        per[label] = dict(
            precision=precision,
            recall=recall,
            f1=2 * tp / denom if denom else None,
            support=counts[label],
        )
    return dict(
        n=len(rows),
        coverage=len(decided) / len(rows) if rows else None,
        selective_error=sum(r["truth"] != r[col] for r in decided) / len(decided)
        if decided
        else None,
        balanced_accuracy=sum(per[l]["recall"] for l in LABELS) / 2
        if all(counts[l] for l in LABELS)
        else None,
        macro_f1=sum(per[l]["f1"] for l in LABELS) / 2
        if all(counts[l] for l in LABELS)
        else None,
        by_class=per,
        confusion={l: {p: matrix[l, p] for p in [*LABELS, UNKNOWN]} for l in LABELS},
    )


def main():
    with closing(connect()) as db:
        refs = active_references(db)
        gallery = [(r, features(r["local_path"], r["sha256"])) for r in refs]
        # Do not select a gold reference, paraphrase, article, verdict or named file as a feature.
        query = db.execute("""SELECT c.sample_id,c.split,p.original_post_date,p.caption,a.local_path,a.sha256,
                  (SELECT value_json FROM machine_features m WHERE m.asset_id=a.id AND m.extractor='EasyOCR' LIMIT 1) AS ocr
                 FROM claims c JOIN posts p ON p.id=c.post_id JOIN assets a ON a.id=p.asset_id ORDER BY c.sample_id""").fetchall()
        outputs = []
        for q in query:
            claim = q["caption"] or (json.loads(q["ocr"]) if q["ocr"] else "")
            row = dict(
                sample=q["sample_id"],
                split=q["split"],
                input_source="caption"
                if q["caption"]
                else "machine_ocr"
                if claim
                else "unavailable",
                media=bool(q["local_path"]),
                timestamp_known=bool(q["original_post_date"]),
                visual_only=UNKNOWN,
                full=UNKNOWN,
                historical_full=UNKNOWN,
                three_year_full=UNKNOWN,
                temporal="unknown",
                geographical="unknown",
                historical_eligible=0,
            )
            if q["local_path"]:
                others = [(r, v) for r, v in gallery if r["sha256"] != q["sha256"]]
                ordered = rank(features(q["local_path"], q["sha256"]), others)
                available = [
                    r
                    for r in ordered
                    if q["original_post_date"]
                    and r["published"]
                    and r["published"][:10] < q["original_post_date"][:10]
                    and r["evidence_available_on"]
                    and r["evidence_available_on"][:10] < q["original_post_date"][:10]
                ]
                row["historical_eligible"] = len(available)
                oldest = (
                    (
                        date.fromisoformat(q["original_post_date"][:10])
                        - relativedelta(years=3)
                    ).isoformat()
                    if q["original_post_date"]
                    else None
                )
                rolling = [
                    r for r in available if oldest and r["published"][:10] >= oldest
                ]
                for col, ranking in [
                    ("full", ordered),
                    ("historical_full", available),
                    ("three_year_full", rolling),
                ]:
                    if not ranking or not ranking[0]["verified"]:
                        continue
                    top = ranking[0]
                    checks = compare(claim, q["original_post_date"], top)
                    if col == "full":
                        row.update(
                            visual_only="misleading",
                            temporal=checks["temporal_consistency"],
                            geographical=checks["geographical_consistency"],
                        )
                    if "contradicted" in (
                        checks["temporal_consistency"],
                        checks["geographical_consistency"],
                    ):
                        row[col] = "misleading"
            outputs.append(row)
        truth = dict(
            db.execute(
                "SELECT sample_id,verdict FROM annotations WHERE origin='published_fact_check'"
            )
        )
    train = Counter(truth[r["sample"]] for r in outputs if r["split"] == "dev")
    for row in outputs:
        row.update(
            truth=truth[row["sample"]],
            dev_majority=train.most_common(1)[0][0],
            text_evidence_only=UNKNOWN,
        )
    with (OUT / "blind_claim_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=outputs[0])
        w.writeheader()
        w.writerows(outputs)
    cohorts = {
        "all": outputs,
        "test": [r for r in outputs if r["split"] == "test"],
        "playable_test": [r for r in outputs if r["split"] == "test" and r["media"]],
    }
    result = {
        split: {
            col: metrics(cohort, col)
            for col in (
                "dev_majority",
                "text_evidence_only",
                "visual_only",
                "full",
                "historical_full",
                "three_year_full",
            )
        }
        for split, cohort in cohorts.items()
    }
    (OUT / "verification_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
