"""Blind expanded-archive retrieval. Gold links are joined only after ranking."""

import csv
import json
import statistics
import time
from contextlib import closing
from pathlib import Path
from src.benchmark.catalog import connect
from src.benchmark.matching import features, rank, active_references

OUT = Path("research/experiments")


def main():
    with closing(connect()) as db:
        active = active_references(db)
        index = [(r, features(r["local_path"], r["sha256"])) for r in active]
        rows = db.execute("""SELECT c.sample_id,c.family_id,c.split,a.local_path,a.sha256,e.reference_id
               FROM claims c JOIN posts p ON p.id=c.post_id JOIN assets a ON p.asset_id=a.id
               JOIN evidence e ON c.sample_id=e.sample_id WHERE c.pool='A' AND a.local_path IS NOT NULL
               ORDER BY c.sample_id""").fetchall()
    ids = {r["id"] for r in active}
    outputs = []
    for row in rows:
        start = time.monotonic()
        query = features(row["local_path"], row["sha256"])
        ranked = rank(query, index)
        gold = row["reference_id"]
        position = next(
            (i for i, v in enumerate(ranked, 1) if v["reference_id"] == gold), None
        )
        by_hash = sorted(ranked, key=lambda r: r["phash_distance"])
        top = ranked[0] if ranked else {}
        outputs.append(
            dict(
                sample_id=row["sample_id"],
                family=row["family_id"],
                split=row["split"],
                indexed_references=len(ids),
                gold_in_index=gold in ids,
                rank=position,
                phash_rank=next(
                    (i for i, v in enumerate(by_hash, 1) if v["reference_id"] == gold),
                    None,
                ),
                accepted=top.get("verified", False),
                top_reference=top.get("url"),
                query_span=top.get("query_span"),
                reference_span=top.get("reference_span"),
                seconds=round(time.monotonic() - start, 3),
            )
        )
    with (OUT / "retrieval_results.csv").open("w", newline="") as f:
        if outputs:
            w = csv.DictWriter(f, fieldnames=outputs[0])
            w.writeheader()
            w.writerows(outputs)
    closed = [r for r in outputs if r["gold_in_index"]]
    summary = {
        "archive": "expanded retrospective",
        "references": len(ids),
        "queries": len(outputs),
        "closed_queries": len(closed),
        "distinct_closed_families": len({r["family"] for r in closed}),
        "metrics": {},
    }
    if closed:
        for name, col in [("sift", "rank"), ("phash", "phash_rank")]:
            ranks = [r[col] for r in closed]
            mrr = statistics.mean(1 / i for i in ranks)
            summary["metrics"][name] = {
                **{
                    f"recall@{k}": sum(i <= k for i in ranks) / len(ranks)
                    for k in (1, 5, 10)
                },
                "mrr": mrr,
                "map_one_labeled_reference": mrr,
            }
    (OUT / "retrieval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
