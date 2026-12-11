"""Validate grouped splits and export only factual identifiers, author paraphrases and provenance."""

import csv
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

from src.benchmark.catalog import PRIVATE, RELEASE, canonical, connect, read_csv

OUT = RELEASE / "v1"
VIEWS = {
    "posts": "SELECT id AS post_id,platform,canonical_url,archived_url,original_post_date,timestamp_source FROM posts WHERE id IN (SELECT post_id FROM claims) ORDER BY id",
    "samples": """SELECT c.sample_id,c.post_id,c.normalized_claim,c.claimed_location,c.claimed_event,c.family_id,c.split,c.pool,c.schema_version,c.is_synthetic,
                   a.verdict,a.subtypes,a.origin,a.adjudication_status FROM claims c JOIN annotations a ON a.sample_id=c.sample_id AND a.origin='published_fact_check' ORDER BY c.sample_id""",
    "events": "SELECT id,disaster_type,place,start_date,end_date,country,verification_url FROM events ORDER BY id",
    "evidence": "SELECT sample_id,investigation,reference_id,relation FROM evidence ORDER BY sample_id",
    "references": """SELECT r.id,a.source_url,r.event_id,r.location,r.publication_date,r.provenance_url,r.source_dataset FROM reference_assets r JOIN assets a ON a.id=r.id ORDER BY r.id""",
    "splits": "SELECT sample_id,family_id,claimed_event,split FROM claims ORDER BY sample_id",
    "investigations": "SELECT url,publisher,publication_date FROM investigations ORDER BY url",
}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Unexpected empty export {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def validate(db):
    if db.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("Dangling relationship")
    crossed = db.execute("""WITH memberships AS (
              SELECT claimed_event AS grp,split FROM claims UNION ALL SELECT family_id,split FROM claims
              UNION ALL SELECT f.event_id,c.split FROM claims c JOIN footage_events f ON f.family_id=c.family_id)
              SELECT grp FROM memberships GROUP BY grp HAVING COUNT(DISTINCT split)>1""").fetchone()
    if crossed:
        raise ValueError("Linked footage and events cross partitions")
    for column in ("family_id", "claimed_event", "post_id"):
        if db.execute(
            f"SELECT 1 FROM claims GROUP BY {column} HAVING COUNT(DISTINCT split)>1"
        ).fetchone():
            raise ValueError("Query leakage through " + column)
    if db.execute("""SELECT 1 FROM claims c JOIN posts p ON p.id=c.post_id JOIN assets a ON a.id=p.asset_id
                   WHERE a.sha256 IS NOT NULL GROUP BY a.sha256 HAVING COUNT(DISTINCT c.split)>1""").fetchone():
        raise ValueError("Identical footage across splits")
    for r in db.execute(
        "SELECT local_path,media_status FROM assets WHERE media_status IN ('playable','local_probed','archive_decoded')"
    ):
        if not r[0] or not Path(r[0]).is_file():
            raise ValueError("A locally counted asset is missing")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with closing(connect()) as db:
        validate(db)
        private_pairs = [
            dict(r)
            for r in db.execute("""SELECT c.sample_id,c.pool,c.split,c.normalized_claim AS claim,
                       p.platform,p.canonical_url AS query_url,a.local_path AS query_file,
                       ref.source_url AS reference_url,ref.local_path AS reference_file,e.investigation AS evidence_url
                       FROM claims c JOIN posts p ON p.id=c.post_id JOIN assets a ON a.id=p.asset_id
                       JOIN evidence e ON e.sample_id=c.sample_id LEFT JOIN assets ref ON ref.id=e.reference_id
                       WHERE a.local_path IS NOT NULL ORDER BY c.sample_id""")
        ]
        if private_pairs:
            write_csv(PRIVATE / "usable_claim_media.csv", private_pairs)
        for name, sql in VIEWS.items():
            rows = [dict(r) for r in db.execute(sql)]
            write_csv(OUT / (name + ".csv"), rows)
            (OUT / (name + ".jsonl")).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            )
        candidates = {
            r[0]
            for r in db.execute(
                "SELECT a.source_url FROM reference_assets r JOIN assets a ON r.id=a.id WHERE r.source_dataset='existing_postgres'"
            )
        }
        raw = read_csv(PRIVATE / "reference_archive.csv")
        if raw:
            keep = (
                "source_url",
                "publication_ts",
                "event_category",
                "location_text",
                "status",
                "is_verified_subset",
            )
            write_csv(
                RELEASE / "reference_inventory.csv",
                [
                    {k: r[k] for k in keep}
                    for r in raw
                    if canonical(r["source_url"]) in candidates
                ],
            )
        data = [
            dict(r)
            for r in db.execute("""SELECT c.sample_id,p.platform,c.pool,v.verdict,e.disaster_type,a.media_status,c.split,
                EXISTS(SELECT 1 FROM evidence l JOIN assets rr ON rr.id=l.reference_id WHERE l.sample_id=c.sample_id
                AND rr.media_status='playable' AND rr.id!=a.id AND rr.sha256!=a.sha256) AS paired
                FROM claims c JOIN annotations v ON v.sample_id=c.sample_id AND v.origin='published_fact_check'
                JOIN posts p ON p.id=c.post_id JOIN events e ON e.id=c.claimed_event JOIN assets a ON a.id=p.asset_id""")
        ]
        totals = {
            k: dict(Counter(r[k] for r in data))
            for k in (
                "platform",
                "pool",
                "verdict",
                "disaster_type",
                "media_status",
                "split",
            )
        }
        totals.update(
            claims=len(data),
            documented_pairs_with_distinct_playable_assets=sum(
                r["paired"] and r["media_status"] == "playable" for r in data
            ),
            human_double_reviewed=db.execute(
                "SELECT COUNT(*) FROM (SELECT sample_id FROM human_reviews WHERE round='independent' GROUP BY sample_id HAVING COUNT(DISTINCT reviewer_code)>=2)"
            ).fetchone()[0],
            reference_records=db.execute(
                "SELECT COUNT(*) FROM reference_assets"
            ).fetchone()[0],
            reference_media=dict(
                db.execute(
                    "SELECT a.media_status,count(*) FROM reference_assets r JOIN assets a ON r.id=a.id GROUP BY a.media_status"
                )
            ),
            unique_publisher_recordings=db.execute(
                "SELECT COUNT(DISTINCT sha256) FROM assets WHERE media_status='playable' AND capture_method='publisher screen recording'"
            ).fetchone()[0],
            distinct_posts=db.execute(
                "SELECT COUNT(DISTINCT post_id) FROM claims"
            ).fetchone()[0],
            synthetic_query_rows=0,
        )
        (Path("research/experiments") / "dataset_counts.json").write_text(
            json.dumps(totals, indent=2) + "\n"
        )
        print(json.dumps(totals))


if __name__ == "__main__":
    main()
