"""Export source/date inventory from the existing DB via a read-only transaction."""

import csv
from pathlib import Path
from sqlalchemy import text
from src.db.session import engine

SQL = """
select video_id, source_url, publication_ts, event_category, location_text, district, province,
       municipality, status, is_verified_subset, title, checksum_sha256
from videos where event_category in ('flood','landslide','earthquake','fire','severe_weather')
order by video_id
"""
if __name__ == "__main__":
    out = Path("data/benchmark_private/reference_archive.csv")
    out.parent.mkdir(exist_ok=True)
    with engine.connect() as conn, out.with_suffix(".tmp").open("w", newline="") as f:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        records = conn.execute(text(SQL))
        w = csv.writer(f)
        w.writerow(records.keys())
        count = 0
        for row in records:
            w.writerow(row)
            count += 1
    out.with_suffix(".tmp").replace(out)
    print(count, "disaster reference records")
