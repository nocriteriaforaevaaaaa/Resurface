"""Verify that every local archived video stream decodes to completion and record failures."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from src.benchmark.catalog import PRIVATE, connect, read_csv


def decode(item):
    rec = dict(item)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-threads",
                "2",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,webm",
                "-i",
                rec["local_path"],
                "-map",
                "0:v:0",
                "-enc_time_base:v",
                "1:90000",
                "-f",
                "null",
                "-",
            ],
            check=True,
            capture_output=True,
            timeout=150,
        )
        status = "decoded"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except subprocess.CalledProcessError:
        status = "decode_failed"
    return {"asset_id": rec["id"], "sha256": rec["sha256"], "status": status}


def main():
    out = PRIVATE / "reference_decodes.csv"
    seen = {
        (r["asset_id"], r["sha256"]) for r in read_csv(out) if r["status"] == "decoded"
    }
    with closing(connect()) as db:
        assets = [
            dict(r)
            for r in db.execute("""SELECT a.* FROM assets a JOIN reference_assets r ON r.id=a.id
              WHERE r.source_dataset='existing_postgres' AND a.local_path IS NOT NULL ORDER BY a.id""")
        ]
    with out.open("a", newline="") as f, ThreadPoolExecutor(max_workers=2) as workers:
        w = csv.DictWriter(f, fieldnames=["asset_id", "sha256", "status"])
        if f.tell() == 0:
            w.writeheader()
        for row in workers.map(
            decode, [a for a in assets if (a["id"], a["sha256"]) not in seen]
        ):
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
