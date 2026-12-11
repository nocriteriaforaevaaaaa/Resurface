"""Register an authorized local social recording and its provenance, without publishing it."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from src.benchmark.catalog import DATABASE, PRIVATE, build, connect, identifier, probe
from src.ingestion.social import identify


def ingest(manifest, video):
    doc = json.loads(manifest.read_text())
    platform, url = identify(doc["original_post_url"])
    if doc["platform"] != platform or doc["research_use_permission"] not in {
        "creator_authorized",
        "institutionally_authorized",
        "licensed",
    }:
        raise ValueError(
            "Record the actual platform and documented research-use permission"
        )
    if not all(
        doc.get(k)
        for k in ("permission_record", "capture_method", "capture_date", "caption")
    ):
        raise ValueError(
            "Supply permission evidence, method, capture date and observed caption"
        )
    when = datetime.fromisoformat(doc["capture_date"])
    if when.tzinfo is None:
        raise ValueError("Capture date needs a timezone")
    post_date = doc.get("original_post_datetime")
    if post_date:
        datetime.fromisoformat(post_date)
        if not doc.get("timestamp_source"):
            raise ValueError("Provide a source for the original post time")
    for k in ("fact_check_url", "reference_url"):
        if doc.get(k) and urlsplit(doc[k]).scheme != "https":
            raise ValueError("Evidence must be an HTTPS URL")
    if not video.is_file() or video.stat().st_size > 100 * 1024**2:
        raise ValueError("Missing file or exceeds 100 MiB")
    if not DATABASE.is_file():
        build()
    folder = PRIVATE / "manual"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as td:
        copy = Path(td) / "recording.mp4"
        shutil.copyfile(video, copy)
        duration, w, h, codec = probe(copy)
        if duration > 3600 or w * h > 16_000_000:
            raise ValueError("Media exceeds processing limits")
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
                str(copy),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )
        with copy.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        target = folder / (digest + ".mp4")
        key = identifier(url)
        with closing(connect()) as db, db:
            old = db.execute("SELECT sha256 FROM assets WHERE id=?", (key,)).fetchone()
            if old and old[0] and old[0] != digest:
                raise ValueError(
                    "An existing capture differs; retain it and review the new recording separately"
                )
            os.replace(copy, target)
            db.execute(
                """INSERT INTO assets(id,source_url,media_status) VALUES(?,?,'playable')
                       ON CONFLICT(id) DO NOTHING""",
                (key, url),
            )
            db.execute(
                """UPDATE assets SET local_path=?,sha256=?,width=?,height=?,codec=?,duration_seconds=?,file_bytes=?,
                       capture_method=?,captured_at=?,research_permission=?,media_status='playable' WHERE id=?""",
                (
                    str(target.resolve()),
                    digest,
                    w,
                    h,
                    codec,
                    duration,
                    target.stat().st_size,
                    doc["capture_method"],
                    when.isoformat(),
                    doc["research_use_permission"],
                    key,
                ),
            )
            db.execute(
                """INSERT INTO posts(id,canonical_url,original_url,platform,asset_id) VALUES(?,?,?,?,?)
                          ON CONFLICT(id) DO NOTHING""",
                (key, url, doc["original_post_url"], platform, key),
            )
            db.execute(
                """UPDATE posts SET original_post_date=COALESCE(original_post_date,?),timestamp_source=COALESCE(timestamp_source,?),
                          caption=?,metadata_json=? WHERE id=?""",
                (
                    post_date,
                    doc.get("timestamp_source"),
                    doc["caption"],
                    json.dumps(doc, ensure_ascii=False),
                    key,
                ),
            )
    return key


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("recording", type=Path)
    a = p.parse_args()
    print(ingest(a.manifest, a.recording))
