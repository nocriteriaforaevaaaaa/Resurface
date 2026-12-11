"""Portable research catalogue. Raw assets and private metadata stay outside the release."""

import csv
import errno
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from contextlib import closing, contextmanager
from urllib.parse import urlsplit

from src.config import PROJECT_ROOT
from src.ingestion.social import facebook_video_id, identify, resolve_share

RELEASE = PROJECT_ROOT / "research/release"
PRIVATE = PROJECT_ROOT / "data/benchmark_private"
DATABASE = PRIVATE / "benchmark.sqlite3"
PILOT = PROJECT_ROOT / "data/social_repost_pilot"


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def identifier(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def canonical(url):
    try:
        return identify(url)[1]
    except ValueError:
        return url


def locate_post(db, submitted):
    """Keep the original post row when the submitted URL is another spelling of it."""
    def exact(url):
        return db.execute("SELECT 1 FROM assets WHERE source_url=?", (url,)).fetchone()

    if exact(submitted):
        return submitted
    resolved = resolve_share(submitted)
    if exact(resolved):
        return resolved
    number = facebook_video_id(resolved)
    if not number:
        return resolved
    aliases = {r["shared_url"]: facebook_video_id(r["permalink"])
               for r in read_csv(RELEASE / "facebook_permalinks.csv")}
    matches = []
    for (url,) in db.execute("SELECT canonical_url FROM posts WHERE platform='Facebook'"):
        if (aliases.get(url) or facebook_video_id(url)) == number:
            matches.append(url)
    return matches[0] if len(matches) == 1 else resolved


def observed_references(db, url):
    """Return attributed viewing notes only for this post and an existing archive source."""
    number = facebook_video_id(url)
    observations = []
    for row in read_csv(RELEASE / "post_observations.csv"):
        observed_url = row["post_url"]
        if canonical(observed_url) != url and not (number and facebook_video_id(observed_url) == number):
            continue
        ref = db.execute(
            "SELECT r.publication_date FROM assets a JOIN reference_assets r ON r.id=a.id WHERE a.source_url=?",
            (canonical(row["reference_url"]),),
        ).fetchone()
        if ref:
            observations.append({**row, "reference_date": ref["publication_date"]})
    return observations


def groups(rows):
    """Connected components of shared claimed events, source events and footage families."""
    parents = {}

    def root(x):
        while parents.setdefault(x, x) != x:
            x = parents[x]
        return x

    for r in rows:
        a, b = root(r["claimed_event"]), root(r["family"])
        parents[max(a, b)] = min(a, b)
    known_events = {
        r["family_id"]: r["event_id"] for r in read_csv(RELEASE / "footage_events.csv")
    }
    for r in rows:
        alias = known_events.get(r["family"])
        if alias:
            a, b = root(r["family"]), root(alias)
            parents[max(a, b)] = min(a, b)
    fixed = {}
    for assignment in read_csv(RELEASE / "group_assignments.csv"):
        tag = assignment["group_id"]
        if tag not in parents:
            continue
        key = root(tag)
        if fixed.setdefault(key, assignment["split"]) != assignment["split"]:
            raise ValueError(
                "A new linkage bridges frozen splits; adjudicate or release a new partition"
            )
    splits = {}
    for r in rows:
        key = root(r["family"])
        if key not in fixed:
            fixed[key] = "test" if int(identifier(key), 16) % 3 == 0 else "dev"
        splits[r["sample_id"]] = fixed[key]
    return splits


def connect(path=DATABASE):
    db = sqlite3.connect(path, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name:format=duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=8,
    )
    obj = json.loads(raw)
    s = obj["streams"][0]
    return float(obj["format"]["duration"]), s["width"], s["height"], s["codec_name"]


def build(path=DATABASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in (RELEASE / "claims.jsonl").read_text().splitlines()
        if line
    ]
    splits = groups(rows)
    inventory = {}
    for folder in [PILOT, PRIVATE]:
        for item in read_csv(folder / "media_inventory.csv"):
            media = folder / item["local_path"]
            if media.is_file() and media.stat().st_size == int(item["bytes"]):
                with media.open("rb") as source:
                    if (
                        hashlib.file_digest(source, "sha256").hexdigest()
                        == item["sha256"]
                    ):
                        inventory[item["publisher_capture_url"]] = (media, item)
    with closing(connect(path)) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript((RELEASE / "schema.sql").read_text())

        # Existing human-reviewed or manual records are kept across catalog refreshes.
        db.execute(
            "UPDATE assets SET local_path=NULL,media_status='documented' WHERE capture_method='publisher screen recording'"
        )

        def asset(url, capture=None):
            url = canonical(url)
            key = identifier(url)
            db.execute(
                "INSERT INTO assets(id,source_url,capture_url,media_status) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET capture_url=COALESCE(excluded.capture_url,assets.capture_url)",
                (key, url, capture, "documented"),
            )
            if capture in inventory:
                file, detail = inventory[capture]
                dur, w, h, codec = probe(file)
                db.execute(
                    """UPDATE assets SET local_path=?,sha256=?,duration_seconds=?,width=?,height=?,codec=?,
                            file_bytes=?,capture_method='publisher screen recording',media_status='playable' WHERE id=?""",
                    (
                        str(file.resolve()),
                        detail["sha256"],
                        dur,
                        w,
                        h,
                        codec,
                        file.stat().st_size,
                        key,
                    ),
                )
            return key

        for r in rows:
            platform, url = identify(r["post_url"])
            key = asset(url, r["query_capture"])
            post = identifier(url)
            evidence = r["investigation"]
            db.execute(
                "INSERT INTO investigations VALUES(?,?,?) ON CONFLICT(url) DO UPDATE SET publication_date=excluded.publication_date",
                (evidence, urlsplit(evidence).hostname, r["review_date"]),
            )
            # A claimed flood can depict glacier calving or an invented scene.
            source_type = {
                "kachin-jade-mine": "non_disaster",
                "glacier-compilation": "glacier_footage",
                "columbia-glacier": "glacier_calving",
            }.get(
                r["family"],
                "unverified_scene"
                if "ai_generated" in r["subtypes"]
                else r["disaster_type"],
            )
            for event, place, source, kind in [
                (r["claimed_event"], r["claimed_location"], None, r["disaster_type"]),
                (
                    r["family"],
                    r["verified_location"],
                    evidence if r["verified_location"] else None,
                    source_type,
                ),
            ]:
                db.execute(
                    """INSERT INTO events(id,disaster_type,place,verification_url) VALUES(?,?,?,?)
                           ON CONFLICT(id) DO UPDATE SET disaster_type=excluded.disaster_type,
                           place=COALESCE(excluded.place,events.place),
                           verification_url=COALESCE(excluded.verification_url,events.verification_url)""",
                    (event, kind, place, source),
                )
            db.execute(
                """INSERT OR IGNORE INTO posts(id,canonical_url,original_url,platform,original_post_date,
                       timestamp_source,archived_url,asset_id) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    post,
                    url,
                    r["post_url"],
                    platform,
                    r["post_date"],
                    evidence if r["post_date"] else None,
                    r["archive"],
                    key,
                ),
            )
            pool = "B" if r["verdict"] == "supported" else "A"
            db.execute(
                """INSERT INTO claims(sample_id,post_id,normalized_claim,claimed_event,claimed_location,
                       family_id,split,pool,source_record) VALUES(?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(sample_id) DO UPDATE SET split=excluded.split,normalized_claim=excluded.normalized_claim,
                       claimed_event=excluded.claimed_event,claimed_location=excluded.claimed_location,family_id=excluded.family_id,
                       post_id=excluded.post_id,pool=excluded.pool,source_record=excluded.source_record""",
                (
                    r["sample_id"],
                    post,
                    r["claim"],
                    r["claimed_event"],
                    r["claimed_location"],
                    r["family"],
                    splits[r["sample_id"]],
                    pool,
                    r["source_record"],
                ),
            )
            ref = None
            if r["reference_url"]:
                ref = asset(r["reference_url"], r["reference_capture"])
                db.execute(
                    "INSERT OR IGNORE INTO reference_assets VALUES(?,?,?,?,?,?,?,?)",
                    (
                        ref,
                        r["family"],
                        r["verified_location"],
                        r["reference_publication"],
                        evidence,
                        "fact_check",
                        None,
                        None,
                    ),
                )
            db.execute(
                "INSERT OR REPLACE INTO evidence(sample_id,investigation,reference_id,relation) VALUES(?,?,?,?)",
                (r["sample_id"], evidence, ref, "reported_by_publisher"),
            )
            db.execute(
                "INSERT OR REPLACE INTO annotations VALUES(?,?,?,?,?,?,?)",
                (
                    r["sample_id"],
                    "published_fact_check",
                    "publisher",
                    r["verdict"],
                    json.dumps(r["subtypes"]),
                    None,
                    "independent_review_pending",
                ),
            )
        for ev in read_csv(RELEASE / "event_sources.csv"):
            db.execute(
                """INSERT INTO events(id,disaster_type,place,start_date,end_date,country,verification_url)
                       VALUES(?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET start_date=excluded.start_date,
                       end_date=excluded.end_date,country=excluded.country,verification_url=excluded.verification_url""",
                tuple(
                    ev[k] or None
                    for k in (
                        "event_id",
                        "disaster_type",
                        "place",
                        "start_date",
                        "end_date",
                        "country",
                        "verification_url",
                    )
                ),
            )
        snapshot = read_csv(PRIVATE / "reference_archive.csv") or read_csv(
            RELEASE / "reference_inventory.csv"
        )
        for rec in snapshot:
            if re.search(
                r"protest|parliament|singha.?durbar|singha.?darbar|singhdarbar|gen.?z|plane crash|plane wreckage|aircraft crash|aviation|विमान|संसद|सिंहदरबार",
                rec.get("title", ""),
                re.I,
            ):
                # Older local catalogs may have included these as category=fire.
                db.execute(
                    "DELETE FROM reference_assets WHERE id=? AND source_dataset='existing_postgres'",
                    (identifier(canonical(rec["source_url"])),),
                )
                continue
            key = asset(rec["source_url"])
            db.execute(
                "INSERT OR IGNORE INTO reference_assets VALUES(?,?,?,?,?,?,?,?)",
                (
                    key,
                    None,
                    rec["location_text"],
                    rec["publication_ts"][:10],
                    rec["source_url"],
                    "existing_postgres",
                    rec["status"],
                    rec["is_verified_subset"] == "True",
                ),
            )
            # Resolve only local bytes explicitly identified by the archive checksum.
            try:
                platform, url = identify(rec["source_url"])
            except ValueError:
                continue
            if platform != "YouTube":
                continue
            f = PROJECT_ROOT / "data/raw_videos" / (url.split("=")[-1] + ".mp4")
            if f.is_file() and rec.get("checksum_sha256"):
                with f.open("rb") as src:
                    digest = hashlib.file_digest(src, "sha256").hexdigest()
                if digest == rec["checksum_sha256"]:
                    dur, w, h, codec = probe(f)
                    db.execute(
                        "UPDATE assets SET local_path=?,sha256=?,duration_seconds=?,width=?,height=?,codec=?,file_bytes=?,media_status='local_probed' WHERE id=? AND local_path IS NULL",
                        (str(f), digest, dur, w, h, codec, f.stat().st_size, key),
                    )
        for receipt in read_csv(PRIVATE / "reference_decodes.csv"):
            if receipt["status"] == "decoded":
                db.execute(
                    "UPDATE assets SET media_status='archive_decoded' WHERE id=? AND sha256=? AND local_path IS NOT NULL",
                    (receipt["asset_id"], receipt["sha256"]),
                )
        for record in read_csv(RELEASE / "footage_events.csv"):
            db.execute(
                "INSERT OR REPLACE INTO footage_events VALUES(?,?)",
                (record["family_id"], record["event_id"]),
            )
        for link in read_csv(RELEASE / "archive_event_links.csv"):
            db.execute(
                "UPDATE reference_assets SET event_id=? WHERE id=? AND source_dataset='existing_postgres'",
                (link["event_id"], identifier(canonical(link["source_url"]))),
            )
        for rec in read_csv(
            PROJECT_ROOT / "research/experiments/acquisition_results.csv"
        ):
            db.execute(
                "INSERT OR IGNORE INTO acquisition_attempts VALUES(?,?,?,?,?,?,?)",
                (
                    identifier(rec["url"] + rec["checked_at"]),
                    rec["url"],
                    rec["route"],
                    rec["checked_at"],
                    rec["status"],
                    rec["seconds"],
                    rec["error_type"],
                ),
            )
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Inconsistent evidence relationships")
        db.execute("PRAGMA user_version=2")
    return path


@contextmanager
def _exclusive_catalog_lock(lock):
    if os.name == "nt":
        import msvcrt

        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
                time.sleep(0.1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def ensure_catalog():
    """Serialize first-use initialization across server processes."""
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "catalog.lock").open("a+b") as lock, _exclusive_catalog_lock(lock):
        if DATABASE.is_file():
            with closing(connect()) as db:
                if db.execute("PRAGMA user_version").fetchone()[0] == 2:
                    return
        build()


if __name__ == "__main__":
    print(build())
