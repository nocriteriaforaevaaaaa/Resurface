"""Hydrate explicitly documented publisher captures for local research. Never uploads assets."""

import argparse
import csv
import fcntl
import hashlib
import json
import subprocess
import requests
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.robotparser import RobotFileParser

from src.benchmark.transfer import retrieve
from scripts.collect_disaster_articles import AGENT, HOST, fetch

PRIVATE = Path("data/benchmark_private")
PILOT = Path("data/social_repost_pilot")
RELEASE = Path("research/release/claims.jsonl")
LOG = PRIVATE / "media_attempts.jsonl"


def records():
    with RELEASE.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def local_assets():
    result = {}
    for manifest in [PILOT / "media_inventory.csv", PRIVATE / "media_inventory.csv"]:
        if manifest.exists():
            with manifest.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    p = manifest.parent / row["local_path"]
                    if p.is_file() and p.stat().st_size == int(row["bytes"]):
                        with p.open("rb") as src:
                            if (
                                hashlib.file_digest(src, "sha256").hexdigest()
                                == row["sha256"]
                            ):
                                result[row["publisher_capture_url"]] = (
                                    p,
                                    row["sha256"],
                                )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delay", type=float, default=1)
    p.add_argument("--transport", choices=("resumable", "curl"), default="resumable")
    p.add_argument(
        "--only", help="Process one filename from the documented publisher inventory"
    )
    args = p.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "hydrate.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        collect(args)


def collect(args):
    media = PRIVATE / "media"
    media.mkdir(exist_ok=True, parents=True)
    logpath = PRIVATE / "media_inventory.csv"
    existing = local_assets()
    robot_path = PRIVATE / "media_robots.txt"
    fetch(f"https://{HOST}/robots.txt", robot_path, 1_000_000)
    robots = RobotFileParser()
    robots.parse(robot_path.read_text().splitlines())
    urls = sorted(
        {
            r[k]
            for r in records()
            for k in ("reference_capture", "query_capture")
            if r[k]
        }
    )
    with logpath.open("a", newline="") as f, LOG.open("a") as log:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(
                [
                    "publisher_capture_url",
                    "local_path",
                    "bytes",
                    "sha256",
                    "duration_seconds",
                ]
            )
        for url in urls:
            if url in existing or (args.only and not url.endswith("/" + args.only)):
                continue
            started = time.monotonic()
            item = {
                "url": url,
                "transport": args.transport,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                if not robots.can_fetch(AGENT, url):
                    raise ValueError("robots_disallowed")
                partials = PRIVATE / "partial_transfers"
                partials.mkdir(exist_ok=True)
                dest = partials / (hashlib.sha256(url.encode()).hexdigest() + ".part")
                if args.transport == "curl":
                    fetch(url, dest.with_suffix(".mp4"), 180_000_000, timeout=240)
                    dest = dest.with_suffix(".mp4")
                else:
                    retrieve(url, dest, 180_000_000)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-xerror",
                        "-threads",
                        "2",
                        "-protocol_whitelist",
                        "file",
                        "-f",
                        "mov",
                        "-i",
                        str(dest),
                        "-map",
                        "0:v:0",
                        "-enc_time_base:v",
                        "1:90000",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    check=True,
                    timeout=90,
                )
                duration = float(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-f",
                            "mov",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "csv=p=0",
                            str(dest),
                        ],
                        timeout=10,
                    )
                )
                with dest.open("rb") as source:
                    sha = hashlib.file_digest(source, "sha256").hexdigest()
                target = media / (sha + ".mp4")
                dest.replace(target)
                w.writerow(
                    [
                        url,
                        target.relative_to(PRIVATE),
                        target.stat().st_size,
                        sha,
                        duration,
                    ]
                )
                f.flush()
                item.update(status="playable", bytes=target.stat().st_size)
            except (
                ValueError,
                OSError,
                RuntimeError,
                requests.RequestException,
                subprocess.SubprocessError,
            ) as exc:
                item.update(status="failed", error=str(exc)[:350])
            item["elapsed_seconds"] = round(time.monotonic() - started, 3)
            log.write(json.dumps(item) + "\n")
            log.flush()
            time.sleep(max(args.delay, robots.crawl_delay(AGENT) or 0))


if __name__ == "__main__":
    main()
