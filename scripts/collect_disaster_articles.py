"""Cache disaster fact-check HTML and inventory publisher-hosted recordings. No social-site crawling."""

import argparse
import csv
import hashlib
import json
import os
import ipaddress
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from scripts.find_factcheck_recordings import ArticleMedia
from scripts.social_acquisition_experiment import DISASTER

ROOT = Path("data/benchmark_private/articles")
HOST = "nepalfactcheck.org"
AGENT = "ResurfaceResearch/1.0"


def fetch(url, dest, limit, timeout=None):
    if urlsplit(url).hostname != HOST or urlsplit(url).scheme != "https":
        raise ValueError("Unsupported publisher")
    # No redirects to other hosts. Only accept complete HTTP 200 responses.
    tmp = dest.with_suffix(".part")
    command = [
        "curl",
        "-4",
        "-A",
        AGENT,
        "--silent",
        "--show-error",
        "--fail",
        "--connect-timeout",
        "6",
        "--max-time",
        str(timeout or (100 if limit > 2_000_000 else 18)),
        "--max-filesize",
        str(limit),
        "--output",
        str(tmp),
        "--write-out",
        "%{http_code}",
        url,
    ]
    # Optional operator-selected address of the publisher's public CDN for flaky routes.
    # TLS hostname verification and the destination host remain unchanged.
    hint = os.environ.get("RESURFACE_PUBLISHER_ADDRESS")
    if hint:
        ip = ipaddress.ip_address(hint)
        if ip.version != 4 or not ip.is_global:
            raise ValueError("Expected a public IPv4 publisher address")
        command[1:1] = ["--resolve", f"{HOST}:443:{ip}"]
    r = subprocess.run(command, capture_output=True, text=True)
    if r.returncode or r.stdout != "200":
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"curl={r.returncode} http={r.stdout}")
    tmp.replace(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--delay", type=float, default=1)
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    robots_url = f"https://{HOST}/robots.txt"
    fetch(robots_url, ROOT / "robots.txt", 1_000_000)
    robots = RobotFileParser()
    robots.parse((ROOT / "robots.txt").read_text().splitlines())
    results = []
    with args.snapshot.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            url = row["source_url"]
            if urlsplit(url).hostname != HOST or not DISASTER.search(row["headline"]):
                continue
            if not row["date_published"] or row["date_published"] < "2023-12-10":
                continue
            path = ROOT / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".html")
            media = ArticleMedia()
            status = "robots_disallowed"
            if robots.can_fetch(AGENT, url):
                try:
                    if not path.exists():
                        fetch(url, path, 2_000_000)
                        time.sleep(max(args.delay, robots.crawl_delay(AGENT) or 0))
                    media.feed(path.read_text())
                    media.close()
                    status = "article_read"
                except (ValueError, OSError, RuntimeError) as exc:
                    status = str(exc)
            results.append(
                {
                    "id": row["example_id"],
                    "article": url,
                    "status": status,
                    "mp4": list(media.recordings),
                }
            )
            if len(results) >= args.limit:
                break
    dest = Path("research/experiments/publisher_discovery.json")
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(
        len(results),
        "articles,",
        sum(len(r["mp4"]) for r in results),
        "linked recordings",
    )


if __name__ == "__main__":
    main()
